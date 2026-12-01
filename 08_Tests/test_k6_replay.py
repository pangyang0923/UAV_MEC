import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "09_Experiments"))
from train_k6 import CONFIG, collect
from k6_env import K6Env, SearchDeadline
from k6_learning import Batch, Learner, Replay


CFG = yaml.safe_load(CONFIG.read_text(encoding="utf-8-sig"))["learner"]


class ReplayTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_actual_request_and_execution_separate(self):
        env = K6Env("direct")
        state, _ = env.reset(777)
        z = np.r_[np.full(18, -1.), np.ones(6)]
        z[:6] = -0.8
        z[6:12] = 1  # No local workload. Reject and run the physical fallback.
        replay = Replay(2, 7)
        with patch.object(env, "step", wraps=env.step) as step:
            successor, reward, done, cut, info = collect(env, state, z, replay)
        actual = step.call_args.args[0]
        self.assertTrue(info["fallback"])
        np.testing.assert_array_equal(actual, z)
        np.testing.assert_array_equal(replay.request[0], actual)
        self.assertFalse(np.array_equal(replay.request[0], info["action"]))
        np.testing.assert_array_equal(replay.state[0], state)
        np.testing.assert_array_equal(replay.next_state[0], successor)
        self.assertEqual(replay.reward[0, 0], reward)
        self.assertFalse(done or cut)

    def test_active_dims_critic_input_and_fixed_expansion(self):
        for dims in (18, 24):
            for algorithm in ("sac", "td3"):
                env = K6Env("direct", fixed_split=dims == 18)
                state, _ = env.reset(777)
                learner = Learner(algorithm, dims, CFG)
                action = learner.act(state)
                self.assertEqual(action.shape, (dims,))
                replay = Replay(1, 7)
                _, _, _, _, info = collect(env, state, action, replay)
                critic_calls = []
                hook = learner.critic.register_forward_pre_hook(
                    lambda _, args: critic_calls.append(args[1].detach().numpy().copy()))
                try:
                    learner.update(replay.sample(1))
                    learner.update(replay.sample(1))
                finally:
                    hook.remove()
                self.assertTrue(all(call.shape == (1, dims) for call in critic_calls))
                np.testing.assert_array_equal(critic_calls[0][0], action)
                if dims == 18:
                    np.testing.assert_array_equal(replay.request[0, 18:], 0)
                    np.testing.assert_array_equal(info["action"][18:], 0.5)
                if algorithm == "sac":
                    self.assertEqual(learner.target_entropy, -dims)

    def test_reward_counts_completed_bits(self):
        env = K6Env("direct")
        state, _ = env.reset(777)
        z = np.r_[np.full(6, -0.8), np.full(6, -0.7), np.full(6, -1.), np.zeros(6)]
        replay = Replay(1, 7)
        _, reward, _, _, info = collect(env, state, z, replay)
        self.assertGreater(sum(info["d"]), 0)
        self.assertGreater(sum(info["ell"]), 0)
        self.assertAlmostEqual(reward * 1e6, sum(info["ell"] + info["u"]))
        self.assertEqual(replay.reward[0, 0], reward)

    def test_targets_use_next_state_and_request_and_only_mask_terminal(self):
        dtype = torch.float64
        state = torch.zeros((3, 45), dtype=dtype)
        next_state = torch.arange(135, dtype=dtype).reshape(3, 45)
        request = torch.full((3, 24), 0.8, dtype=dtype)
        rewards = torch.tensor([[1.], [2.], [3.]], dtype=dtype)
        batch = Batch(state, request, rewards, next_state, torch.tensor([[True], [False], [False]]),
                      torch.tensor([[False], [True], [False]]))
        for algorithm in ("sac", "td3"):
            learner = Learner(algorithm, 24, dict(CFG, target_noise=0))
            actor = learner.actor if learner.sac else learner.target_actor
            successor_action = torch.full((2, 24), -0.2, dtype=dtype)
            log_prob = torch.full((2, 1), -2., dtype=dtype) if learner.sac else None
            calls = []

            def target_critic(state, action):
                calls.append((state.clone(), action.clone()))
                return state[:, :1] / 10, state[:, :1] / 10 + 10

            with patch.object(actor, "forward", return_value=(successor_action, log_prob)) as forward:
                with patch.object(learner.target_critic, "forward", side_effect=target_critic):
                    result = learner.target(batch)
            torch.testing.assert_close(forward.call_args.args[0], next_state[1:])
            torch.testing.assert_close(calls[0][0], next_state[1:])
            torch.testing.assert_close(calls[0][1], successor_action)
            adjustment = 0.4 if learner.sac else 0
            torch.testing.assert_close(result, torch.tensor([[1.], [6.5 + adjustment], [12. + adjustment]],
                                                           dtype=dtype))

    def test_real_slot_20_and_external_truncation(self):
        env = K6Env("direct")
        obs, _ = env.reset(777)
        replay = Replay(21, 7)
        z = np.r_[np.full(18, -1.), np.zeros(6)]
        for t in range(20):
            obs, reward, done, cut, _ = collect(env, obs, z, replay, force_cutoff=t in (4, 19))
            self.assertEqual(done, t == 19)
            self.assertEqual(cut, t == 4)
        np.testing.assert_array_equal(replay.next_state[19], obs)
        self.assertTrue(replay.terminated[19, 0])
        self.assertFalse(replay.truncated[19, 0])
        self.assertTrue(replay.truncated[4, 0])
        self.assertFalse(replay.terminated[4, 0])
        np.testing.assert_array_equal(replay.next_state[4], replay.state[5])
        self.assertTrue(np.all(replay.next_state[4, 26:38] > 0))
        learner = Learner("sac", 24, CFG)
        last = Batch(*(torch.from_numpy(field[19:20]) for field in
                       (replay.state, replay.request, replay.reward, replay.next_state,
                        replay.terminated, replay.truncated)))
        with patch.object(learner.actor, "forward", side_effect=AssertionError("Bootstrapped terminal")):
            self.assertEqual(float(learner.target(last).item()), reward)

    def test_timeout_fallback_does_not_stop_episode(self):
        env = K6Env("projection", timing="profile")
        obs, _ = env.reset(777)
        replay = Replay(1, 7)
        z = np.r_[np.zeros(12), np.ones(6), np.zeros(6)]
        with patch.object(env, "_solve", side_effect=SearchDeadline()):
            successor, _, done, cut, info = collect(env, obs, z, replay)
        self.assertTrue(info["search_timeout"] and info["fallback"])
        self.assertFalse(done or cut)
        np.testing.assert_array_equal(replay.next_state[0], successor)

    def test_ring_overwrites_oldest_and_copies_request(self):
        replay = Replay(2, 7)
        obs = np.zeros(45)
        z = np.zeros(24)
        for i in range(3):
            z[:] = i / 3
            replay.add(obs, z, i, obs, False, False)
        z[:] = -1
        self.assertEqual(replay.size, 2)
        np.testing.assert_array_equal(replay.reward[:, 0], [2, 1])
        np.testing.assert_allclose(replay.request[:, 0], [2 / 3, 1 / 3])


if __name__ == "__main__":
    unittest.main()
