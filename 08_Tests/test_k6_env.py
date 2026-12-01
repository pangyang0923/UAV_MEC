import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "06_Source"))
from k6_env import K6Env, SearchDeadline


def action(power=0, local=0, edge=0, split=0.5):
    return 2 * np.repeat([power, local, edge, split], 6) - 1


class EnvironmentTests(unittest.TestCase):
    def env(self, mechanism="direct", **options):
        env = K6Env(mechanism, **options)
        env.reset(123)
        return env

    def test_split_and_conservation(self):
        for beta in (0, 0.5, 1):
            with self.subTest(beta=beta):
                env = self.env()
                _, _, _, _, x = env.step(action(split=beta))
                np.testing.assert_allclose(x["L_next"], (1 - beta) * x["A"])
                np.testing.assert_allclose(x["O_next"], beta * x["A"])
                np.testing.assert_allclose(x["residual"], 0, atol=1e-8)
        env = self.env()
        env.A[:] = 200
        env.L[:] = env.Lmax - 50
        env.O[:] = env.Omax
        _, _, _, _, x = env.step(action(local=0.5, split=0.5))
        np.testing.assert_allclose(x["admission_local"], 50)
        np.testing.assert_allclose(x["reject_local"], 50)
        np.testing.assert_allclose(x["reject_offload"], 100)
        self.assertLess(x["L_next"][0], env.Lmax[0])

    def test_no_phantom_upload(self):
        env = self.env()
        env.A[:] = 0
        _, _, _, _, x = env.step(action(power=1))
        np.testing.assert_array_equal(x["d"], 0)
        np.testing.assert_array_equal(x["action"][:6], 0)
        np.testing.assert_array_equal(x["user_energy"], 0)

    def test_new_upload_only_computed_next_slot(self):
        env = self.env()
        _, reward, _, _, x = env.step(action(power=0.1, split=1))
        self.assertGreater(sum(x["d"]), 0)
        self.assertEqual(reward, 0)
        np.testing.assert_array_equal(x["u"], 0)
        _, reward, _, _, x = env.step(action(edge=0.05, split=1))
        self.assertGreater(reward, 0)
        self.assertTrue(np.all(x["u"] <= x["Q"]))

    def test_local_cannot_compute_unavailable_tasks(self):
        env = self.env()
        env.A[:] = 0
        _, reward, _, _, x = env.step(action(local=1))
        self.assertTrue(x["fallback"])
        self.assertEqual(reward, 0)
        np.testing.assert_array_equal(x["ell"], 0)

    def test_shared_cpu_cap(self):
        env = self.env()
        env.Q[:] = 800000
        _, _, _, _, x = env.step(action(edge=0.2))
        self.assertTrue(x["fallback"])
        self.assertLessEqual(sum(x["action"][12:18]), env.fmax)
        _, _, _, _, x = env.step(action(edge=0.125))
        self.assertFalse(x["fallback"])
        self.assertAlmostEqual(sum(x["action"][12:18]), 2.25e9)

    def test_user_and_uav_budget(self):
        env = self.env()
        env.E[:] = 0.001
        env.Eu = env.reserve
        env.Q[:] = 200000
        _, _, _, _, x = env.step(action(power=0.1, local=0.2, edge=0.05))
        self.assertTrue(x["fallback"])
        np.testing.assert_array_equal(x["E_next"], x["E"])
        self.assertEqual(x["Eu_next"], x["reserve_next"])
        env = self.env()
        env.Q[:] = 200000
        _, _, _, _, x = env.step(action(power=0.1, local=0.2, edge=0.05))
        self.assertFalse(x["fallback"])
        np.testing.assert_allclose(x["E"] - x["E_next"], x["user_energy"], atol=1e-15)
        self.assertAlmostEqual(x["Eu"] - x["Eu_next"], 110 + x["edge_energy"])

    def test_noma_and_sic(self):
        p = np.array([0.01, 0.04, 0, 0, 0, 0])
        for scenario in ("K6-R3-S0", "K6-R3-S1-RX"):
            env = self.env(scenario=scenario)
            env.g[:2] = [2e-10, 1e-10]
            first, last = (0, 1) if scenario.endswith("S0") else (1, 0)
            self.assertEqual(env._sic(p)[0], [first, last])
            received = env.g * p
            r = env.rates(p)
            self.assertAlmostEqual(r[first], env.B * np.log2(1 + received[first] / (env.noise + received[last])))
            self.assertAlmostEqual(r[last], env.B * np.log2(1 + received[last] / env.noise))
            env.g[:2] = 1e-10
            self.assertEqual(env._sic(np.ones(6))[0], [0, 1])
        env = self.env(scenario="K6-R3-S2-PAIR")
        np.testing.assert_array_equal(env.pairs + 1, [[1, 3], [5, 6], [4, 2]])

    def test_strict_next_slot_commitment_and_reserve(self):
        env = self.env("strict")
        with patch.object(env, "_solve", side_effect=RuntimeError("injected solver failure")):
            _, _, _, _, x = env.step(action(power=0.05, split=1))
            self.assertGreater(sum(x["d"]), 0)
            self.assertGreaterEqual(x["Eu_next"], x["reserve_next"] + x["new_commitment_energy"])
            _, _, _, _, y = env.step(action())
            self.assertTrue(y["fallback"])
            np.testing.assert_array_equal(y["fulfilled"], x["d"])
            np.testing.assert_array_equal(y["u"], x["d"])
            self.assertAlmostEqual(y["edge_energy"], x["new_commitment_energy"])

    def test_request_can_execute_exact_batch_with_new_upload(self):
        env = self.env("strict")
        with patch.object(env, "_solve", side_effect=RuntimeError("injected solver failure")):
            _, _, _, _, x = env.step(action(power=0.05, split=1))
            self.assertGreater(x["d"].sum(), 0)
            z = action(power=0.04, local=0.1)
            z[12:18] = 2 * (env.h * env.cU / env.dt) / env.fmax - 1
            _, _, _, _, y = env.step(z)
        self.assertFalse(y["fallback"])
        np.testing.assert_array_equal(y["u"], x["d"])
        self.assertGreater(y["d"].sum(), 0)
        self.assertGreater(y["ell"].sum(), 0)

    def test_final_upload_off_and_remaining_inventory(self):
        env = self.env()
        env.t = env.N - 1
        env.Eu = env.reserve + 1
        env.O[:] = 100
        obs, reward, done, truncated, x = env.step(action(power=1, split=1))
        self.assertTrue(done)
        self.assertFalse(truncated)
        self.assertEqual(reward, 0)
        np.testing.assert_array_equal(x["d"], 0)
        self.assertTrue(np.all(x["O_next"] > 0))
        raw = obs * env.observation_scale
        np.testing.assert_array_equal(raw[26:44], 0)
        self.assertEqual(raw[-1], x["Z"])
        with self.assertRaises(RuntimeError):
            env.step(action())

    def test_timeout_failure_and_rejected_solver_result(self):
        for error, timed_out in ((RuntimeError("injected"), False), (SearchDeadline(), True)):
            env = self.env("projection", timing="profile")
            with patch.object(env, "_solve", side_effect=error):
                _, _, _, _, x = env.step(action(edge=1))
            self.assertTrue(x["fallback"])
            self.assertEqual(x["search_timeout"], timed_out)
        env = self.env("projection")
        invalid = SimpleNamespace(x=np.ones(30), status=0, success=True, nit=1, message="injected")
        with patch.object(env, "_solve", return_value=invalid):
            _, _, _, _, x = env.step(action(edge=1))
        self.assertTrue(x["fallback"])
        self.assertTrue(all(not e["certified"] for e in x["events"]))

    def test_late_solver_answer_is_discarded(self):
        env = self.env("projection", timing="profile")
        clock = [0.0]

        def late_result(*args):
            clock[0] = 0.081
            vector = np.r_[(action(power=0.05) + 1) / 2, np.zeros(6)]
            return SimpleNamespace(x=vector, status=0, success=True, nit=1, message="late")

        with patch("k6_env.perf_counter", side_effect=lambda: clock[0]):
            with patch.object(env, "_solve", side_effect=late_result):
                _, _, _, _, x = env.step(action(edge=1))
        self.assertTrue(x["search_timeout"])
        self.assertTrue(x["fallback"])
        np.testing.assert_array_equal(x["d"], 0)

    def test_no_numerical_slack_for_shared_cpu(self):
        env = self.env()
        env.Q[:] = 800000
        x = np.r_[np.zeros(12), np.full(6, 500e6), np.full(6, 0.5)]
        decision, _ = env._certify(x)
        self.assertIsNotNone(decision)
        x[12] = np.nextafter(x[12], np.inf)
        decision, reason = env._certify(x)
        self.assertIsNone(decision)
        self.assertEqual(reason, "boundary")

    def test_strict_upload_does_not_spend_reserved_hover_energy(self):
        strict = self.env("strict")
        plain = self.env("direct")
        x = np.r_[np.full(6, 0.01), np.zeros(12), np.ones(6)]
        for env in (strict, plain):
            env.Eu = env.reserve
        baseline, _ = plain._certify(x)
        protected, _ = strict._certify(x)
        self.assertGreater(baseline["d"].sum(), 0)
        np.testing.assert_array_equal(protected["d"], 0)
        np.testing.assert_array_equal(protected["action"][:6], 0)
        self.assertEqual(protected["Eu_next"], strict.reserve - strict.b)

    def test_reward_counts_only_actual_completion(self):
        env = self.env()
        env.Q[:] = 150000
        _, reward, _, _, x = env.step(action(power=0.1, local=0.1, edge=0.03, split=0.5))
        self.assertGreater(sum(x["d"]), 0)
        self.assertGreater(sum(x["u"]), 0)
        self.assertAlmostEqual(reward * 1e6, sum(x["ell"] + x["u"]))
        self.assertNotAlmostEqual(reward * 1e6, sum(x["ell"] + x["u"] + x["d"]))

    def test_seed_reproduces_complete_trajectory(self):
        def trace(seed, beta):
            env = self.env()
            obs, _ = env.reset(seed)
            rows = [obs]
            for _ in range(env.N):
                obs, _, _, _, _ = env.step(action(split=beta))
                rows.append(obs)
            return np.array(rows)
        first = trace(127, 0.3)
        np.testing.assert_array_equal(first, trace(127, 0.3))
        np.testing.assert_array_equal(first[:, 26:38], trace(127, 0.8)[:, 26:38])
        self.assertFalse(np.array_equal(first, trace(128, 0.3)))

    def test_observation_request_and_execution(self):
        env = self.env(fixed_split=True)
        obs = env.observe()
        self.assertEqual(obs.shape, (45,))
        self.assertEqual(obs.dtype, np.float64)
        raw = obs * env.observation_scale
        np.testing.assert_array_equal(raw[26:32], env.A)
        before = env.observe()
        for z in (np.ones(23), np.full(24, np.nan), np.full(24, 1.01)):
            with self.assertRaises(ValueError):
                env.step(z)
            np.testing.assert_array_equal(env.observe(), before)
        _, _, _, _, x = env.step(action(power=0.1, local=0.04, split=0.9))
        np.testing.assert_allclose(x["request_z"], action(power=0.1, local=0.04, split=0.9))
        np.testing.assert_allclose(x["action"][:6], 0.01)
        np.testing.assert_allclose(x["action"][6:12], 24e6)
        np.testing.assert_array_equal(x["action"][18:], 0.5)

    def test_weak_ranking_and_projection_use_common_pool(self):
        z = action(split=0.5)
        for mechanism, chosen in (("weak", 2), ("projection", 0)):
            env = self.env(mechanism)
            point = action(power=0.05, split=0.5)
            solver = SimpleNamespace(x=np.r_[(point + 1) / 2, np.zeros(6)],
                                     status=0, success=True, nit=1, message="injected feasible point")
            with patch.object(env, "_solve", return_value=solver):
                _, _, _, _, x = env.step(z)
            self.assertEqual(x["candidate_index"], chosen)
            self.assertEqual(x["new_commitment_energy"], 0)


if __name__ == "__main__":
    unittest.main()
