import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "09_Experiments"))
import qualify_k6 as qualification
from k6_env import K6Env


RULE = yaml.safe_load(qualification.CONFIG.read_bytes())["teacher"]
LEARNING = yaml.safe_load(qualification.LEARNING.read_bytes())


class QualificationTests(unittest.TestCase):
    def test_request_from_public_observation_and_different_reference_env(self):
        env = K6Env("direct")
        obs, _ = env.reset(90817)
        public = K6Env("direct")  # No episode, RNG streams or hidden state.
        z = qualification.feasible_request(obs, public, RULE)
        self.assertEqual(z.shape, (24,))
        np.testing.assert_array_equal(z[12:18], -1)
        np.testing.assert_array_equal(z[18:], 0)
        checked, reason, _ = qualification.direct_check(public, obs, z)
        self.assertTrue(checked, reason)
        _, _, done, _, info = env.step(z)
        self.assertFalse(done or info["fallback"])
        self.assertGreater(info["completed_bit"], 0)

    def test_energy_inventory_and_final_slot_bounds(self):
        checker = K6Env("direct")
        obs, _ = checker.reset(90817)
        physical = obs * checker.observation_scale
        physical[0] = checker.N - 1
        physical[13:19] = checker.qmax / 6
        physical[19:25] = 0
        physical[25] = checker.b
        obs = physical / checker.observation_scale
        z = qualification.feasible_request(obs, checker, RULE)
        np.testing.assert_array_equal(z[:18], -1)
        self.assertTrue(qualification.direct_check(checker, obs, z)[0])

    def test_calibration_uses_same_requests_and_active_prefix(self):
        torch.set_num_threads(1)
        env = K6Env("direct")
        obs, _ = env.reset(90817)
        z = qualification.feasible_request(obs, K6Env("direct"), RULE)
        data = (np.asarray([obs, obs]), np.asarray([z, z]))
        settings = dict(updates=2, learning_rate=0.001, latent_clip_epsilon=1e-6)
        records = []
        for arm in ("sac-direct", "td3-direct", "sac-strict-fixed05"):
            actor, record = qualification.calibrate(arm, 7, LEARNING["arms"][arm], [16, 16], settings, data)
            action = qualification.actor_request(actor, obs)
            self.assertTrue(np.all(np.isfinite(action)) and np.all(np.abs(action) <= 1))
            self.assertEqual((record["samples"], record["updates"], record["target_field"]), (2, 2, "request_z"))
            if arm.endswith("fixed05"):
                np.testing.assert_array_equal(action[18:], 0)
            records.append(record)
        self.assertEqual(len({r["source_sha256"] for r in records}), 1)
        self.assertEqual(records[0]["target_sha256"], records[1]["target_sha256"])
        self.assertNotEqual(records[0]["target_sha256"], records[2]["target_sha256"])

    def test_criteria_require_both_exposures_and_all_ledger_checks(self):
        valid = dict(ledger_passed=True, base_certified=True, completed_bit=1)
        self.assertTrue(qualification.qualifies([valid]))
        self.assertFalse(qualification.qualifies([]))
        for key, replacement in (("ledger_passed", False), ("base_certified", False), ("completed_bit", 0)):
            self.assertFalse(qualification.qualifies([dict(valid, **{key: replacement})]))

    def test_path_overlap_stops_before_running(self):
        with self.assertRaises(ValueError):
            qualification.check_seed_isolation([LEARNING["formal_proposal"]["test_path_ids"][0]], LEARNING, 20)

    def test_failed_direct_leg_stops_later_arms_and_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "failed"
            with patch.object(qualification, "run_arm", side_effect=[None, RuntimeError("fixture failure")]) as run:
                with patch("sys.stdout", new=io.StringIO()):
                    self.assertFalse(qualification.run(out))
            self.assertEqual([(c.args[0], c.args[1]) for c in run.call_args_list],
                             [("sac-direct", 520101), ("td3-direct", 520101)])
            error = json.loads((out / "failure_reasons.json").read_text(encoding="utf-8"))
            self.assertEqual(error["qualification_stop"]["arm"], "td3-direct")
            self.assertFalse((out / "slots_520102.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
