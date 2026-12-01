"""Authorized pilot entry point for all request-space SAC and TD3 arms."""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import torch
import yaml

from run_k6_acceptance import ROOT, json_value, validate
from k6_env import K6Env
from k6_learning import Learner, Replay, environment_request


CONFIG = ROOT / "07_Configs/K6_M5_LEARNING_R1.yaml"
TIMING_KEYS = {"actor_ms", "safety_ms", "environment_step_ms", "decision_ms",
               "anchor_ms", "elapsed_ms"}


def collect(env, obs, active, replay, force_cutoff=False):
    request = environment_request(active)
    if not np.isfinite(request).all() or np.any(np.abs(request) > 1):
        raise FloatingPointError("Invalid request")
    successor, reward, terminated, truncated, audit = env.step(request)
    validate(audit, env, obs, reward, successor, terminated)
    np.testing.assert_array_equal(audit["request_z"], request)
    truncated = truncated or (force_cutoff and not terminated)
    if replay is not None:
        replay.add(obs, request, reward, successor, terminated, truncated)
    return successor, reward, terminated, truncated, audit


def run_arm(arm, role, settings, pilot, timing="nominal", learner=None):
    profile = timing == "profile"
    if not profile:
        torch.manual_seed(pilot["master_seed"])
    rng = np.random.default_rng(pilot["master_seed"])
    fixed_split = role["fixed_split"]
    dims = 18 if fixed_split else 24
    env = K6Env(role["mechanism"], scenario=pilot["scenario"], fixed_split=fixed_split, timing=timing)
    if learner is None:
        learner = Learner(role["algorithm"], dims, settings)
    replay = None if profile else Replay(pilot["replay_capacity"], pilot["master_seed"] + 1)
    count = pilot["profile_steps"] if profile else pilot["steps"]
    seeds = [pilot["profile_seed"]] if profile else pilot["episode_seeds"]
    episode = 0
    obs, _ = env.reset(seeds[episode])
    rows = []
    for index in range(count):
        started = perf_counter()
        warmup = not profile and index < pilot["warmup"]
        actor_ms = None
        if warmup:
            active = rng.uniform(-1, 1, dims)
        else:
            active = learner.act(obs, deterministic=profile)
            actor_ms = (perf_counter() - started) * 1000
            if not profile and not learner.sac:
                active = np.clip(active + rng.normal(0, settings["exploration_noise"], dims), -1, 1)
        before_step = perf_counter()
        successor, reward, terminated, truncated, audit = collect(
            env, obs, active, replay, force_cutoff=index + 1 == count
        )
        # Environment timestamps precede the independent audit and replay insertion.
        decision_ms = (before_step - started) * 1000 + audit["elapsed_ms"]
        loss = {}
        if replay is not None and index >= pilot["warmup"] and replay.size >= pilot["batch_size"]:
            loss = learner.update(replay.sample(pilot["batch_size"]))
        rows.append(dict(audit, arm=arm, timing=timing, index=index + 1, seed=seeds[episode],
                         active_request=active, observation=obs, next_observation=successor, reward=reward,
                         terminated=terminated, truncated=truncated, warmup=warmup, actor_ms=actor_ms,
                         safety_ms=audit["safety_mapping_ms"], environment_step_ms=audit["elapsed_ms"],
                         decision_ms=decision_ms, loss=loss))
        obs = successor
        if (terminated or truncated) and index + 1 < count:
            episode += 1
            obs, _ = env.reset(seeds[episode])
    return rows, learner


def trajectory_digest(rows, learner):
    digest = hashlib.sha256()
    for row in rows:
        normalized = {k: v for k, v in row.items() if k not in TIMING_KEYS | {"safety_mapping_ms"}}
        digest.update(json.dumps(normalized, default=json_value, sort_keys=True, allow_nan=False).encode())
    for model in (learner.actor, learner.critic, learner.target_actor, learner.target_critic):
        if model is not None:
            for param in model.parameters():
                digest.update(param.detach().numpy().tobytes())
    if learner.sac:
        digest.update(learner.log_alpha.detach().numpy().tobytes())
    return digest.hexdigest()


def summary(rows):
    result = {"arm": rows[0]["arm"], "timing": rows[0]["timing"], "steps": len(rows),
              "completed_bit": sum(x["completed_bit"] for x in rows),
              "reward_sum": sum(x["reward"] for x in rows),
              "updates": sum(bool(x["loss"]) for x in rows),
              "actor_updates": sum("actor_loss" in x["loss"] for x in rows),
              "terminal": sum(x["terminated"] for x in rows),
              "truncated": sum(x["truncated"] for x in rows),
              "fallback_count": sum(x["fallback"] for x in rows),
              "search_timeout_count": sum(x["search_timeout"] for x in rows),
              "deadline_miss_count": sum(x["total_deadline_miss"] for x in rows)}
    result["fallback_rate"] = result["fallback_count"] / len(rows)
    result["search_timeout_rate"] = result["search_timeout_count"] / len(rows)
    result["deadline_miss_rate"] = result["deadline_miss_count"] / len(rows)
    for key in ("actor_ms", "safety_ms", "decision_ms"):
        values = [x[key] for x in rows if x[key] is not None]
        result[key] = {"median": float(np.median(values)), "p95": float(np.percentile(values, 95)),
                       "count": len(values)} if values else None
    return result


def run(out, selected):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8-sig"))
    roles, learner_cfg, pilot = (settings[key] for key in ("arms", "learner", "pilot"))
    out.mkdir(parents=True, exist_ok=True)
    results = []
    with (out / "pilot_slots.jsonl").open("w", encoding="utf-8") as stream:
        for arm in selected or roles:
            rows, learner = run_arm(arm, roles[arm], learner_cfg, pilot)
            result = summary(rows)
            assert result["updates"] == pilot["steps"] - pilot["warmup"]
            assert result["actor_updates"] > 0 and result["terminal"] == result["truncated"] == 1
            assert np.isclose(result["completed_bit"], result["reward_sum"] * 1e6, atol=1e-8, rtol=0)
            digest = trajectory_digest(rows, learner)
            if arm in ("sac-strict", "td3-direct"):
                duplicate, duplicate_learner = run_arm(arm, roles[arm], learner_cfg, pilot)
                assert digest == trajectory_digest(duplicate, duplicate_learner)
                result["reproduced"] = True
            result["deterministic_digest"] = digest
            results.append(result)
            if arm == "sac-strict":
                profile, _ = run_arm(arm, roles[arm], learner_cfg, pilot, "profile", learner)
                assert all(not r["terminated"] for r in profile)
                rows += profile
                results.append(summary(profile))
            for row in rows:
                stream.write(json.dumps(row, default=json_value, allow_nan=False) + "\n")
            stream.flush()
            print(f"{arm}: {result['steps']} steps, {result['updates']} updates, ledger checked", flush=True)
    meta = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                scipy=scipy.__version__, threads=torch.get_num_threads(), proposal=settings["version"],
                results=results)
    (out / "pilot_summary.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "09_Experiments/02_Runs/K6_M5_PILOT_R1")
    parser.add_argument("--arm", action="append", choices=yaml.safe_load(CONFIG.read_text(
        encoding="utf-8-sig"))["arms"])
    opts = parser.parse_args()
    run(opts.out, opts.arm)
