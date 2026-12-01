"""Run one frozen qualification campaign with a read-only R3 physical model."""
from collections import Counter
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from math import fsum
from pathlib import Path
from time import perf_counter
import argparse
import json
import platform

import numpy as np
import scipy
import torch
import torch.nn.functional as F
import yaml

from run_k6_acceptance import ROOT, json_value, validate
from k6_env import CONFIG as R3_CONFIG, K6Env
from k6_learning import Actor, Learner, environment_request


CONFIG = ROOT / "07_Configs/K6_M5_QUALIFICATION_R1.yaml"
LEARNING = ROOT / "07_Configs/K6_M5_LEARNING_R1.yaml"
PLAN = ROOT / "09_Experiments/01_Protocols/K6_M5_QUALIFICATION_PLAN_R1.md"
PILOT = ROOT / "09_Experiments/02_Runs/K6_M5_PILOT_R1"
PILOT_ARCHIVE = ROOT / "12_Deliveries/UAV_MEC_K6_M5_IMPLEMENTATION_R1.zip"
DIRECT = ("sac-direct", "td3-direct")


def feasible_request(obs, public, rule):
    """Compute a conservative request from the current public observation."""
    x = obs * public.observation_scale
    t = int(x[0])
    local, offload, edge, user_energy = x[1:25].reshape(4, 6)
    arrivals, gain = x[26:38].reshape(2, 6)
    share = rule["inventory_fraction"]
    energy_share = rule["energy_fraction_user_per_component"]
    beta = public.beta
    local_work = local + np.minimum((1 - beta) * arrivals, public.Lmax - local)
    offload_work = offload + np.minimum(beta * arrivals, public.Omax - offload)
    local_energy_cap = np.cbrt(energy_share * user_energy / (public.dt * public.kL))
    local_f = np.minimum.reduce([share * local_work * public.cL / public.dt, local_energy_cap,
                                 public.scale[6:12], np.full(6, rule["local_cap_cycles_per_s"])])
    available = max(0.0, x[25] - (public.N - t) * public.b)
    edge_limit = min(public.fmax, np.cbrt(available / (public.dt * public.kU)))
    edge_cap = min(rule["edge_cap_cycles_per_s_per_user"], share * edge_limit / public.K)
    edge_f = np.minimum(share * edge * public.cU / public.dt, edge_cap)
    leftover = edge - public.dt * edge_f / public.cU
    room = rule["shared_room_fraction"]
    shared_quota = room * max(0.0, public.qmax - fsum(leftover)) / public.K
    quota = np.minimum.reduce([offload_work, room * (public.Qmax - leftover),
                               np.full(6, min(shared_quota, rule["uplink_cap_bit_per_user"]))])
    sinr_cap = np.expm1(np.log(2) * quota / (public.B * public.dt))
    power_cap = np.divide(public.noise * sinr_cap, gain, out=np.zeros(6), where=gain > 0)
    power = np.minimum.reduce([power_cap, energy_share * user_energy / public.dt, public.scale[:6]])
    if t == public.N - 1:
        power[:] = 0
    return 2 * np.r_[power, local_f, edge_f, np.full(6, beta)] / public.scale - 1


def direct_check(checker, obs, z):
    """Invoke the unchanged base certificate without stepping any environment."""
    x = obs * checker.observation_scale
    checker.t = int(x[0])
    checker.L, checker.O, checker.Q, checker.E = x[1:25].reshape(4, 6)
    checker.Eu = x[25]
    checker.A, checker.g, checker.h = x[26:44].reshape(3, 6)
    checker.Z = int(x[44])
    decoded = checker.scale * (z + 1) / 2
    decision, reason = checker._certify(decoded)
    constraints = []
    if decision is None:
        _, _, edge_f, _, local, _, ell, edge_load = checker._services(decoded)
        if fsum(edge_f) > checker.fmax:
            constraints.append("shared_edge_cpu_limit")
        if np.any(edge_load > checker.Q):
            constraints.append("slot_start_edge_inventory")
        if np.any(ell > checker.L + local):
            constraints.append("local_inventory")
    return decision is not None, reason, constraints


def calibrate(arm, seed, role, widths, cfg, shared):
    obs, requests = shared
    dims = 18 if role["fixed_split"] else 24
    torch.manual_seed(seed)
    actor = Actor(dims, widths, role["algorithm"] == "sac")
    states, targets = torch.from_numpy(obs), torch.from_numpy(requests[:, :dims])
    epsilon = cfg["latent_clip_epsilon"]
    latent = targets.clamp(-1 + epsilon, 1 - epsilon).atanh()
    optimizer = torch.optim.Adam(actor.parameters(), lr=cfg["learning_rate"])
    losses = []
    with torch.no_grad():
        actor.net[-1].bias[:dims].copy_(latent.median(dim=0).values)
    for _ in range(cfg["updates"]):
        location = actor.net(states)[:, :dims]
        loss = F.mse_loss(location, latent)
        losses.append(float(loss.detach()))
        Learner.optimize(optimizer, loss)
    actor.requires_grad_(False).eval()
    with torch.no_grad():
        rmse = float(F.mse_loss(actor(states, deterministic=True)[0], targets).sqrt())
    if not np.isfinite(rmse) or not all(bool(torch.isfinite(p).all()) for p in actor.parameters()):
        raise FloatingPointError("Non-finite calibrated Actor")
    record = dict(arm=arm, seed=seed, effective_dimensions=dims, source_arm="sac-direct",
                  target_field="request_z", samples=len(states), updates=len(losses),
                  learning_rate=cfg["learning_rate"], normalized_rmse=rmse, latent_losses=losses,
                  source_sha256=sha256(obs.tobytes() + requests.tobytes()).hexdigest(),
                  target_sha256=sha256(np.ascontiguousarray(requests[:, :dims]).tobytes()).hexdigest(),
                  actor_sha256=sha256(b"".join(p.detach().numpy().tobytes() for p in actor.parameters())).hexdigest())
    return actor, record


@torch.no_grad()
def actor_request(actor, obs):
    return environment_request(actor(torch.from_numpy(obs), deterministic=True)[0].numpy())


def append(stream, row):
    try:
        line = json.dumps(row, default=json_value, allow_nan=False)
    except ValueError:
        # Preserve invalid numerical values as strings in failure evidence.
        line = json.dumps(json.loads(json.dumps(row, default=json_value), parse_constant=str))
    stream.write(line + "\n")
    stream.flush()


def qualifies(slots):
    return (bool(slots) and all(x["ledger_passed"] for x in slots)
            and any(x["base_certified"] for x in slots)
            and any(x["completed_bit"] > 0 for x in slots))


def run_arm(arm, seed, cfg, learning, checker, shared, log, calibration_log):
    role = learning["arms"][arm]
    env = K6Env(role["mechanism"], scenario=cfg["scenario"],
                fixed_split=role["fixed_split"], timing=cfg["timing"])
    obs, _ = env.reset(seed)
    initial = obs.copy()
    warmup, total = cfg["warmup_slots"], cfg["warmup_slots"] + cfg["actor_slots"]
    samples, requests, actor_rows = [], [], []
    for i in range(total):
        if i == warmup:
            if arm == DIRECT[0]:
                shared = (np.array(samples), np.array(requests))
            actor, calibration = calibrate(arm, seed, role, learning["learner"]["hidden"], cfg["calibration"], shared)
            initial_request = actor_request(actor, initial)
            passed, reason, constraints = direct_check(checker, initial, initial_request)
            calibration["empty_queue_probe"] = dict(
                base_certified=passed, rejection=reason, failed_checks=constraints,
                requested_uav_cpu_cycles_per_s=fsum(checker.scale[12:18] * (initial_request[12:18] + 1) / 2),
            )
            append(calibration_log, calibration)
        phase = "warmup" if i < warmup else "actor"
        row = dict(arm=arm, mechanism=role["mechanism"], seed=seed, slot=i, phase=phase,
                   observation=obs, ledger_passed=False, env_step_called=False)
        try:
            started = perf_counter()
            z = feasible_request(obs, checker, cfg["teacher"]) if phase == "warmup" else actor_request(actor, obs)
            row["request_generation_ms"] = (perf_counter() - started) * 1000
            row["request_z"] = z
            if z.shape != (24,) or not np.all(np.isfinite(z)) or np.any(np.abs(z) > 1):
                raise FloatingPointError("Invalid R3 request")
            passed, reason, constraints = direct_check(checker, obs, z)
            row.update(base_certified=passed, base_rejection=reason, base_failed_checks=constraints)
            if phase == "warmup" and not passed:
                raise RuntimeError(f"Common warmup request failed R3 base authentication ({reason}, {constraints})")
            row["env_step_called"] = True
            nxt, reward, term, trunc, info = env.step(z)
            row.update(info, next_observation=nxt, reward=reward, terminated=term, truncated=trunc,
                       requested_uav_cpu_cycles_per_s=fsum(info["request"][12:18]),
                       uav_energy_used_j=info["overhead_energy"] + info["edge_energy"])
            if not np.all(np.isfinite(nxt)) or not np.isfinite(reward):
                raise FloatingPointError("Non-finite transition")
            validate(info, env, obs, reward, nxt, term)
            np.testing.assert_array_equal(info["request_z"], z)
            successor = nxt * env.observation_scale
            np.testing.assert_array_equal(
                successor[1:26],
                np.r_[info["L_next"], info["O_next"], info["Q_next"], info["E_next"], info["Eu_next"]],
            )
            if term != (i == total - 1) or trunc:
                raise RuntimeError("Unexpected R3 service-period end")
            if arm in DIRECT and (passed != (info["candidate_index"] == 0) or passed == info["fallback"]):
                raise RuntimeError("Direct audit differs from certified execution")
            json.dumps(row, default=json_value, allow_nan=False)
            row["ledger_passed"] = True
        except Exception as error:
            row["execution_error"] = f"{type(error).__name__}: {error}"
            append(log, row)
            raise
        append(log, row)
        if arm == DIRECT[0] and phase == "warmup":
            samples.append(obs.copy())
            requests.append(info["request_z"].copy())
        if phase == "actor":
            actor_rows.append(row)
        obs = nxt
    if arm in DIRECT and not qualifies(actor_rows):
        raise RuntimeError(f"Actor takeover did not qualify ({arm}, seed {seed})")
    return shared


def phase_summary(rows):
    valid = [row for row in rows if row["ledger_passed"]]
    exposures = sum(row["base_certified"] for row in valid)
    fallback = sum(row["fallback"] for row in valid)
    edge_band = [row["requested_uav_cpu_cycles_per_s"] for row in valid]
    return dict(records=len(rows), environment_steps=sum(row["env_step_called"] for row in rows),
                ledger_passed_slots=len(valid), base_certified_slots=exposures, fallback_slots=fallback,
                base_certification_rate=exposures / len(valid) if valid else None,
                fallback_rate=fallback / len(valid) if valid else None,
                positive_completion_slots=sum(row["completed_bit"] > 0 for row in valid),
                completed_bit=fsum(row["completed_bit"] for row in valid),
                user_energy_used_j=[fsum(row["user_energy"][i] for row in valid) for i in range(6)],
                uav_background_energy_j=fsum(row["overhead_energy"] for row in valid),
                uav_edge_energy_j=fsum(row["edge_energy"] for row in valid),
                requested_uav_cpu_min_cycles_per_s=min(edge_band) if edge_band else None,
                requested_uav_cpu_max_cycles_per_s=max(edge_band) if edge_band else None)


def file_hashes(paths):
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in paths}


def write(path, value):
    path.write_text(json.dumps(value, default=json_value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def check_seed_isolation(seeds, learning, horizon):
    old, formal = learning["pilot"], learning["formal_proposal"]
    training_episodes = (formal["steps_per_training_run"] + horizon - 1) // horizon
    tuning_episodes = (formal["tuning_steps_per_trial"] + horizon - 1) // horizon
    other = {
        "uniform_pilot": set(old["episode_seeds"]) | {old["profile_seed"]},
        "proposed_formal_training": {
            formal["training_path_namespace"] + 10000 * replica + j
            for replica in range(len(formal["training_replicates"])) for j in range(1, training_episodes + 1)
        },
        "proposed_tuning_training": {
            formal["tuning_path_namespace"] + 100000 + j for j in range(1, tuning_episodes + 1)
        },
        "proposed_tuning_validation": set(formal["validation_path_ids"]),
        "proposed_independent_test": set(formal["test_path_ids"]),
    }
    overlaps = {name: sorted(set(seeds) & paths) for name, paths in other.items()}
    if any(overlaps.values()):
        raise ValueError(f"Qualification seeds overlap other cohorts: {overlaps}")
    return {name: len(paths) for name, paths in other.items()}


def run(out):
    if not __debug__:
        raise RuntimeError("R3 ledger checks require Python without -O")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = yaml.safe_load(CONFIG.read_bytes())
    learning = yaml.safe_load(LEARNING.read_bytes())
    checker = K6Env("direct", scenario=cfg["scenario"])
    total = cfg["warmup_slots"] + cfg["actor_slots"]
    if (cfg["paired_seeds"] != [520101, 520102, 520103] or cfg["arms"][:2] != list(DIRECT)
            or sorted(cfg["arms"]) != sorted(learning["arms"]) or cfg["timing"] != "nominal"
            or cfg["interaction_cap_per_arm_seed"] != 60 or total != checker.N or total > 60
            or not cfg["calibration"]["deterministic_takeover"]):
        raise ValueError("Qualification configuration outside the frozen contract")
    disjoint_path_counts = check_seed_isolation(cfg["paired_seeds"], learning, checker.N)
    old_paths = [PILOT / name for name in ("pilot_slots.jsonl", "pilot_summary.json",
                                           "pilot_diagnostics.png", "unit_tests.txt")] + [PILOT_ARCHIVE]
    sources = [CONFIG, LEARNING, R3_CONFIG, PLAN, Path(__file__).resolve(), ROOT / "06_Source/k6_env.py",
               ROOT / "06_Source/k6_learning.py", ROOT / "09_Experiments/run_k6_acceptance.py"]
    plan = dict(frozen_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                configuration=cfg, planned_slots_per_arm_seed=total, source_sha256=file_hashes(sources),
                prior_uniform_pilot_sha256=file_hashes(old_paths), disjoint_path_counts=disjoint_path_counts,
                python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, torch=torch.__version__)
    out.mkdir(parents=True, exist_ok=False)
    write(out / "frozen_plan.json", plan)
    stop = None
    progress = []
    arm, seed = None, None
    try:
        with (out / "calibration.jsonl").open("x", encoding="utf-8") as cal:
            for seed in cfg["paired_seeds"]:
                shared = None
                with (out / f"slots_{seed}.jsonl").open("x", encoding="utf-8") as log:
                    for arm in cfg["arms"]:
                        shared = run_arm(arm, seed, cfg, learning, checker, shared, log, cal)
                        progress.append((arm, seed))
                        print(f"{seed} {arm}: {total} audited slots", flush=True)
    except Exception as error:
        stop = dict(arm=arm, seed=seed, reason=f"{type(error).__name__}: {error}")
        print(f"Stopped: {stop}", flush=True)

    integrity = dict(prior_uniform_pilot_preserved=file_hashes(old_paths) == plan["prior_uniform_pilot_sha256"],
                     frozen_sources_preserved=file_hashes(sources) == plan["source_sha256"])
    summaries, rejections = [], []
    for path in sorted(out.glob("slots_*.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for arm in cfg["arms"]:
            run_rows = [row for row in rows if row["arm"] == arm]
            if not run_rows:
                continue
            seed = run_rows[0]["seed"]
            warmup = [row for row in run_rows if row["phase"] == "warmup"]
            actor = [row for row in run_rows if row["phase"] == "actor"]
            complete = (arm, seed) in progress
            summaries.append(dict(seed=seed, arm=arm, completed=complete, warmup=phase_summary(warmup),
                                  actor=phase_summary(actor),
                                  direct_qualification=(complete and qualifies(actor)) if arm in DIRECT else None))
            for phase, data in (("warmup", warmup), ("actor", actor)):
                rejected = [row for row in data if row.get("base_certified") is False]
                rejections.append(dict(seed=seed, arm=arm, phase=phase, rejected=len(rejected),
                                       certificate_reasons=Counter(row["base_rejection"] for row in rejected),
                                       diagnosed_constraints=Counter(code for row in rejected
                                                                     for code in row["base_failed_checks"])))
    qualified = stop is None and all(integrity.values()) and len(progress) == len(cfg["arms"]) * len(cfg["paired_seeds"])
    write(out / "qualification_summary.json",
          dict(status="passed" if qualified else "failed", finished_arm_seed_pairs=len(progress),
               planned_arm_seed_pairs=len(cfg["arms"]) * len(cfg["paired_seeds"]), integrity=integrity,
               results=summaries, formal_training_started=False))
    write(out / "failure_reasons.json",
          dict(qualification_stop=stop, base_request_rejections=rejections, integrity=integrity))
    return qualified


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=ROOT / "09_Experiments/02_Runs/K6_M5_QUALIFICATION_R1")
    raise SystemExit(0 if run(parser.parse_args().out) else 1)
