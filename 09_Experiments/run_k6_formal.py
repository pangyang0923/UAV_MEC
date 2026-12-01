"""Frozen R2 tuning, training and paired test on the unchanged R3 environment."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from hashlib import sha256
from math import fsum
from pathlib import Path
from time import perf_counter, sleep
import argparse
import gzip
import json
import os
import platform
import subprocess
import sys

import numpy as np
import scipy
import torch
import yaml

from train_k6 import ROOT, collect
from k6_env import K6Env
from k6_learning import Learner, Replay
from qualify_k6 import calibrate, direct_check, feasible_request, file_hashes


CONFIG = ROOT / "07_Configs/K6_M5_FORMAL_R2.yaml"
DYNAMIC = ("sac-direct", "td3-direct", "sac-projection", "sac-strict", "sac-weak")
ARMS = DYNAMIC + ("sac-strict-fixed05",)


def object_json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def atomic_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=object_json, allow_nan=False),
                    encoding="utf-8")
    temp.replace(path)


def save_torch(path, state):
    temp = path.with_suffix(".tmp")
    # File handles avoid the native PyTorch Windows Unicode-path limitation.
    with temp.open("wb") as stream:
        torch.save(state, stream, pickle_protocol=4)
    temp.replace(path)


def init_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def environment(role, spec):
    return K6Env(role["mechanism"], scenario=spec["scenario"],
                 fixed_split=role["fixed_split"], timing=spec["timing"])


def setup(job, learning, formal):
    role = learning["arms"][job["arm"]]
    cfg = dict(learning["learner"])
    for name in ("actor_lr", "critic_lr", "alpha_lr"):
        cfg[name] = job["rate"]
    torch.manual_seed(job["model_seed"])
    learner = Learner(role["algorithm"], 18 if role["fixed_split"] else 24, cfg)
    return role, learner, environment(role, formal)


def transition(env, learner, obs, rng, teacher, replay, evaluation):
    start = perf_counter()
    actor_ms = None
    if env.t == 0:
        active = feasible_request(obs, env, teacher)[:learner.dims]
    else:
        active = learner.act(obs, deterministic=evaluation)
        actor_ms = (perf_counter() - start) * 1000
        if not evaluation and not learner.sac:
            active = np.clip(active + rng.normal(0, learner.config["exploration_noise"], learner.dims), -1, 1)
    action_ms = (perf_counter() - start) * 1000
    reward_scale = env.cfg["reward_scale"]
    nxt, reward, done, cut, info = collect(env, obs, active, replay)
    if cut or done != (info["t"] == env.N - 1) or not np.isfinite(nxt).all():
        raise RuntimeError("Invalid R3 transition")
    if not np.isclose(reward * reward_scale, info["completed_bit"], atol=1e-8, rtol=0):
        raise RuntimeError("Reward and actual completed bits diverge")
    if info["t"] == 0:
        if np.any(info["request"][12:18] != 0) or not any(
                x.get("index") == 0 and x["certified"] for x in info["events"]):
            raise RuntimeError("The common first-slot request failed its physical certificate")
    row = {key: info[key] for key in (
        "t", "request_z", "request", "action", "d", "ell", "u", "user_energy", "edge_energy",
        "overhead_energy", "E_next", "Eu_next", "L_next", "O_next", "Q_next", "A", "g", "Z",
        "reject_local", "reject_offload", "fulfilled", "completed_bit", "fallback",
        "search_timeout", "total_deadline_miss", "candidate_index", "safety_mapping_ms",
    )}
    row.update(actor_ms=actor_ms, decision_ms=action_ms + info["elapsed_ms"], reward=reward,
               terminated=done, truncated=False)
    return nxt, row


def rollout(job, env, learner, paths, teacher):
    rng = np.random.default_rng(job["model_seed"])
    for seed in paths:
        obs, _ = env.reset(seed)
        for _ in range(env.N):
            obs, row = transition(env, learner, obs, rng, teacher, None, True)
            yield dict(row, path_seed=seed)


def totals(rows):
    return dict(completed_bit=fsum(r["completed_bit"] for r in rows),
                actor_completed_bit=fsum(r["completed_bit"] for r in rows if r["t"]),
                startup_completed_bit=fsum(r["completed_bit"] for r in rows if not r["t"]),
                fallback_slots=sum(r["fallback"] for r in rows),
                actor_fallback_slots=sum(r["fallback"] for r in rows if r["t"]),
                user_energy_j=np.sum([r["user_energy"] for r in rows], axis=0).tolist(),
                uav_compute_j=fsum(r["edge_energy"] for r in rows),
                uav_overhead_j=fsum(r["overhead_energy"] for r in rows),
                final_queues_bit=[fsum(rows[-1][q]) for q in ("L_next","O_next","Q_next")],
                mean_decision_ms=fsum(r["decision_ms"] for r in rows)/len(rows))


def gzip_rows(path, rows):
    temp = path.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8", compresslevel=3) as stream:
        for row in rows:
            stream.write(json.dumps(row, default=object_json, allow_nan=False, separators=(",", ":")) + "\n")
    temp.replace(path)


def replay_data(replay):
    return dict(cursor=replay.cursor, size=replay.size, rng=replay.rng.bit_generator.state,
                arrays={name: getattr(replay, name)[:replay.size].copy() for name in
                        ("state", "request", "reward", "next_state", "terminated", "truncated")})


def models(learner):
    parts = ("actor", "critic", "target_actor", "target_critic", "actor_opt", "critic_opt", "alpha_opt")
    result = {key: getattr(learner, key).state_dict() for key in parts if getattr(learner, key, None) is not None}
    if learner.sac:
        result["log_alpha"] = learner.log_alpha.detach().clone()
    result["updates"] = learner.updates
    return result


def restore(learner, replay, rng, state):
    for key, value in state["models"].items():
        if key == "log_alpha":
            with torch.no_grad():
                learner.log_alpha.copy_(value)
        elif key == "updates":
            learner.updates = value
        else:
            getattr(learner, key).load_state_dict(value)
    source = state["replay"]
    for key, value in source["arrays"].items():
        getattr(replay, key)[:source["size"]] = value
    replay.cursor, replay.size = source["cursor"], source["size"]
    replay.rng.bit_generator.state = source["rng"]
    rng.bit_generator.state = state["rng"]
    torch.set_rng_state(state["torch_rng"])
    return state["steps"], state["reference_states"], state["reference_requests"]


def apply_calibration(job, learner, role, qualification, states, requests):
    with torch.random.fork_rng(devices=[]):
        actor, record = calibrate(job["arm"], job["model_seed"], role, learner.config["hidden"],
                                  qualification["calibration"], (states, requests))
    learner.actor.load_state_dict(actor.state_dict())
    if learner.target_actor is not None:
        learner.target_actor.load_state_dict(actor.state_dict())
    return record


def shared_calibration(job, parent, learner, role, qualification, states, requests):
    reference = parent / job["reference"]
    reference.mkdir(parents=True, exist_ok=True)
    path = reference / "common_calibration.npz"
    if job["id"] == job["reference"] and not path.exists():
        temp = reference / "common_calibration.tmp"
        with temp.open("wb") as stream:
            np.savez_compressed(stream, state=np.asarray(states), request=np.asarray(requests))
        temp.replace(path)
    while not path.exists():
        if (parent / "FAILED.json").exists():
            raise RuntimeError("Calibration reference terminated prematurely")
        sleep(1)
    with np.load(path) as dataset:
        return apply_calibration(job, learner, role, qualification, dataset["state"], dataset["request"])


def train_job(job, parent, learning, qualification, frozen):
    parent = Path(parent)
    directory = parent / job["id"]
    directory.mkdir(parents=True, exist_ok=True)
    if (directory/"result.json").exists():
        return json.loads((directory/"result.json").read_text(encoding="utf-8"))
    study = learning["formal_proposal"]
    role, learner, env = setup(job, learning, study)
    replay = Replay(study["replay_capacity"], job["model_seed"] + 1)
    rng = np.random.default_rng(job["model_seed"])
    teacher = qualification["teacher"]
    path = directory/"resume.pt"
    steps, states, requests = 0, [], []
    if path.exists():
        with path.open("rb") as stream:
            steps, states, requests = restore(learner, replay, rng, torch.load(stream, map_location="cpu"))
    limit = len(job["training_paths"]) * env.N
    rows, episodes = [], []
    while steps < limit:
        if (parent / "FAILED.json").exists():
            raise RuntimeError("Campaign paused on a recorded failure")
        seed = job["training_paths"][steps//env.N]
        obs,_ = env.reset(seed)
        episode = []
        for _ in range(env.N):
            if steps < study["warmup"] and job["id"] == job["reference"]:
                states.append(obs.copy())
                requests.append(feasible_request(obs, env, teacher))
            obs, row = transition(env, learner, obs, rng, teacher, replay, False)
            steps += 1
            row.update(step=steps, path_seed=seed, replay_warmup=steps <= study["warmup"])
            if steps == study["warmup"]:
                record = shared_calibration(job, parent, learner, role, qualification, states, requests)
                atomic_json(directory/"calibration.json", record)
                states, requests = [], []
            if steps > study["warmup"]:
                row["loss"] = learner.update(replay.sample(study["batch_size"]))
            episode.append(row)
        rows.extend(episode)
        episodes.append(dict(totals(episode), path_seed=seed, step=steps))
        if steps % frozen["checkpoint_every_steps"] == 0 or steps == limit:
            gzip_rows(directory/f"slots_{steps:06d}.jsonl.gz", rows)
            atomic_json(directory/f"curve_{steps:06d}.json", episodes)
            state = models(learner)
            if steps % frozen["retain_model_every_steps"] == 0 or steps == limit:
                save_torch(directory/f"weights_{steps:06d}.pt", dict(models=state, steps=steps,
                                                                    source_sha=job["source_sha"], job=job))
            save_torch(path, dict(steps=steps, models=state, replay=replay_data(replay), rng=rng.bit_generator.state,
                                  torch_rng=torch.get_rng_state(), reference_states=states, reference_requests=requests))
            atomic_json(directory/"progress.json", dict(steps=steps, total=limit, arm=job["arm"], model_seed=job["model_seed"]))
            rows, episodes = [], []
            if steps % 2000 == 0:
                print(f"{job['id']} {steps}/{limit}", flush=True)
    evaluation = list(rollout(job, env, learner, job["evaluation_paths"], teacher))
    gzip_rows(directory/"evaluation.jsonl.gz", evaluation)
    by_path = {str(seed): totals([row for row in evaluation if row["path_seed"] == seed])
               for seed in job["evaluation_paths"]}
    result = dict(id=job["id"], arm=job["arm"], model_seed=job["model_seed"], rate=job["rate"], steps=steps,
                  evaluation=by_path)
    atomic_json(directory/"result.json", result)
    return result


def smoke(out, learning, qualification, frozen):
    results = []
    for arm in ARMS:
        job = dict(arm=arm, rate=learning["learner"]["actor_lr"], model_seed=frozen["smoke_model_seed"])
        _, learner, env = setup(job, learning, learning["formal_proposal"])
        replay = Replay(128, job["model_seed"]+1)
        rng = np.random.default_rng(job["model_seed"])
        obs,_ = env.reset(frozen["smoke_seed"])
        rows = []
        for _ in range(env.N):
            obs, row = transition(env, learner, obs, rng, qualification["teacher"], replay, False)
            row["loss"] = learner.update(replay.sample(128))
            rows.append(row)
        if len(rows) != 20 or not rows[-1]["terminated"] or learner.updates != 20:
            raise RuntimeError("Smoke period or learner update incomplete")
        gzip_rows(out / f"smoke_{arm}.jsonl.gz", rows)
        results.append(dict(totals(rows), arm=arm, steps=len(rows), learner_updates=learner.updates))
        print(f"Smoke passed: {arm}, 20 slots", flush=True)
    atomic_json(out/"smoke_summary.json", results)


def execute(jobs, parent, pool, learning, qualification, frozen):
    parent.mkdir(exist_ok=True)
    results = {}
    # Workers start in submission order; reference jobs are listed before dependent arms.
    futures = {pool.submit(train_job, job, parent, learning, qualification, frozen): job for job in jobs}
    try:
        for future in as_completed(futures):
            job = futures[future]
            results[job["id"]] = future.result()
            print(f"Completed: {job['id']}", flush=True)
    except BaseException as error:
        atomic_json(parent/"FAILED.json", dict(error=str(error), job=job["id"]))
        for future in futures:
            future.cancel()
        raise
    return list(results.values())


def select_rates(tuning, rates):
    scores = {arm: {rate: np.mean([r["completed_bit"] for r in next(
        x for x in tuning if x["arm"] == arm and x["rate"] == rate)["evaluation"].values()])
                    for rate in rates} for arm in DYNAMIC}
    ranking = {arm: sorted(rates, key=lambda rate: (-scores[arm][rate], rates.index(rate))) for arm in DYNAMIC}
    shared = min(rates, key=lambda rate: (sum(ranking[arm].index(rate) for arm in DYNAMIC if arm != "td3-direct"),
                                          rates.index(rate)))
    return dict(sac=shared, td3=ranking["td3-direct"][0], scores=scores)


def make_plan(learning, sha):
    p = learning["formal_proposal"]
    rates = p["tuning_candidate_learning_rates"]
    tunes = []
    for index, rate in enumerate(rates):
        for arm in DYNAMIC:
            tunes.append(dict(id=f"lr{index}-{arm}", arm=arm, rate=rate, model_seed=p["tuning_master_seed"],
                              reference="lr0-sac-direct", source_sha=sha,
                              training_paths=list(range(62100001, 62100001 + p["tuning_steps_per_trial"]//20)),
                              evaluation_paths=p["validation_path_ids"]))
    trainings = []
    for i, seed in enumerate(p["training_replicates"]):
        for arm in ARMS:
            basis = p["training_path_namespace"] + 10000*i
            trainings.append(dict(id=f"{seed}-{arm}", arm=arm, model_seed=seed, source_sha=sha,
                                  reference=f"{seed}-sac-direct", rate_rule=learning["arms"][arm]["algorithm"],
                                  training_paths=list(range(basis+1,basis+1+p["steps_per_training_run"]//20)),
                                  evaluation_paths=p["test_path_ids"]))
    train_paths = set(x for j in trainings for x in j["training_paths"])
    cohorts = [train_paths,set(tunes[0]["training_paths"]),set(p["validation_path_ids"]),set(p["test_path_ids"]),
               {520101,520102,520103},set(learning["pilot"]["episode_seeds"])|{learning["pilot"]["profile_seed"]}]
    if len(set.union(*cohorts)) != sum(map(len,cohorts)):
        raise RuntimeError("Overlapping experimental path cohorts")
    return tunes, trainings


def main(out):
    if not __debug__:
        raise RuntimeError("Run ledger auditing with assertions enabled")
    frozen = yaml.safe_load(CONFIG.read_bytes())
    learning_file = CONFIG.parent/frozen["learning_config"]
    qualification_file = CONFIG.parent/frozen["qualification_config"]
    learning = yaml.safe_load(learning_file.read_bytes())
    qualification = yaml.safe_load(qualification_file.read_bytes())
    sha = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    files = [CONFIG,learning_file,qualification_file,ROOT/"07_Configs/K6_R3_PARAMETER_TABLE.yaml",
             ROOT/"06_Source/k6_env.py",ROOT/"06_Source/k6_learning.py",
             ROOT/"09_Experiments/train_k6.py",ROOT/"09_Experiments/qualify_k6.py",
             ROOT/"09_Experiments/run_k6_acceptance.py",Path(__file__).resolve()]
    hashes = file_hashes(files)
    for filename in hashes:
        committed = subprocess.check_output(["git","show",f"{sha}:{filename}"],cwd=ROOT)
        checkout = (ROOT/filename).read_bytes()
        if committed.replace(b"\r\n",b"\n") != checkout.replace(b"\r\n",b"\n"):
            raise RuntimeError(f"Execution source differs from {sha}: {filename}")
    tunes, trainings = make_plan(learning, sha)
    if frozen["smoke_seed"] in {seed for job in tunes+trainings
                               for seed in job["training_paths"]+job["evaluation_paths"]}:
        raise RuntimeError("Smoke seed overlaps formal paths")
    out.mkdir(parents=True,exist_ok=True)
    snapshot = out/"frozen_run.json"
    if snapshot.exists():
        saved = json.loads(snapshot.read_text(encoding="utf-8"))
        if saved["source_sha"] != sha or saved["source_hashes"] != hashes:
            raise RuntimeError("Resume requires identical frozen code and configuration")
    else:
        atomic_json(snapshot, dict(source_sha=sha, source_hashes=hashes, config=frozen, learning=learning,
                                   qualification=qualification, tuning_plan=tunes, training_plan=trainings,
                                   python=platform.python_version(), torch=torch.__version__, scipy=scipy.__version__,
                                   numpy=np.__version__, platform=platform.platform()))
    init_worker()
    if not (out/"smoke_summary.json").exists():
        smoke(out, learning, qualification, frozen)
    print(f"Formal run frozen at {sha}. Launching R2 tuning.",flush=True)
    with ProcessPoolExecutor(max_workers=frozen["workers"], initializer=init_worker) as pool:
        tuning = execute(tunes, out/"tuning", pool, learning, qualification, frozen)
        selected = select_rates(tuning, learning["formal_proposal"]["tuning_candidate_learning_rates"])
        atomic_json(out/"selected_rates.json",selected)
        for job in trainings:
            job["rate"] = selected[job["rate_rule"]]
        atomic_json(out/"released_training_jobs.json",trainings)
        print(f"Formal training launched with matching rates: {selected['sac']}, {selected['td3']}",flush=True)
        results = execute(trainings, out/"training", pool, learning, qualification, frozen)
    atomic_json(out/"formal_results.json", results)
    print("Formal training and paired test completed.",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"09_Experiments/02_Runs/K6_M5_FORMAL_R2")
    main(parser.parse_args().out.resolve())
