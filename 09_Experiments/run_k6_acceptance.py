"""M4 smoke runs with deterministic requests and independent ledger checks."""
import argparse
import csv
from decimal import Decimal, localcontext
from math import fsum
import json
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "06_Source"))
from k6_env import K6Env


def request(obs, env):
    raw = obs * env.observation_scale
    local, q, arrivals = raw[1:7], raw[13:19], raw[26:32]
    split = 0.35 + 0.05 * ((int(raw[0]) + np.arange(6)) % 6)
    power = np.full(6, 0.004)
    frequency = np.minimum(100e6, 0.55 * (local + (1 - split) * arrivals) * env.cL / env.dt)
    edge = (raw[38:44] + 0.5 * (q - raw[38:44])) * env.cU / env.dt
    return 2 * np.clip(np.r_[power, frequency, edge, split] / env.scale, 0, 1) - 1


def within_shared_queue_cap(queue, capacity):
    total = fsum(queue)
    if total != capacity:
        return total < capacity
    with localcontext() as context:
        context.prec = 90
        return sum(Decimal.from_float(float(q)) for q in queue) <= Decimal(capacity)


def validate(info, env, obs, reward, next_obs, terminated):
    x = info
    raw, successor = obs * env.observation_scale, next_obs * env.observation_scale
    p, fl, fu, beta = x["action"].reshape(4, 6)
    assert len(obs) == len(next_obs) == 45
    assert raw[0] == x["t"] and successor[0] == x["t"] + 1
    for key, section in (("L", slice(1, 7)), ("O", slice(7, 13)), ("Q", slice(13, 19)),
                         ("E", slice(19, 25)), ("A", slice(26, 32)), ("g", slice(32, 38)),
                         ("h", slice(38, 44))):
        np.testing.assert_array_equal(x[key], raw[section])
    for key, queue, produced, served, cap in (
        ("L_next", "L", x["admission_local"], x["ell"], env.Lmax),
        ("O_next", "O", x["admission_offload"], x["d"], env.Omax),
        ("Q_next", "Q", x["d"], x["u"], env.Qmax),
    ):
        successor_queue = x[key]
        assert np.all(successor_queue >= 0) and np.all(successor_queue <= cap)
        np.testing.assert_allclose(successor_queue, x[queue] + produced - served, atol=1e-9, rtol=0)
    np.testing.assert_allclose(x["admission_local"] + x["reject_local"], (1 - beta) * x["A"], atol=1e-9)
    np.testing.assert_allclose(x["admission_offload"] + x["reject_offload"], beta * x["A"], atol=1e-9)
    assert within_shared_queue_cap(x["Q_next"], env.qmax) and fsum(fu) <= env.fmax + 1e-6
    assert np.all(x["u"] <= x["Q"] + 1e-9)
    assert np.all(x["d"] <= env.dt * x["rates"] + 1e-9)
    np.testing.assert_array_equal(p > 0, x["d"] > 0)
    np.testing.assert_allclose(x["ell"], env.dt * fl / env.cL, atol=1e-9, rtol=0)
    np.testing.assert_allclose(x["u"], env.dt * fu / env.cU, atol=1e-9, rtol=0)
    np.testing.assert_allclose(x["user_energy"], env.dt * (p + env.kL * fl ** 3), atol=1e-15)
    np.testing.assert_allclose(x["edge_energy"], env.dt * env.kU * fu.sum() ** 3, atol=1e-14)
    np.testing.assert_allclose(x["E"] - x["E_next"], x["user_energy"], atol=1e-15)
    np.testing.assert_allclose(x["Eu"] - x["Eu_next"], x["overhead_energy"] + x["edge_energy"], atol=5e-13)
    assert np.all(x["E_next"] >= 0) and x["Eu_next"] >= x["reserve_next"]
    if env.strict:
        np.testing.assert_array_equal(x["fulfilled"], x["h"])
        assert x["Eu_next"] >= x["reserve_next"] + x["new_commitment_energy"] - 5e-13
    np.testing.assert_array_equal(successor[38:44], x["d"])
    np.testing.assert_allclose(reward * 1e6, sum(x["ell"] + x["u"]), atol=1e-9)
    if terminated:
        np.testing.assert_array_equal(x["d"], 0)
        np.testing.assert_array_equal(successor[26:38], 0)
        assert successor[-1] == x["Z"]


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "slots.jsonl"
    summaries = []
    with log_path.open("w", encoding="utf-8") as log:
        for timing, seeds in (("nominal", (101, 202, 303)), ("profile", (101,))):
            for mechanism in ("strict", "weak", "projection"):
                for seed in seeds:
                    env = K6Env(mechanism, timing=timing)
                    obs, _ = env.reset(seed)
                    rows = []
                    for _ in range(env.N):
                        next_obs, reward, terminated, truncated, info = env.step(request(obs, env))
                        assert not truncated
                        validate(info, env, obs, reward, next_obs, terminated)
                        row = dict(info, scenario=env.scenario, mechanism=mechanism, timing=timing,
                                   seed=seed, observation=obs, next_observation=next_obs,
                                   reward=reward, terminated=terminated, truncated=truncated)
                        rows.append(row)
                        log.write(json.dumps(row, default=json_value, allow_nan=False) + "\n")
                        obs = next_obs
                    log.flush()
                    assert terminated and len(rows) == 20 and not any(row["terminated"] for row in rows[:-1])
                    ms = np.array([row["elapsed_ms"] for row in rows])
                    totals = {
                        "mechanism": mechanism, "timing": timing, "seed": seed, "slots": len(rows),
                        "completed_bit": sum(row["completed_bit"] for row in rows),
                        "local_bit": sum(row["ell"].sum() for row in rows),
                        "edge_bit": sum(row["u"].sum() for row in rows),
                        "uploaded_bit": sum(row["d"].sum() for row in rows),
                        "fulfilled_bit": sum(row["fulfilled"].sum() for row in rows),
                        "rejected_bit": sum((row["reject_local"] + row["reject_offload"]).sum() for row in rows),
                        "terminal_backlog_bit": sum((rows[-1]["L_next"] + rows[-1]["O_next"] + rows[-1]["Q_next"])),
                        "uav_energy_remaining_J": rows[-1]["Eu_next"],
                        "uav_cpu_total_J": sum(row["edge_energy"] for row in rows),
                        "fallback_slots": sum(row["fallback"] for row in rows),
                        "search_timeouts": sum(row["search_timeout"] for row in rows),
                        "total_deadline_misses": sum(row["total_deadline_miss"] for row in rows),
                        "median_ms": np.median(ms), "p95_ms": np.percentile(ms, 95),
                        "max_residual_bit": max(np.max(np.abs(row["residual"])) for row in rows),
                    }
                    completed = sum(row["ell"] + row["u"] for row in rows)
                    totals.update({f"completed_user_{i}_bit": bits for i, bits in enumerate(completed, 1)})
                    summaries.append(totals)
                    print(f"{timing} {mechanism} seed {seed}: 20 slots passed", flush=True)
    with (out / "episodes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    meta = dict(python=platform.python_version(), platform=platform.platform(), processor=platform.processor(),
                numpy=np.__version__, scipy=scipy.__version__, pyyaml=yaml.__version__,
                matplotlib=matplotlib.__version__, episodes=len(summaries), slots=sum(x["slots"] for x in summaries))
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    plot(log_path, out / "engineering_trace.png")


def plot(log_path, destination):
    with log_path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    data = [x for x in rows if x["mechanism"] == "strict" and x["timing"] == "nominal" and x["seed"] == 101]
    t = np.arange(1, len(data) + 1)
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8.2, 7.4), layout="constrained")
    for key, label in (("ell", "Local"), ("u", "Edge")):
        axes[0].plot(t, [sum(x[key]) / 1e6 for x in data], label=label)
    axes[0].set_ylabel("Completed (Mbit)")
    for key, label in (("L_next", "Local"), ("O_next", "Offload"), ("Q_next", "Edge")):
        axes[1].plot(t, [sum(x[key]) / 1e6 for x in data], label=label)
    axes[1].set_ylabel("End-of-slot queue (Mbit)")
    axes[2].plot(t, [x["Eu_next"] - x["reserve_next"] for x in data], label="Above hover/background reserve")
    axes[2].plot(t, [x["new_commitment_energy"] for x in data], label="Next-slot pledge")
    axes[2].set_ylabel("UAV energy (J)")
    axes[2].set_xlabel("Slot")
    axes[2].set_xticks([1, 5, 10, 15, 20])
    for ax in axes:
        ax.legend(loc="best")
        ax.grid(alpha=0.25)
    fig.suptitle("M4 engineering check | S0, strict, nominal, seed 101")
    fig.savefig(destination, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "09_Experiments/02_Runs/K6_M4_ACCEPTANCE")
    run(parser.parse_args().out)
