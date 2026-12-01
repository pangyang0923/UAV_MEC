"""Render engineering diagnostics from the saved M5 pilot records."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def plot(source):
    with (source / "pilot_slots.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    nominal = [row for row in rows if row["timing"] == "nominal"]
    arms = list(dict.fromkeys(row["arm"] for row in nominal))
    params = yaml.safe_load((ROOT / "07_Configs/K6_R3_PARAMETER_TABLE.yaml").read_bytes())
    c = {record["id"]: record["value"] for record in params["records"]}
    scale = np.r_[c["pmax"], c["f_local_max"], [c["f_shared_max"]] * 6, np.ones(6)]
    plt.rcParams.update({"font.size": 9})
    fig, grid = plt.subplots(3, 2, figsize=(12, 9), layout="constrained")
    reward_ax, critic_ax, actor_ax, entropy_ax, action_ax, runtime_ax = grid.flat
    for arm in arms:
        data = [row for row in nominal if row["arm"] == arm]
        steps = [row["index"] for row in data]
        (line,) = reward_ax.plot(steps, np.cumsum([row["reward"] for row in data]), label=arm)
        for ax, field in ((critic_ax, "critic_loss"), (actor_ax, "actor_loss"), (entropy_ax, "alpha")):
            points = [(x["index"], x["loss"][field]) for x in data if field in x["loss"]]
            if points:
                ax.plot(*zip(*points), color=line.get_color(), marker=".", markersize=3)
    reward_ax.axvline(20, color="gray", linestyle=":", linewidth=1)
    reward_ax.set_ylabel("Cumulative completed Mbit")
    critic_ax.set_ylabel("Twin critic MSE")
    actor_ax.set_ylabel("Actor loss")
    entropy_ax.set_ylabel("SAC temperature alpha")
    for ax in (reward_ax, critic_ax, actor_ax, entropy_ax):
        ax.set_xlabel("Pilot interaction")
        ax.grid(alpha=.2)
    reward_ax.legend(fontsize=7, loc="upper left", ncol=2)
    actor_rows = [x for x in nominal if not x["warmup"]]
    learned = [x for x in actor_rows if not x["arm"].endswith("fixed05")]
    req = np.array([x["request_z"] for x in learned]).reshape(-1, 4, 6)
    exe = (2 * np.array([x["action"] for x in learned]) / scale - 1).reshape(-1, 4, 6)
    for shift, values, label, color in ((-.17, req, "Request", "#176194"),
                                          (.17, exe, "Executed", "#ba5b29")):
        boxes = action_ax.boxplot([values[:, i, :].ravel() for i in range(4)],
                                 positions=np.arange(4) + shift, widths=.25, patch_artist=True,
                                 showfliers=False, manage_ticks=False)
        for box in boxes["boxes"]:
            box.set(facecolor=color, alpha=.65)
        action_ax.plot([], [], color=color, linewidth=5, alpha=.65, label=label)
    action_ax.set_xticks(np.arange(4), ("Tx power", "Local CPU", "UAV CPU", "Split"))
    action_ax.set_ylabel("Normalized coordinate")
    action_ax.set_title("Dynamic arms, actor-driven slots")
    action_ax.legend()
    positions = np.arange(len(arms))
    for shift, key, label in ((-.24, "actor_ms", "Actor"), (0, "safety_ms", "Safety map"),
                              (.24, "decision_ms", "End-to-end")):
        values = [np.median([x[key] for x in actor_rows if x["arm"] == arm]) for arm in arms]
        runtime_ax.bar(positions + shift, values, width=.22, label=label)
    runtime_ax.set_xticks(positions, [arm.replace("sac-", "SAC\n").replace("td3-", "TD3\n")
                                     for arm in arms])
    runtime_ax.set_yscale("log")
    runtime_ax.set_ylabel("Median ms (log scale)")
    runtime_ax.set_title("Nominal actor-driven slots")
    runtime_ax.legend()
    fig.suptitle("M5 integration pilot diagnostics")
    fig.savefig(source / "pilot_diagnostics.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    plot(parser.parse_args().source)
