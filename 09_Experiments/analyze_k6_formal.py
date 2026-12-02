"""Verify and analyze completed formal K6 R2 artifacts and package the delivery."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED
import argparse
import csv
import gzip
import json
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "09_Experiments/02_Runs/K6_M5_FORMAL_R2"
ORDER = ("sac-direct", "td3-direct", "sac-projection", "sac-strict", "sac-weak", "sac-strict-fixed05")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def write_csv(path, data):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def hash_file(path):
    with path.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_run(run, freeze):
    result = read(run / "formal_results.json")
    expected = {job["id"]:job for job in freeze["training_plan"]}
    assert len(result) == len(expected) == 30
    assert set(expected) == {entry["id"] for entry in result}
    assert len(read(run/"smoke_summary.json")) == len(ORDER)
    for entry in result:
        job = expected[entry["id"]]
        assert entry["steps"] == len(job["training_paths"])*20 == 20000
        assert set(map(int,entry["evaluation"])) == set(job["evaluation_paths"])
        assert entry["arm"] == job["arm"] and entry["model_seed"] == job["model_seed"]
        directory = run/"training"/entry["id"]
        assert (directory/"weights_020000.pt").is_file()
        assert read(directory/"progress.json")["steps"] == 20000
    tuning = []
    for job in freeze["tuning_plan"]:
        record=read(run/"tuning"/job["id"]/"result.json")
        assert record["steps"] == 4000 and set(map(int,record["evaluation"]))==set(job["evaluation_paths"])
        tuning.append(record)
    assert len(tuning)==15
    return sorted(result,key=lambda e:(ORDER.index(e["arm"]),e["model_seed"])),tuning


def evaluate(run, results):
    tests, steps = [], defaultdict(list)
    startup = {}
    for entry in results:
        key = entry["arm"]
        path = run/"training"/entry["id"]/"evaluation.jsonl.gz"
        by_seed=defaultdict(list)
        for row in rows(path):
            by_seed[row["path_seed"]].append(row)
        for seed, sample in sorted(by_seed.items()):
            assert [row["t"] for row in sample] == list(range(20))
            assert [row["terminated"] for row in sample] == [False]*19+[True]
            assert all(row["truncated"] is False for row in sample)
            assert not any(sample[0]["request"][12:18])
            start = np.asarray(sample[0]["request_z"])
            if seed in startup:
                np.testing.assert_array_equal(start,startup[seed])
            else:
                startup[seed]=start
            summary=entry["evaluation"][str(seed)]
            assert abs(summary["completed_bit"]-sum(row["completed_bit"] for row in sample))<1e-7
            tests.append(dict(arm=key,model_seed=entry["model_seed"],path_seed=seed,
                              **{k:v for k,v in summary.items() if k not in ("user_energy_j","final_queues_bit")},
                              **{f"user_{i+1}_energy_j":v for i,v in enumerate(summary["user_energy_j"])},
                              **{f"final_{q}_bit":v for q,v in zip(("L","O","Q"),summary["final_queues_bit"])}))
            steps[key].extend(sample)
    assert len(tests)==600 and sum(map(len,steps.values()))==12000
    overview, actions = [], []
    for arm in ORDER:
        slot=steps[arm]
        actor=[r for r in slot if r["t"]]
        ep=[r for r in tests if r["arm"]==arm]
        item=dict(arm=arm,model_replicates=len({r["model_seed"] for r in ep}),paired_paths=20,
                  episodes=len(ep),slots=len(slot),
                  mean_completed_bit=float(np.mean([r["completed_bit"] for r in ep])),
                  mean_actor_completed_bit=float(np.mean([r["actor_completed_bit"] for r in ep])),
                  fallback_rate=float(np.mean([r["fallback"] for r in slot])),
                  actor_fallback_rate=float(np.mean([r["fallback"] for r in actor])),
                  actor_positive_completion_rate=float(np.mean([r["completed_bit"]>0 for r in actor])),
                  mean_total_user_energy_j=float(np.mean([sum(r[f"user_{i}_energy_j"] for i in range(1,7)) for r in ep])),
                  mean_uav_compute_energy_j=float(np.mean([r["uav_compute_j"] for r in ep])))
        for name in ("actor_ms","safety_mapping_ms","decision_ms"):
            data=[r[name] for r in (actor if name=="actor_ms" else slot)]
            item[f"{name}_median"],item[f"{name}_p95"]=map(float,np.percentile(data,[50,95]))
        overview.append(item)
        for dimension in range(24):
            axis=[r["request_z"][dimension] for r in actor]
            q=np.percentile(axis,[5,25,50,75,95])
            actions.append(dict(arm=arm,coordinate=dimension+1,n=len(axis),
                                p05=q[0],p25=q[1],median=q[2],p75=q[3],p95=q[4]))
    return tests, overview, actions


def contrasts(tests, seed, draws):
    indexed={(r["arm"],r["model_seed"],r["path_seed"]):r["completed_bit"] for r in tests}
    models=sorted({r["model_seed"] for r in tests})
    paths=sorted({r["path_seed"] for r in tests})
    rng=np.random.default_rng(seed)
    ix=rng.integers(len(models),size=(draws,len(models)))
    iy=rng.integers(len(paths),size=(draws,len(paths)))
    comparisons=[("sac-strict","sac-projection"),("sac-strict","sac-direct"),
                 ("sac-strict","td3-direct"),("sac-strict","sac-weak"),
                 ("sac-strict","sac-strict-fixed05")]
    output = []
    for index,(a,b) in enumerate(comparisons):
        d=np.array([[indexed[a,i,j]-indexed[b,i,j] for j in paths] for i in models])
        estimates=d[ix[:,:,None],iy[:,None,:]].mean(axis=(1,2))
        low,high=map(float,np.percentile(estimates,[2.5,97.5]))
        output.append(dict(contrast=f"{a} minus {b}", primary=index==0,
                           model_replicates=len(models),paired_paths=len(paths),
                           mean_difference_bit=float(d.mean()),ci95_low_bit=low,ci95_high_bit=high,
                           per_model_difference_bit=d.mean(axis=1).tolist()))
    return output


def training_curves(run, result):
    out=[]
    for entry in result:
        directory=run/"training"/entry["id"]
        files=sorted(directory.glob("slots_*.jsonl.gz"))
        assert len(files)==40
        prior=0
        for path in files:
            shard=list(rows(path))
            assert len(shard)==500 and shard[0]["step"]==prior+1
            assert shard[-1]["step"]==prior+500
            prior+=500
            episodes=read(directory/f"curve_{prior:06d}.json")
            assert len(episodes)==25
            losses=[r["loss"] for r in shard if "loss" in r]
            critic=[r["critic_loss"] for r in losses]
            actor=[r["actor_loss"] for r in losses if "actor_loss" in r]
            alpha=[r["alpha"] for r in losses if "alpha" in r]
            out.append(dict(arm=entry["arm"],model_seed=entry["model_seed"],step=prior,
                            mean_period_completed_bit=float(np.mean([r["completed_bit"] for r in episodes])),
                            mean_critic_loss=float(np.mean(critic)) if critic else None,
                            mean_actor_loss=float(np.mean(actor)) if actor else None,
                            mean_alpha=float(np.mean(alpha)) if alpha else None,
                            mean_fallback_rate=float(np.mean([r["fallback"] for r in shard]))))
        assert prior==20000
    return out


def plot_training(metrics, output):
    fig,axs=plt.subplots(2,2,figsize=(11,7.1),layout="constrained")
    fields=[("mean_period_completed_bit","Actual completed Mbit / 20 slots",1e6),
            ("mean_critic_loss","Mean twin critic MSE",1),
            ("mean_alpha","SAC entropy temperature",1),
            ("mean_fallback_rate","Fallback rate",1)]
    for arm in ORDER:
        data=defaultdict(list)
        for row in metrics:
            if row["arm"]==arm:
                data[row["step"]].append(row)
        for idx,(ax,(name,label,scale)) in enumerate(zip(axs.flat,fields)):
            x=[]; y=[]
            for step,records in sorted(data.items()):
                v=[r[name] for r in records if r[name] is not None]
                if v:
                    x.append(step); y.append(float(np.median(v))/scale)
            if x:
                ax.plot(x,y,label=arm,color=f"C{ORDER.index(arm)}")
            ax.set_xlabel("Training interaction")
            ax.set_ylabel(label)
            ax.grid(alpha=.25)
    axs.flat[0].legend(fontsize=8)
    fig.suptitle("K6 R2 formal training | median of five runs, non-overlapping 500-step windows")
    fig.savefig(output,dpi=175)
    plt.close(fig)


def report(run, baseline, effects, tunings, freeze):
    primary=effects[0]
    fmt=lambda x:f"{x/1e6:.3f}"
    narrative = ["# K=6 M5 正式实验 R2", "",
        "完成 15 个调参运行和 30 个正式训练复制，正式训练共 600,000 步。",
        "独立测试按 20 条路径跨五个模型复制配对，共 600 个完整服务期和 12,000 槽。",
        f"正式源码 SHA 为 `{freeze['source_sha']}`。", "",
        "## 主比较", "",
        f"strict 相对 projection 的平均实际完成量差为 **{fmt(primary['mean_difference_bit'])} Mbit**，"
        f"双轴配对 Bootstrap 95% 区间为 **[{fmt(primary['ci95_low_bit'])}, {fmt(primary['ci95_high_bit'])}] Mbit**。",
        "训练复制与独立外生路径分别有放回抽样。每次抽样保持各臂的配对，区间由 10,000 次重复的分位数给出。",
        "五个训练复制限制了可估计的训练随机性。单槽没有作为独立统计单位。其他对照为描述性比较。", "",
        "## 独立测试汇总", ""]
    for row in baseline:
        narrative.append(f"- **{row['arm']}** 平均完成 {fmt(row['mean_completed_bit'])} Mbit / 周期，"
                         f"Actor 接管平均 {fmt(row['mean_actor_completed_bit'])} Mbit，"
                         f"接管回退率 {row['actor_fallback_rate']:.1%}，"
                         f"端到端决策时间中位数 {row['decision_ms_median']:.2f} ms。")
    narrative += ["", "## 范围与复算", "",
                  f"按预先定义规则选出 SAC 学习率 {tunings['sac']} 和 TD3 学习率 {tunings['td3']}。",
                  "完成量包含共同首槽的真实服务。接管、能耗、队列、时延和归一化请求分位数可从 CSV 及逐槽日志复算。",
                  "正式主口径使用名义求解预算。时延与当前机器负载相关。本次比较保留六个学习臂，Lyapunov 留待另行决定。",
                  "学习曲线由真实日志按 500 步非重叠窗口计算，并绘制五个复制的中位数。"]
    (run/"analysis/results.md").write_text("\n".join(narrative)+"\n",encoding="utf-8")


def analyze(run):
    freeze=read(run/"frozen_run.json")
    for name,digest in freeze["source_hashes"].items():
        assert hash_file(ROOT/name)==digest, name
    result,tuning=validate_run(run,freeze)
    dest=run/"analysis"
    dest.mkdir(exist_ok=True)
    tests, baseline, actions=evaluate(run,result)
    effects=contrasts(tests,freeze["learning"]["formal_proposal"]["statistics_resampling_seed"],
                      freeze["config"]["bootstrap_draws"])
    curves=training_curves(run,result)
    for name,value in (("paired_test_periods",tests),("baseline_summary",baseline),
                       ("paired_contrasts",effects),("request_distributions",actions),
                       ("training_curves",curves)):
        write_csv(dest/f"{name}.csv",value)
    plot_training(curves,dest/"training_curves.png")
    report(run,baseline,effects,read(run/"selected_rates.json"),freeze)
    info=dict(serialized_results=len(result),tuning_trials=len(tuning),test_periods=len(tests),
              test_slots=12000,training_steps=600000,baseline=baseline,contrasts=effects)
    (dest/"results.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    return info


def package(run, info):
    state_path=ROOT/"SCI_SKILLS_PROJECT_STATE.yaml"
    name="UAV_MEC_K6_M5_FORMAL_R2.zip"
    archive=ROOT/"12_Deliveries"/name
    state=yaml.safe_load(state_path.read_text(encoding="utf-8-sig"))
    freeze=read(run/"frozen_run.json")
    state["working_checkpoint"]="M5 R2 正式训练和配对测试完成，等待研究者审阅正式证据"
    state["m5_formal_r2"].update(status="completed",source_sha=freeze["source_sha"],
                                training_steps=info["training_steps"],test_periods=info["test_periods"],
                                archive=archive.relative_to(ROOT).as_posix())
    state["completed_outputs"]["M5_formal_r2"]=[archive.relative_to(ROOT).as_posix(),
                                                (run/"analysis/results.md").relative_to(ROOT).as_posix()]
    state["major_decision_approval"]["current_candidate_authority"]="R2 正式运行已完成，结论与稿件写作待研究者审阅"
    state["next_action"]={"type":"PROMPT","stage":"M5",
                          "plan":(run/"analysis/results.md").relative_to(ROOT).as_posix()}
    state["field_status"]["verified"]["M5_formal_R2"]="六臂正式训练 600000 步，600 个独立配对周期已核算"
    state["field_status"]["pending_verification"]=["正式统计解释与论文主张审阅","Lyapunov 是否纳入"]
    state_path.write_text(yaml.safe_dump(state,allow_unicode=True,sort_keys=False,width=110),encoding="utf-8")
    paths=set(ROOT / x for x in freeze["source_hashes"])
    paths.update({state_path,Path(__file__).resolve(),ROOT/"09_Experiments/01_Protocols/K6_M5_FORMAL_EXECUTION_R2.md"})
    paths.update(p for p in run.rglob("*") if p.is_file() and p.suffix!=".tmp")
    pairs={path.relative_to(ROOT).as_posix():path for path in paths}
    manifest="".join(f"{hash_file(path)}  {n}\n" for n,path in sorted(pairs.items())).encode()
    receipt=dict(archive=name,version=freeze["config"]["version"],source_sha=freeze["source_sha"],
                 member_count=len(pairs)+2,manifest_sha256=sha256(manifest).hexdigest(),
                 training_steps=info["training_steps"],test_periods=info["test_periods"],
                 tuning_trials=info["tuning_trials"])
    temp=archive.with_suffix(".partial")
    with ZipFile(temp,"x",compression=ZIP_STORED,allowZip64=True) as z:
        for n,path in sorted(pairs.items()):
            z.write(path,n)
        z.writestr("MANIFEST.sha256",manifest)
        z.writestr("archive_receipt.json",json.dumps(receipt,indent=2)+"\n")
    with ZipFile(temp) as z:
        assert len(z.namelist())==receipt["member_count"] and z.testzip() is None
        assert sha256(z.read("MANIFEST.sha256")).hexdigest()==receipt["manifest_sha256"]
        assert json.loads(z.read("archive_receipt.json"))==receipt
        for item in manifest.decode().splitlines():
            digest,path=item.split(maxsplit=1)
            h=sha256()
            with z.open(path) as stream:
                for chunk in iter(lambda:stream.read(1024*1024),b""): h.update(chunk)
            assert h.hexdigest()==digest,path
    temp.replace(archive)
    digest=hash_file(archive)
    archive.with_suffix(".zip.sha256").write_text(f"{digest}  {name}\n",encoding="ascii")
    print(f"{archive}: {digest}; {receipt['member_count']} members verified")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=DEFAULT)
    parser.add_argument("--package",action="store_true")
    options=parser.parse_args()
    root=options.run.resolve()
    result=analyze(root)
    if options.package:
        package(root,result)
