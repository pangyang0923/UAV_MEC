# M5 第一阶段运行说明

使用 Python 3.10.8、PyTorch 1.13.1+cpu、NumPy 1.23.5、SciPy 1.9.3、PyYAML 6.0 和 Matplotlib 3.6.2。以下 PowerShell 命令从解压目录或项目根目录执行。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -X utf8 -m unittest discover -s 08_Tests -v
python -X utf8 09_Experiments/train_k6.py --out ./K6_M5_REPRODUCTION
python -X utf8 09_Experiments/plot_k6_pilot.py ./K6_M5_REPRODUCTION
```

`train_k6.py --arm sac-direct` 可单独复跑角色，重复给出 --arm 可指定多个角色。该入口读取 pilot 段。各角色名义试跑最多 24 步和 16 次 Critic 更新。严格臂另做四步冻结策略时钟诊断，严格臂和 TD3 各做一次名义复现。种子、暖启动和网络设置见 YAML。更改 trial 参数会改变验收口径。

`k6_learning.py` 统一实现 Actor、TwinCritic、SAC、TD3 及 Replay。Critic 学习的是请求动作的价值。SAC 采用当前 Actor 与双目标 Critic，TD3 采用平滑的目标 Actor 与双目标 Critic。指示变量仅由 terminated 触发。外部采集截断保留真实后继观测，继续计算目标值。状态及请求保存 float64。逐槽 JSONL 记录实际执行动作、能量和队列以及 Replay 的主字段、时间和损失。累计完成 bit、回退率、超时率、分项时间与可复现摘要见 pilot_summary.json。

短试跑主要检验训练数据流、有限数值和物理账本。两个 direct 臂均 24 槽全回退、实际完成 0 bit。各机制的工程诊断结果未做推断统计。执行延迟参照试跑主机，由实际候选求解与系统调度决定。
