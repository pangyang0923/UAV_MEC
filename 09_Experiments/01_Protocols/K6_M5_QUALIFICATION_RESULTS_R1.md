# K6 M5 资格检查结果 R1

## 验收结论

SAC-direct 与 TD3-direct 均达到预先规定的资格条件。每个种子的 8 个 Actor 槽全部通过原 R3 基础认证，全部产生正的实际计算完成量，没有回退。每臂每种子执行 12 槽共同规则和 8 槽 Actor，18 个组合共 360 槽。全部物理账本通过，未发现非有限数据或非法状态转移。

两个 direct 臂分别校准。由于同维位置网络、初始随机种子以及确定性拟合数据一致，它们在这次接管中请求和轨迹相同。以下完成量为每臂各自的原始结果，Mbit 按 10⁶ bit 换算。

- **520101**。预热完成 10.939 Mbit，接管完成 7.750 Mbit。接管请求总边缘频率峰值 4.958×10⁸ cycles/s。
- **520102**。预热完成 10.948 Mbit，接管完成 7.710 Mbit。接管请求总边缘频率峰值 4.875×10⁸ cycles/s。
- **520103**。预热完成 10.924 Mbit，接管完成 7.785 Mbit。接管请求总边缘频率峰值 5.051×10⁸ cycles/s。

资格阈值只涉及是否得到可行请求和正完成量。数值用于核对数据流与接管能力。逐槽最大三队列守恒残差为 7.14×10⁻¹⁰ bit 以内。

## 认证与失败原因

216 条预热请求均通过共同基础认证。144 槽 Actor 接管中有两条在旁路基础认证中被拒，位于种子 520102 的 strict 与 strict-fixed05。两条请求均超过个别用户的槽初边缘库存，各自的原机制成功完成本槽认证与执行。本轮没有触发停止条件，全部实际机制回退数为零。

初始空边缘队列上的离线 Actor 探针中，两个 direct 臂的六个组合均因请求正的边缘 CPU 而未认证。离线探针不推进环境。资格结论适用于共同预热后、确定性控制的接管。正式方案需要明确共同启动条件，并单独验证随机探索接管。

## 工件与复现

- 跑前定稿为 `K6_M5_QUALIFICATION_PLAN_R1.md` 和 `07_Configs/K6_M5_QUALIFICATION_R1.yaml`。实际运行开始前的文件哈希和路径排重记录在 `frozen_plan.json`。
- `slots_520101.jsonl`、`slots_520102.jsonl`、`slots_520103.jsonl` 逐槽记录归一化请求、解码后请求、实际动作、每用户本地及边缘队列、用户耗能、UAV 固定和计算耗能、认证、回退、账本与终点信息。可用 `phase` 过滤 warmup 和 actor。
- `calibration.jsonl` 保存共享样本与目标哈希、维数、样本数、全批次数、每次校准损失、校准后误差、参数哈希以及离线空队列探针。不同维数用同一数据源，固定分流目标只取前 18 维。
- `qualification_summary.json` 和 `failure_reasons.json` 分别记录逐臂逐种子汇总及认证拒绝、约束诊断和停止状态。先前均匀预热的四个结果文件与原归档通过跑前跑后哈希核对。

复现使用 Python 3.10、PyTorch CPU、NumPy、SciPy、PyYAML 和 Matplotlib，确切版本见 `frozen_plan.json` 和学习交付说明。已有项目目录可直接用以下命令在新目录生成结果。默认结果目录采用独占创建，原始输出应保存。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -X utf8 -m unittest discover -s 08_Tests -v
python -X utf8 09_Experiments/qualify_k6.py --out ./K6_M5_QUALIFICATION_REPRODUCTION
```

归档解压后若未带原试跑目录，先把归档内的旧学习包解压到临时目录，再将其中 `09_Experiments/02_Runs/K6_M5_PILOT_R1` 四个文件复制到新工作目录的同一路径，以供历史哈希对照。资格检查归档保留旧学习包以便验证此处的历史输入。
