# K=6 UAV-MEC 仿真环境与 M4 验收

## 运行

从项目或解压目录根路径运行。验收使用 Python 3.10 系列，准确版本与依赖见运行元数据。环境需要 NumPy、SciPy 1.9.3、PyYAML。验收图另需 Matplotlib。Windows PowerShell 示例如下。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -X utf8 -m unittest discover -s 08_Tests -v
python -X utf8 09_Experiments/run_k6_acceptance.py --out ./K6_M4_REPRODUCTION
```

Python 环境入口为 `06_Source/k6_env.py` 的 `K6Env`。将 `06_Source` 加到 Python 模块路径后，调用 `env.reset(seed=101)`，再传入 24 维 [-1,1] 请求调用 `env.step(z)`。返回观测、奖励、终止、截断及审计信息。一个服务期有 20 槽。终点之后需重置。初始化和普通单槽运行可使用下列 PowerShell 示例。

```powershell
$env:PYTHONPATH = '06_Source'
python -c "import numpy as np; from k6_env import K6Env; env=K6Env('direct'); obs,_=env.reset(101); next_obs,r,done,truncated,info=env.step(np.r_[np.full(18,-1.),np.zeros(6)]); print(obs.shape, next_obs.shape, r, done, truncated)"
```

构造参数包括 `mechanism`（strict、weak、projection、direct）、`scenario`（S0、S1-RX、S2-PAIR 的完整 R3 场景编号）、`timing`（nominal、profile）和 `fixed_split`（默认 False）。direct 是供标准连续学习器使用的共同基础直接认证或回退入口。

## 规格和代码对应

- **R3 §2、§6**。参数和来源逐项引用 `07_Configs/K6_R3_PARAMETER_TABLE.yaml`。reset 创立模式转移、到达、信道三个随机流，`_disclose` 公开当前信息。观测顺序为 t、L、O、Q、用户能量、UAV 能量、到达、信道、上一槽上传批次、模式。接口按 R3 的 2 次幂尺度返回 float64。期末保留终态库存、电量和上一模式，零填充到达与信道。
- **R3 §3**。step 解码请求并保留原坐标。1–6 用户发射功率，7–12 本地 CPU，13–18 UAV CPU，19–24 卸载比例。分流只处理新增到达，拒接不跨支。rates 按等分带宽和指定场景的 SIC 次序求速率。末槽停发。用槽初 Q 计算边缘服务，旧库存释放后才接收新上传。用户扣整槽发射与本地计算，UAV 扣 110 J 固定能耗和共享总频率的立方能耗。
- **R3 §4–§5**。_allocate 按 cycles/bit 和编号顺序分配共享缓存及严格臂的承诺周期。_certify 清理空载发射、复算 SIC 并审计物理约束和下槽储备。将最优上传量向零收取 8 个浮点表示单位以避免上取整，同一规则用于各机制。上一槽上传批次在所有机制内优先服务。严格臂的下一槽能源承诺进入可行性检查和单独日志，到实际服务时才扣账。
- **R3 §5 求解**。_select 固定候选生成次序和编号，_solve 用零辅助上传初值和固定 SLSQP 限额生成局部候选。weak 与 projection 共用基础认证，分别按带内 W 和最小距离选取。strict 使用其较小的可行域。在 profile 模式从 step 入口计时，80 ms 后丢弃搜索答案，保留已认证动作或回退；超过 100 ms 时回退并记录超时。计时覆盖环境侧请求解码、执行器与提交，策略生成请求的时间由后续 M5 另测。Python 回调检查时钟，存在调度延迟。
- **R3 §5 数值处理**。先做 binary64 筛查，再使用 50 位和 70 位 Decimal 复算；物理不等式复算若为负则拒绝，求解器停止阈值不用于放宽约束。已知批次等式由原 bit 定义，严格候选频率仅在约 3.8 微 cycle/s 的表示误差内锚定，`batch_frequency_anchored` 逐用户记录。回退用同一原批次等式，实际能量与共享 CPU 审计采用其等价精确频率。
- **R3 §6 奖励**。只有成功提交的动作更新环境。奖励是实际本地完成 bit 与边缘完成 bit 之和除以 1e6。日志同时保留请求 z、解码请求、执行动作、真实后继状态和终止标志，供后续采用请求语义的 Replay。

## 验收与复算入口

`09_Experiments/02_Runs/K6_M4_ACCEPTANCE` 保存 `unit_tests.txt`、`slots.jsonl`、`episodes.csv`、`run_metadata.json` 和 `engineering_trace.png`。槽编号 t 从 0 开始，图的槽标签从 1 开始。JSONL 的 SIC 编号从 0 开始。日志按槽保留用户队列、到达、信道、两支接纳与拒接、本地和边缘完成、上传、原批次兑现、残差、期初及期末能量、固定支出、CPU 支出、下槽储备及候选复验结果。CSV 保留逐用户完成量、汇总能耗和求解统计。图使用一个确定性工程验收轨迹。

验收覆盖 S0 三机制的三个固定种子，以及各机制的一个限时周期。每槽独立核对账本、回报、CPU、速率、承诺与状态字段，固定种子复现由单元测试检查。验收请求来自同一个简单确定性函数。测试用例另涵盖 S1-RX 排序与 S2-PAIR 分组。初轮严格臂的批次频率舍入问题属于 A 级实现问题，会人为增加回退并混淆机制效果。修复只增加批次边界的一处表示对齐及回归测试，使用原 R3 等式，未修改数学模型。

运行证据的解释限于固定请求的工程验收。性能与创新证据在后续独立实验取得。100 ms 是候选配置目标，单机计时结果与实际调用次数见验收表。复算依赖软件和硬件，墙钟轨迹可能变化。

最终验收记录为 18 项单元测试通过、12 个完整周期通过、240 槽账本核对通过。180 个名义槽均未回退。限时模式 60 槽均达到搜索截止，其中 3 槽超过总时限，4 槽执行回退。逐户三队列守恒最大残差为约 2.33×10⁻¹⁰ bit。
