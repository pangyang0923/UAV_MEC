---
contract_version: "1.0"
expert_skill: sci-skills-statistical-reporting
project_id: UAV_MEC
paper_family: M
stage_id: M5
task_id: K6-M5-QUALIFICATION-R1-REVIEW
task_status: COMPLETE
inputs_reviewed:
  - 07_Configs/K6_M5_QUALIFICATION_R1.yaml
  - 09_Experiments/qualify_k6.py
  - 09_Experiments/01_Protocols/K6_M5_QUALIFICATION_PLAN_R1.md
  - 09_Experiments/02_Runs/K6_M5_QUALIFICATION_R1
  - 12_Deliveries/UAV_MEC_K6_M5_IMPLEMENTATION_R1.zip
outputs:
  - 资格判据和原始账本复核
evidence_status:
  - 已核实全部 360 槽的旁路共同基础认证及执行后账本
  - 已核实三个配对种子的路径、交互预算和校准公平性
  - 已核实初始空库存的离线诊断
assumptions:
  - 结论范围为独立固定种子上的预热后确定性接管
author_input_needed:
  - 正式启动口径及训练协议审批
manual_actions: []
quality_checks:
  - 31 项单元测试独立通过
  - 18 组共享校准数据哈希从请求日志重建
  - 旧均匀预热日志逐字节匹配原学习归档
conflicts: []
conflict_resolution_status: NOT_REQUIRED
merge_permission: orchestrator_only
recommended_next_action: 审批正式启动预检，然后审核正式配置
stage_acceptance_recommendation: NOT_ASSESSED
---

# M5 资格检查独立复审 R1

复审日期为 2026-12-02。本记录汇总独立审查代理对源码、冻结配置、日志、历史工件和测试的只读复核。独立复核复用日志进行基础再认证，没有增加资格环境交互。

## 独立验收

- 核对 18 个臂与种子组合。每组 12 槽预热和 8 槽接管。每个种子的 A、g、Z 在六臂间逐位相同，资格种子与原均匀预热、拟定训练、调参与独立测试路径无交集。
- 从 12 条 SAC-direct 预热观测和请求重建每个种子的校准源 SHA-256。18 组校准记录均与源数据匹配，动态 24 维目标相同，固定分流的 18 维目标与有效前缀一致。每组 160 次更新均记录有限损失。逐条重认证确认共同请求仅取公开当前状态，实际执行保留各自机制。
- 离线重算全部 360 槽的基础认证和账本。216 条预热请求均认证通过。Actor 基础认证共通过 142/144。两条被拒请求是种子 520102 的第 20 槽，分别来自 strict 与 strict-fixed05。理由是个别用户的请求超过槽初边缘库存，实际执行分别由原机制认证候选 4 和 3 通过。360 槽无实际回退。
- 两个 direct 臂在三个种子的所有接管槽均通过认证、有正完成量且无回退。逐臂合计各为 24/24。三种子的每臂接管完成量分别约为 7.749551、7.710070、7.785352 Mbit。逐用户守恒残差最大约 7.13×10⁻¹⁰ bit。
- 先前均匀预热的四个文件与原学习归档字节一致。资格源码和输入与跑前冻结的文件摘要一致。只读复跑 31 项测试全部通过。

## 正式比较的 A 级条件

六个 direct 空队列探针在离线基础认证中全部失败。请求边缘总频率约为 8,992 到 9,004 cycles/s，但所有用户槽初边缘库存均为零。该结果影响纯 Actor 冷启动及可能的随机探索表现，正式比较需要明确共同启动协议并取得审查证据。此诊断位于用户定义的接管资格范围之外，原资格判据保持不变。

**结论为本轮直接基线资格检查通过。** M5 的正式效果验证仍待授权与执行。
