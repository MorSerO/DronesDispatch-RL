# 端到端多无人机协同实验

研究问题是，在任务已分配且所有无人机都可起飞时，策略是否会根据空域、机队和任务时间调整起飞顺序，并在不增加冲突的情况下提高按时送达率。

学生策略只接收地图、22 维单机状态和机队掩码。它每 0.1 秒输出航向、水平速度和爬升率。在地面、有有效任务且爬升率超过起飞阈值时离地。实验没有增加固定起飞间隔、订单重分配或人工指定的让行顺序。C0 仍有原有的规则教师示范阶段。行为实验仅运行学生的确定性策略。

## 运行

在仓库根目录安装适合本机的 PyTorch，然后执行以下命令。更新旧安装时也需要重新安装命令入口。默认设备为自动选择，训练或评测可追加 `--device cpu`。

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
dronesim-benchmark-training --size small --stage 3 --num-envs 2 --rollout-steps 64 --epochs 1
dronesim-train --size small
```

基准命令只运行一次更新，不写正式训练断点。Small 使用 C0 到 C3、1 至 4 架机、40M 环境步预算。Large 使用 C0 到 C10、1 至 64 架机、400M 环境步预算。选择 Large 时将命令中的 `--size small` 改为 `--size large`，并使用 `artifacts/training/large` 里的断点。课程晋级仍要满足成功率要求，预算耗尽也可能停在较早的课程。先看断点实际达到的阶段，再解释跨阶段评测。训练完成后可执行以下命令。

```bash
dronesim-evaluate artifacts/training/small/checkpoints/final.pt --size small --stage 3 --episodes 128 --num-envs 16
dronesim-behavior artifacts/training/small/checkpoints/final.pt --size small --stage 3 --fleets 2 4 8 --episodes 16 --num-envs 8 --output artifacts/training/small/behavior.json
```

两种规模使用相同的规则教师示范、四项学生考核、价值头预热和自主 PPO 流程。网络宽度不同，不能直接交叉恢复。恢复时保持网络结构、辅助预测步数和课程定义一致。不要将流程试跑的断点作为收敛模型提交。

## 模型与消融

Small 有 1,776,028 个参数，Large 有 22,652,896 个参数。地图 CNN 输出最多 8×8 个空间单元。每个单元叠加归一化的二维中心坐标投影。各机用自身状态查询这些单元，随后聚合机间信息，再进入原有机队 Transformer。机间关系模块的每个注意力头都学习一个加性偏置，输入为归一化位置差、速度差、剩余时限差和归一化三维距离。距离使用归一化坐标，不能当作物理米数。补位机不会参与有效机的注意力。

|试验|配置项 / 预设|复现实验时的控制变量|
|---|---|---|
|空间分辨率|`model.map_token_grid` 取 1、4、8|1 使用全局池化并关闭地图交叉注意力。4 和 8 分别使用 16 和 64 个单元|
|机间交互|`model.relation_attention` 与 `model.independent_agents`|`relation_attention=false` 保留原机队 Transformer；`independent_agents=true`（`configs/ablation_small_ippo.yaml`）阻断跨机注意力实现严格 IPPO|
|短期预测|`model.auxiliary_horizon` 取 50 或 0|0 关闭辅助输出（`configs/ablation_small_no_short_aux.yaml`），保持主价值学习不变|
|长期信用分配|`ppo.gae_lambda` 取 0.997 或 0.98|保持 gamma 为 0.9995 和相同的 rollout 步数|
|团队 vs 混合逐机信用|`ppo.credit_assignment_mode` 取 `team` 或 `hybrid`|等预算对照见 `configs/ablation_small_team.yaml` 与 `configs/ablation_small_hybrid.yaml`；不预设哪种更优|
|高分辨率局部感知|`model.local_obs_grid_size`（如 16）、`local_obs_radius_m`|直接从原始建筑/禁飞区几何采样 `[B,N,4,G,G]`，见 `configs/ablation_small_local_obs.yaml`|
|拉格朗日安全约束|`model.cost_critic` 与 `ppo.cost_constraint_enabled`|独立约束 PPO 实验（`configs/ablation_small_constrained.yaml`），报告安全代价预算与效率权衡，不承诺零碰撞|
|Small vs Large 规模效应|`configs/ablation_large_matched_small_curriculum.yaml`|与 `configs/ablation_small_team.yaml` 共享完全一致的 C0–C3 课程与 40M 预算|
|时限变化|从 C2 开始的 `min_deadline_fraction` 取 0.5 或 1|每条任务链独立抽取一个介于该值与 1 之间的系数，缩放生成到截止之间的时长，不改变航线、载荷和优先级|

主价值使用 GAE，团队模式下 PPO 的策略优势只来自主价值；启用 `hybrid` 逐机信用分配后，优势为 `team_advantage_weight * A_team + agent_advantage_weight * A_agent`（两者分别在有效机掩码上归一化，个体碰撞/违规与因事故导致的未完成处罚仅归因于对应故障机）。辅助输出预测从当前动作开始未来 50 步（5 秒）内经过 reward_scale 缩放的未折扣回报之和，在真实终止（`terminated`）时截断，并在外部时间限制截断（`truncated`）覆盖窗口时自动屏蔽，避免截断边界污染辅助目标。外部截断对主价值、逐机价值和代价价值统一使用自动重置前的末状态估值做 bootstrap，同时阻断跨回合 GAE。价值预热时仍冻结共享表征。该模型没有跨步循环记忆。

无梯度采样/推理阶段可开启 `model.cache_map_features=true` 缓存静态地图 CNN 特征（自动校验张量对象、张量版本、编码器参数版本与 AMP dtype，并在梯度开启、换图或参数更新时自动失效）。

每个重新训练的消融条件使用独立的 YAML 和 `run_dir`；推理时输入屏蔽（`no_map`、`no_peers`、机号置换、优先级/截止时间互换）与重新训练消融在报告中严格区分（`ablation_type`）。正式实验建议至少使用 3 个独立训练种子、同一组隔离测试场景（保存 SHA-256 哈希），并使用 `dronesim.training.benchmark_suite.paired_difference_ci` 报告配对差值与 95% 置信区间。当前仓库未包含已跑完的 40M/400M 多种子正式训练结果，相关数值结论待长训验证。

`dronesim-train` 可用 `--seed` 和 `--run-dir` 覆盖 YAML 中的种子和输出目录，生效配置写入 `run_dir/config.json`。多配置、多种子训练用批量脚本依次执行，每组写入 `artifacts/sweeps/<配置名>/seed-<种子>`。已达到预算的组合会跳过，中断的组合从最新断点继续。

续训要求设置与断点一致：课程、教师、模型、PPO、奖励或种子不同时，`--resume` 会列出差异并拒绝。需要有意从旧断点分出新实验时，换一个 `--run-dir` 并加 `--allow-config-change`。批量脚本发现目录里是另一组设置的实验时，会在训练开始前停止。教师阶段到 `teacher_max_env_steps` 仍未通过考核的训练会停止并写入 `teacher_failed.json`，批量脚本会跳过它，继续下一组：

```bash
python examples/run_sweep.py --configs configs/ablation_small_team.yaml configs/ablation_small_ippo.yaml --seeds 42 43 44 --device cuda:0
```

## 公平容量仲裁、安全风险与扰动开关

- **公平容量仲裁**：`_task_valid()` 对所有已释放的队首任务开放，不再按机号顺序屏蔽高编号机。仅当同一物理步内实际申请起飞（`v_z > 0.05`）的无人机数量超过剩余 `max_active_tasks` 名额时，才按策略输出的爬升率 `v_z` 仲裁；完全平局使用与数组顺序和任务优先级无关的 64 位 SplitMix 哈希可复现破平。环境分别累计 `unreleased_wait_time`、`capacity_blocked_time`、`policy_wait_time` 与首次/末次离地时刻，容量阻塞和策略主动地面等待都不计入停滞惩罚，避免奖励本身偏向不等待。
- **连续安全风险代价**（`RewardConfig`，默认关闭）：可在训练 YAML 顶层 `reward:`（或 `simulator.reward:`）中直接启用。`separation_risk_enabled`（默认权重 `1.0`、触发裕度 `separation_risk_margin_m=5.0m`）在物理步最近点按柱面归一化风险 `(1-ρ_h)(1-ρ_z) * weight * dt` 计费，每无序机对各分担 `0.5`，并在已发生硬碰撞时抑制；`no_fly_risk_enabled`（默认权重 `2.0`、触发裕度 `no_fly_risk_margin_m=15.0m`）在距禁飞多边形边 `0..margin` 米内线性计费并在硬越界时抑制，避免重复计费。
- **物理与观测扰动**（`PerturbationConfig`，默认关闭）：可在训练 YAML 顶层 `perturbation:`（或 `simulator.perturbation:`）中直接启用。支持可设种子的常风/阵风位移（作用在 CCD 之前的真实物理轨迹）、动力学缩放系数以及仅作用于观测（含局部观测采样）而不改变物理真值的定位/测速噪声。未知顶层 YAML 字段会直接报错，避免静默忽略。
- **动作空间说明**：保留未约束三维高斯动作与固定 `tanh`+仿射物理映射（以及 `179° -> -179°` 的最短角差包装）。固定双射的雅可比行列式在 PPO 概率比与 KL 中精确抵消；日志中的 `entropy` 为原始高斯微分熵，与饱和后的物理动作熵不同，解读时需结合三轴 `action_std` 判断。

## 评测、基线对比与同步回放

### 1. 隔离划分与完整指标套件

`dronesim.training.benchmark_suite` 与 `examples/run_comparison.py` 使用互斥种子段隔离 `train`（`42`）、`val`（`3,000,043`）与 `test`（`5,000,043`），并将全部测试场景的规范化 SHA-256 哈希写入输出 JSON。单次对比可在相同任务链、相同地图与 10 Hz 控制频率下评测：

- 规则策略 `RuleBasedController`
- 时空避碰规划基线 `SpatioTemporalPlannerController`（A* 障碍绕行 + 3D CPA 冲突消解，航线在任务开始时固定）
- 强规划基线 `SpatioTemporalPlannerController(replan=True, grid_resolution=48)`（逐步重规划、避开所有建筑，与 C1 教师相同，报告名 `replanning_planner`）
- 仅用于对照的固定错峰起飞包装器 `FixedLaunchControlWrapper`（严禁进入正式学生训练或学生决策）
- 纯行为克隆（`train_bc_baseline`）、严格 IPPO、团队 PPO、混合奖励 PPO 等模型断点

评测输出显式记录所有分母与零样本处理（如零飞行小时下 `collisions_per_1000_flight_hours=null`、零送达下 `energy_per_delivered_task=null`）：任务完成率、以全部任务为分母的按时率、安全按时完成率、每千飞行小时碰撞数、间隔违规时长与机对事件数、禁飞违规率、平均与 P95 等待时间（及三类等待拆分）、未起飞比例、吞吐量、单位送达能耗、CPU/GPU 推理平均与 P95 延迟。

### 2. 同场景配对行为实验

`dronesim-behavior` 保留原有八组行为实验（`control`、`deadline_0/1`、`priority_0/1`、`shared_pad`、`no_map`、`no_peers`），并支持追加 `--include-capacity` 增加 5 组带并发容量约束的配对实验（`cap_control`、`cap_deadline_0/1`、`cap_priority_0/1`，汇总于 `summary[N]["paired_capacity"]`）。JSON 中的 `episodes` 同时记录每机的 `unreleased_wait_s`、`capacity_blocked_s` 和 `policy_wait_s`。

### 3. 双策略同步回放

使用 `dronesim.viewer.compare_replay.record_dual_policy_comparison` 为同一场景录制两份真实 JSON 轨迹后，可通过 `dronesim-compare-replay rec_a.json rec_b.json`（或 `--save-png out.png`）在同步时间轴上并排对比两种策略的真实轨迹、完成数、碰撞数、间隔违规时长、能耗与等待时间。注意：任何后续注意力权重可视化均不得作为因果证据。
