# 端到端多无人机协同实验

研究问题是，在任务已分配且所有无人机都可起飞时，策略是否会根据空域、机队和任务时间调整起飞顺序，并在不增加冲突的情况下提高按时送达率。

学生策略只接收地图、22 维单机状态和机队掩码。它每 0.1 秒输出航向、水平速度和爬升率。在地面、有有效任务且爬升率超过起飞阈值时离地。实验没有增加固定起飞间隔、订单重分配或人工指定的让行顺序。C0 仍有原有的规则教师示范阶段。行为实验仅运行学生的确定性策略。

## 运行

在仓库根目录安装适合本机的 PyTorch，然后执行以下命令。更新旧安装时也需要重新安装命令入口。默认设备为自动选择，训练或评测可追加 `--device cpu`。

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
dronesim-benchmark-training --config configs/train_research.yaml --stage 3 --num-envs 2 --rollout-steps 64 --epochs 1
dronesim-train --config configs/train_research.yaml
```

基准命令只运行一次更新，不写正式训练断点。研究配置使用 C0 到 C3、1 至 4 架机、20M 环境步预算。课程晋级仍要满足成功率要求，预算耗尽也可能停在较早的课程。先看断点实际达到的阶段，再解释跨阶段评测。训练完成后可执行以下命令。

```bash
dronesim-evaluate artifacts/training/coordination-research/checkpoints/final.pt --config configs/train_research.yaml --stage 3 --episodes 128 --num-envs 16
dronesim-behavior artifacts/training/coordination-research/checkpoints/final.pt --config configs/train_research.yaml --stage 3 --fleets 2 4 8 --episodes 16 --num-envs 8 --output artifacts/behavior.json
```

原 20M 参数模型使用 `configs/train_20m.yaml`。两种配置的网络宽度不同，不能直接交叉恢复。研究配置下从头训练，恢复时保持网络结构、辅助预测步数和课程定义一致。不要将流程试跑的断点作为收敛模型提交。

## 模型与消融

研究配置有 1,776,028 个参数。地图 CNN 输出最多 8×8 个空间单元。每个单元叠加归一化的二维中心坐标投影。各机用自身状态查询这些单元，随后聚合机间信息，再进入原有机队 Transformer。机间关系模块的每个注意力头都学习一个加性偏置，输入为归一化位置差、速度差、剩余时限差和归一化三维距离。距离使用归一化坐标，不能当作物理米数。补位机不会参与有效机的注意力。

|试验|配置项|复现实验时的控制变量|
|---|---|---|
|空间分辨率|`model.map_token_grid` 取 1、4、8|1 使用全局池化并关闭地图交叉注意力。4 和 8 分别使用 16 和 64 个单元|
|机间交互|`model.relation_attention` 取 true 或 false|关闭整个附加关系注意力层，保留原机队 Transformer|
|短期预测|`model.auxiliary_horizon` 取 50 或 0|0 关闭辅助输出，保持主价值学习不变|
|长期信用分配|`ppo.gae_lambda` 取 0.997 或 0.98|保持 gamma 为 0.9995 和相同的 rollout 步数|
|时限变化|C2、C3 的 `min_deadline_fraction` 取 0.5 或 1|每条任务链独立抽取一个介于该值与 1 之间的系数，缩放生成到截止之间的时长，不改变航线、载荷和优先级|

主价值使用 GAE，PPO 的策略优势只来自主价值。辅助输出预测从当前动作开始未来 50 步（5 秒）内经过 reward_scale 缩放的未折扣回报之和，在首次终止时截断。未终止且剩余样本不足的 rollout 尾部不计入辅助损失。辅助步数不能超过 rollout 长度。PPO 中按 `ppo.auxiliary_coefficient` 加权辅助均方损失，日志 `short_value_loss` 记录加权前的半均方误差。价值预热时仍冻结共享表征。该模型没有跨步循环记忆。

每个消融条件复制一份 YAML，设置独立的 `run_dir`，重新训练。建议至少使用 3 个训练种子、同一组独立评测场景，按种子报告差值和波动。20M 参数旧模型与研究配置同时改变了宽度和训练预算，二者直接对比无法归因到单个模块。

## 两种评测回答不同的问题

### 完整课程任务

`dronesim-evaluate` 按课程执行任务链。默认评测种子改为 5,000,043，避开原默认 C0 学生验证场景的 1,000,042。各场景种子步长为 1009。自定义种子时需自行保持训练、选模、行为探索和最终测试场景互斥。

- `mean_success_rate` 是场景任务完成率的均值。`on_time_rate` 将按时送达数除以全部任务数后按场景平均。
- `deadline_miss_rate` 包含排在当前任务后、已过期且未完成的任务，每单只记一次。提前失败时未到期的任务不算逾期。逐步逾期奖励仍针对当前任务。
- `separation_violation_rate`、`no_fly_violation_rate`、`energy_depletion_rate` 分别统计曾发生相应事件的场景占比。
- `safe_on_time_fleet_rate` 要求至少一单、全队按时送完、未发生碰撞、越界、超高、禁飞区违规、安全间隔违规或电量耗尽。着陆沿用当前仿真器的接地条件，未验证实机接地速度约束。

### 同场景行为实验

`dronesim-behavior` 为每种机队规模构造同一组地图，每机一单，全在 0 秒释放，并发名额等于机数。地图起降点数为课程设定与最大机数加一的较大值。比较不同模型时保持 `--fleets`、课程和种子相同，改变最大机数可能改变地图。每个规模的 `--episodes` 个种子会分别运行以下八组。默认行为种子为 6,000,043。

|组别|干预|
|---|---|
|control|统一优先级 1，统一使用课程单程截止时间|
|deadline_0、deadline_1|分别只将 0 号或 1 号机的截止时间减半|
|priority_0、priority_1|分别只将 0 号或 1 号机的任务优先级提高到 3|
|shared_pad|所有无人机送往同一未被用作起点的起降点|
|no_map|只在推理时将地图栅格置零，保留本机目标相对位置|
|no_peers|每架机单独调用同一策略，实际环境中仍有其他飞机|

最后两组用来检查对输入信息的敏感性。分布外输入可能造成退化，不能替代移除模块后重新训练的消融实验。共享起降点实验也改变了航线长度，解读时应考虑这一因素。

JSON 中的 `episodes` 按机号记录起飞决策时刻、接地时刻、平均空中高度等，未发生的动作记为 null。起飞时间取动作发出的步首，到达取接地的步末。`separation_s` 是存在任意机对间隔违规的累计仿真秒数。若机队因事故提前终止，其他机的起飞和到达时间也可能缺失。

`summary` 按机数汇总。平均起飞时间只计已起飞的飞机，应同时看未起飞占比。配对分析按种子对齐，只有两次互换中前两架均起飞的场景才计入，并报告排除数量。`mean_advance_s` 将每架机在未获优先时的起飞时间减去获优先时的起飞时间，然后取两机和各场景的均值。正值代表平均提前。`urgent_first_both_rate` 表示互换前后紧急任务均严格先于另一架起飞的完整配对比例，同时起飞不算。没有完整配对时两个指标均为 null。提前起飞本身无法证明运输效率或安全性提升，还须检查按时送达和冲突指标。
