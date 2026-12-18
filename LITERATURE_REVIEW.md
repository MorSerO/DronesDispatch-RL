# 文献调研与创新点定位

调研日期：2026-12-17。本文把 DronesDispatch-RL 放进现有文献中，逐条判断哪些设计算创新、哪些只是标准做法，并给出论文主线建议。

> **可靠性说明**：除 Wang 等（ATRDS 2026）读过全文外，其余论文的信息来自 arXiv 摘要页或检索摘要。表中“未提及”只表示摘要没写，不代表论文没有。写进论文前，请逐篇读全文核实，尤其是第 4 节“最接近的工作”。“没检索到”也不等于“不存在”；投稿前建议再查 Google Scholar、AIAA ARC 和 IEEE Xplore。

---

## 1. 一句话结论

**领域的主流做法是分层架构**：起飞时机或地面等待由战略层或预战术层决定，通常是优化方法，或输出离散动作的学习方法；飞行中的冲突消解由战术层负责，输出离散的速度、高度建议。**我们没有找到任何工作用同一个策略，既决定何时起飞，又在 3D 建筑环境中输出连续的航向、速度、爬升率，覆盖起飞、巡航、降落全过程。**

最锋利的切入点来自 Chen 等（2023）的结论：战术强化学习必须先由需求容量平衡（DCB）把交通密度“预处理”到合适水平，才能达到安全目标。本项目可以直接检验：**一个端到端策略能否自己学会这种“预处理”，也就是在拥堵时主动延迟起飞？**

---

## 2. 文献地图

### 2.1 UAM / UTM 冲突管理（分层体系）

| 工作 | 层级 | 策略输出 | 与本项目的区别 |
|---|---|---|---|
| Brittain, Yang & Wei，[arXiv 2003.08353](https://arxiv.org/pdf/2003.08353) | 战术 | 用注意力压缩数量可变的入侵机信息；面向航路扇区 | 只管飞行中的分离，不管起飞时机，没有建筑障碍 |
| Brittain, Alvarez & Breeden，[arXiv 2308.04958](https://arxiv.org/pdf/2308.04958) | 战术 | 在 AAM 走廊中做速度和垂直机动，分布式训练 | 同上 |
| Aziz & Wei，[arXiv 2601.04401](https://arxiv.org/abs/2601.04401)（SESAR Innovation Days 2025） | 战术 | 分布式 Transformer MARL，输出**速度建议** | 去中心化；只调速度；摘要未提起飞和障碍物 |
| Zhang et al., *Green Energy & Intelligent Transportation* 2023（[DOAJ](https://doaj.org/article/faafaf04db5e4d41a2cbd3251dc66f1d)） | 战术 | DDQN 加注意力，城市超低空，考虑高楼 | 单机视角，离散机动，不管起飞时机和任务 |
| Chen, Evans, Brittain & Wei，[arXiv 2305.10556](https://arxiv.org/abs/2305.10556)（作者主页 PDF 显示为 T-ITS 2024 版本，引用前请核实） | 战略 DCB 加战术 RL | 两层分开 | **核心对照**：结论是 DCB 预处理密度后，RL 才能达到原本达不到的安全水平 |
| Wang, Zhang, Li & Wei，[ATRDS 2026](https://bpb-us-w2.wpmucdn.com/web.seas.gwu.edu/dist/9/15/files/2026/06/ATRDS_2026_paper_128-final.pdf)（已读全文） | **预战术**（起飞前短时域） | 多智能体上下文老虎机加 CTDE；对每批航班**一次性**输出地面延迟、速度调整、改高度层；实验为 10 分钟内 20、50、80 架次 | 显式“地面延迟”动作；轨迹先抽象为冲突图，不控制飞行，也不处理建筑 |
| Hemmati et al.，[arXiv 2511.11854](https://arxiv.org/abs/2511.11854) | 战略 | 优化方法决定起飞时刻 | 不是学习方法，只做起飞时刻 |
| Murthy, Clarke, Topcu & Gao，[arXiv 2501.08941](https://arxiv.org/pdf/2501.08941)（AIAA SciTech 2025） | 战术 | MARL 调整高度层，同时权衡噪声和间隔 | 只调高度 |

### 2.2 垂直起降场（vertiport）起降调度

| 工作 | 内容 | 与本项目的区别 |
|---|---|---|
| KrisshnaKumar et al.，[arXiv 2308.09075](https://arxiv.org/abs/2308.09075)（IROS 2023）；前作 [arXiv 2302.05849](https://arxiv.org/pdf/2302.05849) | 图强化学习，在悬停/巡航、待机/起飞、降落到指定机位之间做**离散**决策；AirSim 仿真 | **在“决定起飞时机”上最接近**，但动作是离散高层决策，摘要未提障碍物和连续控制 |
| Altun et al., Cranfield（[仓库](https://dspace.lib.cranfield.ac.uk/items/22bad1ec-887d-4f9b-a24f-d78016db8d82/full)） | 用 RL 做 vertiport 需求容量平衡和冲突消解 | 飞行前规划，不控制飞行 |
| Waltz & Okhrin，[arXiv 2404.03710](https://arxiv.org/html/2404.03710v1) | 进场阶段的共享策略，部署到 Crazyflie | 只管到达和分离 |

### 2.3 无人机配送的调度与派单

| 工作 | 内容 | 与本项目的区别 |
|---|---|---|
| Zhou & Cheng（[NSF PAR](https://par.nsf.gov//servlets/purl/10486894)） | DDQN 决定派出几架无人机、何时离开仓库 | 离散调度，不控制飞行 |
| Guven & Parlak，[arXiv 2603.10528](https://arxiv.org/abs/2603.10528) | 有截止时间和紧急程度的医疗配送，PPO | 关注资源分配和调度；摘要未提飞行控制和障碍物 |
| CEDA，[arXiv 2605.09342](https://arxiv.org/pdf/2605.09342) | CTDE 的 DQN，同时做分诊路由、调度和轨迹规划 | 离散 DQN 加分层 |
| [arXiv 2509.15830](https://arxiv.org/pdf/2509.15830v1) | 末端配送：聚类加 actor-critic 加航线选择 | 选择航线，不是连续控制 |
| C-SPPO，*Chinese Journal of Aeronautics* 2024，[DOI 10.1016/j.cja.2024.09.005](https://ouci.dntb.gov.ua/works/4Npzm8K9) | 大规模动态物流无人机路由，集中式 RL | 只见到书目和二手描述，需要读原文 |

### 2.4 通用 MARL 架构

| 工作 | 要点 | 本项目对应的设计 |
|---|---|---|
| MAPPO，Yu et al.，[NeurIPS 2022](https://arxiv.org/abs/2103.01955) | PPO 加集中式价值函数，在协作任务上很强 | 本项目的 PPO 属于这一家族，是**标准做法**，不算创新 |
| MAT，Wen et al.，[NeurIPS 2022](https://arxiv.org/abs/2205.14953) | 把 MARL 视为序列建模，编码器-解码器结构，完全集中式 | 集中式 Transformer 策略早有先例 |
| UPDeT，Hu et al.，[ICLR 2021](https://arxiv.org/abs/2101.08001) | 把观测看作实体，用 Transformer 处理数量可变的实体 | “处理可变机队规模”不新 |
| PRIMAL，Sartoretti et al.，[RA-L 2019](https://arxiv.org/abs/1809.03531) | 强化学习加模仿集中式规划器，最多 1024 个智能体 | “规则教师加 RL”有先例 |
| 边特征注意力偏置：[arXiv 2504.08195](https://arxiv.org/html/2504.08195v1)、MAST [arXiv 2509.17195](https://arxiv.org/html/2509.17195v1) | 把相对位置或距离作为注意力偏置 | 本项目 `FleetAttention` 的“相对状态到每头偏置”属于同一类思路 |

### 2.5 安全约束 MARL

- MAPPO-Lagrangian / MACPO（[arXiv 2110.02793](https://arxiv.org/pdf/2110.02793v2.pdf)）已经是标准基线。阈值为零时拉格朗日方法训练不稳定，是已知问题。
- 本项目的 `cost_constraint_enabled` 属于标准做法，**只适合作为消融，不应作为贡献**。

### 2.6 仿真平台

| 平台 | 特点 | 有没有“城市配送交通”任务 |
|---|---|---|
| BlueSky-Gym，[SESAR Innovation Days 2024](https://repository.tudelft.nl/record/uuid:d1397874-fb9a-401c-be32-86b35a129713) | Gymnasium 接口的 ATM 环境，7 个环境 | 空管类任务；没有城市建筑和配送截止时间 |
| AAM-Gym，[arXiv 2206.04513](https://arxiv.org/pdf/2206.04513.pdf) | 基于 BlueSky 的 AAM 走廊分离 | 没有配送任务；检索摘要未表明支持 GPU 向量化 |
| OmniDrones，[arXiv 2309.12825](https://arxiv.org/abs/2309.12825) | 基于 Isaac Sim 的 GPU 并行旋翼控制 | 没有 |
| Aerial Gym，[arXiv 2503.01471](https://arxiv.org/abs/2503.01471)（RA-L） | 基于 Isaac Gym 的大规模并行仿真 | 没有 |
| MuJoCo-Drones-Gym，[arXiv 2606.08039](https://arxiv.org/abs/2606.08039) | 基于 MJX/JAX，默认 4096 个并行环境，带 PettingZoo 封装 | 只有航点、编队等任务，没有配送 |
| JaxMARL，[NeurIPS 2024](https://arxiv.org/abs/2311.10090) | GPU 上的 MARL 环境合集 | 不是航空领域 |

**结论**：我们没有找到一个 **GPU 向量化、并含城市建筑、禁飞区、起降容量、截止时间与优先级** 的配送交通环境。这是一个次要但真实的空白。

### 2.7 从行为克隆到 RL 的交接崩溃

- 这是已知现象：VLA 后训练中 PPO 约一半任务崩溃（[arXiv 2509.25718](https://arxiv.org/pdf/2509.25718)）；离线转在线的性能下降（[arXiv 2210.13846](https://www.arxiv.org/pdf/2210.13846)）；Jump-Start RL 及其自动化版本（[arXiv 2505.00913](https://arxiv.org/html/2505.00913v1)）；先冻结 actor、只训练 critic 再解冻（[arXiv 2602.23804](https://arxiv.org/pdf/2602.23804)）。
- 本项目 [TRAINING_DIAGNOSIS.md](TRAINING_DIAGNOSIS.md) 的修复办法（价值头预热、渐退模仿约束、低初始噪声）与这些工作高度重合。**这部分写成方法细节即可，不能作为贡献。**

### 2.8 用反事实或干预解释多智能体策略

- 对多智能体 MDP 做反事实效应分解：Triantafyllou et al.，[arXiv 2410.12539](https://arxiv.org/abs/2410.12539)。
- MACIE，[arXiv 2511.15716](https://arxiv.org/abs/2511.15716)：结构因果模型加 do 演算加 Shapley 值，事后解释，尚未经同行评审。
- 这些都是通用的归因方法。本项目做的是**受控场景干预**（只改一架机的截止时间或优先级，其余完全相同），用来检验领域行为，与它们互补。

---

## 3. 创新点逐条落实

评级含义：**A** = 可以作为论文核心贡献；**B** = 可以作为次要贡献；**C** = 只算实现细节或消融项。

| # | 本项目做法 | 最接近的工作 | 差异 | 评级 | 成立所需的证据 |
|---|---|---|---|---|---|
| **1** | **统一策略**：同一个连续动作 `(航向, 水平速度, 爬升率)` 同时表达地面等待（`v_z ≤ 0`）、起飞时机、巡航避障和降落；没有显式调度模块 | 2308.09075（离散起降决策）；ATRDS 2026（离散地面延迟，另设战术层）；2305.10556（DCB 与战术 RL 分开） | 现有工作都把“何时起飞”和“怎么飞”交给不同模块或离散动作；本项目把二者放进同一个连续策略 | **A** | 训练出能用的策略；能证明“地面等待”**随拥堵程度系统性变化**；与“DCB 或地面延迟调度器 + 战术控制器”的分层流水线做等条件比较 |
| **2** | **容量约束下的涌现排序**：`max_active_tasks` 限制同时执行的任务数，超额起飞申请按 `v_z` 公平仲裁；三类等待时间分开计量 | ATRDS 2026 和 DCB 文献中的容量平衡（都由显式优化或离散动作完成） | 容量冲突由策略输出隐式竞争解决；等待时间拆分便于解释 | **A−**（与第 1 点合并讲） | `cap_*` 配对实验：容量收紧时策略能否把起飞让给截止时间更紧、优先级更高的任务 |
| **3** | **配对反事实行为实验**：只改一架机的截止时间或优先级，看起飞顺序和送达结果如何变化 | 2410.12539、MACIE（通用归因方法） | 方法本身不新，但用来回答“策略是否真的利用了截止时间和优先级信息”很有说服力 | **B+**（主要的证据工具） | 3 个训练种子；配对差值和 95% 置信区间（`paired_difference_ci` 已实现） |
| **4** | **GPU 向量化的城市配送交通环境**：建筑 AABB、任意多边形禁飞区、连续碰撞检测、可变机队、截止时间与优先级、载荷影响动力学、完整指标 | BlueSky-Gym、AAM-Gym（CPU、空管类）；OmniDrones、Aerial Gym、MuJoCo-Drones-Gym（物理控制，无交通任务） | 检索范围内没有同类环境 | **B** | 吞吐基准；与 BlueSky 类环境的速度对比；开源，最好提供 Gymnasium/PettingZoo 接口和英文文档 |
| 5 | 机间关系偏置注意力，加每机对地图网格的交叉注意力 | 2504.08195、MAST、Brittain 的注意力 | 同类思路已有 | **C** | 消融：`relation_attention`、`map_token_grid` 取 1、4、8 |
| 6 | 集中式 Transformer PPO，可变机队，置换等变 | MAT、UPDeT、MAPPO | 无 | **C** | 与 IPPO 的对比（已有配置） |
| 7 | 规则教师、四项学生考核、价值头预热 | PRIMAL、Jump-Start、2602.23804 | 无 | **C** | 写进方法部分 |
| 8 | 拉格朗日安全约束、逐机混合信用分配 | MAPPO-L / MACPO、COMA 类反事实信用 | 无 | **C** | 可选消融；篇幅不够就删 |

---

## 4. 推荐的论文主线

**暂定题目**：*Can One Policy Learn When to Fly and How to Fly? Emergent Ground-Holding in End-to-End Reinforcement Learning for Urban Drone Delivery*

**研究问题**：现有 UAM 冲突管理都依赖一个独立的层（DCB 或预战术层）来决定起飞时机。在只有连续低层动作、没有显式调度的条件下，一个集中式策略能否：

1. 学会在拥堵时延迟起飞（隐式完成密度预处理）；
2. 按截止时间和优先级调整起飞顺序；
3. 在安全上不输给分层方案，同时总延误更低？

**直接对标的论点**：Chen 等（2023）认为必须先做 DCB 预处理，战术强化学习才能达标；本文检验端到端策略能否把这一层“内化”。

**必须补上的实验**：

1. **分层基线**（目前缺失，最重要）：先用先来先服务加时隙预留的简单地面延迟调度器决定起飞时刻，再交给 `RuleBasedController` 或 `SpatioTemporalPlannerController` 飞行。现有的 `FixedLaunchControlWrapper`（固定错峰）太弱，不足以作为对照。
2. **密度扫描**：固定地图，逐步提高任务到达率或机队规模，画出“策略等待时间—拥堵程度”曲线，以及安全按时完成率曲线。
3. **配对行为实验**：已有的 `deadline_*`、`priority_*`、`cap_*` 变体。
4. **消融**：IPPO（去掉机间信息）、`no_peers`、`no_map` 推理屏蔽、`relation_attention`、`map_token_grid`。
5. **泛化**：在 Small 上训练，零样本测试 8 架机和没见过的地图，并加入扰动。

**范围建议**：只用 Small（C0–C3，1 到 4 架机），外加零样本扩展。Large 训练和 64 架机留作后续工作。

---

## 5. 风险与待核实事项

- 第 2.1、2.2 节的论文大多只读了摘要。**写“首个”“唯一”之类的说法前，必须读全文**，尤其是 2308.09075、2305.10556、2601.04401 和 C-SPPO。建议用“据我们所知”这类措辞。
- 审稿人可能会说：“端到端只是把调度藏进黑箱。”应对办法是第 3 点的配对干预实验和等待时间拆分，用它们说明策略学到的行为可以被检验。
- 审稿人可能会说：“分层方案更可认证、更透明。”应在讨论部分承认这一点；端到端方案的价值在于证明协同行为可以学出来，并量化与分层方案的差距，而不是主张取代分层。
- 本环境的动力学是质点模型，应定位为交通管理层面的研究，不是飞控研究。

---

## 6. 本次检索的方向（供补检）

UAM 分离保障中的 MARL 与 Transformer；vertiport 起飞调度与预战术冲突消解；地面等待与起飞延迟的强化学习；无人机配送中调度和轨迹的联合 RL；MAPPO、MAT、UPDeT、PRIMAL；边特征与相对位置注意力；安全 MARL 中的拉格朗日方法；GPU 无人机仿真器与 BlueSky-Gym；行为克隆到 PPO 的交接崩溃；多智能体反事实解释；端到端与分层架构的比较。
