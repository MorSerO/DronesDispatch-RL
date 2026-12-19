# DroneSim · Small 和 Large

DroneSim 用集中式 Transformer-PPO 控制城市低空配送机队。两种规模共用地图交叉注意力、
机间关系注意力和长短期价值预测。策略每 0.1 秒输出航向、水平速度与爬升率，自主控制
等待、起飞、飞行和降落。任务链由场景预分配。

| 训练预设 | 参数量 | 宽度 / 层数 / 注意力头 | 课程范围 | 环境步预算 | 训练目录 |
|---|---:|---:|---|---:|---|
| [Small](configs/train_small.yaml) | 1,776,028 | 128 / 3 / 4 | C0–C3，1–4 机 | 40M | `artifacts/training/small` |
| [Large](configs/train_large.yaml) | 22,652,896 | 512 / 6 / 8 | C0–C10，1–64 机 | 400M | `artifacts/training/large` |

在仓库根目录安装后，按需要选择一条训练命令。两者可以独立从头训练。

```bash
dronesim-train --size small
dronesim-train --size large
```

训练、基准、评测、行为实验和策略可视化均可用 `--size small` 或 `--size large`，省略时默认
Large。自定义实验或旧权重可改用 `--config 文件路径`，不同时传 `--size`。两种规模不能互相续训。
下文的完整训练命令、课程表和日志以 Large 为例。

**两种规模均保留 C0 规则教师。** 至少示范 1M 环境步后，学生需要在训练和保留场景上分别
通过确定性与随机采样考核，四项成功率均达到 97% 才撤去教师控制。随后先预热价值头，
再由学生执行 PPO，教师标签的损失权重逐渐降至零。Large 从 C1 起无教师；Small 在 C1（单机、
首次出现建筑）再由逐步重规划的时空规划器示范避障，C2 起的多机阶段均无教师。评测和行为实验始终由学生独立执行。

课程上限和预算描述训练计划。仓库未提供已收敛权重。参见[配对行为实验与消融指南](COORDINATION.md)
和[第一阶段仿真平台验收](PHASE1_REPORT.md)。

## 已完成

- 不可变、强校验的地图模型：边界、建筑 AABB、起降点、任意多边形禁飞区。
- UTF-8 JSON 读写，兼容 `PROJECT_DOC.md` 第 7.3 节 schema，并增加版本字段。
- 确定性随机地图：`random` / `street_grid` 布局、独立 seed、放置约束。
- 手动地图构建 API，可直接作为后续 2D 编辑器的模型层。
- 可选的 64×64 粗粒度可达性检查，100m 及以上建筑视作不可飞越。
- 批量张量：变长建筑/起降点/禁飞区经 padding + mask 变为 `[B,...]`，可直接驻留 CUDA。
- 向量化 4 通道地图观测：建筑占据、高度、起降点热力图、禁飞区掩码。
- RL 协议：观测 `[B,4,64,64] + [B,N,22]`，动作 `[B,N,3]`，并支持可变机队 mask。
- L0 质点运动学 + L1 航向、水平/垂直加速度限幅；云脑连续控制等待、起飞、飞行和降落。
- 建筑、机间、地面、边界、高度和禁飞区**连续碰撞检测（CCD）**，在物理步 `[p_0, p_1]` 内精确求机间水平/垂直重叠区间、3D 建筑 AABB slab 交集与 2D 禁飞区多边形线段相交，并区分实体碰撞与安全间隔违规。
- 公平容量仲裁：所有已释放队首任务对策略可见；仅当实际起飞申请超出并发上限 `max_active_tasks` 时，按策略输出的爬升率 `v_z`（与数组顺序/机号/优先级无关的 64 位确定性哈希破平）仲裁，并分别计时未释放等待、容量阻塞、策略主动等待与实际离地时刻。
- 可独立开关的连续安全间隔与禁飞区边界风险代价（默认关闭以保持原奖励完全一致），以及去重的机对事件数与违规时长统计。
- 严格区分真实任务终止（`terminated`）与外部时间步截断（`truncated`）：真实终止清零后继估值，外部截断使用自动重置前末观测做 bootstrap，两者均阻断跨回合 GAE 与截断后的短期辅助目标。
- 可选逐机信用分配（`model.per_agent_critic`、`ppo.credit_assignment_mode: hybrid`）、原始几何高分辨率局部观测（`local_obs_grid_size`）、无梯度推理/采样 CNN 特征缓存（`cache_map_features`）、可设种子风场/动力学/纯观测噪声扰动（`PerturbationConfig`）与拉格朗日安全约束 PPO（`cost_constraint_enabled`）。所有新增项默认关闭，完全兼容旧配置、旧断点及 Small/Large 精确参数量。
- 随机/固定频率任务流、手动任务、任务链、生成/截止时间、递增逾期惩罚和 KPI。
- 规则式控制器（`RuleBasedController`）、A* + 3D CPA 时空避碰规划基线（`SpatioTemporalPlannerController`）以及仅用于对照实验的固定起飞包装器（`FixedLaunchControlWrapper`）。
- 2D 实时 Viewer、地图/任务编辑器、JSON 轨迹录制、单策略回放以及同场景双策略同步回放（`dronesim-compare-replay`）。
- 隔离训练/验证/测试划分及场景 SHA-256 哈希、带显式分母和零样本处理的完整指标套件、纯行为克隆（BC）/ 严格 IPPO 与等预算消融配置（`configs/ablation_*.yaml`、`examples/run_comparison.py`）。
- Headless 批量运行；运动学、碰撞、任务和观测均保持在同一 PyTorch device。
- Small / Large 两种规模的地图 CNN + 机队 Transformer actor-critic。
- GPU PPO：GAE、裁剪策略/价值损失、KL 提前停止、梯度裁剪、BF16/FP16 混合精度。
- Small 4 级、Large 11 级课程，支持显存档位、断点和训练吞吐基准。
- C0 先由规则老师示范点对点起飞、巡航、降落，再撤去老师，使用独立的 PPO 采样考核策略。
- 可复现 GPU Docker 镜像与 Compose 训练、监控和云端断点持久化配置。

## 环境安装

项目支持 Python 3.10+，当前已在 Python 3.14.7、PyTorch 2.11.0、CUDA 12.8 和
RTX 5060 Laptop GPU 上完成验证。CUDA 是否可用取决于安装的 PyTorch wheel、显卡驱动
和硬件。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

上面的第一条安装 CUDA 12.8 构建；纯 CPU 环境可省略它，让项目依赖解析器安装默认构建。

### Linux 云服务器：使用 Conda 从零构建环境

以下命令在常见的 Linux x86_64 云服务器上执行。先用 `nvidia-smi` 确认服务器能看到 NVIDIA
显卡，并确认驱动支持 CUDA 12.8；Conda 环境中不必另装 CUDA Toolkit。请先通过 Git 或
`scp` 把整个项目上传到服务器，保留 `pyproject.toml`、`src/`、`configs/` 和
`requirements-runtime.txt`，不要复制 Windows 的 `.venv`。

如果服务器尚未安装 Conda，先安装 Miniconda；已有 Conda 时跳过这组命令：

```bash
curl -O https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
source ~/miniconda3/etc/profile.d/conda.sh
```

安装器询问是否初始化 shell 时选择 `yes`。如果选择了非默认安装目录，请把上面 `source`
命令中的路径改为实际位置。重新登录 SSH 后，进入项目根目录并安装：

```bash
nvidia-smi
conda create -n dronesim python=3.12 pip -y
conda activate dronesim
cd ~/DronesDispatch-RL  # 换成你上传项目的真实路径
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-runtime.txt
python -m pip install --no-deps --no-build-isolation -e .
```

最后一条会把本项目的 `dronesim` 包及 `dronesim-train` 等命令入口安装到当前 Conda 环境。
`python -m pip` 始终使用当前 `python` 对应环境的 pip；`--no-deps` 避免再次解析或覆盖
已经安装好的 CUDA 版 PyTorch。验证安装结果：

```bash
which python
python -c "import torch, dronesim; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), dronesim.__file__); print(torch.cuda.get_device_name(0))"
command -v dronesim-train
dronesim-train --help
```

上面应显示 `torch.cuda.is_available()` 为 `True`，并显示 `.../envs/dronesim/` 中的
Python 和训练入口。若出现 `ModuleNotFoundError: No module named 'dronesim'` 或
`dronesim-train: command not found`，请确认当前目录有 `pyproject.toml`、环境已激活，再执行：

```bash
python -m pip install --force-reinstall --no-deps --no-build-isolation -e .
hash -r
```

先分别检查教师示范和 PPO 更新，再正式启动。以下命令从零开始，不带 `--resume`：

```bash
dronesim-benchmark-training --device cuda:0 --stage 0 --num-envs 16 --rollout-steps 64 --epochs 1
dronesim-benchmark-training --device cuda:0 --stage 1 --num-envs 8 --rollout-steps 64 --epochs 1
mkdir -p logs
nohup env PYTHONUNBUFFERED=1 "$CONDA_PREFIX/bin/dronesim-train" \
  --size large --device cuda:0 \
  > logs/train.log 2>&1 </dev/null &
TRAIN_PROCESS_ID=$!
echo "$TRAIN_PROCESS_ID"
tail -f logs/train.log
```

`Ctrl+C` 只退出 `tail` 的日志查看，不会停止后台训练。若同一个 `run_dir` 里有旧
`metrics.jsonl` 或 checkpoint，开始全新实验前先选一个新的 `run_dir`，避免日志混合。
查看 GPU 与训练进度：

```bash
nvidia-smi
pgrep -af dronesim-train
tail -n 1 artifacts/training/large/metrics.jsonl
```

安全停止时，如果仍在启动训练的同一个终端，可直接使用保存的进程号；重新登录后先用
`pgrep -af dronesim-train` 查到实际 PID。训练器会完成当前更新并写入
`checkpoints/final.pt`；不要直接用 `kill -9`：

```bash
kill -TERM "$TRAIN_PROCESS_ID"  # 若已重新登录，把变量换成查到的数字 PID
tail -f logs/train.log
```

断点恢复命令如下；恢复时继续使用相同的配置和 `run_dir`：

```bash
nohup env PYTHONUNBUFFERED=1 "$CONDA_PREFIX/bin/dronesim-train" \
  --size large --device cuda:0 \
  --resume artifacts/training/large/checkpoints/final.pt \
  > logs/train-resume.log 2>&1 </dev/null &
```

如果 `nvidia-smi` 显示 `No running processes found`，可结合上面的 CUDA 检查、GPU
显存与功耗、日志中的 `device=cuda:0` 和持续增长的 `global_steps` 判断；有些云容器不会
显示宿主机的进程列表。Miniconda 安装细节见
[官方文档](https://www.anaconda.com/docs/getting-started/miniconda/install/linux-install)，
PyTorch CUDA 12.8 wheel 命令见
[官方版本表](https://pytorch.org/get-started/previous-versions/)。

### 移动或重命名项目后的启动入口修复

Windows 虚拟环境中的 `dronesim-*.exe` 会记录安装时 Python 和项目目录的绝对路径。如果项目
文件夹或 `.venv` 被移动、复制或重命名，运行训练等命令时可能出现 `Fatal error in launcher`
并显示旧目录。进入项目的新目录后执行：

```powershell
.\.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps --no-build-isolation -e .
```

该命令只重新生成 `dronesim-train.exe`、`dronesim-edit.exe` 等启动入口，并更新 editable
安装路径；不会重新安装 PyTorch、CUDA 或其他依赖。修复后可先验证：

```powershell
.\.venv\Scripts\dronesim-train.exe --help
```

## Docker / 云 GPU 部署

Docker 与 Compose 默认使用 Large。Linux 下可用 `DRONESIM_SIZE=small docker compose up -d trainer`
选择 Small。切换规模前确认当前训练已安全停止。

仓库提供的 `Dockerfile` 固定使用 `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime`，并锁定
NumPy、PyYAML、Matplotlib 和 TensorBoard 版本。这样云服务器不需要安装本项目的 Python、
PyTorch 或 CUDA Toolkit；但宿主机仍必须有支持 CUDA 12.8 的 NVIDIA 驱动、Docker 和
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)。
容器不能替代宿主显卡驱动。

把代码通过 Git 或 `scp` 上传到 Linux 云服务器，不要上传本机 `.venv`。在项目目录执行：

```bash
nvidia-smi
docker run --rm --gpus all pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime \
  python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name())"
docker compose build
docker compose run --rm trainer dronesim-benchmark-training \
  --device cuda:0 --stage 6 --num-envs 64 --rollout-steps 128 --epochs 4
docker compose up -d trainer
docker compose logs -f trainer
```

`compose.yaml` 把宿主机 `./artifacts` 挂载到容器 `/workspace/artifacts`，checkpoint 和日志不会
随容器删除。停止和恢复：

```bash
docker compose stop -t 300 trainer
docker compose run --rm trainer dronesim-train \
  --size large --device cuda:0 \
  --resume artifacts/training/large/checkpoints/final.pt
```

容器收到 `SIGTERM`/`Ctrl+C` 后会完成当前 PPO update 并写 `final.pt`；Compose 提供 5 分钟
宽限期，适合云平台关机或抢占前保存。开启远程 TensorBoard：

```bash
docker compose --profile monitoring up -d tensorboard
```

随后通过 SSH 端口转发访问，避免直接把监控端口暴露到公网：

```bash
ssh -L 6006:127.0.0.1:6006 user@server-address
```

本机浏览器打开 `http://127.0.0.1:6006`。PyTorch 官方镜像标签可在
[Docker Hub](https://hub.docker.com/r/pytorch/pytorch/tags/)核对；NVIDIA 官方说明 GPU 容器通过
`--gpus all`/Container Toolkit 将宿主 GPU 和驱动能力注入容器。

## 打开实时地图窗口

```powershell
.\.venv\Scripts\dronesim-view.exe
```

也可以不使用安装后的命令入口：

```powershell
.\.venv\Scripts\python.exe examples\run_viewer.py --device auto --drones 6 --tasks 2
```

窗口控制：

- `Space`：暂停/继续；`Right`：单步。
- `1` / `4` / `6`：1× / 4× / 16× 推进。
- `R`：重置当前场景；`N`：生成新的随机地图和任务。
- 鼠标点击无人机：显示单机位置、速度、阶段和电量。
- `W`：保存轨迹；`Q` 或 `Esc`：退出。

## 打开地图和任务编辑器

```powershell
.\.venv\Scripts\dronesim-edit.exe --output artifacts\maps\manual-map.json
```

若当前 Python 没有完整 Tcl/Tk（本机 Python 3.14 即属于这种情况），入口会自动改用本地
WebAgg，在默认浏览器中打开同一套编辑界面；无需修改命令，所有数据仍只保存在本机。

编辑器现在保存完整的 `*.scenario.json`，可直接用于模型评测：

右侧常驻 **Exact task editor** 是任务的主要编辑方式：

- `Previous/Next` 逐条选择任务，表单直接显示 Drone、Origin pad、Destination、Generated s、
  Deadline s、Payload kg 和 Priority。
- 修改任意字段后点 `Apply`；点 `New` 输入一条新任务；点 `Delete` 删除当前任务。
- 起点、终点和时间均可直接输入精确数值，不需要再用快捷键逐级调整。
- 修改一条任务的起点时，编辑器会同步前一任务终点或无人机初始点；修改终点时会同步下一任务
  起点，使每架无人机的任务链始终连续。

地图部分仍使用快捷键和鼠标：

- `P` 放置起降点；`B` 两次点击绘制建筑；`F` 绘制禁飞多边形并用 `Enter` 完成。
- `D` 后点击起降点放置无人机；`[` / `]` 选择正在编辑任务的无人机。
- `T` 后依次点击任务起点和终点。编辑器要求同一无人机的任务首尾相接，避免生成无效任务链。
- `A/Z` 调最大并发任务数；原有方向键、`PageUp/PageDown` 和 `Home/End` 仍可用于粗调新任务默认值。
- `+/-` 调建筑高度；`Backspace` 撤销当前模式最后一个元素；`S` 保存。

继续编辑已经保存的场景：

```powershell
.\.venv\Scripts\dronesim-edit.exe --scenario artifacts\maps\manual-map.scenario.json --output artifacts\maps\edited-map.json
```

## Headless / GPU 批量运行

```powershell
.\.venv\Scripts\dronesim-headless.exe --device cuda:0 --envs 64 --drones 16 --steps 1000
```

安装后也可单独检查地图张量和 CUDA 路径：

```powershell
.\.venv\Scripts\python.exe examples\check_acceleration.py
```

脚本自动优先选择 `cuda`，输出 PyTorch 版本、设备、观测形状和所有张量是否位于同一设备。

## Large 训练与恢复

先运行一次完整的“采样 + GAE + PPO 更新”基准，确认 CUDA 路径、显存和数值都正常：

```powershell
.\.venv\Scripts\dronesim-benchmark-training.exe --device cuda --stage 6 --num-envs 64 --rollout-steps 128 --epochs 4
```

开始默认 400M 环境步训练：

```powershell
.\.venv\Scripts\dronesim-train.exe --size large --device cuda:0
```

断点默认每 5M steps 写入 `artifacts/training/large/checkpoints/`。恢复时使用：

```powershell
.\.venv\Scripts\dronesim-train.exe --size large --resume artifacts\training\large\checkpoints\step-5000000.pt
```

查看曲线：

```powershell
.\.venv\Scripts\tensorboard.exe --logdir artifacts\training\large\tensorboard
```

`metrics.jsonl` 同时记录 throughput、policy/value loss、entropy、KL、梯度范数、成功率、
碰撞率、超时率、越界率、逾期率、episode return 和动作标准差。C0 示范期记录
`phase=teacher` 和 `teacher_loss`；通过学生验收后先进入 `phase=critic_warmup`，再进入
`phase=ppo`。快速冒烟测试可追加 `--total-steps 65536 --max-updates 2`；这只验证程序，
不能产生可用策略，也不会完整跑完默认 C0 教师阶段。

### 训练终端输出说明

训练启动时会先输出一次运行配置，例如：

```text
model_parameters=22,652,896 device=cuda:0 num_envs=64 rollout=512 batch_steps=32768 minibatch=256 amp=True amp_dtype=bfloat16
```

| 字段 | 意义 |
|---|---|
| `model_parameters` | 模型可训练参数总量 |
| `device` | 模型、环境和 rollout 张量所在设备 |
| `num_envs` | 同时并行的独立环境数量 |
| `rollout` | 每个环境在一次 PPO 更新前采集的步数 |
| `batch_steps` | 每次更新新增的环境步，等于 `num_envs × rollout` |
| `minibatch` | PPO 反向传播使用的小批量大小；可根据显存自动下调 |
| `amp` | 是否启用 CUDA 混合精度 |
| `amp_dtype` | 混合精度类型；当前默认 `bfloat16` |

之后每次参数更新输出一行实时状态。C0 示范期显示
`phase=teacher`、`teacher_steps`、`imitation_loss`、`mixed_success`、`mixed_collision`
和 `teacher_probability`。它们描述老师/学生混合执行的训练轨迹；学生自身的成绩见
`student_evaluated` 的四项独立完整回合评测。撤去老师并完成 critic 预热后显示 PPO 指标：

```text
steps=3,276,800/400,000,000 update=100 stage=C0_wait_liftoff phase=ppo stage_steps=3,276,800 sps=900 loss_pi=-0.012 loss_v=0.431 entropy=-4.170 kl=0.0062 clip=0.083 grad=0.492 lr=1.19e-04 success=0.812 collision=0.031 lateness=4.7s timeout=0.125 boundary=0.010 overdue=0.100 return=75.0 post_kl=0.0090 qual=0/1,000,000
```

| 字段 | 意义与判断方法 |
|---|---|
| `steps` | 已训练环境步/全局总步数预算；是所有并行环境的累计值 |
| `update` | 已完成的 PPO 更新次数 |
| `stage` | 当前课程名称 |
| `stage_steps` | 进入当前课程后累计的环境步，不是该课程的固定预算 |
| `sps` | rollout 采样加 PPO 更新的综合环境步/秒；越高表示训练吞吐越高 |
| `loss_pi` | PPO 策略损失；正负号本身不代表策略好坏，需结合成功率和 KL 判断 |
| `loss_v` | critic 对回报预测的价值损失；突然持续增大通常表示回报尺度或训练不稳定 |
| `entropy` | 未约束高斯动作的微分熵；低噪声时可以为负，应结合三个动作 std 判断探索量 |
| `kl` | 更新前后策略的近似 KL；超过 `target_kl=0.025` 时会提前结束本轮 PPO epoch |
| `clip` | 被 PPO clip 限制的样本比例；长期过高通常说明单次策略更新过大 |
| `grad` | 梯度裁剪前的总范数；训练实际使用 `max_grad_norm=0.5` 限幅 |
| `lr` | 当前学习率；默认从 `1.2e-4` 线性衰减到 `1.2e-5` |
| `success` | 最近最多 200 个已结束 episode 的平均任务完成率，也是课程晋级指标 |
| `collision` | 最近最多 200 个 episode 中发生过碰撞的比例 |
| `lateness` | 已送达任务的平均累计迟到秒数；未送达也可能为 0，必须同时检查 overdue 和 timeout |
| `timeout` / `boundary` / `overdue` | 超时、越界的 episode 比例，以及平均任务逾期比例 |
| `return` / `post_kl` | episode 未折扣回报，以及本次所有更新结束后的整批近似 KL |
| `qual` | 晋级指标连续达标的环境步/本级要求保持的环境步；跌破阈值立即回到 0 |

其他事件输出：`checkpoint_saved` 表示已写入断点；`refreshed_maps` 表示按当前课程重新随机生成
整批地图；`advanced_to_stage` 会同时给出原课程、晋级原因、成功率、阈值和连续达标步数。
终端只显示最常用字段，完整数值仍保存在 `metrics.jsonl` 和 TensorBoard 中。

训练后用一组独立 seed 做确定性验收（不从策略分布采样）：

```powershell
.\.venv\Scripts\dronesim-evaluate.exe artifacts\training\large\checkpoints\final.pt --stage 10 --episodes 128 --num-envs 16 --device cuda:0
```

评估输出平均 return、任务成功率、发生过碰撞的 episode 比例和平均迟到秒数；省略 `--stage`
时使用断点保存的课程级别。追加 `--stochastic` 评估实际采样动作；输出还包括超时、越界、
高度违规和任务逾期比例。程序会等每批所有场景结束后再换下一批独立 seed，避免短回合失败
被重复采样而挤掉耗时较长的成功回合。

### 旧权重与迁移

- 需要继续旧 20M 训练或复现旧评测，使用 `--config configs/train_20m.yaml`。
- 原研究配置与 Small 的网络兼容。需要沿用原训练目录时，使用 `--config configs/train_research.yaml`。
- 使用 `--resume` 时保持相同的网络、课程和优化器设置。旧 20M 网络缺少新增模块，不能直接恢复为 Large。
- 若已有 22 维输入的旧 20M 权重，可用以下命令将兼容的策略头与共享骨干导入 Large。新注意力模块保持初始值，价值头、探索噪声、优化器、课程计数与教师考核重新开始。此方式不适用于 Small 和 Large 之间的迁移。

```bash
dronesim-train --size large --warm-start artifacts/training/cloud-brain-20m-v2/checkpoints/teacher-final.pt
```

`checkpoints/best-student.pt` 按训练和保留场景中确定性与采样四项成功率的最低值择优保存。正式评测还需使用独立场景。

在编辑器场景上进行数值评测和可视化评测：

```powershell
.\.venv\Scripts\dronesim-evaluate.exe artifacts\training\large\checkpoints\final.pt --scenario artifacts\maps\manual-map.scenario.json --episodes 1 --num-envs 1 --device cuda:0
.\.venv\Scripts\dronesim-policy-view.exe artifacts\training\large\checkpoints\final.pt artifacts\maps\manual-map.scenario.json --device cuda:0
```

第二条命令会打开训练策略控制下的地图窗口，可暂停、单步、倍速、点选无人机并录制轨迹。

### 地图网格与输入结构

每个并行环境的静态地图只在创建或换图时栅格化一次，缓存为 `[B, 4, 64, 64]` 的
`float32` 张量。64×64 是归一化空间网格，所以地图从 120m 增长到 1200m 时输入尺寸不变，
单格实际边长随地图尺寸从约 1.875m 增加到 18.75m。

| 通道 | 含义 | 数值 |
|---|---|---|
| 0 | 建筑占据 | 建筑内 1，否则 0 |
| 1 | 建筑高度 | `height / 100m` 后裁剪至 `[0,1]` |
| 2 | 起降点 | 以起降点为中心、σ=1.5 格的高斯热图 |
| 3 | 禁飞区 | 多边形内部 1，否则 0 |

动态机队输入为 `[B, N, 22]`。以下是每一维的固定顺序；任务尚未生成时，任务相关的
14–20 维全部置零，不会向模型提前泄露未来任务。

| 索引 | 观测量 | 归一化/范围 |
|---:|---|---|
| 0 | 位置 x | `(x-x_min)/map_width`，通常 `[0,1]` |
| 1 | 位置 y | `(y-y_min)/map_height`，通常 `[0,1]` |
| 2 | 高度 z | `z/100m` |
| 3 | 速度 vx | `vx/20m/s` |
| 4 | 速度 vy | `vy/20m/s` |
| 5 | 垂直速度 vz | `vz/5m/s` |
| 6 | 航向 cos | `cos(yaw)`，`[-1,1]` |
| 7 | 航向 sin | `sin(yaw)`，`[-1,1]` |
| 8 | 水平速度幅值 | `sqrt(vx²+vy²)/20m/s` |
| 9 | ground phase | one-hot |
| 10 | takeoff phase | one-hot |
| 11 | cruise phase | one-hot |
| 12 | landing phase | one-hot |
| 13 | 剩余能量 | `energy/100` |
| 14 | 目标相对 dx | `dx/map_width` |
| 15 | 目标相对 dy | `dy/map_height` |
| 16 | 目标相对 dz | `dz/100m` |
| 17 | 目标水平距离 | `distance/map_diagonal` |
| 18 | 当前任务载荷 | `payload/5kg`，裁剪至 `[0,2]` |
| 19 | 当前任务优先级 | `priority/9`，裁剪至 `[0,1]` |
| 20 | 有符号截止余量 | `(deadline-current_time)/episode_duration`，`[-1,1]`；负数表示逾期 |
| 21 | 高度上限余量 | `(100m-z)/100m` |

此外，`map_feat [B,4,64,64]` 提供上表之前的全局地图，`drone_mask [B,N]` 标记真实无人机与
padding。模型因此能同时观察地图、全部机队状态、任务目标、载荷、优先级和截止状态，并处理
1–64 架的可变机队。

### 网络结构与参数量

网络是 centralized actor-critic：所有无人机共享策略参数，地图 token 作为全局 critic token。
Transformer 没有加入无人机编号位置编码，因此交换无人机排列会等价地交换动作输出，避免策略
记住“第几号飞机”。

| 模块 | Small 参数量 | Large 参数量 |
|---|---:|---:|
| 地图 CNN、网格投影及二维位置编码 | 994,752 | 1,094,592 |
| 地图交叉注意力与查询归一化 | 66,304 | 1,051,648 |
| 机间关系注意力 | 66,516 | 1,051,928 |
| 单机编码器 | 19,456 | 274,432 |
| 类型嵌入 | 256 | 1,024 |
| 机队 Transformer | 594,816 | 18,914,304 |
| 输出归一化 | 256 | 1,024 |
| 策略头 | 16,899 | 132,099 |
| 长短期价值头 | 16,770 | 131,842 |
| 可学习的 `log_std` | 3 | 3 |
| **合计** | **1,776,028** | **22,652,896** |

两者均用带二维位置编码的 8×8 地图网格。每架机单独查询地图，并根据相对位置、相对速度、
剩余时限差和归一化距离聚合机间信息。全局地图表示与机队共同进入 Transformer。
长期价值用于 PPO 优势估计，短期输出辅助预测未来 50 步内的回报。

策略先输出三维高斯分布的未约束动作，再经 `tanh` 映射为目标航向 `[-π,π]`、目标水平速度
`[0,20] m/s`、目标垂直速度 `[-5,5] m/s`。这些是连续目标而非瞬时状态；环境继续施加
1.5 rad/s 转弯、5 m/s² 水平加速度和 3 m/s² 垂直加速度限制。起飞等待、斜向起飞、
巡航变高和任意轨迹降落都由同一动作空间学习，没有硬切换的起降/巡航控制器。

PPO 对每架有效无人机计算裁剪概率比，再用同一个集中式 GAE advantage 训练共享策略；这样在
机队规模从 1 增至 64 时不会因把 64 架飞机的 log-prob 相加而造成概率比指数爆炸。value 是
每个环境一个集中式标量。默认 `rollout=512`、64 env（每次更新 32,768 环境步）、4 epochs、
`γ=0.9995`、`λ=0.997`、clip/value-clip=0.2、entropy=0.001、max-grad-norm=0.5、target-KL=0.025。
学习率从 `1.2e-4` 线性降至 `1.2e-5`，训练 reward 统一乘 `0.01` 以改善 critic 数值尺度。
动作 raw 高斯的初始 std 为 `[0.06, 0.06, 0.06]`，上限分别为 `[0.15, 0.12, 0.10]`。
每一级自主训练最初 1M 环境步的学习率倍率从 0.25 渐增到 1；有教师的级别还保留从 0.5
渐减到 0 的模仿约束，标签来自当前学生实际访问的状态。KL 超阈值时停止后续梯度更新，
`post_update_kl` 额外测量整批更新后的偏移；它仍是监控值，不是逐步 KL 硬约束。

### 奖励函数

环境在每个决策步对一个并行场景给出一个集中式奖励：

```text
w_priority = 1 + 0.25 * max(priority - 1, 0)

navigation_cost = 水平目标距离 + 0.5 * abs(高度 - 目标高度剖面)
目标高度剖面 = 目标起降点高度 + min(水平目标距离 * 0.25, 30m)

r_raw = 0.1 * Σ(w_priority * 本步 navigation_cost 减少量)
      + 100 * Σ(w_priority * 本步完成任务)
      + 0.05 * Σ(首次进入的新探索网格)
      - 1000 * I(发生碰撞)
      - 300 * I(高度违规)
      - 300 * I(越界)
      - 0.1 * dt
      - 0.02 * Σ(本步能耗)
      - 0.05 * Σ(w_priority * 当前任务逾期秒数) * dt
      - 1.0 * Σ(w_priority * 本步送达任务的最终迟到秒数)
      - 0.02 * Σ(clamp(连续无新任务进展秒数 - 2, 0, 10)) * dt
      - 100 * 剩余未完成任务数 * I(本回合失败终止)
r_train = 0.01 * r_raw
```

`dt=0.1s`。进度项鼓励接近当前运输目标，完成奖励防止只靠 shaping 徘徊；碰撞是大额终止
惩罚。逾期有两层代价：超过 deadline 后每一步按当前逾期量积分，最终送达再按总迟到秒数
扣分，所以晚 30 秒一定比晚 10 秒更差。任务在 `generation_time` 前不可执行，云脑还必须学习
任务出现后的调度、起飞时机和多机协调。奖励默认值由 `src/dronesim/sim/config.py` 中的
`RewardConfig` 提供；`configs/default.yaml` 是对应配置示例，不会被训练器自动加载。
训练折扣、探索和 reward_scale 在 `configs/train_large.yaml` 配置。

探索网格是每架无人机独立的 16×16 粗网格，同一格每回合只奖励一次，因此来回抖动不能刷分。
任务生成后，只有 navigation_cost 比本任务历史最佳值进一步降低至少 0.02m，才重置停滞计时；
小幅连续进展会累计到门槛。正常起飞、接近目标和降落都能降低该代价，原地反复上下摆动不能
反复刷新历史最佳值。惩罚在 2 秒宽限后增长，最多按 10 秒超额时间计费；下一任务会重置
进展基准。任务尚未生成时不施加停滞惩罚。任务生成后留在起降点等待
（无论是策略主动选择还是容量受限）也不计停滞；时间、逾期和未完成任务的代价不变，空中停滞照常计费。超时、碰撞、越界、高度违规等失败终止统一增加
未完成任务代价，已结束环境重复 step 不再计费。奖励设计仍需配合独立评测验证收敛。

优先级 1 的权重为 1.0，优先级 2 为 1.25，优先级 3 为 1.5；高优先级任务更值得尽快推进和
完成，同时高优先级任务逾期也会受到更大的惩罚。该权重通过 `priority_weight` 配置。

载荷不仅是观测量，也进入动力学。设 `load_ratio=payload/5kg`，则水平/垂直速度上限和加速度
上限乘 `max(0.35, 1/(1+load_ratio))`，能耗乘 `(1+load_ratio)`。因此默认 5kg 载荷的速度和
加速度能力约为无载荷的 50%，相同轨迹的基础能耗权重约为 2 倍；模型可以根据第 18 维观测
提前调整起飞、制动和截止时间策略。

### Large 课程设置

C2 起，两种规模都按任务链抽取 0.5–1.0 的时限系数，缩放任务生成到截止之间的时长。
下表中各段的时限为缩放前的基准。Small 的 C0 自主热身为 1M 步、连续达标要求为 500k 步，
其余条件见 [Small 配置](configs/train_small.yaml)。

课程故意拆成 11 个小台阶，并在**每次自主 PPO 更新后实时考核**；默认 64 env × 512 rollout，
即约每 32,768 环境步检查一次。先经过 `min_env_steps` 热身，再至少收集
`min(50, num_envs)` 个已结束 episode。最近最多 200 个 episode 的平均任务完成率达到阈值时，
开始累计 `promotion_hold_steps`；只要任何一次检查跌破阈值，连续计数立即清零。只有连续达标
步数满足要求才晋级并换成下一级随机地图，因此偶然一次高成功率不会误触发晋级。

C0 的 `teacher_env_steps=1,000,000` 是最低示范预算。老师执行概率在此期间从 1 渐降到 0.2，
其余动作由学生采样；每一个访问状态都查询 `RuleBasedController` 提供纠正标签，进行行为
克隆。地图每 65,536 环境步刷新，扩展示范覆盖。混合轨迹仅用于监督动作和拟合 critic head，
不会进入 PPO 概率比损失；critic 训练会 detach 共享表征，避免破坏策略。

达到最低预算后，每约 100k 步在当前训练场景和独立保留场景上各测试确定性、采样两种学生
策略（每组最多 64 个完整 episode）。四项成功率均达到本级阈值才保存 `teacher-final.pt`
并撤去教师；未达标就继续示范与纠正，直到通过验收或耗尽全局预算。评估不修改训练环境或
训练随机数状态。撤去教师后，先用 8 个学生 rollout 单独预热 critic head，再开始 PPO。
自主阶段动作全部由学生执行，过渡期仍有渐退的教师监督损失。每约 250k 步再做一次独立
学生评测并择优保存 checkpoint。C0 的 5M 热身步按实际自主采样步数计算，教师或混合执行
成功率不会帮助晋级；随后仍须连续 1M 步达到 97% 成功率才进入 C1。

默认配置的 `max_env_steps` 全部为 0，表示**不按固定课程预算强制晋级**。某一级学不会时会继续
留在该级，直到达到质量门槛或耗尽全局 400M steps。若实验需要防卡死，可为某一级设置正数
`max_env_steps`，它才会成为可选安全上限，只计撤除教师后的自主训练步数；该上限不是默认晋级路径。连续达标计数会写入 checkpoint，
断点恢复后不会丢失。

| 级别 | 地图/无人机 | 建筑/禁飞区 | 任务流 | deadline/段 | 成功阈值 | 热身 steps | 连续达标 steps |
|---|---|---|---|---:|---:|---:|---:|
| C0 | 120m / 1 | 0 / 0 | 1 个；至少 1M 示范、学生达标后自主起降 | 120s | 97% | 自主 5M | 1M |
| C1 | 180m / 1 | 3 / 0 | 2 个；开阔单机 | 180s | 96% | 8M | 1M |
| C2 | 250m / 2 | 8 / 0 | 每机 2 个 | 220s | 94% | 10M | 1.5M |
| C3 | 350m / 4 | 15 / 0 | 每机 2 个 | 260s | 92% | 15M | 1.5M |
| C4 | 450m / 6 | 25 / 1 | 每机 2 个 | 320s | 90% | 18M | 2M |
| C5 | 600m / 10 | 35 / 1 | fixed，0.20 task/s | 380s | 88% | 22M | 2M |
| C6 | 750m / 16 | 50 / 2 | fixed，0.15 task/s | 440s | 86% | 26M | 2.5M |
| C7 | 900m / 24 | 65 / 3 | Poisson，0.12 task/s | 500s | 84% | 30M | 3M |
| C8 | 1000m / 32 | 80 / 4 | Poisson，0.10 task/s | 560s | 82% | 35M | 3M |
| C9 | 1100m / 48 | 90 / 5 | Poisson，0.08 task/s | 620s | 80% | 40M | 4M |
| C10 | 1200m / 64 | 100 / 6 | Poisson，0.07 task/s | 700s | 78% | 50M | 最终级，不再晋级 |

训练地图会严格按照当前课程条件随机生成，而不是固定使用一张地图。每批 64 个并行环境使用
不同 seed，随机生成该级规定的地图尺寸、建筑/禁飞区/起降点数量、建筑尺寸与高度、禁飞区尺寸、
任务目的地、载荷、优先级和任务生成时间；同一个总 seed 又可完整复现。

默认每训练 2M 环境步就替换整批地图，seed 批次偏移 10,000,000；课程晋级时也会立即按新级别
生成新地图。因此一个长课程不会在最初 64 张地图上反复训练。间隔由
`map_refresh_interval_steps` 配置。后五级还逐步增加 active task 上限、episode 时长和每机任务数。
所有课程字段均可直接在 `configs/train_large.yaml` 修改；若研究重点是最终 64 机调度，可复制配置、
缩短 C0–C5 的 `min_env_steps` 或 `promotion_hold_steps`。由于观测现已从 20 维升级为 22 维，
不要加载旧 20 维模型断点。

### 旧版模型的显存与时间参考

下列历史数据来自单地图 token 的旧 20M 模型，尚未实测 Small 或 Large 的 GPU 吞吐。
新预设的 minibatch 上限为 256。请用目标规模的 `dronesim-benchmark-training` 在实际 GPU 上重新测量。

2026-08-15 在本项目环境（PyTorch 2.11.0+cu128、BF16、4 PPO epochs）对用户的 RTX 5060
Laptop 8GB 实测：C2/2 机约 **1,437 steps/s**，C6/16 机约 **1,027 steps/s**，C10/64 机
约 **395 steps/s**。每组均为 64 env、128 rollout 的完整 PPO 更新，而不是只测模型 forward。

下表估算完整 400M steps，假定不开 Viewer、GPU 持续满功耗、散热稳定，并根据显存适当调整
env/minibatch。课程停留长度和笔记本 TGP 会造成很大差异，因此应把区间用于排期而非性能承诺。

| GPU | 显存 | 建议 env / minibatch | 预计 400M 用时 |
|---|---:|---:|---:|
| RTX 3060 | 12GB | 48–64 / 384 | 12–18 天 |
| RTX 3070 | 8GB | 48–64 / 256 | 9–14 天 |
| RTX 3080 | 10/12GB | 64 / 384 | 6.5–10 天 |
| RTX 3090 | 24GB | 96 / 768 | 5–8 天 |
| RTX 4060 | 8GB | 48–64 / 256 | 10–15 天 |
| RTX 4070 | 12GB | 64 / 384 | 6–9 天 |
| RTX 4080 / SUPER | 16GB | 96 / 512 | 3.5–5.5 天 |
| RTX 4090 | 24GB | 128 / 768 | 2.2–3.5 天 |
| **RTX 5060 Laptop（本机）** | **8GB** | **64 / 256** | **7–11 天** |
| RTX 5060 Desktop | 8GB | 64 / 256 | 6.5–10 天 |
| RTX 5070 | 12GB | 64–96 / 384 | 4.5–7 天 |
| RTX 5080 | 16GB | 96–128 / 512 | 2.8–4.5 天 |
| RTX 5090 | 32GB | 128–192 / 1024 | 1.6–2.8 天 |

历史配置按显存自动选择 minibatch：`<10GB→256`、`<16GB→384`、`<22GB→512`、
`<30GB→768`、其余 1024；`num_envs` 可用 `--num-envs` 覆盖。先在目标机器运行同一 stage 6
基准，再用 `预计秒数 ≈ 400,000,000 / 加权平均 steps/s` 修正表格。50 系桌面卡显存与核心规格
参考 [NVIDIA GeForce 对比页](https://www.nvidia.com/en-us/geforce/graphics-cards/compare/?section=compare-specs)，
40 系参考 [NVIDIA RTX 40 系规格](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/)，
本机 Laptop GPU 的 8GB 显存和 45–100W 功耗范围参考
[NVIDIA RTX 50 Laptop 规格](https://www.nvidia.com/en-eu/geforce/laptops/50-series/)。

这些吞吐对应约 39–144 倍的“所有并行环境累计模拟时间/墙钟时间”；它不表示单架无人机的
物理运动被改写，也不保证 400M steps 就一定收敛。应以成功率、碰撞率、迟到时间和独立 seed
评估为最终验收标准。

## Python API

```python
from dronesim.maps import RandomMapConfig, generate_random_map, save_map
from dronesim.maps.tensors import MapTensorBatch

maps = [generate_random_map(RandomMapConfig(), seed=i) for i in range(32)]
batch = MapTensorBatch.from_maps(maps, device="cuda")
map_observation = batch.rasterize()  # [32, 4, 64, 64]，留在 CUDA
save_map(maps[0], "artifacts/maps/example.json")
```

完整仿真：

```python
from dronesim.maps import RandomMapConfig, generate_random_map
from dronesim.sim import RuleBasedController, TensorDroneEnv, generate_scenario

map_data = generate_random_map(RandomMapConfig(), seed=42)
scenario = generate_scenario(map_data, num_drones=8, tasks_per_drone=2, seed=42)
env = TensorDroneEnv([scenario], device="cuda:0")
controller = RuleBasedController()

observation, info = env.reset(42)
observation, reward, done, info = env.step(controller.act(env))
```

### 连续起降与飞行控制

`phase` 只是供观察和 Viewer 显示的语义标签，不会覆盖动作。云脑在所有飞行阶段始终使用
同一组 `(目标航向, 目标水平速度, 目标爬升率)`：

- 地面时保持 `v_z <= 0` 即继续等待，由云脑决定起飞时刻。
- 地面时给出 `v_z > 0.05` 即离地，同时可以给出水平速度，实现斜向/水平加速起飞。
- 飞行中可随时改变高度、速度和方向；landing 标签下也可重新爬升或离开起降点。
- 在目标起降点半径内下降到接地容差并保持非正垂直速度，才完成任务。

转弯、水平加速度和垂直加速度仍分别受 `yaw_rate_max`、
`horizontal_acceleration_max`、`vertical_acceleration_max` 限制。

### 任务时间与逾期代价

每个 `TransportTask` 都有绝对仿真时间字段 `generation_time` 和 `deadline`。任务在生成前
不会进入云脑的可执行集合；超过截止时间后，环境每步按“当前逾期秒数 × dt”扣分，送达
时再按总逾期秒数追加扣分，因此越晚送达惩罚越大。旧 JSON 中的 `release_time` 在读取时
仍会兼容映射到 `generation_time`。

手动建图：

```python
from dronesim.maps import ManualMapBuilder, MapBounds

map_data = (
    ManualMapBuilder(MapBounds(0, 0, 1000, 1000), name="manual-city")
    .add_building(100, 200, 160, 260, height=45)
    .add_pad(0, 50, 50)
    .add_pad(1, 900, 900)
    .add_no_fly_zone([(400, 400), (500, 400), (500, 500), (400, 500)])
    .build()
)
```

## RL 接口约定

`TensorDroneEnv` 已实现 `dronesim.rl.api.RLVectorEnv` 契约：

```text
reset(seeds) -> ({map_feat, drones, drone_mask}, info)
step(actions) -> (observation, reward, done, info)
actions.shape == [num_envs, max_drones, 3]
```

机队数量变化使用 `drone_mask` 表示，避免每次重建 GPU 张量和策略网络。静态地图只在
初始化/换图时栅格化并缓存，`step()` 只推进动态状态。环境奖励已包含进度、完成、碰撞、
约束、能耗和递增逾期代价，并已由上面的 PPO 训练器使用。

## 轨迹录制、单策略回放与双策略同步回放

启动 Viewer 时传入 `--record`，退出时会保存真实 JSON 轨迹：

```bash
python examples/run_viewer.py --record artifacts/recordings/demo.json
dronesim-replay artifacts/recordings/demo.json --speed 4
```

基于同场景两份真实 JSON 轨迹做双策略同步对比回放（或无头导出关键帧 PNG）：

```bash
dronesim-compare-replay recording_a.json recording_b.json --label-a rule --label-b planner
dronesim-compare-replay recording_a.json recording_b.json --save-png artifacts/compare.png
```

在隔离的 `test` 划分上对比规则基线、时空避碰规划基线、固定起飞对照与已训练断点，并保存场景 SHA-256 哈希和带显式分母的完整指标：

```bash
python examples/run_comparison.py --stage 3 --split test --episodes 16 --include-fixed-launch-control --output artifacts/comparison_c3.json
```

> 注：本仓库未内置已收敛的 20M/400M 完整训练权重；多种子对比与消融结果需使用 `configs/ablation_*.yaml` 完成正式训练后报告。

## 测试

```bash
python -m pytest -q
ruff check .
```

测试覆盖地图/任务 JSON、确定性生成、可达性、连续碰撞检测（CCD）、公平容量仲裁与等待计时、连续安全风险代价、真实终止与外部截断 bootstrap、逐机信用分配、原始几何局部观测、无梯度 CNN 缓存、扰动鲁棒性、动作空间数学性质、时空规划基线、双策略同步回放及 CPU/CUDA 训练路径。

## 目录

```text
src/dronesim/maps/       地图模型、生成、存取、可达性、张量化与原始几何局部采样
src/dronesim/sim/        场景、任务、运动学、连续碰撞、风险代价、规则基线与时空规划器
src/dronesim/viewer/     实时 Viewer、编辑器、轨迹录制、单策略与双策略同步回放
src/dronesim/rl/         RL 环境协议、动作校验、观测构建
src/dronesim/training/   Transformer 模型、GAE、PPO/PPO-Lag、课程、行为实验与评测套件
configs/                 默认配置、Small/Large 预设及等预算消融配置（ablation_*.yaml）
examples/                Viewer、编辑器、Headless、多策略对比、训练与回放入口
tests/                   仿真、CCD、容量仲裁、安全代价、截断、逐机信用、Phase 2/3 测试
```
