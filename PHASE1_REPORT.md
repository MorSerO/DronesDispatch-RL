# 第一阶段交付与验收报告

本报告对应 `PROJECT_DOC.md` 的 M1.1–M1.9。当前边界停在强化学习算法之前：环境接口和
奖励/观测已可用于 rollout，但 Transformer、PPO、GAE、训练器和模型权重均未实现。

| 里程碑 | 状态 | 主要实现 |
|---|---|---|
| M1.1 地图系统 | 完成 | 随机/街区生成、手动构建、JSON、可达性与校验 |
| M1.2 无人机与运动学 | 完成 | L0 质点、L1 加速度/偏航限幅、云脑连续控制起降、能耗 |
| M1.3 碰撞与约束 | 完成 | 机-机、机-楼、地面、边界、高度、禁飞区和安全间隔 |
| M1.4 任务系统 | 完成 | 随机/固定/泊松生成、任务链、生成/截止时间、递增逾期惩罚 |
| M1.5 最简 2D Viewer | 完成 | 高度色带、航向、轨迹、目标线、KPI、点选、暂停/倍速 |
| M1.6 简易 2D 编辑器 | 完成 | 建筑、起降点、禁飞区、任务的点击编辑与 JSON 保存 |
| M1.7 加速与并行 | 完成 | Headless、frameskip/倍速、批量环境 `[B,N,...]` |
| M1.8 GPU 张量化 | 完成 | 地图、状态、任务、碰撞、观测和 step 全部支持 CUDA |
| M1.9 规则式基线 | 完成 | 直飞、升降剖面、障碍前视和局部机间避让 |

## 验收环境

- Windows，Python 3.14.7。
- PyTorch 2.11.0+cu128，CUDA 12.8。
- NVIDIA GeForce RTX 5060 Laptop GPU，8 GB。

## 自动验收

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\python.exe -m compileall -q src tests examples
```

覆盖内容包括：确定性地图、JSON 往返、可达性、地图张量、动作/观测契约、任务生成和
并发限制、可控等待/斜向起飞、连续飞行控制、递增逾期惩罚、任务闭环、建筑碰撞、CUDA step、RGB 渲染、
编辑器保存、轨迹录制和场景往返。

## CUDA 批量实测

命令：

```powershell
.\.venv\Scripts\dronesim-headless.exe --device cuda:0 --envs 64 --drones 16 --steps 300 --buildings 20
```

连续起降控制改版后的本机验收结果为约 8,262 environment-steps/s。规则式基线只用于验证环境闭环，
不是最终策略；复杂随机地图上的碰撞正是第二阶段强化学习需要优化的目标。

## 应用入口

```powershell
.\.venv\Scripts\dronesim-view.exe
.\.venv\Scripts\dronesim-edit.exe
.\.venv\Scripts\dronesim-headless.exe
.\.venv\Scripts\dronesim-replay.exe <recording.json>
```
