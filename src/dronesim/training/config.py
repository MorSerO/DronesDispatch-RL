"""Configuration schema for the 20M-parameter Transformer PPO trainer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True, slots=True)
class ModelConfig:
    map_channels: int = 4
    drone_state_size: int = 22
    d_model: int = 512
    num_layers: int = 6
    num_heads: int = 8
    dim_feedforward: int = 2048
    head_hidden_size: int = 256
    dropout: float = 0.0
    horizontal_speed_max: float = 20.0
    vertical_speed_max: float = 5.0

    def __post_init__(self) -> None:
        if self.d_model % self.num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        if (
            min(
                self.map_channels,
                self.drone_state_size,
                self.d_model,
                self.num_layers,
                self.num_heads,
                self.dim_feedforward,
            )
            <= 0
        ):
            raise ValueError("model dimensions must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


@dataclass(frozen=True, slots=True)
class PPOConfig:
    total_env_steps: int = 400_000_000
    rollout_steps: int = 256
    learning_rate: float = 1.2e-4
    final_learning_rate: float = 1.2e-5
    gamma: float = 0.995
    gae_lambda: float = 0.95
    reward_scale: float = 0.01
    update_epochs: int = 4
    minibatch_size: int = 512
    auto_minibatch: bool = True
    clip_coefficient: float = 0.2
    value_clip_coefficient: float = 0.2
    value_loss_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float = 0.025
    normalize_advantages: bool = True
    anneal_learning_rate: bool = True
    mixed_precision: bool = True
    amp_dtype: str = "bfloat16"
    checkpoint_interval_steps: int = 5_000_000
    log_interval_updates: int = 1

    def __post_init__(self) -> None:
        if (
            min(
                self.total_env_steps,
                self.rollout_steps,
                self.update_epochs,
                self.minibatch_size,
            )
            <= 0
        ):
            raise ValueError("PPO sizes must be positive")
        if not 0.0 < self.gamma <= 1.0 or not 0.0 < self.gae_lambda <= 1.0:
            raise ValueError("gamma and gae_lambda must be in (0, 1]")
        if self.reward_scale <= 0:
            raise ValueError("reward_scale must be positive")
        if self.amp_dtype not in ("float16", "bfloat16"):
            raise ValueError("amp_dtype must be float16 or bfloat16")


@dataclass(frozen=True, slots=True)
class CurriculumStage:
    name: str
    map_size: float
    drones: int
    pads: int
    buildings: int
    no_fly_zones: int
    tasks_per_drone: int
    task_stream_mode: str = "all_at_once"
    task_rate: float = 0.1
    max_active_tasks: int = 20
    deadline_per_leg: float = 600.0
    episode_seconds: float = 900.0
    success_threshold: float = 0.9
    min_env_steps: int = 5_000_000
    promotion_hold_steps: int = 2_000_000
    max_env_steps: int = 0
    teacher_env_steps: int = 0
    teacher_update_epochs: int = 1

    def __post_init__(self) -> None:
        if (
            min(
                self.map_size,
                self.drones,
                self.pads,
                self.tasks_per_drone,
                self.max_active_tasks,
                self.deadline_per_leg,
                self.episode_seconds,
            )
            <= 0
        ):
            raise ValueError(f"invalid curriculum stage {self.name}")
        if (
            self.buildings < 0
            or self.no_fly_zones < 0
            or self.min_env_steps < 0
            or self.promotion_hold_steps <= 0
            or self.max_env_steps < 0
            or self.teacher_env_steps < 0
            or self.teacher_update_epochs <= 0
        ):
            raise ValueError("invalid obstacle counts or curriculum step settings")
        if self.max_env_steps and self.max_env_steps <= self.min_env_steps:
            raise ValueError("max_env_steps must exceed min_env_steps or be 0 to disable it")
        if not 0.0 < self.success_threshold <= 1.0:
            raise ValueError("success_threshold must be in (0, 1]")


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    seed: int = 42
    device: str = "auto"
    num_envs: int = 64
    map_refresh_interval_steps: int = 2_000_000
    run_dir: str = "artifacts/training/cloud-brain-20m"
    model: ModelConfig = field(default_factory=ModelConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    curriculum: tuple[CurriculumStage, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.num_envs <= 0 or self.map_refresh_interval_steps <= 0:
            raise ValueError("num_envs and map_refresh_interval_steps must be positive")
        if not self.curriculum:
            raise ValueError("at least one curriculum stage is required")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_training_config(path: str | Path) -> TrainingConfig:
    with Path(path).open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError("training config root must be a mapping")
    stages = tuple(CurriculumStage(**stage) for stage in data.get("curriculum", ()))
    return TrainingConfig(
        seed=int(data.get("seed", 42)),
        device=str(data.get("device", "auto")),
        num_envs=int(data.get("num_envs", 64)),
        map_refresh_interval_steps=int(data.get("map_refresh_interval_steps", 2_000_000)),
        run_dir=str(data.get("run_dir", "artifacts/training/cloud-brain-20m")),
        model=ModelConfig(**data.get("model", {})),
        ppo=PPOConfig(**data.get("ppo", {})),
        curriculum=stages,
    )


def automatic_minibatch_size(configured: int, device_memory_bytes: int | None) -> int:
    if device_memory_bytes is None:
        return min(configured, 128)
    gib = device_memory_bytes / 1024**3
    if gib < 10:
        return min(configured, 256)
    if gib < 16:
        return min(configured, 384)
    if gib < 22:
        return min(configured, 512)
    if gib < 30:
        return min(configured, 768)
    return configured
