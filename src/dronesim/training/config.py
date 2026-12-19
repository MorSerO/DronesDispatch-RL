"""Configuration for the Transformer PPO trainer and coordination experiments."""

from __future__ import annotations

import json
from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from dronesim.sim.config import PerturbationConfig, RewardConfig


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
    initial_action_std: tuple[float, float, float] = (0.06, 0.06, 0.06)
    maximum_action_std: tuple[float, float, float] = (0.15, 0.12, 0.10)

    map_token_grid: int = 1
    relation_attention: bool = False
    auxiliary_horizon: int = 0
    per_agent_critic: bool = False
    local_obs_grid_size: int = 0
    local_obs_radius_m: float = 50.0
    cache_map_features: bool = False
    cost_critic: bool = False
    independent_agents: bool = False

    def __post_init__(self) -> None:
        if type(self.map_token_grid) is not int or self.map_token_grid not in (1, 4, 8):
            raise ValueError("map_token_grid must be 1, 4 or 8")
        if self.relation_attention and self.drone_state_size != 22:
            raise ValueError("relation_attention requires the 22-feature drone schema")
        if not isinstance(self.relation_attention, bool):
            raise ValueError("relation_attention must be boolean")
        if not isinstance(self.per_agent_critic, bool):
            raise ValueError("per_agent_critic must be boolean")
        if not isinstance(self.cache_map_features, bool):
            raise ValueError("cache_map_features must be boolean")
        if not isinstance(self.cost_critic, bool):
            raise ValueError("cost_critic must be boolean")
        if not isinstance(self.independent_agents, bool):
            raise ValueError("independent_agents must be boolean")
        if self.independent_agents and self.relation_attention:
            raise ValueError("independent_agents cannot be combined with relation_attention=True")
        if type(self.local_obs_grid_size) is not int or self.local_obs_grid_size < 0:
            raise ValueError("local_obs_grid_size must be a nonnegative integer")
        if self.local_obs_radius_m <= 0.0:
            raise ValueError("local_obs_radius_m must be positive")
        if type(self.auxiliary_horizon) is not int or self.auxiliary_horizon < 0:
            raise ValueError("auxiliary_horizon must be a nonnegative step count")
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
        if len(self.initial_action_std) != 3 or len(self.maximum_action_std) != 3:
            raise ValueError("action standard deviations must have three dimensions")
        if any(
            not 0.0068 <= initial <= maximum <= 1.0
            for initial, maximum in zip(
                self.initial_action_std, self.maximum_action_std, strict=True
            )
        ):
            raise ValueError("action std must satisfy 0.0068 <= initial <= maximum <= 1")


@dataclass(frozen=True, slots=True)
class PPOConfig:
    total_env_steps: int = 400_000_000
    rollout_steps: int = 512
    learning_rate: float = 1.2e-4
    final_learning_rate: float = 1.2e-5
    gamma: float = 0.9995
    gae_lambda: float = 0.98
    reward_scale: float = 0.01
    update_epochs: int = 4
    minibatch_size: int = 512
    auto_minibatch: bool = True
    clip_coefficient: float = 0.2
    value_clip_coefficient: float = 0.2
    value_loss_coefficient: float = 0.5
    entropy_coefficient: float = 0.001
    critic_warmup_updates: int = 8
    critic_pretrain_epochs: int = 1
    transition_env_steps: int = 1_000_000
    transition_learning_rate_scale: float = 0.25
    transition_imitation_coefficient: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.025
    normalize_advantages: bool = True
    anneal_learning_rate: bool = True
    mixed_precision: bool = True
    amp_dtype: str = "bfloat16"
    checkpoint_interval_steps: int = 5_000_000
    log_interval_updates: int = 1
    auxiliary_coefficient: float = 0.1
    credit_assignment_mode: str = "team"
    team_advantage_weight: float = 0.5
    agent_advantage_weight: float = 0.5
    agent_value_loss_coefficient: float = 0.5
    cost_constraint_enabled: bool = False
    cost_limit: float = 0.1
    lagrange_multiplier_init: float = 0.1
    lagrange_learning_rate: float = 0.05
    lagrange_multiplier_max: float = 10.0
    cost_value_loss_coefficient: float = 0.5
    # KL-adaptive learning rate: after each PPO update, divide the learning-rate scale by
    # adaptive_lr_factor when post-update KL exceeds 2 * target_kl and multiply it when KL
    # falls below target_kl / 2. The scale multiplies the scheduled learning rate.
    adaptive_kl_learning_rate: bool = False
    adaptive_lr_factor: float = 1.5
    adaptive_lr_initial_scale: float = 1.0
    adaptive_lr_min_scale: float = 1e-3
    adaptive_lr_max_scale: float = 1.0
    # Fraction of the critic losses' gradient that reaches the shared actor backbone.
    # 1.0 keeps the original joint update; 0.0 trains only the critic heads on detached
    # features, so value fitting cannot move the policy.
    critic_backbone_gradient_scale: float = 1.0
    # Stop an update once a minibatch's KL exceeds this multiple of target_kl. 1.0 keeps the
    # original rule; a looser stop lets the whole-batch KL (adaptive rate) govern instead
    # of single noisy minibatches.
    kl_early_stop_multiplier: float = 1.0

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
        if self.adaptive_lr_factor <= 1.0:
            raise ValueError("adaptive_lr_factor must be greater than 1")
        if not (
            0.0 < self.adaptive_lr_min_scale
            <= self.adaptive_lr_initial_scale
            <= self.adaptive_lr_max_scale
        ):
            raise ValueError("adaptive learning-rate scales must satisfy 0 < min <= initial <= max")
        if self.kl_early_stop_multiplier < 1.0:
            raise ValueError("kl_early_stop_multiplier must be at least 1")
        if not 0.0 <= self.critic_backbone_gradient_scale <= 1.0:
            raise ValueError("critic_backbone_gradient_scale must be in [0, 1]")
        if not 0.0 < self.gamma <= 1.0 or not 0.0 < self.gae_lambda <= 1.0:
            raise ValueError("gamma and gae_lambda must be in (0, 1]")
        if self.reward_scale <= 0:
            raise ValueError("reward_scale must be positive")
        if self.amp_dtype not in ("float16", "bfloat16"):
            raise ValueError("amp_dtype must be float16 or bfloat16")
        if self.credit_assignment_mode not in ("team", "hybrid"):
            raise ValueError("credit_assignment_mode must be 'team' or 'hybrid'")
        if (
            self.team_advantage_weight < 0
            or self.agent_advantage_weight < 0
            or self.agent_value_loss_coefficient < 0
        ):
            raise ValueError("credit assignment weights cannot be negative")
        if (
            self.credit_assignment_mode == "hybrid"
            and self.team_advantage_weight + self.agent_advantage_weight <= 0
        ):
            raise ValueError(
                "hybrid mode requires positive team_advantage_weight + agent_advantage_weight"
            )
        if (
            self.cost_limit < 0
            or self.lagrange_multiplier_init < 0
            or self.lagrange_learning_rate < 0
            or self.lagrange_multiplier_max < 0
            or self.cost_value_loss_coefficient < 0
        ):
            raise ValueError("cost constraint hyperparameters cannot be negative")
        if (
            self.auxiliary_coefficient < 0
            or self.critic_warmup_updates < 0
            or self.critic_pretrain_epochs <= 0
            or self.transition_env_steps < 0
            or not 0 < self.transition_learning_rate_scale <= 1
            or self.transition_imitation_coefficient < 0
            or self.target_kl <= 0
        ):
            raise ValueError("invalid PPO transition settings")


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
    teacher_eval_interval_steps: int = 100_000
    teacher_map_refresh_interval_steps: int = 65_536
    teacher_min_control_probability: float = 0.2
    # "rule" = RuleBasedController; "planner" = SpatioTemporalPlannerController(replan=True).
    teacher: str = "rule"
    # Student score required to remove the teacher; 0 uses success_threshold.
    teacher_success_threshold: float = 0.0
    # Stop the run if the student has not passed by this many stage steps; 0 disables the limit.
    teacher_max_env_steps: int = 0
    min_deadline_fraction: float = 1.0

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
        if not 0 < self.min_deadline_fraction <= 1:
            raise ValueError("min_deadline_fraction must be in (0, 1]")
        if not 0.0 < self.success_threshold <= 1.0:
            raise ValueError("success_threshold must be in (0, 1]")
        if self.teacher not in ("rule", "planner"):
            raise ValueError("teacher must be 'rule' or 'planner'")
        if not 0.0 <= self.teacher_success_threshold <= 1.0:
            raise ValueError("teacher_success_threshold must be in [0, 1]")
        if self.teacher_max_env_steps and self.teacher_max_env_steps <= self.teacher_env_steps:
            raise ValueError("teacher_max_env_steps must exceed teacher_env_steps or be 0")
        if (
            self.teacher_eval_interval_steps <= 0
            or self.teacher_map_refresh_interval_steps <= 0
            or not 0.0 <= self.teacher_min_control_probability <= 1.0
        ):
            raise ValueError("invalid teacher evaluation or control settings")


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    seed: int = 42
    device: str = "auto"
    num_envs: int = 64
    map_refresh_interval_steps: int = 2_000_000
    evaluation_interval_steps: int = 250_000
    evaluation_num_envs: int = 64
    run_dir: str = "artifacts/training/cloud-brain-20m-v2"
    model: ModelConfig = field(default_factory=ModelConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    curriculum: tuple[CurriculumStage, ...] = field(default_factory=tuple)
    reward: RewardConfig = field(default_factory=RewardConfig)
    perturbation: PerturbationConfig = field(default_factory=PerturbationConfig)

    def __post_init__(self) -> None:
        if self.num_envs <= 0 or self.map_refresh_interval_steps <= 0:
            raise ValueError("num_envs and map_refresh_interval_steps must be positive")
        if self.model.auxiliary_horizon > self.ppo.rollout_steps:
            raise ValueError("auxiliary_horizon cannot exceed rollout_steps")
        if self.ppo.credit_assignment_mode == "hybrid" and not self.model.per_agent_critic:
            raise ValueError("hybrid credit assignment requires model.per_agent_critic=True")
        if not self.curriculum:
            raise ValueError("at least one curriculum stage is required")
        if self.evaluation_interval_steps <= 0 or self.evaluation_num_envs <= 0:
            raise ValueError("evaluation settings must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_ALLOWED_TRAINING_KEYS = frozenset(
    {
        "seed",
        "device",
        "num_envs",
        "map_refresh_interval_steps",
        "evaluation_interval_steps",
        "evaluation_num_envs",
        "run_dir",
        "model",
        "ppo",
        "curriculum",
        "reward",
        "perturbation",
        "simulator",
    }
)


def _extract_sim_section(data: dict[str, Any], name: str) -> dict[str, Any]:
    top = data.get(name)
    simulator = data.get("simulator")
    nested = None
    if simulator is not None:
        if not isinstance(simulator, dict):
            raise ValueError("training config 'simulator' section must be a mapping")
        unknown_sim = set(simulator.keys()) - {"reward", "perturbation"}
        if unknown_sim:
            raise ValueError(
                f"unsupported keys in training config 'simulator': {sorted(unknown_sim)}"
            )
        nested = simulator.get(name)
    if top is not None and nested is not None:
        raise ValueError(
            f"specify '{name}' either at top level or under 'simulator', not both"
        )
    section = top if top is not None else nested
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise ValueError(f"training config '{name}' section must be a mapping")
    return section


# Settings that change where or how often a run reports, not what it learns.
_OPERATIONAL_KEYS = frozenset(
    {
        "device", "run_dir", "ppo.total_env_steps", "ppo.checkpoint_interval_steps",
        "ppo.log_interval_updates",
    }
)


def config_differences(saved: dict[str, Any], current: TrainingConfig) -> list[str]:
    """Settings that would make `current` a different experiment from the `saved` one.

    Settings missing from an older saved configuration are read as their defaults, because
    every new option is introduced with a default that keeps the earlier behavior.
    """

    def defaults(cls: type) -> dict[str, Any]:
        return {f.name: f.default for f in fields(cls) if f.default is not MISSING}

    def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
        if isinstance(value, dict):
            items = value.items()
        elif isinstance(value, list) and value and isinstance(value[0], dict):
            items = ((f"{i}({v.get('name', '')})", v) for i, v in enumerate(value))
        else:
            return {prefix: value}
        flat: dict[str, Any] = {}
        for key, item in items:
            flat.update(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return flat

    filled = {**defaults(TrainingConfig), **saved}
    for name, cls in (
        ("model", ModelConfig), ("ppo", PPOConfig),
        ("reward", RewardConfig), ("perturbation", PerturbationConfig),
    ):
        filled[name] = {**defaults(cls), **saved.get(name, {})}
    filled["curriculum"] = [
        {**defaults(CurriculumStage), **stage} for stage in saved.get("curriculum", ())
    ]
    # A JSON round trip makes tuples and lists compare equal.
    old = flatten(json.loads(json.dumps(filled)))
    new = flatten(json.loads(json.dumps(current.to_dict())))
    missing = "(absent)"
    return [
        f"{key}: {old.get(key, missing)} -> {new.get(key, missing)}"
        for key in sorted(old.keys() | new.keys())
        if key not in _OPERATIONAL_KEYS and old.get(key, missing) != new.get(key, missing)
    ]


def load_training_config(path: str | Path) -> TrainingConfig:
    with Path(path).open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError("training config root must be a mapping")
    unknown = set(data.keys()) - _ALLOWED_TRAINING_KEYS
    if unknown:
        raise ValueError(f"unknown training config keys: {sorted(unknown)}")
    stages = tuple(CurriculumStage(**stage) for stage in data.get("curriculum", ()))
    reward_data = _extract_sim_section(data, "reward")
    perturbation_data = _extract_sim_section(data, "perturbation")
    return TrainingConfig(
        seed=int(data.get("seed", 42)),
        device=str(data.get("device", "auto")),
        num_envs=int(data.get("num_envs", 64)),
        map_refresh_interval_steps=int(data.get("map_refresh_interval_steps", 2_000_000)),
        evaluation_interval_steps=int(data.get("evaluation_interval_steps", 250_000)),
        evaluation_num_envs=int(data.get("evaluation_num_envs", 64)),
        run_dir=str(data.get("run_dir", "artifacts/training/cloud-brain-20m-v2")),
        model=ModelConfig(**data.get("model", {})),
        ppo=PPOConfig(**data.get("ppo", {})),
        curriculum=stages,
        reward=RewardConfig(**reward_data),
        perturbation=PerturbationConfig(**perturbation_data),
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
