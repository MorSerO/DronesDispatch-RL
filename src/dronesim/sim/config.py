"""Validated simulator configuration grouped by physical concern."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class DynamicsConfig:
    dt: float = 0.1
    altitude_limit: float = 100.0
    horizontal_speed_max: float = 20.0
    vertical_speed_max: float = 5.0
    horizontal_acceleration_max: float = 5.0
    vertical_acceleration_max: float = 3.0
    yaw_rate_max: float = 1.5
    takeoff_altitude: float = 20.0
    liftoff_vertical_speed_threshold: float = 0.05
    touchdown_height_tolerance: float = 0.25
    pad_radius: float = 6.0
    payload_reference_kg: float = 5.0
    minimum_payload_performance_scale: float = 0.35

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.takeoff_altitude >= self.altitude_limit:
            raise ValueError("takeoff_altitude must be below altitude_limit")


@dataclass(frozen=True, slots=True)
class SafetyConfig:
    drone_radius: float = 1.0
    minimum_horizontal_separation: float = 5.0
    minimum_vertical_separation: float = 5.0
    terminate_on_collision: bool = True
    terminate_on_altitude_violation: bool = True
    terminate_on_boundary_violation: bool = True

    def __post_init__(self) -> None:
        if (
            min(
                self.drone_radius,
                self.minimum_horizontal_separation,
                self.minimum_vertical_separation,
            )
            <= 0
        ):
            raise ValueError("safety distances must be positive")


@dataclass(frozen=True, slots=True)
class EnergyConfig:
    initial_energy: float = 100.0
    base_rate: float = 0.005
    horizontal_rate: float = 0.001
    vertical_rate: float = 0.003

    def __post_init__(self) -> None:
        if (
            self.initial_energy <= 0
            or min(self.base_rate, self.horizontal_rate, self.vertical_rate) < 0
        ):
            raise ValueError("invalid energy configuration")


@dataclass(frozen=True, slots=True)
class RewardConfig:
    progress: float = 0.1
    completion: float = 100.0
    collision: float = 1000.0
    altitude_violation: float = 300.0
    boundary_violation: float = 300.0
    time: float = 0.1
    energy: float = 0.02
    overdue: float = 0.05
    late_delivery: float = 1.0
    exploration: float = 0.05
    stagnation: float = 0.02
    stagnation_grace_seconds: float = 2.0
    stagnation_max_seconds: float = 10.0
    vertical_progress_weight: float = 0.5
    unfinished_task: float = 100.0
    movement_epsilon: float = 0.02
    exploration_grid_size: int = 16
    priority_weight: float = 0.25

    def __post_init__(self) -> None:
        if (
            min(
                self.progress,
                self.completion,
                self.collision,
                self.altitude_violation,
                self.boundary_violation,
                self.time,
                self.energy,
                self.overdue,
                self.late_delivery,
                self.exploration,
                self.stagnation,
                self.stagnation_grace_seconds,
                self.stagnation_max_seconds,
                self.vertical_progress_weight,
                self.unfinished_task,
                self.movement_epsilon,
                self.priority_weight,
            )
            < 0
        ):
            raise ValueError("reward coefficients cannot be negative")
        if self.exploration_grid_size <= 0:
            raise ValueError("exploration_grid_size must be positive")


@dataclass(frozen=True, slots=True)
class SimulatorConfig:
    dynamics: DynamicsConfig = field(default_factory=DynamicsConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    energy: EnergyConfig = field(default_factory=EnergyConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    max_episode_steps: int = 12_000
    validate_actions: bool = False
    map_grid_size: int = 64
    raster_chunk_size: int = 32
    priority_normalization: float = 9.0

    def __post_init__(self) -> None:
        if (
            self.max_episode_steps <= 0
            or self.map_grid_size <= 0
            or self.priority_normalization <= 0
        ):
            raise ValueError("episode and grid sizes must be positive")
