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
    time: float = 0.01
    energy: float = 0.02
    overdue: float = 0.05
    late_delivery: float = 1.0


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

    def __post_init__(self) -> None:
        if self.max_episode_steps <= 0 or self.map_grid_size <= 0:
            raise ValueError("episode and grid sizes must be positive")
