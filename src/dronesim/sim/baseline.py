"""Rule-based controller used for simulator validation and comparison."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from dronesim.sim.collisions import _points_in_no_fly_zones
from dronesim.sim.env import FlightPhase, TensorDroneEnv


class RuleBasedController:
    """Direct flight with altitude profile and deterministic local avoidance."""

    def __init__(
        self,
        cruise_altitude: float = 30.0,
        cruise_speed: float = 12.0,
        obstacle_lookahead: float = 30.0,
    ) -> None:
        self.cruise_altitude = cruise_altitude
        self.cruise_speed = cruise_speed
        self.obstacle_lookahead = obstacle_lookahead

    @torch.no_grad()
    def act(self, env: TensorDroneEnv) -> Tensor:
        position = env.positions
        target = env.target_positions
        delta = target[:, :, :2] - position[:, :, :2]
        distance = torch.linalg.vector_norm(delta, dim=-1)
        heading = torch.atan2(delta[:, :, 1], delta[:, :, 0])
        unit = delta / distance.clamp_min(1e-6).unsqueeze(-1)
        lookahead_distance = torch.minimum(
            distance, torch.full_like(distance, self.obstacle_lookahead)
        )
        lookahead = position[:, :, :2] + unit * lookahead_distance.unsqueeze(-1)

        buildings = env.maps.buildings
        x = lookahead[:, None, :, 0]
        y = lookahead[:, None, :, 1]
        blocked_by_building = (
            (x >= buildings[:, :, None, 0] - 8.0)
            & (x <= buildings[:, :, None, 2] + 8.0)
            & (y >= buildings[:, :, None, 1] - 8.0)
            & (y <= buildings[:, :, None, 3] + 8.0)
            & (buildings[:, :, None, 4] + 5.0 >= position[:, None, :, 2])
            & env.maps.building_mask[:, :, None]
        ).any(dim=1)
        blocked_by_zone = _points_in_no_fly_zones(lookahead, env.maps)
        blocked = blocked_by_building | blocked_by_zone

        drone_index = torch.arange(env.max_drones, device=env.device)[None, :]
        turn_sign = torch.where(
            drone_index.remainder(2) == 0,
            torch.ones_like(distance),
            -torch.ones_like(distance),
        )
        heading = heading + blocked * turn_sign * (math.pi / 2.0)

        pair_delta = position[:, :, None, :2] - position[:, None, :, :2]
        pair_distance = torch.linalg.vector_norm(pair_delta, dim=-1)
        identity = torch.eye(env.max_drones, dtype=torch.bool, device=env.device)[None]
        flying = (env.phase != FlightPhase.GROUND) & env.scenario_batch.drone_mask
        close_pair = (
            (pair_distance < env.config.safety.minimum_horizontal_separation * 2.0)
            & flying[:, :, None]
            & flying[:, None, :]
            & ~identity
        )
        avoiding_drone = close_pair.any(dim=2)
        heading = heading + avoiding_drone * turn_sign * (math.pi / 3.0)

        desired_altitude = torch.clamp(distance * 0.25, min=0.0, max=self.cruise_altitude)
        vertical_speed = (desired_altitude - position[:, :, 2]).clamp(
            -env.config.dynamics.vertical_speed_max,
            env.config.dynamics.vertical_speed_max,
        )
        vertical_speed = torch.where(
            blocked_by_building & (position[:, :, 2] < env.config.dynamics.altitude_limit - 10),
            torch.maximum(vertical_speed, torch.full_like(vertical_speed, 3.0)),
            vertical_speed,
        )
        speed = torch.full_like(distance, self.cruise_speed)
        speed = torch.where(blocked | avoiding_drone, speed * 0.45, speed)
        speed = torch.where(distance < 30.0, torch.minimum(speed, distance * 0.35), speed)
        active_task = env._task_valid()
        speed = torch.where(active_task, speed, torch.zeros_like(speed))
        vertical_speed = torch.where(active_task, vertical_speed, torch.zeros_like(vertical_speed))
        on_ground = env.phase == FlightPhase.GROUND
        launch_ready_time = drone_index * 2.0
        baseline_waiting = on_ground & (env.elapsed_time[:, None] < launch_ready_time)
        speed = torch.where(baseline_waiting, torch.zeros_like(speed), speed)
        vertical_speed = torch.where(
            baseline_waiting, torch.zeros_like(vertical_speed), vertical_speed
        )
        low_altitude = (position[:, :, 2] < 5.0) & ~on_ground
        speed = torch.where(low_altitude, torch.minimum(speed, torch.full_like(speed, 6.0)), speed)
        actions = torch.stack((heading, speed, vertical_speed), dim=-1)
        return actions.to(dtype=env.maps.bounds.dtype)


@torch.no_grad()
def run_baseline(
    env: TensorDroneEnv,
    controller: RuleBasedController | None = None,
    max_steps: int | None = None,
) -> dict[str, Tensor]:
    policy = controller or RuleBasedController()
    limit = max_steps or env.config.max_episode_steps
    for _step in range(limit):
        _, _, done, _ = env.step(policy.act(env))
        if done.all().item():
            break
    return env.metrics()
