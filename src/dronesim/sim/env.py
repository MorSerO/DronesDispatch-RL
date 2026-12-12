"""GPU-native batched drone simulator implementing the stable environment API."""

from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum
from typing import Any

import torch
import torch.nn.functional as functional
from torch import Tensor

from dronesim.maps.tensors import MapTensorBatch
from dronesim.rl.api import BatchedObservation, validate_actions
from dronesim.rl.observations import MapObservationBuilder
from dronesim.sim.collisions import detect_safety_events
from dronesim.sim.config import SimulatorConfig
from dronesim.sim.scenario import FleetScenario, ScenarioTensorBatch


class FlightPhase(IntEnum):
    GROUND = 0
    TAKEOFF = 1
    CRUISE = 2
    LANDING = 3


class TensorDroneEnv:
    """Advance many maps and fleets with vectorized PyTorch operations.

    Python loops are limited to reset-time scenario packing and viewer/recording.
    The hot `step()` path contains no per-environment or per-drone Python loop.
    """

    def __init__(
        self,
        scenarios: Sequence[FleetScenario],
        *,
        config: SimulatorConfig | None = None,
        device: str | torch.device = "auto",
        max_drones: int | None = None,
    ) -> None:
        if not scenarios:
            raise ValueError("at least one scenario is required")
        self.scenarios = tuple(scenarios)
        self.config = config or SimulatorConfig()
        self.device = _resolve_device(device)
        self.maps = MapTensorBatch.from_maps(
            [scenario.map_data for scenario in self.scenarios], device=self.device
        )
        self.scenario_batch = ScenarioTensorBatch.from_scenarios(
            self.scenarios, device=self.device, max_drones=max_drones
        )
        self.num_envs = len(self.scenarios)
        self.max_drones = self.scenario_batch.max_drones
        self._map_observations = MapObservationBuilder(
            self.maps,
            self.max_drones,
            grid_size=self.config.map_grid_size,
            raster_chunk_size=self.config.raster_chunk_size,
        )
        self._viewer: Any = None
        self._seeds = tuple(range(self.num_envs))
        self.reset()

    @property
    def dt(self) -> float:
        return self.config.dynamics.dt

    @property
    def target_positions(self) -> Tensor:
        """Current destination pad per padded drone as `[B, N, 4]`."""

        return self._current_target()

    def observe(self) -> BatchedObservation:
        """Return the current observation without advancing simulation time."""

        return self._observation()

    def reset(
        self, seeds: int | Sequence[int] | None = None
    ) -> tuple[BatchedObservation, dict[str, Any]]:
        self._seeds = _normalize_seeds(seeds, self.num_envs, self._seeds)
        initial_positions = self._gather_pads(self.scenario_batch.initial_pad_index)[:, :, :3]
        dtype = self.maps.bounds.dtype
        shape = (self.num_envs, self.max_drones)
        self.positions = initial_positions.clone()
        self.velocities = torch.zeros((*shape, 3), dtype=dtype, device=self.device)
        self.yaw = self._gather_pads(self.scenario_batch.initial_pad_index)[:, :, 3].clone()
        self.phase = torch.full(shape, FlightPhase.GROUND, dtype=torch.long, device=self.device)
        self.energy = torch.full(
            shape, self.config.energy.initial_energy, dtype=dtype, device=self.device
        )
        self.task_index = torch.zeros(shape, dtype=torch.long, device=self.device)
        self.deadline_reported = torch.zeros(
            (
                self.num_envs,
                self.max_drones,
                self.scenario_batch.max_tasks_per_drone,
            ),
            dtype=torch.bool,
            device=self.device,
        )
        self.task_started = torch.zeros_like(self.deadline_reported)
        self.elapsed_time = torch.zeros(self.num_envs, dtype=dtype, device=self.device)
        self.step_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.completed_tasks = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.collision_count = torch.zeros_like(self.completed_tasks)
        self.altitude_violation_count = torch.zeros_like(self.completed_tasks)
        self.boundary_violation_count = torch.zeros_like(self.completed_tasks)
        self.no_fly_violation_count = torch.zeros_like(self.completed_tasks)
        self.separation_violation_steps = torch.zeros_like(self.completed_tasks)
        self.task_slots = torch.arange(
            self.scenario_batch.max_tasks_per_drone, device=self.device
        )
        self.deadline_miss_count = torch.zeros_like(self.completed_tasks)
        self.late_delivery_count = torch.zeros_like(self.completed_tasks)
        self.distance_travelled = torch.zeros(self.num_envs, dtype=dtype, device=self.device)
        self.energy_consumed = torch.zeros_like(self.distance_travelled)
        self.flight_time = torch.zeros_like(self.distance_travelled)
        self.total_lateness = torch.zeros_like(self.distance_travelled)
        self.accumulated_overdue = torch.zeros_like(self.distance_travelled)
        self.exploration_cell_count = torch.zeros_like(self.completed_tasks)
        self.stationary_time = torch.zeros(shape, dtype=dtype, device=self.device)
        self.best_task_cost = self._navigation_cost(self.positions, self._current_target())
        grid_size = self.config.reward.exploration_grid_size
        self.exploration_visits = torch.zeros(
            (self.num_envs, self.max_drones, grid_size * grid_size),
            dtype=torch.bool,
            device=self.device,
        )
        initial_cells = self._exploration_cell_indices()
        self.exploration_visits.scatter_(
            2,
            initial_cells.unsqueeze(-1),
            self.scenario_batch.drone_mask.unsqueeze(-1),
        )
        observation = self._observation()
        return observation, {"seeds": self._seeds, "metrics": self.metrics()}

    def step(self, actions: Tensor) -> tuple[BatchedObservation, Tensor, Tensor, dict[str, Any]]:
        if self.config.validate_actions:
            validate_actions(
                actions,
                self.num_envs,
                self.max_drones,
                self.scenario_batch.drone_mask,
            )
        else:
            self._validate_action_layout(actions)
        dynamics = self.config.dynamics
        live_env = ~self.done
        live_drone = self.scenario_batch.drone_mask & live_env[:, None]
        task_valid_before = self._task_valid()
        target_before = self._current_target()
        deadline_before = self._current_task_value(self.scenario_batch.task_deadline)
        generation_time_before = self._current_task_value(self.scenario_batch.task_generation_time)
        payload_before = self._current_task_value(self.scenario_batch.task_payload)
        priority_before = self._current_task_value(self.scenario_batch.task_priority)
        effective_payload = torch.where(
            task_valid_before, payload_before, torch.zeros_like(payload_before)
        )
        payload_ratio = effective_payload / dynamics.payload_reference_kg
        payload_performance_scale = (1.0 / (1.0 + payload_ratio)).clamp_min(
            dynamics.minimum_payload_performance_scale
        )
        priority_weight = 1.0 + self.config.reward.priority_weight * (
            priority_before - 1.0
        ).clamp_min(0.0)
        priority_weight = torch.where(
            task_valid_before, priority_weight, torch.ones_like(priority_weight)
        )
        navigation_before = self._navigation_cost(self.positions, target_before)

        liftoff = (
            (self.phase == FlightPhase.GROUND)
            & task_valid_before
            & (actions[:, :, 2] > dynamics.liftoff_vertical_speed_threshold)
            & live_drone
        )
        self.phase = torch.where(
            liftoff,
            torch.full_like(self.phase, FlightPhase.TAKEOFF),
            self.phase,
        )
        current_task_slot = self.task_index.clamp_max(self.scenario_batch.max_tasks_per_drone - 1)
        already_started = torch.gather(
            self.task_started, 2, current_task_slot.unsqueeze(-1)
        ).squeeze(-1)
        self.task_started.scatter_(
            2,
            current_task_slot.unsqueeze(-1),
            (already_started | liftoff).unsqueeze(-1),
        )
        takeoff_complete = (
            (self.phase == FlightPhase.TAKEOFF)
            & ((self.positions[:, :, 2] >= dynamics.takeoff_altitude) | (actions[:, :, 2] <= 0.0))
            & live_drone
        )
        self.phase = torch.where(
            takeoff_complete,
            torch.full_like(self.phase, FlightPhase.CRUISE),
            self.phase,
        )

        target = self._current_target()
        horizontal_to_target = target[:, :, :2] - self.positions[:, :, :2]
        horizontal_distance = torch.linalg.vector_norm(horizontal_to_target, dim=-1)
        landing_start = (
            (self.phase != FlightPhase.GROUND)
            & (horizontal_distance <= dynamics.pad_radius * 2.0)
            & (actions[:, :, 2] < 0.0)
            & live_drone
        )
        landing_cancelled = (
            (self.phase == FlightPhase.LANDING)
            & ((horizontal_distance > dynamics.pad_radius * 2.0) | (actions[:, :, 2] >= 0.0))
            & live_drone
        )
        self.phase = torch.where(
            landing_start,
            torch.full_like(self.phase, FlightPhase.LANDING),
            self.phase,
        )
        self.phase = torch.where(
            landing_cancelled,
            torch.full_like(self.phase, FlightPhase.CRUISE),
            self.phase,
        )

        target_yaw = torch.atan2(torch.sin(actions[:, :, 0]), torch.cos(actions[:, :, 0]))
        target_horizontal_speed = torch.minimum(
            actions[:, :, 1].clamp_min(0.0),
            dynamics.horizontal_speed_max * payload_performance_scale,
        )
        vertical_limit = dynamics.vertical_speed_max * payload_performance_scale
        target_vertical_speed = torch.maximum(
            torch.minimum(actions[:, :, 2], vertical_limit), -vertical_limit
        )
        idle = (self.phase == FlightPhase.GROUND) | ~live_drone
        target_vertical_speed = torch.where(
            idle, torch.zeros_like(target_vertical_speed), target_vertical_speed
        )
        target_horizontal_speed = torch.where(
            idle, torch.zeros_like(target_horizontal_speed), target_horizontal_speed
        )

        yaw_delta = torch.atan2(torch.sin(target_yaw - self.yaw), torch.cos(target_yaw - self.yaw))
        yaw_delta = yaw_delta.clamp(
            -dynamics.yaw_rate_max * self.dt, dynamics.yaw_rate_max * self.dt
        )
        self.yaw = torch.where(live_drone, self.yaw + yaw_delta, self.yaw)
        desired_horizontal_velocity = torch.stack(
            (
                target_horizontal_speed * torch.cos(self.yaw),
                target_horizontal_speed * torch.sin(self.yaw),
            ),
            dim=-1,
        )
        horizontal_delta = desired_horizontal_velocity - self.velocities[:, :, :2]
        horizontal_delta_norm = torch.linalg.vector_norm(horizontal_delta, dim=-1, keepdim=True)
        horizontal_scale = torch.clamp(
            dynamics.horizontal_acceleration_max
            * payload_performance_scale.unsqueeze(-1)
            * self.dt
            / horizontal_delta_norm.clamp_min(1e-6),
            max=1.0,
        )
        new_horizontal_velocity = self.velocities[:, :, :2] + horizontal_delta * horizontal_scale
        vertical_delta = (target_vertical_speed - self.velocities[:, :, 2]).clamp(
            -dynamics.vertical_acceleration_max * payload_performance_scale * self.dt,
            dynamics.vertical_acceleration_max * payload_performance_scale * self.dt,
        )
        new_vertical_velocity = self.velocities[:, :, 2] + vertical_delta
        self.velocities = torch.cat(
            (new_horizontal_velocity, new_vertical_velocity.unsqueeze(-1)), dim=-1
        )
        self.velocities = torch.where(
            live_drone.unsqueeze(-1), self.velocities, torch.zeros_like(self.velocities)
        )

        previous_positions = self.positions.clone()
        self.positions = self.positions + self.velocities * self.dt
        distance_moved = torch.linalg.vector_norm(self.positions - previous_positions, dim=-1)
        reward_config = self.config.reward
        active_task_drone = task_valid_before & live_drone
        exploration_cells = self._exploration_cell_indices()
        cell_was_visited = torch.gather(
            self.exploration_visits, 2, exploration_cells.unsqueeze(-1)
        ).squeeze(-1)
        new_exploration_cell = active_task_drone & ~cell_was_visited
        self.exploration_visits.scatter_(
            2,
            exploration_cells.unsqueeze(-1),
            (cell_was_visited | active_task_drone).unsqueeze(-1),
        )
        self.exploration_cell_count += new_exploration_cell.sum(dim=1)
        navigation_after = self._navigation_cost(self.positions, target_before)
        # Only new progress toward the current delivery resets stagnation. Revisiting
        # cells, bobbing vertically or repeating the same approach cannot reset it.
        meaningful_activity = (
            self.best_task_cost - navigation_after >= reward_config.movement_epsilon
        )
        self.best_task_cost = torch.where(
            active_task_drone & meaningful_activity, navigation_after, self.best_task_cost
        )
        self.stationary_time = torch.where(
            active_task_drone & ~meaningful_activity,
            self.stationary_time + self.dt,
            torch.zeros_like(self.stationary_time),
        )
        stagnation_excess = (
            self.stationary_time - reward_config.stagnation_grace_seconds
        ).clamp(0.0, reward_config.stagnation_max_seconds)
        stagnating = active_task_drone & (stagnation_excess > 0.0)

        target_after_motion = self._current_target()
        landing_distance = torch.linalg.vector_norm(
            target_after_motion[:, :, :2] - self.positions[:, :, :2], dim=-1
        )
        airborne_before_touchdown = self.phase != FlightPhase.GROUND
        touchdown = (
            airborne_before_touchdown
            & task_valid_before
            & (
                self.positions[:, :, 2]
                <= target_after_motion[:, :, 2] + dynamics.touchdown_height_tolerance
            )
            & (landing_distance <= dynamics.pad_radius)
            & (self.velocities[:, :, 2] <= 0.0)
            & live_drone
        )
        delivery_time = self.elapsed_time[:, None] + self.dt
        # Include already released tasks waiting behind the current leg. Count a
        # late touchdown before advancing task_index, never again after reset/done.
        expired = (
            (self.task_slots >= self.task_index.unsqueeze(-1))
            & (self.task_slots < self.scenario_batch.task_count.unsqueeze(-1))
            & (delivery_time.unsqueeze(-1) > self.scenario_batch.task_deadline)
            & live_drone.unsqueeze(-1)
            & ~self.deadline_reported
        )
        self.deadline_reported |= expired
        deadline_missed = expired.any(dim=2)
        task_lateness = torch.where(
            touchdown,
            (delivery_time - deadline_before).clamp_min(0.0),
            torch.zeros_like(deadline_before),
        )
        task_generated = self._task_exists() & (
            self.elapsed_time[:, None] >= generation_time_before
        )
        current_overdue = torch.where(
            task_generated,
            (delivery_time - deadline_before).clamp_min(0.0),
            torch.zeros_like(deadline_before),
        )
        self.positions = torch.where(
            touchdown.unsqueeze(-1), target_after_motion[:, :, :3], self.positions
        )
        self.velocities = torch.where(
            touchdown.unsqueeze(-1), torch.zeros_like(self.velocities), self.velocities
        )
        self.task_index = self.task_index + touchdown.to(torch.long)
        self.phase = torch.where(
            touchdown, torch.full_like(self.phase, FlightPhase.GROUND), self.phase
        )
        self.best_task_cost = torch.where(
            touchdown,
            self._navigation_cost(self.positions, self._current_target()),
            self.best_task_cost,
        )

        horizontal_speed = torch.linalg.vector_norm(self.velocities[:, :, :2], dim=-1)
        energy_delta = (
            self.dt
            * (
                self.config.energy.base_rate
                + self.config.energy.horizontal_rate * horizontal_speed.square()
                + self.config.energy.vertical_rate * self.velocities[:, :, 2].abs()
            )
            * (1.0 + payload_ratio)
        )
        airborne = (self.phase != FlightPhase.GROUND) & live_drone
        energy_delta = torch.where(airborne, energy_delta, torch.zeros_like(energy_delta))
        self.energy = (self.energy - energy_delta).clamp_min(0.0)
        energy_depleted = (self.energy <= 0.0) & live_drone

        safety_events = detect_safety_events(
            self.positions,
            live_drone,
            airborne,
            self.maps,
            dynamics,
            self.config.safety,
        )
        collision = safety_events.collision
        self.velocities = torch.where(
            collision.unsqueeze(-1), torch.zeros_like(self.velocities), self.velocities
        )

        self.elapsed_time = self.elapsed_time + live_env.to(self.elapsed_time.dtype) * self.dt
        self.step_count = self.step_count + live_env.to(torch.long)

        self.completed_tasks += touchdown.sum(dim=1)
        self.collision_count += collision.sum(dim=1)
        self.altitude_violation_count += safety_events.altitude_violation.sum(dim=1)
        self.boundary_violation_count += safety_events.boundary_violation.sum(dim=1)
        self.no_fly_violation_count += safety_events.no_fly_violation.sum(dim=1)
        self.deadline_miss_count += expired.sum(dim=(1, 2))
        self.separation_violation_steps += safety_events.separation_violation.any(dim=1)
        self.late_delivery_count += (task_lateness > 0.0).sum(dim=1)
        self.distance_travelled += (distance_moved * live_drone).sum(dim=1)
        self.energy_consumed += energy_delta.sum(dim=1)
        self.flight_time += airborne.sum(dim=1) * self.dt
        self.total_lateness += task_lateness.sum(dim=1)
        self.accumulated_overdue += current_overdue.sum(dim=1) * self.dt

        all_tasks_complete = (
            (~self.scenario_batch.drone_mask) | (self.task_index >= self.scenario_batch.task_count)
        ).all(dim=1)
        collision_terminal = (
            safety_events.collision.any(dim=1) & self.config.safety.terminate_on_collision
        )
        altitude_terminal = (
            safety_events.altitude_violation.any(dim=1)
            & self.config.safety.terminate_on_altitude_violation
        )
        boundary_terminal = (
            safety_events.boundary_violation.any(dim=1)
            & self.config.safety.terminate_on_boundary_violation
        )
        no_fly_terminal = safety_events.no_fly_violation.any(dim=1)
        energy_terminal = energy_depleted.any(dim=1)
        time_terminal = self.step_count >= self.config.max_episode_steps
        self.done = (
            self.done
            | all_tasks_complete
            | collision_terminal
            | altitude_terminal
            | boundary_terminal
            | no_fly_terminal
            | energy_terminal
            | time_terminal
        )
        failed_terminal = live_env & self.done & ~all_tasks_complete
        unfinished_tasks = (
            self.scenario_batch.task_count - self.task_index
        ).clamp_min(0).sum(dim=1)

        weighted_progress = (navigation_before - navigation_after) * priority_weight
        weighted_completion = touchdown * priority_weight
        weighted_overdue = current_overdue * priority_weight
        weighted_lateness = task_lateness * priority_weight
        progress = torch.where(task_valid_before, weighted_progress, 0.0).sum(dim=1)
        reward = (
            reward_config.progress * progress
            + reward_config.completion * weighted_completion.sum(dim=1)
            + reward_config.exploration * new_exploration_cell.sum(dim=1)
            - reward_config.collision * collision.any(dim=1)
            - reward_config.altitude_violation * safety_events.altitude_violation.any(dim=1)
            - reward_config.boundary_violation * safety_events.boundary_violation.any(dim=1)
            - reward_config.time * self.dt * live_env
            - reward_config.energy * energy_delta.sum(dim=1)
            - reward_config.overdue * weighted_overdue.sum(dim=1) * self.dt
            - reward_config.late_delivery * weighted_lateness.sum(dim=1)
            - reward_config.stagnation * stagnation_excess.sum(dim=1) * self.dt
            - reward_config.unfinished_task * unfinished_tasks * failed_terminal
        ).to(self.maps.bounds.dtype)
        reward = torch.where(live_env, reward, torch.zeros_like(reward))

        events = safety_events.as_dict()
        events.update(
            {
                "liftoff": liftoff,
                "takeoff_complete": takeoff_complete,
                "landing_complete": touchdown,
                "task_complete": touchdown,
                "deadline_missed": deadline_missed,
                "task_lateness": task_lateness,
                "current_overdue": current_overdue,
                "energy_depleted": energy_depleted,
                "new_exploration_cell": new_exploration_cell,
                "stagnating": stagnating,
                "stationary_time": self.stationary_time,
                "payload_kg": effective_payload,
                "priority_weight": priority_weight,
                "episode_complete": all_tasks_complete,
                "timeout": time_terminal,
                "failed_terminal": failed_terminal,
            }
        )
        observation = self._observation()
        return observation, reward, self.done.clone(), {"events": events, "metrics": self.metrics()}

    def reset_done(self, done_mask: Tensor) -> tuple[BatchedObservation, dict[str, Any]]:
        """Reset selected environments in place without rebuilding static map tensors."""

        if tuple(done_mask.shape) != (self.num_envs,) or done_mask.dtype != torch.bool:
            raise ValueError(f"done_mask must be bool with shape ({self.num_envs},)")
        if done_mask.device != self.device:
            raise ValueError(f"done_mask must be on {self.device}")
        initial_pads = self._gather_pads(self.scenario_batch.initial_pad_index)
        drone_select = done_mask[:, None]
        vector_select = done_mask[:, None, None]
        task_select = done_mask[:, None, None]
        self.positions = torch.where(vector_select, initial_pads[:, :, :3], self.positions)
        self.velocities = torch.where(
            vector_select, torch.zeros_like(self.velocities), self.velocities
        )
        self.yaw = torch.where(drone_select, initial_pads[:, :, 3], self.yaw)
        self.phase = torch.where(
            drone_select,
            torch.full_like(self.phase, FlightPhase.GROUND),
            self.phase,
        )
        self.energy = torch.where(
            drone_select,
            torch.full_like(self.energy, self.config.energy.initial_energy),
            self.energy,
        )
        self.task_index = torch.where(
            drone_select, torch.zeros_like(self.task_index), self.task_index
        )
        self.deadline_reported = torch.where(
            task_select, torch.zeros_like(self.deadline_reported), self.deadline_reported
        )
        self.task_started = torch.where(
            task_select, torch.zeros_like(self.task_started), self.task_started
        )
        self.stationary_time = torch.where(
            drone_select, torch.zeros_like(self.stationary_time), self.stationary_time
        )
        self.best_task_cost = torch.where(
            drone_select,
            self._navigation_cost(self.positions, self._current_target()),
            self.best_task_cost,
        )
        visit_select = done_mask[:, None, None]
        self.exploration_visits = torch.where(
            visit_select, torch.zeros_like(self.exploration_visits), self.exploration_visits
        )
        initial_cells = self._exploration_cell_indices()
        initial_visited = torch.gather(
            self.exploration_visits, 2, initial_cells.unsqueeze(-1)
        ).squeeze(-1)
        self.exploration_visits.scatter_(
            2,
            initial_cells.unsqueeze(-1),
            (initial_visited | (self.scenario_batch.drone_mask & done_mask[:, None])).unsqueeze(-1),
        )
        for attribute in (
            "elapsed_time",
            "step_count",
            "done",
            "completed_tasks",
            "collision_count",
            "separation_violation_steps",
            "altitude_violation_count",
            "boundary_violation_count",
            "no_fly_violation_count",
            "deadline_miss_count",
            "late_delivery_count",
            "distance_travelled",
            "energy_consumed",
            "flight_time",
            "total_lateness",
            "accumulated_overdue",
            "exploration_cell_count",
        ):
            value = getattr(self, attribute)
            setattr(self, attribute, torch.where(done_mask, torch.zeros_like(value), value))
        observation = self._observation()
        return observation, {"reset_mask": done_mask, "metrics": self.metrics()}

    def metrics(self) -> dict[str, Tensor]:
        total_tasks = self.scenario_batch.task_count.sum(dim=1)
        elapsed = self.elapsed_time.clamp_min(self.dt)
        return {
            "elapsed_time": self.elapsed_time,
            "completed_tasks": self.completed_tasks,
            "total_tasks": total_tasks,
            "success_rate": self.completed_tasks / total_tasks.clamp_min(1),
            "throughput_per_hour": self.completed_tasks / elapsed * 3600.0,
            "collision_count": self.collision_count,
            "separation_violation_steps": self.separation_violation_steps,
            "altitude_violation_count": self.altitude_violation_count,
            "boundary_violation_count": self.boundary_violation_count,
            "no_fly_violation_count": self.no_fly_violation_count,
            "deadline_miss_count": self.deadline_miss_count,
            "late_delivery_count": self.late_delivery_count,
            "total_lateness": self.total_lateness,
            "accumulated_overdue": self.accumulated_overdue,
            "distance_travelled": self.distance_travelled,
            "energy_consumed": self.energy_consumed,
            "flight_time": self.flight_time,
            "exploration_cell_count": self.exploration_cell_count,
        }

    def _navigation_cost(self, positions: Tensor, target: Tensor) -> Tensor:
        """Distance plus altitude-profile error supplies launch and landing progress."""
        distance = torch.linalg.vector_norm(target[..., :2] - positions[..., :2], dim=-1)
        desired_altitude = target[..., 2] + (distance * 0.25).clamp(max=30.0)
        return distance + self.config.reward.vertical_progress_weight * (
            positions[..., 2] - desired_altitude
        ).abs()

    def snapshot(self, env_index: int = 0) -> dict[str, Any]:
        if not 0 <= env_index < self.num_envs:
            raise IndexError("environment index out of range")
        target = self._current_target()
        metrics = {
            key: value[env_index].detach().cpu().item() for key, value in self.metrics().items()
        }
        return {
            "time": float(self.elapsed_time[env_index].detach().cpu()),
            "positions": self.positions[env_index].detach().cpu().tolist(),
            "velocities": self.velocities[env_index].detach().cpu().tolist(),
            "yaw": self.yaw[env_index].detach().cpu().tolist(),
            "phase": self.phase[env_index].detach().cpu().tolist(),
            "energy": self.energy[env_index].detach().cpu().tolist(),
            "drone_mask": self.scenario_batch.drone_mask[env_index].detach().cpu().tolist(),
            "targets": target[env_index, :, :3].detach().cpu().tolist(),
            "task_index": self.task_index[env_index].detach().cpu().tolist(),
            "metrics": metrics,
        }

    def render(self, mode: str = "rgb_array") -> Any:
        from dronesim.viewer.viewer import MatplotlibViewer

        if self._viewer is None:
            self._viewer = MatplotlibViewer(self.scenarios[0].map_data)
        return self._viewer.draw(self.snapshot(0), mode=mode)

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

    def _observation(self) -> BatchedObservation:
        dynamics = self.config.dynamics
        bounds = self.maps.bounds
        target = self._current_target()
        task_valid = self._task_valid()
        position = self.positions
        normalized_position = torch.stack(
            (
                (position[:, :, 0] - bounds[:, None, 0])
                / (bounds[:, None, 2] - bounds[:, None, 0]),
                (position[:, :, 1] - bounds[:, None, 1])
                / (bounds[:, None, 3] - bounds[:, None, 1]),
                position[:, :, 2] / dynamics.altitude_limit,
            ),
            dim=-1,
        )
        normalized_velocity = torch.stack(
            (
                self.velocities[:, :, 0] / dynamics.horizontal_speed_max,
                self.velocities[:, :, 1] / dynamics.horizontal_speed_max,
                self.velocities[:, :, 2] / dynamics.vertical_speed_max,
            ),
            dim=-1,
        )
        heading = torch.stack((torch.cos(self.yaw), torch.sin(self.yaw)), dim=-1)
        horizontal_speed = (
            torch.linalg.vector_norm(self.velocities[:, :, :2], dim=-1, keepdim=True)
            / dynamics.horizontal_speed_max
        )
        phase = functional.one_hot(self.phase, num_classes=4).to(position.dtype)
        energy = (self.energy / self.config.energy.initial_energy).unsqueeze(-1)
        relative = torch.where(
            task_valid.unsqueeze(-1), target[:, :, :3] - position, torch.zeros_like(position)
        )
        normalized_relative = torch.stack(
            (
                relative[:, :, 0] / (bounds[:, None, 2] - bounds[:, None, 0]),
                relative[:, :, 1] / (bounds[:, None, 3] - bounds[:, None, 1]),
                relative[:, :, 2] / dynamics.altitude_limit,
            ),
            dim=-1,
        )
        horizontal_distance = torch.linalg.vector_norm(relative[:, :, :2], dim=-1)
        map_diagonal = torch.linalg.vector_norm(bounds[:, 2:] - bounds[:, :2], dim=-1)
        normalized_distance = (horizontal_distance / map_diagonal[:, None]).unsqueeze(-1)
        payload = self._current_task_value(self.scenario_batch.task_payload)
        payload = torch.where(task_valid, payload, torch.zeros_like(payload))
        normalized_payload = (payload / dynamics.payload_reference_kg).clamp(0.0, 2.0).unsqueeze(-1)
        priority = self._current_task_value(self.scenario_batch.task_priority)
        priority = torch.where(task_valid, priority, torch.zeros_like(priority))
        normalized_priority = (
            (priority / self.config.priority_normalization).clamp(0.0, 1.0).unsqueeze(-1)
        )
        deadline = self._current_task_value(self.scenario_batch.task_deadline)
        episode_duration = self.config.max_episode_steps * self.dt
        remaining = ((deadline - self.elapsed_time[:, None]) / episode_duration).clamp(-1.0, 1.0)
        remaining = torch.where(task_valid, remaining, torch.zeros_like(remaining)).unsqueeze(-1)
        altitude_margin = (
            (dynamics.altitude_limit - position[:, :, 2]) / dynamics.altitude_limit
        ).unsqueeze(-1)
        drones = torch.cat(
            (
                normalized_position,
                normalized_velocity,
                heading,
                horizontal_speed,
                phase,
                energy,
                normalized_relative,
                normalized_distance,
                normalized_payload,
                normalized_priority,
                remaining,
                altitude_margin,
            ),
            dim=-1,
        )
        drones = torch.where(
            self.scenario_batch.drone_mask.unsqueeze(-1), drones, torch.zeros_like(drones)
        )
        return {
            "map_feat": self._map_observations.map_feat,
            "drones": drones,
            "drone_mask": self.scenario_batch.drone_mask,
        }

    def _task_valid(self) -> Tensor:
        generation_time = self._current_task_value(self.scenario_batch.task_generation_time)
        exists = self._task_exists()
        task_slot = self.task_index.clamp_max(self.scenario_batch.max_tasks_per_drone - 1)
        started = torch.gather(self.task_started, 2, task_slot.unsqueeze(-1)).squeeze(-1) & exists
        released_candidate = exists & (self.elapsed_time[:, None] >= generation_time) & ~started
        active_count = started.sum(dim=1)
        available_slots = (self.scenario_batch.max_active_tasks - active_count).clamp_min(0)
        candidate_rank = released_candidate.to(torch.long).cumsum(dim=1)
        admitted = released_candidate & (candidate_rank <= available_slots[:, None])
        return exists & (started | admitted)

    def _task_exists(self) -> Tensor:
        return (self.task_index < self.scenario_batch.task_count) & self.scenario_batch.drone_mask

    def _current_target(self) -> Tensor:
        destination_index = self._current_task_value(self.scenario_batch.task_destination).long()
        return self._gather_pads(destination_index)

    def _current_task_value(self, values: Tensor) -> Tensor:
        index = self.task_index.clamp_max(values.shape[2] - 1)
        return torch.gather(values, 2, index.unsqueeze(-1)).squeeze(-1)

    def _gather_pads(self, indices: Tensor) -> Tensor:
        return torch.gather(
            self.maps.pads,
            1,
            indices.unsqueeze(-1).expand(-1, -1, self.maps.pads.shape[-1]),
        )

    def _validate_action_layout(self, actions: Tensor) -> None:
        expected = (self.num_envs, self.max_drones, 3)
        if tuple(actions.shape) != expected:
            raise ValueError(f"actions shape must be {expected}, got {tuple(actions.shape)}")
        if actions.device != self.device:
            raise ValueError(f"actions must be on {self.device}, got {actions.device}")
        if not actions.is_floating_point():
            raise TypeError("actions must be floating point")

    def _exploration_cell_indices(self) -> Tensor:
        grid_size = self.config.reward.exploration_grid_size
        bounds = self.maps.bounds
        normalized_x = (self.positions[:, :, 0] - bounds[:, None, 0]) / (
            bounds[:, None, 2] - bounds[:, None, 0]
        )
        normalized_y = (self.positions[:, :, 1] - bounds[:, None, 1]) / (
            bounds[:, None, 3] - bounds[:, None, 1]
        )
        cell_x = (normalized_x * grid_size).floor().long().clamp(0, grid_size - 1)
        cell_y = (normalized_y * grid_size).floor().long().clamp(0, grid_size - 1)
        return cell_y * grid_size + cell_x


def _resolve_device(device: str | torch.device) -> torch.device:
    if str(device) == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if resolved.type == "cuda" and resolved.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return resolved


def _normalize_seeds(
    seeds: int | Sequence[int] | None,
    count: int,
    previous: tuple[int, ...],
) -> tuple[int, ...]:
    if seeds is None:
        return previous
    if isinstance(seeds, int):
        return tuple(seeds + index for index in range(count))
    normalized = tuple(int(seed) for seed in seeds)
    if len(normalized) != count:
        raise ValueError(f"expected {count} seeds, got {len(normalized)}")
    return normalized
