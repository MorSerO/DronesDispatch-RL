"""GPU rollout storage with GAE and static-map-aware minibatching."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(slots=True)
class RolloutBatch:
    observation: dict[str, Tensor]
    raw_actions: Tensor
    old_log_probabilities: Tensor
    old_values: Tensor
    advantages: Tensor
    returns: Tensor
    teacher_actions: Tensor | None = None
    short_returns: Tensor | None = None
    short_valid: Tensor | None = None
    old_agent_values: Tensor | None = None
    agent_advantages: Tensor | None = None
    agent_returns: Tensor | None = None
    old_cost_values: Tensor | None = None
    cost_advantages: Tensor | None = None
    cost_returns: Tensor | None = None


def short_targets(
    rewards: Tensor,
    dones: Tensor,
    horizon: int,
    *,
    truncated: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Sum the next H rewards, stopping at true termination and masking truncated tails."""
    if not 1 <= horizon <= rewards.shape[0]:
        raise ValueError("short horizon must be within the rollout")
    steps, batch = rewards.shape
    time = torch.arange(steps, device=rewards.device)[:, None].expand(-1, batch)
    if truncated is None:
        terminated = dones
        trunc_mask = torch.zeros_like(dones)
    else:
        trunc_mask = truncated
        terminated = dones & ~trunc_mask
    term_ends = torch.where(terminated, time + 1, steps + 1)
    trunc_ends = torch.where(trunc_mask, time + 1, steps + 1)
    first_term = term_ends.flip(0).cummin(0).values.flip(0)
    first_trunc = trunc_ends.flip(0).cummin(0).values.flip(0)
    first_end = torch.minimum(first_term, first_trunc)
    stop = torch.minimum(time + horizon, first_end)
    prefix = torch.cat((rewards.new_zeros(1, batch), rewards.cumsum(0)))
    targets = prefix.gather(0, stop.clamp_max(steps)) - prefix[:-1]
    full_window = (time + horizon <= first_end) & (time + horizon <= steps)
    true_terminal_within = (
        (first_term < time + horizon) & (first_term <= first_trunc) & (first_term <= steps)
    )
    return targets, full_window | true_terminal_within


class RolloutBuffer:
    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        max_drones: int,
        drone_state_size: int,
        map_features: Tensor,
        drone_mask: Tensor,
        *,
        per_agent: bool = False,
        local_obs_grid_size: int = 0,
        track_cost: bool = False,
    ) -> None:
        self.rollout_steps = rollout_steps
        self.num_envs = num_envs
        self.max_drones = max_drones
        self.per_agent = per_agent
        self.local_obs_grid_size = local_obs_grid_size
        self.track_cost = track_cost
        self.device = map_features.device
        self.map_features = map_features
        self.drone_mask = drone_mask
        self.drones = torch.empty(
            (rollout_steps, num_envs, max_drones, drone_state_size),
            dtype=torch.float32,
            device=self.device,
        )
        if local_obs_grid_size > 0:
            self.local_maps: Tensor | None = torch.empty(
                (
                    rollout_steps,
                    num_envs,
                    max_drones,
                    map_features.shape[1],
                    local_obs_grid_size,
                    local_obs_grid_size,
                ),
                dtype=torch.float32,
                device=self.device,
            )
        else:
            self.local_maps = None
        self.raw_actions = torch.empty(
            (rollout_steps, num_envs, max_drones, 3),
            dtype=torch.float32,
            device=self.device,
        )
        self.teacher_actions = torch.empty_like(self.raw_actions)
        self.has_teacher_actions = False
        self.log_probabilities = torch.empty(
            (rollout_steps, num_envs, max_drones),
            dtype=torch.float32,
            device=self.device,
        )
        self.rewards = torch.empty(
            (rollout_steps, num_envs), dtype=torch.float32, device=self.device
        )
        self.dones = torch.empty((rollout_steps, num_envs), dtype=torch.bool, device=self.device)
        self.terminated = torch.zeros_like(self.dones)
        self.truncated = torch.zeros_like(self.dones)
        self.truncated_bootstrap_values = torch.zeros_like(self.rewards)
        self.values = torch.empty_like(self.rewards)
        self.advantages = torch.empty_like(self.rewards)
        self.returns = torch.empty_like(self.rewards)
        self.short_returns: Tensor | None = None
        self.short_valid: Tensor | None = None
        if per_agent:
            agent_shape = (rollout_steps, num_envs, max_drones)
            self.agent_rewards: Tensor | None = torch.zeros(
                agent_shape, dtype=torch.float32, device=self.device
            )
            self.agent_values: Tensor | None = torch.zeros(
                agent_shape, dtype=torch.float32, device=self.device
            )
            self.agent_advantages: Tensor | None = torch.zeros(
                agent_shape, dtype=torch.float32, device=self.device
            )
            self.agent_returns: Tensor | None = torch.zeros(
                agent_shape, dtype=torch.float32, device=self.device
            )
            self.agent_truncated_bootstrap_values: Tensor | None = torch.zeros(
                agent_shape, dtype=torch.float32, device=self.device
            )
        else:
            self.agent_rewards = None
            self.agent_values = None
            self.agent_advantages = None
            self.agent_returns = None
            self.agent_truncated_bootstrap_values = None
        if track_cost:
            self.costs: Tensor | None = torch.zeros_like(self.rewards)
            self.cost_values: Tensor | None = torch.zeros_like(self.rewards)
            self.cost_advantages: Tensor | None = torch.zeros_like(self.rewards)
            self.cost_returns: Tensor | None = torch.zeros_like(self.rewards)
            self.cost_truncated_bootstrap_values: Tensor | None = torch.zeros_like(self.rewards)
        else:
            self.costs = None
            self.cost_values = None
            self.cost_advantages = None
            self.cost_returns = None
            self.cost_truncated_bootstrap_values = None
        self.position = 0

    def add(
        self,
        drones: Tensor,
        raw_actions: Tensor,
        log_probabilities: Tensor,
        rewards: Tensor,
        dones: Tensor,
        values: Tensor,
        teacher_actions: Tensor | None = None,
        *,
        terminated: Tensor | None = None,
        truncated: Tensor | None = None,
        truncated_bootstrap_values: Tensor | None = None,
        agent_rewards: Tensor | None = None,
        agent_values: Tensor | None = None,
        agent_truncated_bootstrap_values: Tensor | None = None,
        local_maps: Tensor | None = None,
        costs: Tensor | None = None,
        cost_values: Tensor | None = None,
        cost_truncated_bootstrap_values: Tensor | None = None,
    ) -> None:
        if self.position >= self.rollout_steps:
            raise RuntimeError("rollout buffer is full")
        index = self.position
        self.drones[index].copy_(drones)
        if self.local_maps is not None:
            if local_maps is None:
                raise ValueError("rollout buffer configured with local_maps requires local_maps")
            self.local_maps[index].copy_(local_maps)
        self.raw_actions[index].copy_(raw_actions)
        self.log_probabilities[index].copy_(log_probabilities)
        self.rewards[index].copy_(rewards)
        self.dones[index].copy_(dones)
        if terminated is None and truncated is None:
            self.terminated[index].copy_(dones)
            self.truncated[index].zero_()
        else:
            term = dones & ~truncated if terminated is None else terminated
            trunc = dones & ~term if truncated is None else truncated
            self.terminated[index].copy_(term)
            self.truncated[index].copy_(trunc)
        if truncated_bootstrap_values is not None:
            self.truncated_bootstrap_values[index].copy_(truncated_bootstrap_values)
        else:
            self.truncated_bootstrap_values[index].zero_()
        self.values[index].copy_(values)
        if self.per_agent:
            assert self.agent_rewards is not None
            assert self.agent_values is not None
            assert self.agent_truncated_bootstrap_values is not None
            if agent_rewards is None or agent_values is None:
                raise ValueError("per-agent rollout buffer requires agent_rewards and agent_values")
            mask_f = self.drone_mask.to(torch.float32)
            self.agent_rewards[index].copy_(agent_rewards.float() * mask_f)
            self.agent_values[index].copy_(agent_values.float() * mask_f)
            if agent_truncated_bootstrap_values is not None:
                self.agent_truncated_bootstrap_values[index].copy_(
                    agent_truncated_bootstrap_values.float() * mask_f
                )
            else:
                self.agent_truncated_bootstrap_values[index].zero_()
        if self.track_cost:
            assert self.costs is not None
            assert self.cost_values is not None
            assert self.cost_truncated_bootstrap_values is not None
            if costs is not None:
                self.costs[index].copy_(costs.float())
            else:
                self.costs[index].zero_()
            if cost_values is not None:
                self.cost_values[index].copy_(cost_values.float())
            else:
                self.cost_values[index].zero_()
            if cost_truncated_bootstrap_values is not None:
                self.cost_truncated_bootstrap_values[index].copy_(
                    cost_truncated_bootstrap_values.float()
                )
            else:
                self.cost_truncated_bootstrap_values[index].zero_()
        if teacher_actions is not None:
            if index > 0 and not self.has_teacher_actions:
                raise ValueError("teacher labels must cover the entire rollout")
            self.teacher_actions[index].copy_(teacher_actions)
            self.has_teacher_actions = True
        elif self.has_teacher_actions:
            raise ValueError("teacher labels must cover the entire rollout")
        self.position += 1

    def compute_gae(
        self,
        last_value: Tensor,
        gamma: float,
        gae_lambda: float,
        auxiliary_horizon: int = 0,
        *,
        last_agent_values: Tensor | None = None,
        last_cost_value: Tensor | None = None,
    ) -> None:
        if self.position != self.rollout_steps:
            raise RuntimeError("cannot compute GAE before rollout buffer is full")
        last_advantage = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        for step in reversed(range(self.rollout_steps)):
            next_rollout_value = (
                last_value if step == self.rollout_steps - 1 else self.values[step + 1]
            )
            episode_end = self.terminated[step] | self.truncated[step]
            gae_continue = (~episode_end).to(torch.float32)
            # True termination zeroes bootstrap; external truncation uses pre-reset V(s_final);
            # both block cross-episode GAE propagation.
            next_value = torch.where(
                self.truncated[step],
                self.truncated_bootstrap_values[step],
                next_rollout_value * gae_continue,
            )
            delta = self.rewards[step] + gamma * next_value - self.values[step]
            last_advantage = delta + gamma * gae_lambda * gae_continue * last_advantage
            self.advantages[step] = last_advantage
        self.returns.copy_(self.advantages + self.values)
        if self.per_agent:
            assert self.agent_rewards is not None
            assert self.agent_values is not None
            assert self.agent_advantages is not None
            assert self.agent_returns is not None
            assert self.agent_truncated_bootstrap_values is not None
            if last_agent_values is None:
                raise ValueError("per-agent GAE requires last_agent_values")
            mask_f = self.drone_mask.to(torch.float32)
            last_agent_adv = torch.zeros(
                (self.num_envs, self.max_drones), dtype=torch.float32, device=self.device
            )
            for step in reversed(range(self.rollout_steps)):
                next_rollout_av = (
                    last_agent_values.float()
                    if step == self.rollout_steps - 1
                    else self.agent_values[step + 1]
                )
                episode_end = (self.terminated[step] | self.truncated[step])[:, None]
                gae_continue = (~episode_end).to(torch.float32) * mask_f
                next_av = (
                    torch.where(
                        self.truncated[step][:, None],
                        self.agent_truncated_bootstrap_values[step],
                        next_rollout_av * (~episode_end).to(torch.float32),
                    )
                    * mask_f
                )
                delta_a = (
                    self.agent_rewards[step] + gamma * next_av - self.agent_values[step]
                ) * mask_f
                last_agent_adv = (
                    delta_a + gamma * gae_lambda * gae_continue * last_agent_adv
                ) * mask_f
                self.agent_advantages[step] = last_agent_adv
            self.agent_returns.copy_((self.agent_advantages + self.agent_values) * mask_f)
        if self.track_cost:
            assert self.costs is not None
            assert self.cost_values is not None
            assert self.cost_advantages is not None
            assert self.cost_returns is not None
            assert self.cost_truncated_bootstrap_values is not None
            last_cv = (
                torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
                if last_cost_value is None
                else last_cost_value.float()
            )
            last_c_adv = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            for step in reversed(range(self.rollout_steps)):
                next_rollout_cv = (
                    last_cv if step == self.rollout_steps - 1 else self.cost_values[step + 1]
                )
                episode_end = self.terminated[step] | self.truncated[step]
                gae_continue = (~episode_end).to(torch.float32)
                next_cv = torch.where(
                    self.truncated[step],
                    self.cost_truncated_bootstrap_values[step],
                    next_rollout_cv * gae_continue,
                )
                delta_c = self.costs[step] + gamma * next_cv - self.cost_values[step]
                last_c_adv = delta_c + gamma * gae_lambda * gae_continue * last_c_adv
                self.cost_advantages[step] = last_c_adv
            self.cost_returns.copy_(self.cost_advantages + self.cost_values)
        if auxiliary_horizon:
            self.short_returns, self.short_valid = short_targets(
                self.rewards,
                self.terminated | self.truncated,
                auxiliary_horizon,
                truncated=self.truncated,
            )

    def minibatches(self, minibatch_size: int) -> Iterator[RolloutBatch]:
        total_samples = self.rollout_steps * self.num_envs
        permutation = torch.randperm(total_samples, device=self.device)
        flat_drones = self.drones.flatten(0, 1)
        flat_local_maps = self.local_maps.flatten(0, 1) if self.local_maps is not None else None
        flat_actions = self.raw_actions.flatten(0, 1)
        flat_log_probabilities = self.log_probabilities.flatten(0, 1)
        flat_values = self.values.flatten()
        flat_advantages = self.advantages.flatten()
        flat_returns = self.returns.flatten()
        flat_agent_values = (
            self.agent_values.flatten(0, 1) if self.agent_values is not None else None
        )
        flat_agent_advantages = (
            self.agent_advantages.flatten(0, 1) if self.agent_advantages is not None else None
        )
        flat_agent_returns = (
            self.agent_returns.flatten(0, 1) if self.agent_returns is not None else None
        )
        flat_cost_values = self.cost_values.flatten() if self.cost_values is not None else None
        flat_cost_advantages = (
            self.cost_advantages.flatten() if self.cost_advantages is not None else None
        )
        flat_cost_returns = self.cost_returns.flatten() if self.cost_returns is not None else None
        for start in range(0, total_samples, minibatch_size):
            indices = permutation[start : start + minibatch_size]
            environment_indices = indices.remainder(self.num_envs)
            obs: dict[str, Tensor] = {
                "map_feat": self.map_features[environment_indices],
                "drones": flat_drones[indices],
                "drone_mask": self.drone_mask[environment_indices],
            }
            if flat_local_maps is not None:
                obs["local_map"] = flat_local_maps[indices]
            yield RolloutBatch(
                observation=obs,
                raw_actions=flat_actions[indices],
                old_log_probabilities=flat_log_probabilities[indices],
                old_values=flat_values[indices],
                advantages=flat_advantages[indices],
                returns=flat_returns[indices],
                short_returns=(
                    self.short_returns.flatten()[indices]
                    if self.short_returns is not None else None
                ),
                short_valid=(
                    self.short_valid.flatten()[indices] if self.short_valid is not None else None
                ),
                teacher_actions=(
                    self.teacher_actions.flatten(0, 1)[indices]
                    if self.has_teacher_actions else None
                ),
                old_agent_values=(
                    flat_agent_values[indices] if flat_agent_values is not None else None
                ),
                agent_advantages=(
                    flat_agent_advantages[indices] if flat_agent_advantages is not None else None
                ),
                agent_returns=(
                    flat_agent_returns[indices] if flat_agent_returns is not None else None
                ),
                old_cost_values=(
                    flat_cost_values[indices] if flat_cost_values is not None else None
                ),
                cost_advantages=(
                    flat_cost_advantages[indices] if flat_cost_advantages is not None else None
                ),
                cost_returns=(
                    flat_cost_returns[indices] if flat_cost_returns is not None else None
                ),
            )

    def clear(self) -> None:
        self.position = 0
        self.short_returns = self.short_valid = None
        self.has_teacher_actions = False


class TeacherBuffer:
    """Store teacher-labeled states without treating them as PPO rollouts."""

    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        max_drones: int,
        drone_state_size: int,
        map_features: Tensor,
        drone_mask: Tensor,
        *,
        local_obs_grid_size: int = 0,
    ) -> None:
        self.num_envs = num_envs
        self.map_features = map_features
        self.drone_mask = drone_mask
        self.drones = torch.empty(
            (rollout_steps, num_envs, max_drones, drone_state_size),
            dtype=torch.float32,
            device=map_features.device,
        )
        if local_obs_grid_size > 0:
            self.local_maps: Tensor | None = torch.empty(
                (
                    rollout_steps,
                    num_envs,
                    max_drones,
                    map_features.shape[1],
                    local_obs_grid_size,
                    local_obs_grid_size,
                ),
                dtype=torch.float32,
                device=map_features.device,
            )
        else:
            self.local_maps = None
        self.actions = torch.empty(
            (rollout_steps, num_envs, max_drones, 3),
            dtype=torch.float32,
            device=map_features.device,
        )
        self.position = 0

    def add(
        self, drones: Tensor, actions: Tensor, *, local_maps: Tensor | None = None
    ) -> None:
        if self.position >= self.drones.shape[0]:
            raise RuntimeError("teacher buffer is full")
        self.drones[self.position].copy_(drones)
        if self.local_maps is not None:
            if local_maps is None:
                raise ValueError("teacher buffer configured with local_maps requires local_maps")
            self.local_maps[self.position].copy_(local_maps)
        self.actions[self.position].copy_(actions)
        self.position += 1

    def minibatches(self, minibatch_size: int) -> Iterator[tuple[dict[str, Tensor], Tensor]]:
        total_samples = self.position * self.num_envs
        permutation = torch.randperm(total_samples, device=self.drones.device)
        flat_drones = self.drones[: self.position].flatten(0, 1)
        flat_local_maps = (
            self.local_maps[: self.position].flatten(0, 1)
            if self.local_maps is not None
            else None
        )
        flat_actions = self.actions[: self.position].flatten(0, 1)
        for start in range(0, total_samples, minibatch_size):
            indices = permutation[start : start + minibatch_size]
            environment_indices = indices.remainder(self.num_envs)
            obs: dict[str, Tensor] = {
                "map_feat": self.map_features[environment_indices],
                "drones": flat_drones[indices],
                "drone_mask": self.drone_mask[environment_indices],
            }
            if flat_local_maps is not None:
                obs["local_map"] = flat_local_maps[indices]
            yield obs, flat_actions[indices]

    def clear(self) -> None:
        self.position = 0
