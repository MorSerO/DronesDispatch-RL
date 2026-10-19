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


class RolloutBuffer:
    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        max_drones: int,
        drone_state_size: int,
        map_features: Tensor,
        drone_mask: Tensor,
    ) -> None:
        self.rollout_steps = rollout_steps
        self.num_envs = num_envs
        self.max_drones = max_drones
        self.device = map_features.device
        self.map_features = map_features
        self.drone_mask = drone_mask
        self.drones = torch.empty(
            (rollout_steps, num_envs, max_drones, drone_state_size),
            dtype=torch.float32,
            device=self.device,
        )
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
        self.values = torch.empty_like(self.rewards)
        self.advantages = torch.empty_like(self.rewards)
        self.returns = torch.empty_like(self.rewards)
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
    ) -> None:
        if self.position >= self.rollout_steps:
            raise RuntimeError("rollout buffer is full")
        index = self.position
        self.drones[index].copy_(drones)
        self.raw_actions[index].copy_(raw_actions)
        self.log_probabilities[index].copy_(log_probabilities)
        self.rewards[index].copy_(rewards)
        self.dones[index].copy_(dones)
        self.values[index].copy_(values)
        if teacher_actions is not None:
            if index > 0 and not self.has_teacher_actions:
                raise ValueError("teacher labels must cover the entire rollout")
            self.teacher_actions[index].copy_(teacher_actions)
            self.has_teacher_actions = True
        elif self.has_teacher_actions:
            raise ValueError("teacher labels must cover the entire rollout")
        self.position += 1

    def compute_gae(self, last_value: Tensor, gamma: float, gae_lambda: float) -> None:
        if self.position != self.rollout_steps:
            raise RuntimeError("cannot compute GAE before rollout buffer is full")
        last_advantage = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        for step in reversed(range(self.rollout_steps)):
            next_value = last_value if step == self.rollout_steps - 1 else self.values[step + 1]
            next_nonterminal = (~self.dones[step]).to(torch.float32)
            delta = self.rewards[step] + gamma * next_value * next_nonterminal - self.values[step]
            last_advantage = delta + gamma * gae_lambda * next_nonterminal * last_advantage
            self.advantages[step] = last_advantage
        self.returns.copy_(self.advantages + self.values)

    def minibatches(self, minibatch_size: int) -> Iterator[RolloutBatch]:
        total_samples = self.rollout_steps * self.num_envs
        permutation = torch.randperm(total_samples, device=self.device)
        flat_drones = self.drones.flatten(0, 1)
        flat_actions = self.raw_actions.flatten(0, 1)
        flat_log_probabilities = self.log_probabilities.flatten(0, 1)
        flat_values = self.values.flatten()
        flat_advantages = self.advantages.flatten()
        flat_returns = self.returns.flatten()
        for start in range(0, total_samples, minibatch_size):
            indices = permutation[start : start + minibatch_size]
            environment_indices = indices.remainder(self.num_envs)
            yield RolloutBatch(
                observation={
                    "map_feat": self.map_features[environment_indices],
                    "drones": flat_drones[indices],
                    "drone_mask": self.drone_mask[environment_indices],
                },
                raw_actions=flat_actions[indices],
                old_log_probabilities=flat_log_probabilities[indices],
                old_values=flat_values[indices],
                advantages=flat_advantages[indices],
                returns=flat_returns[indices],
                teacher_actions=(
                    self.teacher_actions.flatten(0, 1)[indices]
                    if self.has_teacher_actions else None
                ),
            )

    def clear(self) -> None:
        self.position = 0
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
    ) -> None:
        self.num_envs = num_envs
        self.map_features = map_features
        self.drone_mask = drone_mask
        self.drones = torch.empty(
            (rollout_steps, num_envs, max_drones, drone_state_size),
            dtype=torch.float32,
            device=map_features.device,
        )
        self.actions = torch.empty(
            (rollout_steps, num_envs, max_drones, 3),
            dtype=torch.float32,
            device=map_features.device,
        )
        self.position = 0

    def add(self, drones: Tensor, actions: Tensor) -> None:
        if self.position >= self.drones.shape[0]:
            raise RuntimeError("teacher buffer is full")
        self.drones[self.position].copy_(drones)
        self.actions[self.position].copy_(actions)
        self.position += 1

    def minibatches(self, minibatch_size: int) -> Iterator[tuple[dict[str, Tensor], Tensor]]:
        total_samples = self.position * self.num_envs
        permutation = torch.randperm(total_samples, device=self.drones.device)
        flat_drones = self.drones[: self.position].flatten(0, 1)
        flat_actions = self.actions[: self.position].flatten(0, 1)
        for start in range(0, total_samples, minibatch_size):
            indices = permutation[start : start + minibatch_size]
            environment_indices = indices.remainder(self.num_envs)
            yield (
                {
                    "map_feat": self.map_features[environment_indices],
                    "drones": flat_drones[indices],
                    "drone_mask": self.drone_mask[environment_indices],
                },
                flat_actions[indices],
            )

    def clear(self) -> None:
        self.position = 0
