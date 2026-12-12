"""Backend-neutral, Gymnasium-style tensor environment contract."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NotRequired, Protocol, TypedDict, runtime_checkable

from torch import Tensor

MAP_CHANNELS = 4
MAP_GRID_SIZE = 64
OBSERVATION_STATE_SIZE = 22
ACTION_SIZE = 3


class BatchedObservation(TypedDict):
    map_feat: Tensor  # [B, 4, 64, 64]
    drones: Tensor  # [B, N, 22]
    drone_mask: Tensor  # [B, N], permits variable fleet sizes without shape churn
    local_map: NotRequired[Tensor]  # [B, N, 4, G, G], optional egocentric local patch


@runtime_checkable
class RLVectorEnv(Protocol):
    """Contract that M1.2+ simulation backends must implement."""

    num_envs: int
    max_drones: int

    def reset(
        self, seeds: int | Sequence[int] | None = None
    ) -> tuple[BatchedObservation, dict[str, Any]]: ...

    def step(
        self, actions: Tensor
    ) -> tuple[BatchedObservation, Tensor, Tensor, dict[str, Any]]: ...

    def render(self, mode: str = "rgb_array") -> Any: ...

    def close(self) -> None: ...


def validate_actions(
    actions: Tensor,
    num_envs: int,
    max_drones: int,
    drone_mask: Tensor | None = None,
) -> None:
    """Fail early at the policy/simulator boundary with actionable errors."""

    expected = (num_envs, max_drones, ACTION_SIZE)
    if tuple(actions.shape) != expected:
        raise ValueError(f"actions shape must be {expected}, got {tuple(actions.shape)}")
    if not actions.is_floating_point():
        raise TypeError("actions must use a floating-point dtype")
    if not actions.isfinite().all().item():
        raise ValueError("actions contain NaN or infinity")
    if drone_mask is not None:
        if tuple(drone_mask.shape) != (num_envs, max_drones):
            raise ValueError("drone_mask shape does not match actions")
        if drone_mask.device != actions.device:
            raise ValueError("actions and drone_mask must be on the same device")
