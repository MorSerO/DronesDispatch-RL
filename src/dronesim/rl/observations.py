"""M1.1 observation assembly ready for later dynamics state injection."""

from __future__ import annotations

import torch
from torch import Tensor

from dronesim.maps.tensors import MapTensorBatch
from dronesim.rl.api import OBSERVATION_STATE_SIZE, BatchedObservation


class MapObservationBuilder:
    """Caches static map features and assembles the stable RL observation dict."""

    def __init__(
        self,
        maps: MapTensorBatch,
        max_drones: int,
        grid_size: int = 64,
        raster_chunk_size: int = 32,
    ) -> None:
        if max_drones <= 0:
            raise ValueError("max_drones must be positive")
        self.maps = maps
        self.max_drones = max_drones
        self.map_feat = maps.rasterize(grid_size=grid_size, chunk_size=raster_chunk_size)

    def build(
        self,
        drone_states: Tensor | None = None,
        drone_mask: Tensor | None = None,
    ) -> BatchedObservation:
        expected_state_shape = (
            self.maps.num_envs,
            self.max_drones,
            OBSERVATION_STATE_SIZE,
        )
        if drone_states is None:
            drone_states = torch.zeros(
                expected_state_shape,
                dtype=self.map_feat.dtype,
                device=self.map_feat.device,
            )
        if tuple(drone_states.shape) != expected_state_shape:
            actual_shape = tuple(drone_states.shape)
            raise ValueError(
                f"drone_states shape must be {expected_state_shape}, got {actual_shape}"
            )
        if drone_states.device != self.map_feat.device:
            raise ValueError("drone states and map features must be on the same device")

        expected_mask_shape = (self.maps.num_envs, self.max_drones)
        if drone_mask is None:
            drone_mask = torch.zeros(
                expected_mask_shape, dtype=torch.bool, device=self.map_feat.device
            )
        if tuple(drone_mask.shape) != expected_mask_shape or drone_mask.dtype != torch.bool:
            raise ValueError(f"drone_mask must be bool with shape {expected_mask_shape}")
        if drone_mask.device != self.map_feat.device:
            raise ValueError("drone mask and map features must be on the same device")

        return {"map_feat": self.map_feat, "drones": drone_states, "drone_mask": drone_mask}
