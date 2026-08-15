"""Vectorized safety and constraint checks for batched fleets."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from dronesim.maps.tensors import MapTensorBatch
from dronesim.sim.config import DynamicsConfig, SafetyConfig


@dataclass(frozen=True, slots=True)
class SafetyEvents:
    building_collision: Tensor
    drone_collision: Tensor
    ground_collision: Tensor
    boundary_violation: Tensor
    altitude_violation: Tensor
    no_fly_violation: Tensor
    separation_violation: Tensor

    @property
    def collision(self) -> Tensor:
        return self.building_collision | self.drone_collision | self.ground_collision

    def as_dict(self) -> dict[str, Tensor]:
        return {
            "building_collision": self.building_collision,
            "drone_collision": self.drone_collision,
            "ground_collision": self.ground_collision,
            "boundary_violation": self.boundary_violation,
            "altitude_violation": self.altitude_violation,
            "no_fly_violation": self.no_fly_violation,
            "separation_violation": self.separation_violation,
            "collision": self.collision,
        }


def detect_safety_events(
    positions: Tensor,
    drone_mask: Tensor,
    airborne: Tensor,
    maps: MapTensorBatch,
    dynamics: DynamicsConfig,
    safety: SafetyConfig,
) -> SafetyEvents:
    radius = safety.drone_radius
    buildings = maps.buildings
    building_mask = maps.building_mask[:, :, None]
    x = positions[:, None, :, 0]
    y = positions[:, None, :, 1]
    z = positions[:, None, :, 2]
    inside_building = (
        (x >= buildings[:, :, None, 0] - radius)
        & (x <= buildings[:, :, None, 2] + radius)
        & (y >= buildings[:, :, None, 1] - radius)
        & (y <= buildings[:, :, None, 3] + radius)
        & (z - radius <= buildings[:, :, None, 4])
        & (z + radius >= 0.0)
        & building_mask
    )
    building_collision = inside_building.any(dim=1) & airborne & drone_mask

    delta_xy = positions[:, :, None, :2] - positions[:, None, :, :2]
    horizontal_distance = torch.linalg.vector_norm(delta_xy, dim=-1)
    vertical_distance = (positions[:, :, None, 2] - positions[:, None, :, 2]).abs()
    pair_active = airborne[:, :, None] & airborne[:, None, :]
    identity = torch.eye(positions.shape[1], dtype=torch.bool, device=positions.device).unsqueeze(0)
    collision_pairs = (
        (horizontal_distance < radius * 2.0)
        & (vertical_distance < radius * 2.0)
        & pair_active
        & ~identity
    )
    separation_pairs = (
        (horizontal_distance < safety.minimum_horizontal_separation)
        & (vertical_distance < safety.minimum_vertical_separation)
        & pair_active
        & ~identity
    )
    drone_collision = collision_pairs.any(dim=2) & drone_mask
    separation_violation = separation_pairs.any(dim=2) & drone_mask

    bounds = maps.bounds
    boundary_violation = (
        (positions[:, :, 0] < bounds[:, None, 0])
        | (positions[:, :, 0] > bounds[:, None, 2])
        | (positions[:, :, 1] < bounds[:, None, 1])
        | (positions[:, :, 1] > bounds[:, None, 3])
    ) & drone_mask
    altitude_violation = (positions[:, :, 2] > dynamics.altitude_limit) & drone_mask
    ground_collision = (positions[:, :, 2] < -0.05) & airborne & drone_mask
    no_fly_violation = _points_in_no_fly_zones(positions[:, :, :2], maps) & airborne

    return SafetyEvents(
        building_collision,
        drone_collision,
        ground_collision,
        boundary_violation,
        altitude_violation,
        no_fly_violation,
        separation_violation,
    )


def _points_in_no_fly_zones(points: Tensor, maps: MapTensorBatch) -> Tensor:
    vertices = maps.no_fly_vertices
    next_vertices = maps.no_fly_next_vertices
    px = points[:, None, None, :, 0]
    py = points[:, None, None, :, 1]
    x1 = vertices[:, :, :, None, 0]
    y1 = vertices[:, :, :, None, 1]
    x2 = next_vertices[:, :, :, None, 0]
    y2 = next_vertices[:, :, :, None, 1]
    delta_y = y2 - y1
    denominator = torch.where(
        delta_y.abs() > torch.finfo(points.dtype).eps,
        delta_y,
        torch.ones((), dtype=points.dtype, device=points.device),
    )
    crosses = (
        ((y1 > py) != (y2 > py))
        & (px < (x2 - x1) * (py - y1) / denominator + x1)
        & maps.no_fly_edge_mask[:, :, :, None]
    )
    inside = (crosses.sum(dim=2) % 2 == 1) & maps.no_fly_zone_mask[:, :, None]
    return inside.any(dim=1)
