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
    collision_pairs: Tensor | None = None
    separation_pairs: Tensor | None = None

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
    *,
    previous_positions: Tensor | None = None,
    airborne_during_step: Tensor | None = None,
) -> SafetyEvents:
    start_positions = positions if previous_positions is None else previous_positions
    flight_active = (
        airborne if airborne_during_step is None else airborne_during_step
    ) & drone_mask
    radius = safety.drone_radius

    building_collision = (
        _segments_intersect_buildings(start_positions, positions, maps, radius) & flight_active
    )

    pair_active = flight_active[:, :, None] & flight_active[:, None, :]
    identity = torch.eye(positions.shape[1], dtype=torch.bool, device=positions.device).unsqueeze(0)
    collision_pairs = _pairwise_cylinder_overlap(
        start_positions,
        positions,
        radius * 2.0,
        radius * 2.0,
        pair_active,
        identity,
    )
    separation_pairs = _pairwise_cylinder_overlap(
        start_positions,
        positions,
        safety.minimum_horizontal_separation,
        safety.minimum_vertical_separation,
        pair_active,
        identity,
    )
    drone_collision = collision_pairs.any(dim=2) & drone_mask
    separation_violation = separation_pairs.any(dim=2) & drone_mask

    bounds = maps.bounds
    outside_end = (
        (positions[:, :, 0] < bounds[:, None, 0])
        | (positions[:, :, 0] > bounds[:, None, 2])
        | (positions[:, :, 1] < bounds[:, None, 1])
        | (positions[:, :, 1] > bounds[:, None, 3])
    )
    outside_start = (
        (start_positions[:, :, 0] < bounds[:, None, 0])
        | (start_positions[:, :, 0] > bounds[:, None, 2])
        | (start_positions[:, :, 1] < bounds[:, None, 1])
        | (start_positions[:, :, 1] > bounds[:, None, 3])
    )
    boundary_violation = (outside_end | outside_start) & drone_mask
    altitude_violation = (
        torch.maximum(start_positions[:, :, 2], positions[:, :, 2]) > dynamics.altitude_limit
    ) & drone_mask
    ground_collision = (
        (torch.minimum(start_positions[:, :, 2], positions[:, :, 2]) < -0.05)
        & airborne
        & drone_mask
    )
    no_fly_violation = (
        _segments_intersect_no_fly_zones(start_positions[:, :, :2], positions[:, :, :2], maps)
        & flight_active
    )

    return SafetyEvents(
        building_collision,
        drone_collision,
        ground_collision,
        boundary_violation,
        altitude_violation,
        no_fly_violation,
        separation_violation,
        collision_pairs=collision_pairs,
        separation_pairs=separation_pairs,
    )


def compute_separation_risk(
    start_positions: Tensor,
    end_positions: Tensor,
    flight_active: Tensor,
    safety: SafetyConfig,
    collision_pairs: Tensor,
    margin_m: float,
) -> Tensor:
    """Return `[B, N]` continuous separation risk intensity (split 0.5 per unordered pair).

    For each non-colliding active pair (i, j), evaluates closest approach along the
    motion step in normalized cylindrical coordinates `(R_h, R_z)` where
    `R_h = minimum_horizontal_separation + margin_m` and
    `R_z = minimum_vertical_separation + margin_m` (meters).
    """
    r_h = safety.minimum_horizontal_separation + margin_m
    r_z = safety.minimum_vertical_separation + margin_m
    if r_h <= 0.0 or r_z <= 0.0:
        return torch.zeros_like(start_positions[..., 0])

    rel0 = start_positions[:, :, None, :] - start_positions[:, None, :, :]
    rel1 = end_positions[:, :, None, :] - end_positions[:, None, :, :]
    scale = start_positions.new_tensor([1.0 / r_h, 1.0 / r_h, 1.0 / r_z])
    u0 = rel0 * scale
    du = (rel1 - rel0) * scale
    denom = (du * du).sum(dim=-1)
    moving = denom > 1e-12
    safe_denom = torch.where(moving, denom, torch.ones_like(denom))
    s_star = torch.where(
        moving,
        (-(u0 * du).sum(dim=-1) / safe_denom).clamp(0.0, 1.0),
        torch.zeros_like(denom),
    )
    u_min = u0 + s_star.unsqueeze(-1) * du
    rho_h = torch.linalg.vector_norm(u_min[..., :2], dim=-1)
    rho_z = u_min[..., 2].abs()
    pair_risk = (1.0 - rho_h).clamp(0.0, 1.0) * (1.0 - rho_z).clamp(0.0, 1.0)

    pair_active = flight_active[:, :, None] & flight_active[:, None, :]
    identity = torch.eye(
        start_positions.shape[1], dtype=torch.bool, device=start_positions.device
    ).unsqueeze(0)
    valid_pair = pair_active & ~identity & ~collision_pairs
    pair_risk = torch.where(valid_pair, pair_risk, torch.zeros_like(pair_risk))
    # Split each unordered pair symmetrically so summing over drones counts each pair once.
    return 0.5 * pair_risk.sum(dim=2)


def compute_no_fly_boundary_risk(
    start_xy: Tensor,
    end_xy: Tensor,
    flight_active: Tensor,
    maps: MapTensorBatch,
    no_fly_violation: Tensor,
    margin_m: float,
) -> Tensor:
    """Return `[B, N]` continuous no-fly boundary proximity risk in `[0, 1]`.

    Distance is the exact 2D segment-to-polygon-edge distance in meters over the step.
    Returns 0 when distance >= margin_m, when no no-fly zone exists, or on hard entry.
    """
    if margin_m <= 0.0:
        return torch.zeros_like(start_xy[..., 0])

    p0 = start_xy[:, None, None, :, :]
    p1 = end_xy[:, None, None, :, :]
    q1 = maps.no_fly_vertices[:, :, :, None, :]
    q2 = maps.no_fly_next_vertices[:, :, :, None, :]

    d1 = _point_to_segment_distance(p0, q1, q2)
    d2 = _point_to_segment_distance(p1, q1, q2)
    d3 = _point_to_segment_distance(q1, p0, p1)
    d4 = _point_to_segment_distance(q2, p0, p1)
    seg_dist = torch.minimum(torch.minimum(d1, d2), torch.minimum(d3, d4))

    valid_edge = maps.no_fly_edge_mask[:, :, :, None] & maps.no_fly_zone_mask[:, :, None, None]
    inf = torch.full_like(seg_dist, float("inf"))
    min_dist = torch.where(valid_edge, seg_dist, inf).amin(dim=2).amin(dim=1)
    risk = ((margin_m - min_dist) / margin_m).clamp(0.0, 1.0)
    active = flight_active & ~no_fly_violation
    return torch.where(active, risk, torch.zeros_like(risk))


def _point_to_segment_distance(point: Tensor, seg_a: Tensor, seg_b: Tensor) -> Tensor:
    ab = seg_b - seg_a
    ab_sq = (ab * ab).sum(dim=-1)
    non_zero = ab_sq > 1e-12
    safe_sq = torch.where(non_zero, ab_sq, torch.ones_like(ab_sq))
    t = (((point - seg_a) * ab).sum(dim=-1) / safe_sq).clamp(0.0, 1.0)
    t = torch.where(non_zero, t, torch.zeros_like(t))
    proj = seg_a + t.unsqueeze(-1) * ab
    return torch.linalg.vector_norm(point - proj, dim=-1)


def _pairwise_cylinder_overlap(
    start_positions: Tensor,
    end_positions: Tensor,
    horizontal_radius: float,
    vertical_radius: float,
    pair_active: Tensor,
    identity: Tensor,
) -> Tensor:
    """Return `[B, N, N]` mask where horizontal and vertical thresholds overlap for s in [0, 1]."""
    rel0 = start_positions[:, :, None, :] - start_positions[:, None, :, :]
    rel1 = end_positions[:, :, None, :] - end_positions[:, None, :, :]
    delta = rel1 - rel0

    r_h_sq = horizontal_radius * horizontal_radius
    start_hit = (
        (rel0[..., 0].square() + rel0[..., 1].square() < r_h_sq)
        & (rel0[..., 2].abs() < vertical_radius)
    )
    end_hit = (
        (rel1[..., 0].square() + rel1[..., 1].square() < r_h_sq)
        & (rel1[..., 2].abs() < vertical_radius)
    )

    a = delta[..., 0].square() + delta[..., 1].square()
    half_b = rel0[..., 0] * delta[..., 0] + rel0[..., 1] * delta[..., 1]
    c = rel0[..., 0].square() + rel0[..., 1].square() - r_h_sq
    moving_h = a > 1e-12
    safe_a = torch.where(moving_h, a, torch.ones_like(a))
    disc = half_b.square() - a * c
    sqrt_disc = torch.sqrt(disc.clamp_min(0.0))
    s1 = (-half_b - sqrt_disc) / safe_a
    s2 = (-half_b + sqrt_disc) / safe_a
    h_lo = torch.where(moving_h, s1.clamp(0.0, 1.0), torch.zeros_like(a))
    h_hi = torch.where(moving_h, s2.clamp(0.0, 1.0), torch.ones_like(a))
    # Require strict penetration depth R_h^2 - d_min^2 = disc / a > 1e-6 to ignore exact tangency.
    h_valid = torch.where(moving_h, (disc > 1e-6 * a) & (h_lo < h_hi), c < 0.0)

    dz = delta[..., 2]
    z0 = rel0[..., 2]
    moving_z = dz.abs() > 1e-9
    safe_dz = torch.where(moving_z, dz, torch.ones_like(dz))
    t1 = (-vertical_radius - z0) / safe_dz
    t2 = (vertical_radius - z0) / safe_dz
    v_lo = torch.where(moving_z, torch.minimum(t1, t2).clamp(0.0, 1.0), torch.zeros_like(dz))
    v_hi = torch.where(moving_z, torch.maximum(t1, t2).clamp(0.0, 1.0), torch.ones_like(dz))
    v_valid = torch.where(moving_z, v_lo < v_hi, z0.abs() < vertical_radius)

    overlap = h_valid & v_valid & (torch.maximum(h_lo, v_lo) < torch.minimum(h_hi, v_hi))
    return (overlap | start_hit | end_hit) & pair_active & ~identity


def _slab_interval(
    p0: Tensor,
    d: Tensor,
    box_min: Tensor,
    box_max: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    moving = d.abs() > 1e-9
    safe_d = torch.where(moving, d, torch.ones_like(d))
    u1 = (box_min - p0) / safe_d
    u2 = (box_max - p0) / safe_d
    t_lo = torch.where(moving, torch.minimum(u1, u2), torch.zeros_like(d))
    t_hi = torch.where(moving, torch.maximum(u1, u2), torch.ones_like(d))
    valid = torch.where(moving, torch.ones_like(moving), (p0 >= box_min) & (p0 <= box_max))
    return t_lo, t_hi, valid


def _segments_intersect_buildings(
    start_positions: Tensor,
    end_positions: Tensor,
    maps: MapTensorBatch,
    radius: float,
) -> Tensor:
    buildings = maps.buildings
    building_mask = maps.building_mask[:, :, None]
    p0 = start_positions[:, None, :, :]
    d = end_positions[:, None, :, :] - p0

    tx_lo, tx_hi, vx = _slab_interval(
        p0[..., 0], d[..., 0], buildings[:, :, None, 0] - radius, buildings[:, :, None, 2] + radius
    )
    ty_lo, ty_hi, vy = _slab_interval(
        p0[..., 1], d[..., 1], buildings[:, :, None, 1] - radius, buildings[:, :, None, 3] + radius
    )
    tz_lo, tz_hi, vz = _slab_interval(
        p0[..., 2],
        d[..., 2],
        torch.full_like(buildings[:, :, None, 4], -radius),
        buildings[:, :, None, 4] + radius,
    )
    t_enter = torch.maximum(
        torch.zeros_like(tx_lo), torch.maximum(tx_lo, torch.maximum(ty_lo, tz_lo))
    )
    t_exit = torch.minimum(
        torch.ones_like(tx_hi), torch.minimum(tx_hi, torch.minimum(ty_hi, tz_hi))
    )
    hit = vx & vy & vz & (t_enter <= t_exit) & building_mask
    return hit.any(dim=1)


def _segments_intersect_no_fly_zones(
    start_xy: Tensor,
    end_xy: Tensor,
    maps: MapTensorBatch,
) -> Tensor:
    start_in = _points_in_no_fly_zones(start_xy, maps)
    end_in = _points_in_no_fly_zones(end_xy, maps)

    p0 = start_xy[:, None, None, :, :]
    p1 = end_xy[:, None, None, :, :]
    r = p1 - p0
    q1 = maps.no_fly_vertices[:, :, :, None, :]
    q2 = maps.no_fly_next_vertices[:, :, :, None, :]
    u = q2 - q1
    w = q1 - p0

    denom = r[..., 0] * u[..., 1] - r[..., 1] * u[..., 0]
    w_cross_u = w[..., 0] * u[..., 1] - w[..., 1] * u[..., 0]
    w_cross_r = w[..., 0] * r[..., 1] - w[..., 1] * r[..., 0]

    non_parallel = denom.abs() > 1e-9
    safe_denom = torch.where(non_parallel, denom, torch.ones_like(denom))
    s = w_cross_u / safe_denom
    t = w_cross_r / safe_denom
    cross_hit = (s >= 0.0) & (s <= 1.0) & (t >= 0.0) & (t <= 1.0)

    u_norm = torch.linalg.vector_norm(u, dim=-1).clamp_min(1e-9)
    collinear = w_cross_u.abs() <= 1e-6 * u_norm
    overlap_x = (
        torch.maximum(torch.minimum(p0[..., 0], p1[..., 0]), torch.minimum(q1[..., 0], q2[..., 0]))
        <= torch.minimum(
            torch.maximum(p0[..., 0], p1[..., 0]), torch.maximum(q1[..., 0], q2[..., 0])
        )
        + 1e-6
    )
    overlap_y = (
        torch.maximum(torch.minimum(p0[..., 1], p1[..., 1]), torch.minimum(q1[..., 1], q2[..., 1]))
        <= torch.minimum(
            torch.maximum(p0[..., 1], p1[..., 1]), torch.maximum(q1[..., 1], q2[..., 1])
        )
        + 1e-6
    )
    collinear_hit = collinear & overlap_x & overlap_y
    edge_hit = (
        torch.where(non_parallel, cross_hit, collinear_hit)
        & maps.no_fly_edge_mask[:, :, :, None]
        & maps.no_fly_zone_mask[:, :, None, None]
    )
    return start_in | end_in | edge_hit.any(dim=2).any(dim=1)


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
