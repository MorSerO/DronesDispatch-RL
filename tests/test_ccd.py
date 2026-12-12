"""Tests for continuous collision detection (CCD) across physical steps."""

from __future__ import annotations

import math

import torch

from dronesim.maps import ManualMapBuilder, MapBounds
from dronesim.sim import FleetScenario, TensorDroneEnv, TransportTask
from dronesim.sim.config import DynamicsConfig, SafetyConfig, SimulatorConfig
from dronesim.sim.env import FlightPhase


def _open_map() -> object:
    return (
        ManualMapBuilder(MapBounds(0, 0, 200, 200), name="ccd-open")
        .add_pad(0, 10, 10)
        .add_pad(1, 190, 190)
        .add_pad(2, 10, 190)
        .add_pad(3, 190, 10)
        .build()
    )


def _two_drone_env(map_data=None, *, safety: SafetyConfig | None = None) -> TensorDroneEnv:
    m = map_data or _open_map()
    scenario = FleetScenario(
        m,
        (0, 1),
        (
            TransportTask(0, 0, 1, deadline=100.0, drone_id=0),
            TransportTask(1, 1, 0, deadline=100.0, drone_id=1),
        ),
    )
    config = SimulatorConfig(
        dynamics=DynamicsConfig(
            horizontal_acceleration_max=1000.0,
            vertical_acceleration_max=1000.0,
            yaw_rate_max=100.0,
        ),
        safety=safety or SafetyConfig(),
    )
    return TensorDroneEnv([scenario], config=config, device="cpu")


def test_ccd_head_on_pass_regression_detects_midstep_collision() -> None:
    """Two drones passing at midpoint 1.5m (< 2.0m) with endpoints 2.193m (> 2.0m)."""
    env = _two_drone_env()
    try:
        env.positions[0, 0] = torch.tensor([49.2, 50.0, 20.0])
        env.positions[0, 1] = torch.tensor([50.8, 51.5, 20.0])
        env.velocities[0, 0] = torch.tensor([16.0, 0.0, 0.0])
        env.velocities[0, 1] = torch.tensor([-16.0, 0.0, 0.0])
        env.yaw[0, 0] = 0.0
        env.yaw[0, 1] = math.pi
        env.phase.fill_(FlightPhase.CRUISE)
        actions = torch.tensor([[[0.0, 16.0, 0.0], [math.pi, 16.0, 0.0]]])
        _, _, done, info = env.step(actions)
        assert info["events"]["drone_collision"][0].all().item()
        assert info["events"]["separation_violation"][0].all().item()
        assert done.item()
        assert env.collision_count.item() == 2
    finally:
        env.close()


def test_ccd_staggered_crossing_no_collision() -> None:
    """Paths cross geometrically in XY, but drones pass the intersection at different times."""
    env = _two_drone_env()
    try:
        # Drone 0 starts at (50, 50) going +x at 20 m/s -> (52, 50).
        # Drone 1 starts at (50, 46) going +y at 20 m/s -> (50, 48).
        # Paths are perpendicular toward (50, 50); min dist at s=0.5 is sqrt(1^2 + 3^2) = 3.16m > 2.
        # Separation threshold is 5m so separation IS violated, collision is NOT.
        env.positions[0, 0] = torch.tensor([50.0, 50.0, 20.0])
        env.positions[0, 1] = torch.tensor([50.0, 46.0, 20.0])
        env.velocities[0, 0] = torch.tensor([20.0, 0.0, 0.0])
        env.velocities[0, 1] = torch.tensor([0.0, 20.0, 0.0])
        env.yaw[0, 0] = 0.0
        env.yaw[0, 1] = math.pi / 2.0
        env.phase.fill_(FlightPhase.CRUISE)
        actions = torch.tensor([[[0.0, 20.0, 0.0], [math.pi / 2.0, 20.0, 0.0]]])
        _, _, done, info = env.step(actions)
        assert not info["events"]["drone_collision"].any().item()
        assert info["events"]["separation_violation"][0].all().item()
        assert not done.item()
    finally:
        env.close()


def test_ccd_stationary_and_takeoff_and_collision_during_touchdown() -> None:
    """Stationary inside/outside, takeoff from shared pad, and collision before touchdown."""
    # Stationary within collision radius -> detected
    env_stat = _two_drone_env()
    try:
        env_stat.positions[0, 0] = torch.tensor([50.0, 50.0, 20.0])
        env_stat.positions[0, 1] = torch.tensor([51.0, 50.0, 20.0])
        env_stat.phase.fill_(FlightPhase.CRUISE)
        _, _, done, info = env_stat.step(torch.zeros(1, 2, 3))
        assert info["events"]["drone_collision"][0].all().item()
        assert done.item()
    finally:
        env_stat.close()

    # Two drones on same pad: one lifts off, one stays grounded -> safe; both lift off -> collision
    m = _open_map()
    s_shared = FleetScenario(
        m,
        (0, 0),
        (
            TransportTask(0, 0, 1, deadline=100.0, drone_id=0),
            TransportTask(1, 0, 1, deadline=100.0, drone_id=1),
        ),
    )
    env_takeoff = TensorDroneEnv([s_shared], device="cpu")
    try:
        _, _, done, info = env_takeoff.step(torch.tensor([[[0.0, 0.0, 2.0], [0.0, 0.0, 0.0]]]))
        assert not info["events"]["drone_collision"].any().item()
        assert not done.item()
        env_takeoff.reset()
        _, _, done, info = env_takeoff.step(torch.tensor([[[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]]]))
        assert info["events"]["drone_collision"][0].all().item()
        assert done.item()
    finally:
        env_takeoff.close()

    # Collision with another airborne drone during touchdown approach prevents task completion
    env_land = _two_drone_env()
    try:
        env_land.positions[0, 0] = torch.tensor([188.0, 190.0, 0.2])
        env_land.positions[0, 1] = torch.tensor([189.0, 190.0, 0.2])
        env_land.velocities[0, 0] = torch.tensor([20.0, 0.0, -1.0])
        env_land.velocities[0, 1] = torch.tensor([0.0, 0.0, 0.0])
        env_land.yaw.fill_(0.0)
        env_land.phase.fill_(FlightPhase.CRUISE)
        _, _, done, info = env_land.step(torch.tensor([[[0.0, 20.0, -1.0], [0.0, 0.0, 0.0]]]))
        assert info["events"]["drone_collision"][0].all().item()
        assert not info["events"]["task_complete"][0, 0].item()
        assert done.item()
    finally:
        env_land.close()


def test_ccd_disjoint_horizontal_and_vertical_danger_intervals_no_collision() -> None:
    """Horizontal danger occurs in [0, 0.2], vertical danger occurs in [0.8, 1.0]: no collision."""
    env = _two_drone_env(
        safety=SafetyConfig(
            drone_radius=1.0,
            minimum_horizontal_separation=2.0,
            minimum_vertical_separation=2.0,
        )
    )
    try:
        # Horizontal: p0_x=50 -> 52 (v=+20), p1_x=50 -> 48 (v=-20).
        # |dx(s)| = 4*s < 2.0 iff s in [0, 0.5).
        # Vertical: p0_z=20 -> 20.5 (v=+5), p1_z=22.4 -> 21.9 (v=-5).
        # Wait: dz(s) = 2.4 - 1.0*s -> < 2.0 iff s > 0.4 -> overlaps!
        # Let's make |dx(s)| < 2 for s in [0, 0.25) and |dz(s)| < 2 for s in (0.7, 1.0]:
        # dx0 = 1.0, dvx = +4.0 => dx(s)=1+4s < 2 iff s < 0.25.
        # dz0 = 2.7, dvz = -1.0 => dz(s)=2.7-1.0s < 2 iff s > 0.7.
        env.positions[0, 0] = torch.tensor([51.0, 50.0, 20.0])
        env.positions[0, 1] = torch.tensor([50.0, 50.0, 22.7])
        env.velocities[0, 0] = torch.tensor([20.0, 0.0, 5.0])
        env.velocities[0, 1] = torch.tensor([-20.0, 0.0, -5.0])
        env.yaw[0, 0] = 0.0
        env.yaw[0, 1] = math.pi
        env.phase.fill_(FlightPhase.CRUISE)
        actions = torch.tensor([[[0.0, 20.0, 5.0], [math.pi, 20.0, -5.0]]])
        _, _, done, info = env.step(actions)
        assert not info["events"]["drone_collision"].any().item()
        assert not done.item()
    finally:
        env.close()


def test_ccd_parallel_and_tangent_pairs_behave_accurately() -> None:
    """Parallel drones at exactly 2.0m (tangent/boundary) do not trigger strict < 2.0 collision."""
    env = _two_drone_env()
    try:
        env.positions[0, 0] = torch.tensor([50.0, 50.0, 20.0])
        env.positions[0, 1] = torch.tensor([50.0, 52.0, 20.0])
        env.velocities[0, 0] = torch.tensor([10.0, 0.0, 0.0])
        env.velocities[0, 1] = torch.tensor([10.0, 0.0, 0.0])
        env.yaw.fill_(0.0)
        env.phase.fill_(FlightPhase.CRUISE)
        actions = torch.tensor([[[0.0, 10.0, 0.0], [0.0, 10.0, 0.0]]])
        _, _, done, info = env.step(actions)
        assert not info["events"]["drone_collision"].any().item()
        assert info["events"]["separation_violation"][0].all().item()
        assert not done.item()
    finally:
        env.close()

    # Tangent head-on passing at min distance == 2.0m exactly.
    env_tan = _two_drone_env()
    try:
        env_tan.positions[0, 0] = torch.tensor([49.0, 50.0, 20.0])
        env_tan.positions[0, 1] = torch.tensor([51.0, 52.0, 20.0])
        env_tan.velocities[0, 0] = torch.tensor([16.0, 0.0, 0.0])
        env_tan.velocities[0, 1] = torch.tensor([-16.0, 0.0, 0.0])
        env_tan.yaw[0, 0] = 0.0
        env_tan.yaw[0, 1] = math.pi
        env_tan.phase.fill_(FlightPhase.CRUISE)
        actions = torch.tensor([[[0.0, 16.0, 0.0], [math.pi, 16.0, 0.0]]])
        _, _, done, info = env_tan.step(actions)
        assert not info["events"]["drone_collision"].any().item()
        assert info["events"]["separation_violation"][0].all().item()
        assert not done.item()
    finally:
        env_tan.close()


def test_ccd_thin_building_tunneling_detected_and_overflight_safe() -> None:
    """Single-step tunneling through a thin building is caught; flying over it is safe."""
    # Thin wall x in [50.0, 50.2], height 40m; drone radius 0.2m so expanded x in [49.8, 50.4].
    # Drone flies from x=49.0 to x=51.0 (both endpoints outside [49.8, 50.4]).
    map_data = (
        ManualMapBuilder(MapBounds(0, 0, 200, 200))
        .add_building(50.0, 40.0, 50.2, 60.0, 40.0)
        .add_pad(0, 10, 10)
        .add_pad(1, 190, 190)
        .build()
    )
    safety = SafetyConfig(drone_radius=0.2)
    env = _two_drone_env(map_data, safety=safety)
    try:
        env.positions[0, 0] = torch.tensor([49.0, 50.0, 20.0])
        env.positions[0, 1] = torch.tensor([150.0, 150.0, 20.0])
        env.velocities[0, 0] = torch.tensor([20.0, 0.0, 0.0])
        env.velocities[0, 1] = torch.tensor([0.0, 0.0, 0.0])
        env.yaw.fill_(0.0)
        env.phase.fill_(FlightPhase.CRUISE)
        _, _, done, info = env.step(torch.tensor([[[0.0, 20.0, 0.0], [0.0, 0.0, 0.0]]]))
        assert info["events"]["building_collision"][0, 0].item()
        assert done.item()
    finally:
        env.close()

    # Overflying the same thin wall at z=45m (above height 40 + 0.2) is safe.
    env_over = _two_drone_env(map_data, safety=safety)
    try:
        env_over.positions[0, 0] = torch.tensor([49.0, 50.0, 45.0])
        env_over.positions[0, 1] = torch.tensor([150.0, 150.0, 45.0])
        env_over.velocities[0, 0] = torch.tensor([20.0, 0.0, 0.0])
        env_over.yaw.fill_(0.0)
        env_over.phase.fill_(FlightPhase.CRUISE)
        _, _, done, info = env_over.step(torch.tensor([[[0.0, 20.0, 0.0], [0.0, 0.0, 0.0]]]))
        assert not info["events"]["building_collision"].any().item()
        assert not done.item()
    finally:
        env_over.close()


def test_ccd_thin_no_fly_zone_tunneling_detected() -> None:
    """Single-step crossing of a thin no-fly polygon with both endpoints outside is caught."""
    map_data = (
        ManualMapBuilder(MapBounds(0, 0, 200, 200))
        .add_no_fly_zone([(50.0, 40.0), (50.4, 40.0), (50.4, 60.0), (50.0, 60.0)])
        .add_pad(0, 10, 10)
        .add_pad(1, 190, 190)
        .build()
    )
    env = _two_drone_env(map_data)
    try:
        env.positions[0, 0] = torch.tensor([49.2, 50.0, 20.0])
        env.positions[0, 1] = torch.tensor([150.0, 150.0, 20.0])
        env.velocities[0, 0] = torch.tensor([20.0, 0.0, 0.0])
        env.yaw.fill_(0.0)
        env.phase.fill_(FlightPhase.CRUISE)
        _, _, done, info = env.step(torch.tensor([[[0.0, 20.0, 0.0], [0.0, 0.0, 0.0]]]))
        assert info["events"]["no_fly_violation"][0, 0].item()
        assert done.item()
    finally:
        env.close()


def test_ccd_ignores_reset_jumps_padded_drones_done_envs_and_touchdown_snap() -> None:
    """Reset jumps, padded drones, done envs, and pad touchdown snaps never create false hits."""
    map_data = (
        ManualMapBuilder(MapBounds(0, 0, 200, 200))
        .add_building(95.0, 95.0, 105.0, 105.0, 80.0)
        .add_pad(0, 10, 10)
        .add_pad(1, 190, 190)
        .build()
    )
    s_one = FleetScenario(map_data, (0,), (TransportTask(0, 0, 1, deadline=100.0, drone_id=0),))
    s_two = FleetScenario(
        map_data,
        (0, 1),
        (
            TransportTask(0, 0, 1, deadline=100.0, drone_id=0),
            TransportTask(1, 1, 0, deadline=100.0, drone_id=1),
        ),
    )
    env = TensorDroneEnv([s_one, s_two], device="cpu", max_drones=3)
    try:
        # Place env 0 on opposite side of building, then reset_done -> must not treat jump as flight
        env.positions[0, 0] = torch.tensor([180.0, 180.0, 20.0])
        env.phase[0, 0] = FlightPhase.CRUISE
        env.done[0] = True
        env.reset_done(torch.tensor([True, False]))
        # Place padded drone slot 2 inside building: must be ignored
        env.positions[:, 2] = torch.tensor([100.0, 100.0, 20.0])
        env.phase[:, 2] = FlightPhase.CRUISE
        # Mark env 1 as done inside building: must be ignored
        env.positions[1, 0] = torch.tensor([100.0, 100.0, 20.0])
        env.phase[1, 0] = FlightPhase.CRUISE
        env.done[1] = True
        # Touchdown snap for env 0: near pad 1 at (185, 190, 0.2) -> snaps to (190, 190, 0)
        env.positions[0, 0] = torch.tensor([185.0, 190.0, 0.2])
        env.phase[0, 0] = FlightPhase.CRUISE
        actions = torch.zeros(2, 3, 3)
        actions[0, 0, 2] = -1.0
        _, _, _, info = env.step(actions)
        assert not info["events"]["building_collision"].any().item()
        assert not info["events"]["drone_collision"].any().item()
        assert not info["events"]["ground_collision"].any().item()
        assert info["events"]["task_complete"][0, 0].item()
    finally:
        env.close()
