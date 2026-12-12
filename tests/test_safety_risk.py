"""Tests for continuous safety risk costs, toggles, monotonicity, and deduplication."""

from __future__ import annotations

import torch

from dronesim.maps import ManualMapBuilder, MapBounds
from dronesim.sim import FleetScenario, TensorDroneEnv, TransportTask
from dronesim.sim.config import RewardConfig, SimulatorConfig
from dronesim.sim.env import FlightPhase


def _map_with_nfz():
    return (
        ManualMapBuilder(MapBounds(0, 0, 200, 200), name="risk-map")
        .add_pad(0, 10, 10)
        .add_pad(1, 190, 190)
        .add_no_fly_zone([(100.0, 80.0), (120.0, 80.0), (120.0, 120.0), (100.0, 120.0)])
        .build()
    )


def _make_env(reward_cfg: RewardConfig) -> TensorDroneEnv:
    scenario = FleetScenario(
        _map_with_nfz(),
        (0, 1),
        (
            TransportTask(0, 0, 1, deadline=100.0, drone_id=0),
            TransportTask(1, 1, 0, deadline=100.0, drone_id=1),
        ),
    )
    return TensorDroneEnv([scenario], config=SimulatorConfig(reward=reward_cfg), device="cpu")


def test_safety_risk_disabled_reproduces_exact_original_reward() -> None:
    """When both risk toggles are off, reward equals zero-weight baseline identically."""
    off = _make_env(
        RewardConfig(
            separation_risk_enabled=False,
            separation_risk_weight=50.0,
            no_fly_risk_enabled=False,
            no_fly_risk_weight=50.0,
        )
    )
    zero = _make_env(
        RewardConfig(
            separation_risk_enabled=True,
            separation_risk_weight=0.0,
            no_fly_risk_enabled=True,
            no_fly_risk_weight=0.0,
        )
    )
    try:
        for env in (off, zero):
            env.positions[0, 0] = torch.tensor([95.0, 100.0, 20.0])
            env.positions[0, 1] = torch.tensor([91.0, 100.0, 20.0])
            env.phase.fill_(FlightPhase.CRUISE)
        _, r_off, _, _ = off.step(torch.zeros(1, 2, 3))
        _, r_zero, _, _ = zero.step(torch.zeros(1, 2, 3))
        torch.testing.assert_close(r_off, r_zero)
    finally:
        off.close()
        zero.close()


def test_separation_risk_zero_far_monotonic_near_and_no_double_counting() -> None:
    """Separation risk is zero outside trigger range, increases monotonically, splits pair once."""
    cfg = RewardConfig(
        separation_risk_enabled=True,
        separation_risk_weight=10.0,
        separation_risk_margin_m=5.0,  # trigger range = 5 + 5 = 10m
        no_fly_risk_enabled=False,
    )
    costs = []
    for dist in (12.0, 10.0, 8.0, 4.0, 2.5):
        env = _make_env(cfg)
        try:
            env.positions[0, 0] = torch.tensor([40.0, 40.0, 20.0])
            env.positions[0, 1] = torch.tensor([40.0 + dist, 40.0, 20.0])
            env.phase.fill_(FlightPhase.CRUISE)
            _, _, done, info = env.step(torch.zeros(1, 2, 3))
            assert not done.item()
            per_drone = info["events"]["separation_risk_cost"][0]
            # Symmetric split: both drones pay half, sum equals single unordered pair cost.
            torch.testing.assert_close(per_drone[0], per_drone[1])
            expected = 0.0 if dist >= 10.0 else 10.0 * env.dt * (1.0 - dist / 10.0)
            assert abs(per_drone.sum().item() - expected) < 1e-5
            costs.append(per_drone.sum().item())
        finally:
            env.close()
    assert costs[0] == 0.0 and costs[1] == 0.0
    assert costs[1] < costs[2] < costs[3] < costs[4]


def test_no_fly_boundary_risk_zero_far_monotonic_near_and_preserves_terminal() -> None:
    """NFZ risk is 0 outside margin, monotonic inside, and does not double-bill hard entry."""
    cfg = RewardConfig(
        separation_risk_enabled=False,
        no_fly_risk_enabled=True,
        no_fly_risk_weight=20.0,
        no_fly_risk_margin_m=10.0,
    )
    costs = []
    # NFZ x in [100, 120], y in [80, 120]. Place drone 0 at x = 100 - d, y = 100.
    for dist in (12.0, 10.0, 6.0, 2.0):
        env = _make_env(cfg)
        try:
            env.positions[0, 0] = torch.tensor([100.0 - dist, 100.0, 20.0])
            env.positions[0, 1] = torch.tensor([20.0, 20.0, 20.0])
            env.phase.fill_(FlightPhase.CRUISE)
            _, _, done, info = env.step(torch.zeros(1, 2, 3))
            assert not done.item()
            nfz_cost = info["events"]["no_fly_risk_cost"][0]
            assert nfz_cost[1].item() == 0.0
            expected = 0.0 if dist >= 10.0 else 20.0 * env.dt * (1.0 - dist / 10.0)
            assert abs(nfz_cost[0].item() - expected) < 1e-5
            costs.append(nfz_cost[0].item())
        finally:
            env.close()
    assert costs[0] == 0.0 and costs[1] == 0.0
    assert costs[1] < costs[2] < costs[3]

    # Inside no-fly zone: hard violation terminates, soft no-fly boundary cost is NOT double-billed.
    env_in = _make_env(cfg)
    try:
        env_in.positions[0, 0] = torch.tensor([110.0, 100.0, 20.0])
        env_in.positions[0, 1] = torch.tensor([20.0, 20.0, 20.0])
        env_in.phase.fill_(FlightPhase.CRUISE)
        _, _, done, info = env_in.step(torch.zeros(1, 2, 3))
        assert done.item()
        assert info["events"]["no_fly_violation"][0, 0].item()
        assert info["events"]["no_fly_risk_cost"][0, 0].item() == 0.0
    finally:
        env_in.close()


def test_separation_pair_event_dedup_and_no_collision_double_billing() -> None:
    """Multi-step violation counts 1 pair onset event; hard collision suppresses soft sep cost."""
    cfg = RewardConfig(
        separation_risk_enabled=True,
        separation_risk_weight=10.0,
        separation_risk_margin_m=5.0,
    )
    env = _make_env(cfg)
    try:
        env.positions[0, 0] = torch.tensor([40.0, 40.0, 20.0])
        env.positions[0, 1] = torch.tensor([43.0, 40.0, 20.0])
        env.phase.fill_(FlightPhase.CRUISE)
        for _ in range(4):
            env.step(torch.zeros(1, 2, 3))
        m = env.metrics()
        assert m["separation_pair_event_count"].item() == 1
        assert abs(m["separation_pair_duration_s"].item() - 0.4) < 1e-5
        assert m["separation_violation_steps"].item() == 4
        assert abs(m["separation_risk_cost"].item() - 4 * 10.0 * 0.1 * 0.7) < 1e-4

        # Move apart then violate again -> increments onset event count to 2.
        env.positions[0, 1] = torch.tensor([60.0, 40.0, 20.0])
        env.step(torch.zeros(1, 2, 3))
        env.positions[0, 1] = torch.tensor([43.0, 40.0, 20.0])
        env.step(torch.zeros(1, 2, 3))
        assert env.metrics()["separation_pair_event_count"].item() == 2
    finally:
        env.close()

    # Hard collision step does not additionally charge soft separation risk cost.
    env_col = _make_env(cfg)
    try:
        env_col.positions[0, 0] = torch.tensor([40.0, 40.0, 20.0])
        env_col.positions[0, 1] = torch.tensor([41.0, 40.0, 20.0])
        env_col.phase.fill_(FlightPhase.CRUISE)
        _, _, done, info = env_col.step(torch.zeros(1, 2, 3))
        assert done.item()
        assert info["events"]["drone_collision"][0].all().item()
        assert info["events"]["separation_risk_cost"][0].sum().item() == 0.0
    finally:
        env_col.close()
