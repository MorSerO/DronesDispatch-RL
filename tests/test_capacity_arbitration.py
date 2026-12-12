"""Tests for fair concurrency arbitration, visibility, and waiting telemetry."""

from __future__ import annotations

from dataclasses import replace

import torch

from dronesim.maps import ManualMapBuilder, MapBounds
from dronesim.sim import FleetScenario, TensorDroneEnv, TransportTask
from dronesim.sim.env import FlightPhase
from dronesim.training.behavior import capacity_variants, study, summarize
from dronesim.training.config import ModelConfig, load_training_config
from dronesim.training.curriculum import build_curriculum_env
from dronesim.training.model import CloudBrainActorCritic


def _four_pad_map():
    return (
        ManualMapBuilder(MapBounds(0, 0, 200, 200), name="cap-map")
        .add_pad(0, 20, 20)
        .add_pad(1, 180, 20)
        .add_pad(2, 20, 180)
        .add_pad(3, 180, 180)
        .build()
    )


def test_c10_all_64_released_tasks_visible_and_high_index_can_launch_when_low_wait() -> None:
    """In Large C10 (64 drones, cap 36), all 64 tasks are visible and high indices can launch."""
    cfg = load_training_config("configs/train_large.yaml")
    env = build_curriculum_env(cfg.curriculum[10], 1, 42, "cpu")
    try:
        obs = env.observe()
        # Every drone has a released head task at t=0 -> relative distance dim 17 must be > 0.
        assert (obs["drones"][0, :, 17] > 0.0).all().item()
        assert env._task_valid()[0].all().item()

        # Low-index drones 0..35 wait voluntarily; high-index drones 36..63 (28 <= 36) launch.
        actions = torch.zeros(1, 64, 3)
        actions[0, 36:, 2] = 2.0
        _, _, _, info = env.step(actions)
        launched = info["events"]["liftoff"][0]
        assert not launched[:36].any().item()
        assert launched[36:].all().item()
        assert (env.phase[0, 36:] == FlightPhase.TAKEOFF).all().item()
        assert (env.phase[0, :36] == FlightPhase.GROUND).all().item()
    finally:
        env.close()


def test_arbitration_is_permutation_and_padding_invariant() -> None:
    """Swapping drone indices/tasks/keys and inserting padding selects the same physical drone."""
    m = _four_pad_map()
    tasks_orig = (
        TransportTask(0, 0, 1, deadline=100.0, priority=1, drone_id=0),
        TransportTask(1, 2, 3, deadline=100.0, priority=3, drone_id=1),
    )
    s_orig = FleetScenario(m, (0, 2), tasks_orig, max_active_tasks=1)

    # Permuted order: physical drone A (pad 0->1) at slot 1, physical drone B (pad 2->3) at slot 0.
    tasks_perm = (
        TransportTask(1, 2, 3, deadline=100.0, priority=3, drone_id=0),
        TransportTask(0, 0, 1, deadline=100.0, priority=1, drone_id=1),
    )
    s_perm = FleetScenario(m, (2, 0), tasks_perm, max_active_tasks=1)

    for seed in range(10, 20):
        env_orig = TensorDroneEnv([s_orig], device="cpu")
        env_perm = TensorDroneEnv([s_perm], device="cpu")
        env_pad = TensorDroneEnv([s_orig], device="cpu", max_drones=4)
        try:
            env_orig.reset(seed)
            env_perm.reset(seed)
            env_pad.reset(seed)
            # Synchronously permute arbitration keys for env_perm.
            env_perm.arbitration_keys.copy_(env_orig.arbitration_keys[:, [1, 0]])
            # Keep same keys for real drones in padded env; padded slots are masked out.
            env_pad.arbitration_keys[:, :2].copy_(env_orig.arbitration_keys)

            # Complete tie on climb rate (both request 2.0 m/s).
            act_orig = torch.tensor([[[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]]])
            act_perm = act_orig[:, [1, 0]]
            act_pad = torch.zeros(1, 4, 3)
            act_pad[:, :2] = act_orig
            act_pad[:, 2:, 2] = 5.0  # Padded slots request higher vz, must be ignored.

            _, _, _, info_orig = env_orig.step(act_orig)
            _, _, _, info_perm = env_perm.step(act_perm)
            _, _, _, info_pad = env_pad.step(act_pad)

            win_orig = info_orig["events"]["liftoff"][0].tolist()
            win_perm = info_perm["events"]["liftoff"][0].tolist()
            win_pad = info_pad["events"]["liftoff"][0].tolist()

            assert sum(win_orig) == 1
            assert win_perm == [win_orig[1], win_orig[0]]
            assert win_pad == [win_orig[0], win_orig[1], False, False]
        finally:
            env_orig.close()
            env_perm.close()
            env_pad.close()


def test_arbitration_does_not_schedule_by_priority_or_index() -> None:
    """Across seeds, complete ties distribute winners without favoring priority or index 0."""
    m = _four_pad_map()
    s = FleetScenario(
        m,
        (0, 2),
        (
            TransportTask(0, 0, 1, deadline=100.0, priority=1, drone_id=0),
            TransportTask(1, 2, 3, deadline=50.0, priority=3, drone_id=1),
        ),
        max_active_tasks=1,
    )
    winners = []
    env = TensorDroneEnv([s], device="cpu")
    try:
        actions = torch.tensor([[[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]]])
        for seed in range(60):
            env.reset(seed)
            _, _, _, info = env.step(actions)
            launched = info["events"]["liftoff"][0]
            assert launched.sum().item() == 1
            winners.append(int(launched.nonzero()[0].item()))
    finally:
        env.close()
    # Both drone 0 and drone 1 must win a meaningful share of seeds.
    assert 10 <= winners.count(0) <= 50
    assert 10 <= winners.count(1) <= 50


def test_full_capacity_release_and_mutually_exclusive_wait_telemetry() -> None:
    """Verify unreleased, capacity-blocked, policy-wait, and actual liftoff timers never overlap."""
    m = _four_pad_map()
    s = FleetScenario(
        m,
        (0, 2),
        (
            # Drone 0 released at t=0, drone 1 released at t=0.2s; max_active=1.
            TransportTask(0, 0, 1, deadline=100.0, drone_id=0, generation_time=0.0),
            TransportTask(1, 2, 3, deadline=100.0, drone_id=1, generation_time=0.2),
        ),
        max_active_tasks=1,
    )
    env = TensorDroneEnv([s], device="cpu")
    try:
        # Step 0 (t=0.0): drone 0 voluntarily waits (available=1), drone 1 unreleased.
        env.step(torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]]]))
        assert torch.allclose(env.policy_wait_time[0], torch.tensor([0.1, 0.0]))
        assert torch.allclose(env.unreleased_wait_time[0], torch.tensor([0.0, 0.1]))
        assert torch.allclose(env.capacity_blocked_time[0], torch.tensor([0.0, 0.0]))

        # Step 1 (t=0.1): drone 0 launches at t=0.1, drone 1 still unreleased.
        _, _, _, info = env.step(torch.tensor([[[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]]]))
        assert info["events"]["liftoff"][0].tolist() == [True, False]
        assert abs(env.first_liftoff_time[0, 0].item() - 0.1) < 1e-6
        assert env.first_liftoff_time[0, 1].item() < 0.0
        assert torch.allclose(env.unreleased_wait_time[0], torch.tensor([0.0, 0.2]))

        # Step 2 (t=0.2): drone 1 is released, but capacity is full -> blocked.
        _, _, _, info = env.step(torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]]]))
        assert not info["events"]["liftoff"][0, 1].item()
        assert info["events"]["capacity_blocked"][0, 1].item()
        assert torch.allclose(env.capacity_blocked_time[0], torch.tensor([0.0, 0.1]))

        # Step 3 (t=0.3): move drone 0 over pad 1 and touch down -> frees slot for next step.
        env.positions[0, 0] = torch.tensor([180.0, 20.0, 0.1])
        env.velocities[0, 0] = torch.tensor([0.0, 0.0, -1.0])
        _, _, _, info = env.step(torch.tensor([[[0.0, 0.0, -1.0], [0.0, 0.0, 2.0]]]))
        assert info["events"]["task_complete"][0, 0].item()
        # During step 3 capacity was still occupied until touchdown completed, so drone 1 blocked.
        assert torch.allclose(env.capacity_blocked_time[0], torch.tensor([0.0, 0.2]))

        # Step 4 (t=0.4): capacity is now free -> drone 1 launches!
        _, _, _, info = env.step(torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]]]))
        assert info["events"]["liftoff"][0, 1].item()
        assert abs(env.first_liftoff_time[0, 1].item() - 0.4) < 1e-6
        # Exact non-overlapping identity: t_launch == unreleased + capacity_blocked + policy_wait
        total_wait_1 = (
            env.unreleased_wait_time[0, 1]
            + env.capacity_blocked_time[0, 1]
            + env.policy_wait_time[0, 1]
        )
        assert abs(total_wait_1.item() - env.first_liftoff_time[0, 1].item()) < 1e-5
    finally:
        env.close()


def test_capacity_constrained_paired_behavior_study() -> None:
    """Behavior study retains 8 core variants and supports capacity-constrained paired study."""
    cfg = load_training_config("configs/train_small.yaml")
    stage = replace(cfg.curriculum[3], episode_seconds=0.2)
    env = build_curriculum_env(replace(stage, drones=4, tasks_per_drone=1), 1, 7, "cpu")
    try:
        cap_cases = capacity_variants(env.scenarios[0], stage.deadline_per_leg)
        assert set(cap_cases) == {
            "cap_control",
            "cap_deadline_0",
            "cap_deadline_1",
            "cap_priority_0",
            "cap_priority_1",
        }
        assert all(case.max_active_tasks == 2 for case in cap_cases.values())
    finally:
        env.close()

    model = CloudBrainActorCritic(
        ModelConfig(
            d_model=32,
            num_layers=1,
            num_heads=4,
            dim_feedforward=64,
            head_hidden_size=16,
            map_token_grid=4,
            relation_attention=True,
            auxiliary_horizon=3,
        )
    )
    rows = study(model, stage, [2], episodes=2, num_envs=2, seed=7, include_capacity=True)
    report = summarize(rows)
    assert "cap_control" in report["2"]["groups"]
    assert "paired_capacity" in report["2"]
    assert "deadline" in report["2"]["paired_capacity"]
    assert "priority" in report["2"]["paired_capacity"]
