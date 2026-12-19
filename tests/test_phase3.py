"""Phase 3 tests: planner baseline, fixed-launch control, IPPO, metrics, CI, and dual replay."""

from __future__ import annotations

import math

import matplotlib
import torch

matplotlib.use("Agg")

from dronesim.maps import Building, MapBounds, MapData, NoFlyZone, Pad
from dronesim.sim import (
    FixedLaunchControlWrapper,
    FleetScenario,
    RuleBasedController,
    SimulatorConfig,
    SpatioTemporalPlannerController,
    TensorDroneEnv,
    TransportTask,
)
from dronesim.training.benchmark_suite import (
    PolicyControllerAdapter,
    build_split_scenarios,
    evaluate_controller_detailed,
    paired_difference_ci,
    permute_scenario_drones,
    run_inference_ablations,
    scenario_batch_hash,
    swap_task_attribute,
    train_bc_baseline,
)
from dronesim.training.config import CurriculumStage, ModelConfig, load_training_config
from dronesim.training.model import CloudBrainActorCritic
from dronesim.viewer.compare_replay import load_dual_replay, record_dual_policy_comparison


def test_spatio_temporal_planner_and_fixed_launch_control() -> None:
    # Two drones crossing paths around a central building and an NFZ.
    map_data = MapData(
        name="planner-cross",
        bounds=MapBounds(0.0, 0.0, 220.0, 220.0),
        pads=(
            Pad(0, 30.0, 30.0, 0.0, 0.0),
            Pad(1, 190.0, 190.0, 0.0, 0.0),
            Pad(2, 30.0, 190.0, 0.0, 0.0),
            Pad(3, 190.0, 30.0, 0.0, 0.0),
        ),
        buildings=(Building(95.0, 95.0, 125.0, 125.0, 80.0),),
        no_fly_zones=(NoFlyZone(((150.0, 95.0), (175.0, 95.0), (175.0, 125.0), (150.0, 125.0))),),
    )
    scenario = FleetScenario(
        name="planner-cross",
        map_data=map_data,
        drone_pad_ids=(0, 2),
        tasks=(
            TransportTask(0, 0, 1, deadline=120.0, drone_id=0, generation_time=0.0),
            TransportTask(1, 2, 3, deadline=120.0, drone_id=1, generation_time=0.0),
        ),
    )
    planner = SpatioTemporalPlannerController(cruise_altitude=32.0, cruise_speed=14.0)
    report = evaluate_controller_detailed(
        planner,
        [scenario],
        policy_name="planner",
        stage_name="unit",
        episode_seconds=60.0,
        num_envs=1,
    )
    assert report.completion_rate is not None and report.completion_rate > 0.0
    assert report.denominators["total_tasks"] == 2
    assert report.mean_inference_ms is not None and report.mean_inference_ms >= 0.0

    # Comparison-only FixedLaunchControlWrapper delays drone 1 launch by stagger_seconds.
    wrapped = FixedLaunchControlWrapper(SpatioTemporalPlannerController(), stagger_seconds=5.0)
    assert wrapped.comparison_only is True
    env = TensorDroneEnv([scenario], config=SimulatorConfig(max_episode_steps=100), device="cpu")
    env.reset(42)
    for _ in range(20):  # 2.0s elapsed: drone 0 launched, drone 1 held on ground
        env.step(wrapped.act(env))
    assert float(env.first_liftoff_time[0, 0]) == 0.0
    assert float(env.first_liftoff_time[0, 1]) < 0.0
    for _ in range(40):  # up to 6.0s elapsed: drone 1 launches at t=5.0s
        env.step(wrapped.act(env))
    assert math.isclose(float(env.first_liftoff_time[0, 1]), 5.0, abs_tol=0.15)
    env.close()


def test_strict_ippo_peer_isolation_and_ablation_configs_load() -> None:
    cfg = ModelConfig(
        d_model=32, num_layers=2, num_heads=4, dim_feedforward=64, head_hidden_size=32,
        map_token_grid=4, relation_attention=False, independent_agents=True, per_agent_critic=True,
    )
    model = CloudBrainActorCritic(cfg).eval()
    obs_a = {
        "map_feat": torch.randn(1, 4, 64, 64),
        "drones": torch.randn(1, 3, 22),
        "drone_mask": torch.ones((1, 3), dtype=torch.bool),
    }
    obs_b = {
        "map_feat": obs_a["map_feat"],
        "drones": obs_a["drones"].clone(),
        "drone_mask": obs_a["drone_mask"],
    }
    # Perturb peer drones 1 and 2 drastically; drone 0 output MUST remain bit-for-bit identical.
    obs_b["drones"][:, 1:, :] = torch.randn(1, 2, 22) * 5.0
    with torch.no_grad():
        mean_a, _, av_a = model.forward_all(obs_a)
        mean_b, _, av_b = model.forward_all(obs_b)
    assert torch.allclose(mean_a[:, 0], mean_b[:, 0], atol=1e-6)
    assert av_a is not None and av_b is not None
    assert torch.allclose(av_a[:, 0], av_b[:, 0], atol=1e-6)

    # All new matched-budget ablation configs must parse cleanly.
    for path in (
        "configs/ablation_small_team.yaml",
        "configs/ablation_small_hybrid.yaml",
        "configs/ablation_small_ippo.yaml",
        "configs/ablation_small_local_obs.yaml",
        "configs/ablation_small_no_short_aux.yaml",
        "configs/ablation_small_constrained.yaml",
        "configs/ablation_large_matched_small_curriculum.yaml",
    ):
        loaded = load_training_config(path)
        assert len(loaded.curriculum) == 4


def test_split_hashes_zero_sample_metrics_bc_ablations_and_paired_ci() -> None:
    stage = CurriculumStage(
        name="C2_unit", map_size=220.0, drones=2, pads=4, buildings=4, no_fly_zones=1,
        tasks_per_drone=1, deadline_per_leg=120.0, episode_seconds=15.0,
    )
    train_sc, _, hash_train = build_split_scenarios(stage, split="train", episodes=2)
    val_sc, _, hash_val = build_split_scenarios(stage, split="val", episodes=2)
    test_sc, test_seed, hash_test = build_split_scenarios(stage, split="test", episodes=2)
    assert len({hash_train, hash_val, hash_test}) == 3
    assert scenario_batch_hash(test_sc) == hash_test
    assert len(train_sc) == len(val_sc) == len(test_sc) == 2

    # Zero-flight / zero-delivery edge case: collisions/1000fh and energy/delivery must be None.
    class IdleController:
        def act(self, env: TensorDroneEnv) -> torch.Tensor:
            return torch.zeros((env.num_envs, env.max_drones, 3), device=env.device)

    idle_report = evaluate_controller_detailed(
        IdleController(),
        test_sc[:1],
        policy_name="idle",
        stage_name=stage.name,
        split="test",
        seed=test_seed,
        episode_seconds=2.0,
        num_envs=1,
    )
    assert idle_report.completion_rate == 0.0
    assert idle_report.on_time_rate == 0.0
    assert idle_report.never_launched_rate == 1.0
    assert idle_report.collisions_per_1000_flight_hours is None
    assert idle_report.energy_per_delivered_task is None

    # Pure BC baseline training + inference ablations (permutation / swaps / masking).
    tiny_model_cfg = ModelConfig(
        d_model=32, num_layers=1, num_heads=4, dim_feedforward=64, head_hidden_size=32,
        map_token_grid=4, relation_attention=True,
    )
    bc_model, losses = train_bc_baseline(
        stage, tiny_model_cfg, num_envs=2, rollout_steps=8, updates=1, epochs=1, minibatch_size=8
    )
    assert len(losses) == 1 and math.isfinite(losses[0])
    perm = permute_scenario_drones(test_sc[0], [1, 0])
    assert perm.drone_pad_ids == (test_sc[0].drone_pad_ids[1], test_sc[0].drone_pad_ids[0])
    swapped = swap_task_attribute(test_sc[0], "deadline", 0, 1)
    assert len(swapped.tasks) == len(test_sc[0].tasks)
    abls = run_inference_ablations(
        bc_model, test_sc[:1], stage_name=stage.name, episode_seconds=3.0, num_envs=1
    )
    assert abls["no_map_masked"]["ablation_type"] == "inference_masking"
    assert abls["drone_permutation"]["ablation_type"] == "inference_input_perturbation"
    adapter = PolicyControllerAdapter(bc_model)
    assert adapter.deterministic is True

    # Paired bootstrap CI across 3 independent seeds.
    ci = paired_difference_ci([0.60, 0.65, 0.70], [0.75, 0.80, 0.85], seed=1)
    assert ci["n_seeds"] == 3
    assert math.isclose(float(ci["mean_diff"]), 0.15, abs_tol=1e-6)
    assert ci["ci_low"] is not None and ci["ci_high"] is not None
    assert ci["ci_low"] <= ci["mean_diff"] <= ci["ci_high"]


def test_dual_policy_synchronized_replay_from_real_recordings(tmp_path) -> None:
    stage = CurriculumStage(
        name="replay_unit", map_size=220.0, drones=2, pads=4, buildings=5, no_fly_zones=1,
        tasks_per_drone=1, deadline_per_leg=120.0, episode_seconds=10.0,
    )
    scenarios, seed, _ = build_split_scenarios(stage, split="test", episodes=1)
    path_a, path_b = record_dual_policy_comparison(
        scenarios[0],
        RuleBasedController(),
        SpatioTemporalPlannerController(),
        tmp_path,
        label_a="rule_based",
        label_b="planner",
        seed=seed,
        max_steps=15,
    )
    assert path_a.exists() and path_b.exists()
    viewer = load_dual_replay(path_a, path_b)
    try:
        assert len(viewer.timeline) >= 2
        frame = viewer.draw_at_time(viewer.timeline[-1], mode="rgb_array")
        assert frame is not None and frame.ndim == 3 and frame.shape[2] == 3
        png = viewer.save_keyframe_png(viewer.timeline[-1], tmp_path / "dual.png")
        assert png.exists() and png.stat().st_size > 1000
    finally:
        viewer.close()


def test_swap_task_attribute_changes_only_the_two_head_tasks() -> None:
    stage = load_training_config("configs/train_small.yaml").curriculum[3]
    scenario = build_split_scenarios(stage, split="test", episodes=1)[0][0]
    for field in ("deadline", "priority"):
        before = [[t for t in scenario.tasks if t.drone_id == d] for d in range(4)]
        swapped = swap_task_attribute(scenario, field, 0, 1)
        after = [[t for t in swapped.tasks if t.drone_id == d] for d in range(4)]
        assert getattr(after[0][0], field) == getattr(before[1][0], field)
        assert getattr(after[1][0], field) == getattr(before[0][0], field)
        assert [chain[1:] for chain in after] == [chain[1:] for chain in before]
        assert after[2:] == before[2:]
