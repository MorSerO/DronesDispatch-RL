"""Runnable Phase 3 comparison script on isolated Small 2-4 drone test scenarios.

Compares non-RL baselines (RuleBasedController, SpatioTemporalPlannerController,
FixedLaunchControlWrapper) and any provided trained checkpoints (BC, IPPO, Team PPO,
Hybrid PPO, etc.) on identical fixed task chains, maps, control frequency (10 Hz),
and isolated dataset splits with saved SHA-256 hashes.

Example:
    python examples/run_comparison.py --stage 2 --episodes 4 --split test --output /tmp/cmp.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from dronesim.sim import (
    FixedLaunchControlWrapper,
    RuleBasedController,
    SpatioTemporalPlannerController,
)
from dronesim.training.benchmark_suite import (
    PolicyControllerAdapter,
    build_split_scenarios,
    evaluate_controller_detailed,
    run_inference_ablations,
)
from dronesim.training.config import load_training_config
from dronesim.training.model import CloudBrainActorCritic
from dronesim.viewer.compare_replay import load_dual_replay, record_dual_policy_comparison


def _load_checkpoint_model(
    config_path: Path, checkpoint_path: Path, device: str
) -> tuple[CloudBrainActorCritic, int, float]:
    cfg = load_training_config(config_path)
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = CloudBrainActorCritic(cfg.model).to(device)
    model.load_policy_weights(state["model"])
    model.eval()
    return model, cfg.model.local_obs_grid_size, cfg.model.local_obs_radius_m


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run standardized multi-policy evaluation on isolated scenario splits"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/train_small.yaml"))
    parser.add_argument("--stage", type=int, default=3, help="curriculum stage index (e.g. 2 or 3)")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        metavar="LABEL=CONFIG:CKPT",
        help="optional checkpoint(s) to evaluate, e.g. team=configs/train_small.yaml:run.pt",
    )
    parser.add_argument(
        "--include-fixed-launch-control",
        action="store_true",
        help="also evaluate comparison-only FixedLaunchControlWrapper on identical tasks",
    )
    parser.add_argument("--record-replay-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    base_cfg = load_training_config(args.config)
    stage = base_cfg.curriculum[args.stage]
    scenarios, split_seed, sc_hash = build_split_scenarios(
        stage, split=args.split, episodes=args.episodes
    )

    reports: dict[str, Any] = {}
    rule = RuleBasedController()
    planner = SpatioTemporalPlannerController()
    # Strongest planning baseline: replans from the current state and avoids every building.
    # Same settings as the C1 teacher; the fixed-route planner stays for comparison.
    replanner = SpatioTemporalPlannerController(replan=True, grid_resolution=48)

    for name, ctrl in (
        ("rule_based", rule),
        ("spatio_temporal_planner", planner),
        ("replanning_planner", replanner),
    ):
        reports[name] = evaluate_controller_detailed(
            ctrl,
            scenarios,
            policy_name=name,
            stage_name=stage.name,
            split=args.split,
            seed=split_seed,
            episode_seconds=stage.episode_seconds,
            num_envs=args.num_envs,
            device=args.device,
            reward=base_cfg.reward,
            perturbation=base_cfg.perturbation,
        ).to_dict()

    if args.include_fixed_launch_control:
        fixed_planner = FixedLaunchControlWrapper(
            SpatioTemporalPlannerController(), stagger_seconds=4.0
        )
        reports["fixed_launch_control_planner"] = evaluate_controller_detailed(
            fixed_planner,
            scenarios,
            policy_name="fixed_launch_control_planner",
            stage_name=stage.name,
            split=args.split,
            seed=split_seed,
            ablation_type="fixed_launch_comparison_only",
            episode_seconds=stage.episode_seconds,
            num_envs=args.num_envs,
            device=args.device,
            reward=base_cfg.reward,
            perturbation=base_cfg.perturbation,
        ).to_dict()

    inference_ablations: dict[str, Any] = {}
    for spec in args.checkpoint:
        label, rest = spec.split("=", 1)
        cfg_str, ckpt_str = rest.split(":", 1)
        model, grid, radius = _load_checkpoint_model(Path(cfg_str), Path(ckpt_str), args.device)
        adapter = PolicyControllerAdapter(model, deterministic=True)
        reports[label] = evaluate_controller_detailed(
            adapter,
            scenarios,
            policy_name=label,
            stage_name=stage.name,
            split=args.split,
            seed=split_seed,
            episode_seconds=stage.episode_seconds,
            num_envs=args.num_envs,
            device=args.device,
            local_obs_grid_size=grid,
            local_obs_radius_m=radius,
            reward=base_cfg.reward,
            perturbation=base_cfg.perturbation,
        ).to_dict()
        if args.include_fixed_launch_control:
            fixed_ctrl = FixedLaunchControlWrapper(adapter, stagger_seconds=4.0)
            reports[f"{label}_fixed_launch_control"] = evaluate_controller_detailed(
                fixed_ctrl,
                scenarios,
                policy_name=f"{label}_fixed_launch_control",
                stage_name=stage.name,
                split=args.split,
                seed=split_seed,
                ablation_type="fixed_launch_comparison_only",
                episode_seconds=stage.episode_seconds,
                num_envs=args.num_envs,
                device=args.device,
                local_obs_grid_size=grid,
                local_obs_radius_m=radius,
                reward=base_cfg.reward,
                perturbation=base_cfg.perturbation,
            ).to_dict()
        inference_ablations[label] = run_inference_ablations(
            model,
            scenarios,
            stage_name=stage.name,
            split=args.split,
            seed=split_seed,
            episode_seconds=stage.episode_seconds,
            num_envs=args.num_envs,
            device=args.device,
        )

    if args.record_replay_dir is not None:
        import matplotlib

        matplotlib.use("Agg")
        path_a, path_b = record_dual_policy_comparison(
            scenarios[0],
            RuleBasedController(),
            SpatioTemporalPlannerController(),
            args.record_replay_dir,
            label_a="rule_based",
            label_b="spatio_temporal_planner",
            seed=split_seed,
            max_steps=min(400, int(stage.episode_seconds / 0.1)),
            device=args.device,
        )
        viewer = load_dual_replay(path_a, path_b)
        try:
            viewer.save_keyframe_png(viewer.timeline[-1], args.record_replay_dir / "compare.png")
        finally:
            viewer.close()

    payload = {
        "split": args.split,
        "split_seed": split_seed,
        "scenario_hash": sc_hash,
        "stage": stage.name,
        "episodes": args.episodes,
        "reports": reports,
        "inference_ablations": inference_ablations,
    }
    encoded = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
