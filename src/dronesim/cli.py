"""Command-line entry points for the first-stage application."""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

from dronesim.maps import MapBounds, RandomMapConfig, generate_random_map
from dronesim.sim import TensorDroneEnv, generate_scenario, load_scenario
from dronesim.sim.baseline import RuleBasedController


def _configure_gui_backend() -> None:
    """Use a browser GUI when the local Python installation has no working Tcl/Tk."""

    if os.environ.get("MPLBACKEND"):
        return
    try:
        import tkinter
    except ImportError:
        tkinter_usable = False
    else:
        try:
            tkinter.Tcl()
        except tkinter.TclError:
            tkinter_usable = False
        else:
            tkinter_usable = True
    if not tkinter_usable:
        import matplotlib

        matplotlib.use("WebAgg")
        print("Tcl/Tk is unavailable; opening the DroneSim GUI in your local browser.")


def view_main() -> None:
    _configure_gui_backend()
    from dronesim.viewer import SimulationWindow

    parser = argparse.ArgumentParser(description="Open the DroneSim live 2D viewer")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drones", type=int, default=6)
    parser.add_argument("--tasks", type=int, default=2)
    parser.add_argument("--buildings", type=int, default=35)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--scenario", type=Path)
    arguments = parser.parse_args()
    next_seed = arguments.seed

    def create_env() -> TensorDroneEnv:
        nonlocal next_seed
        if arguments.scenario is not None:
            return TensorDroneEnv([load_scenario(arguments.scenario)], device=arguments.device)
        seed = next_seed
        next_seed += 1
        config = RandomMapConfig(
            building_count=arguments.buildings,
            pad_count=max(4, min(arguments.drones, 10)),
            no_fly_zone_count=1,
        )
        map_data = generate_random_map(config, seed=seed, name=f"viewer-{seed}")
        scenario = generate_scenario(map_data, arguments.drones, arguments.tasks, seed=seed)
        return TensorDroneEnv([scenario], device=arguments.device)

    SimulationWindow(create_env(), new_scenario=create_env, record_path=arguments.record).run()


def edit_main() -> None:
    _configure_gui_backend()
    from dronesim.viewer import MapEditor

    parser = argparse.ArgumentParser(description="Open the DroneSim map editor")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scenario", type=Path, help="load an existing scenario for editing")
    parser.add_argument("--width", type=float, default=1000.0)
    parser.add_argument("--height", type=float, default=1000.0)
    arguments = parser.parse_args()
    if arguments.scenario is not None:
        MapEditor.from_scenario(arguments.scenario, arguments.output).run()
    else:
        output = arguments.output or Path("artifacts/maps/manual-map.json")
        MapEditor(MapBounds(0, 0, arguments.width, arguments.height), output).run()


def replay_main() -> None:
    _configure_gui_backend()
    import matplotlib.pyplot as plt

    from dronesim.viewer import MatplotlibViewer, load_recording

    parser = argparse.ArgumentParser(description="Replay a DroneSim recording")
    parser.add_argument("recording", type=Path)
    parser.add_argument("--speed", type=float, default=1.0)
    arguments = parser.parse_args()
    recording = load_recording(arguments.recording)
    viewer = MatplotlibViewer(recording.map_data)
    plt.show(block=False)
    previous_time = None
    for frame in recording.frames:
        if not plt.fignum_exists(viewer.figure.number):
            break
        viewer.draw(frame, mode="human")
        if previous_time is not None:
            plt.pause(max(0.001, (frame["time"] - previous_time) / arguments.speed))
        previous_time = frame["time"]
    plt.show()


def headless_main() -> None:
    parser = argparse.ArgumentParser(description="Run batched DroneSim without rendering")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--envs", type=int, default=64)
    parser.add_argument("--drones", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--buildings", type=int, default=35)
    arguments = parser.parse_args()
    scenarios = []
    for index in range(arguments.envs):
        seed = arguments.seed + index
        map_data = generate_random_map(
            RandomMapConfig(
                building_count=arguments.buildings,
                pad_count=max(4, min(arguments.drones, 12)),
                no_fly_zone_count=1,
            ),
            seed,
        )
        scenarios.append(generate_scenario(map_data, arguments.drones, 2, seed))
    env = TensorDroneEnv(scenarios, device=arguments.device)
    controller = RuleBasedController()
    started = time.perf_counter()
    for _step in range(arguments.steps):
        env.step(controller.act(env))
    if env.device.type == "cuda":
        torch.cuda.synchronize(env.device)
    elapsed = time.perf_counter() - started
    simulated_steps = arguments.envs * arguments.steps
    metrics = env.metrics()
    print(
        f"device={env.device} envs={arguments.envs} drones={arguments.drones} "
        f"steps={arguments.steps} wall_s={elapsed:.3f} "
        f"env_steps_per_s={simulated_steps / elapsed:.0f}"
    )
    print(
        f"completed={metrics['completed_tasks'].sum().item()} "
        f"collisions={metrics['collision_count'].sum().item()} "
        f"altitude_violations={metrics['altitude_violation_count'].sum().item()}"
    )


def _model_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--size", choices=("small", "large"), type=str.lower, default="large",
        help="training preset (default: large)",
    )
    group.add_argument("--config", type=Path, help="custom or legacy training YAML")


def _config_path(args: argparse.Namespace) -> Path:
    return args.config or Path("configs") / f"train_{args.size}.yaml"


def train_main() -> None:
    from dronesim.training.config import load_training_config
    from dronesim.training.trainer import PPOTrainer

    parser = argparse.ArgumentParser(description="Train the Transformer cloud brain with PPO")
    _model_options(parser)
    parser.add_argument("--device")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--total-steps", type=int)
    parser.add_argument("--seed", type=int, help="override the YAML seed for independent runs")
    parser.add_argument("--run-dir", type=Path, help="override the YAML run_dir")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--resume", type=Path)
    initialization.add_argument(
        "--warm-start", type=Path, help="reuse policy weights with fresh training and student gate"
    )
    parser.add_argument(
        "--allow-config-change",
        action="store_true",
        help="let --resume branch a new experiment from a checkpoint with other settings",
    )
    parser.add_argument("--max-updates", type=int)
    arguments = parser.parse_args()
    config = load_training_config(_config_path(arguments))
    if arguments.device is not None:
        config = replace(config, device=arguments.device)
    if arguments.num_envs is not None:
        config = replace(config, num_envs=arguments.num_envs)
    if arguments.total_steps is not None:
        config = replace(config, ppo=replace(config.ppo, total_env_steps=arguments.total_steps))
    if arguments.seed is not None:
        config = replace(config, seed=arguments.seed)
    if arguments.run_dir is not None:
        config = replace(config, run_dir=str(arguments.run_dir))
    trainer = PPOTrainer(config)

    def request_stop(_signum: int, _frame: object) -> None:
        print("stop requested; finishing current PPO update and saving checkpoint")
        trainer.request_stop()

    signal.signal(signal.SIGINT, request_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, request_stop)
    if arguments.resume is not None:
        trainer.load_checkpoint(
            arguments.resume, allow_config_change=arguments.allow_config_change
        )
    elif arguments.warm_start is not None:
        trainer.warm_start(arguments.warm_start)
    trainer.train(max_updates=arguments.max_updates)


def benchmark_training_main() -> None:
    from dronesim.training.config import load_training_config
    from dronesim.training.trainer import PPOTrainer

    parser = argparse.ArgumentParser(description="Benchmark one Transformer PPO update")
    _model_options(parser)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--stage", type=int, help="default: C3 for Small, C6 for Large")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=2)
    arguments = parser.parse_args()
    base = load_training_config(_config_path(arguments))
    stage = arguments.stage if arguments.stage is not None else min(6, len(base.curriculum) - 1)
    if not 0 <= stage < len(base.curriculum):
        parser.error("stage index out of range")
    if arguments.rollout_steps < base.model.auxiliary_horizon:
        parser.error(f"--rollout-steps must be at least {base.model.auxiliary_horizon}")
    ppo = replace(
        base.ppo,
        rollout_steps=arguments.rollout_steps,
        update_epochs=arguments.epochs,
        minibatch_size=min(base.ppo.minibatch_size, 256),
        auto_minibatch=True,
        total_env_steps=arguments.num_envs * arguments.rollout_steps,
        checkpoint_interval_steps=10**12,
    )
    config = replace(
        base,
        device=arguments.device,
        num_envs=arguments.num_envs,
        run_dir=str(Path(base.run_dir) / "benchmark"),
        ppo=ppo,
        curriculum=(base.curriculum[stage],),
    )
    trainer = PPOTrainer(config)
    trainer.train(max_updates=1, save_final_checkpoint=False)


def evaluate_main() -> None:
    from dronesim.training.config import load_training_config
    from dronesim.training.evaluate import TEST_SEED, evaluate_checkpoint

    parser = argparse.ArgumentParser(description="Evaluate a cloud-brain checkpoint")
    parser.add_argument("checkpoint", type=Path)
    _model_options(parser)
    parser.add_argument("--device")
    parser.add_argument("--stage", type=int)
    parser.add_argument("--scenario", type=Path, help="evaluate an editor-created scenario")
    parser.add_argument("--episode-seconds", type=float)
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=TEST_SEED)
    parser.add_argument("--stochastic", action="store_true", help="evaluate sampled policy actions")
    arguments = parser.parse_args()
    result = evaluate_checkpoint(
        load_training_config(_config_path(arguments)),
        arguments.checkpoint,
        stage_index=arguments.stage,
        episodes=arguments.episodes,
        num_envs=arguments.num_envs,
        device=arguments.device,
        seed=arguments.seed,
        deterministic=not arguments.stochastic,
        scenario_path=arguments.scenario,
        episode_seconds=arguments.episode_seconds,
    )
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))


def build_policy_view_env(
    config: object,
    scenario_path: str | Path,
    device: str | torch.device,
) -> TensorDroneEnv:
    """Build a viewer environment matching the policy config's local obs, reward & perturbation."""
    from dronesim.sim.config import SimulatorConfig
    from dronesim.training.config import TrainingConfig

    assert isinstance(config, TrainingConfig)
    sim_config = SimulatorConfig(
        local_obs_grid_size=config.model.local_obs_grid_size,
        local_obs_radius_m=config.model.local_obs_radius_m,
        reward=config.reward,
        perturbation=config.perturbation,
    )
    return TensorDroneEnv([load_scenario(scenario_path)], config=sim_config, device=device)


def policy_view_main() -> None:
    _configure_gui_backend()
    from dronesim.training.config import load_training_config
    from dronesim.training.inference import CheckpointController
    from dronesim.viewer import SimulationWindow

    parser = argparse.ArgumentParser(description="View a trained policy on a custom scenario")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("scenario", type=Path)
    _model_options(parser)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--record", type=Path)
    arguments = parser.parse_args()
    config = load_training_config(_config_path(arguments))
    device = arguments.device
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = build_policy_view_env(config, arguments.scenario, device)
    controller = CheckpointController(config, arguments.checkpoint, env.device)
    SimulationWindow(env, controller=controller, record_path=arguments.record).run()


def behavior_main() -> None:
    from dronesim.training.behavior import study, summarize
    from dronesim.training.config import load_training_config
    from dronesim.training.evaluate import _resolve_device
    from dronesim.training.inference import CheckpointController

    parser = argparse.ArgumentParser(description="Paired autonomous fleet experiments")
    parser.add_argument("checkpoint", type=Path)
    _model_options(parser)
    parser.add_argument("--stage", type=int, default=3)
    parser.add_argument("--fleets", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=6_000_043)
    parser.add_argument("--device")
    parser.add_argument(
        "--include-capacity",
        action="store_true",
        help="also run capacity-constrained paired experiments",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = load_training_config(_config_path(args))
    if not 0 <= args.stage < len(config.curriculum):
        parser.error("stage index out of range")
    device = _resolve_device(args.device or config.device)
    policy = CheckpointController(config, args.checkpoint, device)
    stage = config.curriculum[args.stage]
    rows = study(
        policy.model,
        stage,
        args.fleets,
        args.episodes,
        args.num_envs,
        args.seed,
        include_capacity=args.include_capacity,
        reward=config.reward,
        perturbation=config.perturbation,
    )
    result = {
        "checkpoint": str(args.checkpoint), "stage": asdict(stage), "model": asdict(config.model),
        "seed": args.seed, "fleets": args.fleets, "summary": summarize(rows), "episodes": rows,
    }
    if args.output is None:
        args.output = Path(config.run_dir) / "behavior.json"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


def compare_replay_main() -> None:
    parser = argparse.ArgumentParser(
        description="Synchronized side-by-side replay of two real JSON recordings"
    )
    parser.add_argument("recording_a", type=Path)
    parser.add_argument("recording_b", type=Path)
    parser.add_argument("--label-a", default=None)
    parser.add_argument("--label-b", default=None)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument(
        "--save-png",
        type=Path,
        default=None,
        help="save a single synchronized keyframe PNG headlessly instead of opening a window",
    )
    parser.add_argument("--timestamp", type=float, default=None)
    args = parser.parse_args()
    if args.save_png is None:
        _configure_gui_backend()
    else:
        import matplotlib

        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from dronesim.viewer.compare_replay import load_dual_replay

    viewer = load_dual_replay(
        args.recording_a, args.recording_b, label_a=args.label_a, label_b=args.label_b
    )
    try:
        timeline = viewer.timeline
        if args.save_png is not None:
            ts = timeline[-1] if args.timestamp is None else float(args.timestamp)
            out = viewer.save_keyframe_png(ts, args.save_png)
            print(f"saved_keyframe={out} timestamp={ts:.2f}s")
            return
        plt.show(block=False)
        prev_t = None
        for ts in timeline:
            if not plt.fignum_exists(viewer.figure.number):
                break
            viewer.draw_at_time(ts, mode="human")
            if prev_t is not None:
                plt.pause(max(0.001, (ts - prev_t) / max(args.speed, 1e-3)))
            prev_t = ts
        plt.show()
    finally:
        viewer.close()
