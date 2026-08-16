"""Deterministic checkpoint evaluation on held-out procedural scenarios."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch

from dronesim.sim import SimulatorConfig, TensorDroneEnv, load_scenario
from dronesim.training.config import TrainingConfig
from dronesim.training.curriculum import build_curriculum_env
from dronesim.training.model import CloudBrainActorCritic


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    stage: str
    episodes: int
    mean_return: float
    mean_success_rate: float
    collision_rate: float
    mean_lateness_seconds: float


def evaluate_checkpoint(
    config: TrainingConfig,
    checkpoint_path: str | Path,
    *,
    stage_index: int | None = None,
    episodes: int = 128,
    num_envs: int = 16,
    device: str | None = None,
    seed: int = 1_000_042,
    scenario_path: str | Path | None = None,
    episode_seconds: float | None = None,
) -> EvaluationResult:
    if episodes <= 0 or num_envs <= 0:
        raise ValueError("episodes and num_envs must be positive")
    if episode_seconds is not None and episode_seconds <= 0:
        raise ValueError("episode_seconds must be positive")
    resolved_device = _resolve_device(device or config.device)
    state = torch.load(checkpoint_path, map_location=resolved_device, weights_only=False)
    if scenario_path is None:
        selected_stage = int(state.get("stage_index", 0)) if stage_index is None else stage_index
        if not 0 <= selected_stage < len(config.curriculum):
            raise ValueError("stage index out of range")
        stage = config.curriculum[selected_stage]
        stage_name = stage.name
        env = build_curriculum_env(stage, num_envs, seed, resolved_device)
    else:
        scenario = load_scenario(scenario_path)
        last_deadline = max((task.deadline for task in scenario.tasks), default=900.0)
        duration = episode_seconds or max(1200.0, last_deadline + 300.0)
        simulator_config = SimulatorConfig(max_episode_steps=math.ceil(duration / 0.1))
        env = TensorDroneEnv(
            [scenario] * num_envs,
            config=simulator_config,
            device=resolved_device,
        )
        stage_name = f"custom:{scenario.name}"
    model = CloudBrainActorCritic(config.model).to(resolved_device)
    model.load_state_dict(state["model"])
    model.eval()
    observation, _ = env.reset(seed)
    running_return = torch.zeros(num_envs, device=resolved_device)
    episode_returns: list[float] = []
    success_rates: list[float] = []
    collisions: list[float] = []
    lateness: list[float] = []
    amp_enabled = config.ppo.mixed_precision and resolved_device.type == "cuda"
    amp_dtype = torch.bfloat16 if config.ppo.amp_dtype == "bfloat16" else torch.float16

    try:
        while len(episode_returns) < episodes:
            with (
                torch.no_grad(),
                torch.autocast(
                    device_type=resolved_device.type,
                    dtype=amp_dtype,
                    enabled=amp_enabled,
                ),
            ):
                actions, _, _, _ = model.act(observation, deterministic=True)
            next_observation, reward, done, info = env.step(actions.float())
            running_return += reward
            if done.any().item():
                indices = done.nonzero(as_tuple=False).squeeze(-1)
                remaining = episodes - len(episode_returns)
                indices = indices[:remaining]
                metrics = info["metrics"]
                episode_returns.extend(running_return[indices].detach().cpu().tolist())
                success_rates.extend(metrics["success_rate"][indices].detach().cpu().tolist())
                collisions.extend(
                    (metrics["collision_count"][indices] > 0).float().detach().cpu().tolist()
                )
                lateness.extend(metrics["total_lateness"][indices].detach().cpu().tolist())
                running_return[done] = 0.0
                next_observation, _ = env.reset_done(done)
            observation = next_observation
    finally:
        env.close()

    return EvaluationResult(
        stage=stage_name,
        episodes=episodes,
        mean_return=_mean(episode_returns),
        mean_success_rate=_mean(success_rates),
        collision_rate=_mean(collisions),
        mean_lateness_seconds=_mean(lateness),
    )


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if resolved.type == "cuda" and resolved.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return resolved


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
