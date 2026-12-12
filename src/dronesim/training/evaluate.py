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

# Separate from the C0 student gate (1_000_042) and the training map stream.
TEST_SEED = 5_000_043


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    stage: str
    episodes: int
    mean_return: float
    mean_success_rate: float
    collision_rate: float
    mean_lateness_seconds: float
    timeout_rate: float = 0.0
    boundary_violation_rate: float = 0.0
    altitude_violation_rate: float = 0.0
    deadline_miss_rate: float = 0.0
    on_time_rate: float = 0.0
    no_fly_violation_rate: float = 0.0
    separation_violation_rate: float = 0.0
    energy_depletion_rate: float = 0.0
    safe_on_time_fleet_rate: float = 0.0


def evaluate_checkpoint(
    config: TrainingConfig,
    checkpoint_path: str | Path,
    *,
    stage_index: int | None = None,
    episodes: int = 128,
    num_envs: int = 16,
    device: str | None = None,
    seed: int = TEST_SEED,
    scenario_path: str | Path | None = None,
    episode_seconds: float | None = None,
    deterministic: bool = True,
) -> EvaluationResult:
    if episodes <= 0 or num_envs <= 0:
        raise ValueError("episodes and num_envs must be positive")
    if episode_seconds is not None and episode_seconds <= 0:
        raise ValueError("episode_seconds must be positive")
    resolved_device = _resolve_device(device or config.device)
    num_envs = min(num_envs, episodes)
    state = torch.load(checkpoint_path, map_location=resolved_device, weights_only=False)
    if scenario_path is None:
        selected_stage = int(state.get("stage_index", 0)) if stage_index is None else stage_index
        if not 0 <= selected_stage < len(config.curriculum):
            raise ValueError("stage index out of range")
        stage = config.curriculum[selected_stage]
        stage_name = stage.name
        env = build_curriculum_env(
            stage,
            num_envs,
            seed,
            resolved_device,
            local_obs_grid_size=config.model.local_obs_grid_size,
            local_obs_radius_m=config.model.local_obs_radius_m,
            reward=config.reward,
            perturbation=config.perturbation,
        )
    else:
        scenario = load_scenario(scenario_path)
        last_deadline = max((task.deadline for task in scenario.tasks), default=900.0)
        duration = episode_seconds or max(1200.0, last_deadline + 300.0)
        simulator_config = SimulatorConfig(
            max_episode_steps=math.ceil(duration / 0.1),
            local_obs_grid_size=config.model.local_obs_grid_size,
            local_obs_radius_m=config.model.local_obs_radius_m,
            reward=config.reward,
            perturbation=config.perturbation,
        )
        env = TensorDroneEnv(
            [scenario] * num_envs,
            config=simulator_config,
            device=resolved_device,
        )
        stage_name = f"custom:{scenario.name}"
    model = CloudBrainActorCritic(config.model).to(resolved_device)
    model.load_policy_weights(state["model"])
    model.eval()
    torch.manual_seed(seed)
    observation, _ = env.reset(seed)
    running_return = torch.zeros(num_envs, device=resolved_device)
    episode_returns: list[float] = []
    success_rates: list[float] = []
    collisions: list[float] = []
    lateness: list[float] = []
    rates_by_episode: dict[str, list[float]] = {}
    amp_enabled = config.ppo.mixed_precision and resolved_device.type == "cuda"
    amp_dtype = torch.bfloat16 if config.ppo.amp_dtype == "bfloat16" else torch.float16

    try:
        while len(episode_returns) < episodes:
            live = ~env.done
            with (
                torch.no_grad(),
                torch.autocast(
                    device_type=resolved_device.type,
                    dtype=amp_dtype,
                    enabled=amp_enabled,
                ),
            ):
                actions, _, _, _ = model.act(observation, deterministic=deterministic)
            next_observation, reward, done, info = env.step(actions.float())
            running_return += reward
            newly_done = done & live
            if newly_done.any().item():
                indices = newly_done.nonzero(as_tuple=False).squeeze(-1)
                metrics = info["metrics"]
                episode_returns.extend(running_return[indices].detach().cpu().tolist())
                success_rates.extend(metrics["success_rate"][indices].detach().cpu().tolist())
                collisions.extend(
                    (metrics["collision_count"][indices] > 0).float().detach().cpu().tolist()
                )
                lateness.extend(metrics["total_lateness"][indices].detach().cpu().tolist())
                total = metrics["total_tasks"]
                on_time = metrics["completed_tasks"] - metrics["late_delivery_count"]
                violations = (
                    metrics["collision_count"] + metrics["boundary_violation_count"]
                    + metrics["altitude_violation_count"] + metrics["no_fly_violation_count"]
                    + metrics["separation_violation_steps"]
                )
                depleted = info["events"]["energy_depleted"].any(dim=1)
                rates = {
                    "on_time": on_time / total.clamp_min(1),
                    "no_fly": (metrics["no_fly_violation_count"] > 0).float(),
                    "separation": (metrics["separation_violation_steps"] > 0).float(),
                    "depleted": depleted.float(),
                    "safe": (
                        (total > 0) & (on_time == total) & (violations == 0) & ~depleted
                    ).float(),
                    "timeout": info["events"]["timeout"].float(),
                    "boundary": (metrics["boundary_violation_count"] > 0).float(),
                    "altitude": (metrics["altitude_violation_count"] > 0).float(),
                    "deadline": (
                        metrics["deadline_miss_count"] / metrics["total_tasks"].clamp_min(1)
                    ),
                }
                for key, value in rates.items():
                    rates_by_episode.setdefault(key, []).extend(value[indices].cpu().tolist())
            observation = next_observation
            if done.all().item() and len(episode_returns) < episodes:
                # Complete every environment in a wave before moving on. Resetting
                # fast failures early biases episode-count evaluation against slow successes.
                env.close()
                count = min(num_envs, episodes - len(episode_returns))
                batch_seed = seed + len(episode_returns) * 1009
                if scenario_path is None:
                    env = build_curriculum_env(
                        stage,
                        count,
                        batch_seed,
                        resolved_device,
                        local_obs_grid_size=config.model.local_obs_grid_size,
                        local_obs_radius_m=config.model.local_obs_radius_m,
                        reward=config.reward,
                        perturbation=config.perturbation,
                    )
                else:
                    env = TensorDroneEnv(
                        [scenario] * count, config=simulator_config, device=resolved_device
                    )
                observation, _ = env.reset(batch_seed)
                running_return = torch.zeros(count, device=resolved_device)
    finally:
        env.close()

    return EvaluationResult(
        stage=stage_name,
        episodes=episodes,
        mean_return=_mean(episode_returns),
        mean_success_rate=_mean(success_rates),
        collision_rate=_mean(collisions),
        mean_lateness_seconds=_mean(lateness),
        timeout_rate=_mean(rates_by_episode["timeout"]),
        boundary_violation_rate=_mean(rates_by_episode["boundary"]),
        altitude_violation_rate=_mean(rates_by_episode["altitude"]),
        deadline_miss_rate=_mean(rates_by_episode["deadline"]),
        on_time_rate=_mean(rates_by_episode["on_time"]),
        no_fly_violation_rate=_mean(rates_by_episode["no_fly"]),
        separation_violation_rate=_mean(rates_by_episode["separation"]),
        energy_depletion_rate=_mean(rates_by_episode["depleted"]),
        safe_on_time_fleet_rate=_mean(rates_by_episode["safe"]),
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
