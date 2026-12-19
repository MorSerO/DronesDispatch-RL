"""Rigorous evaluation suite, split hashing, BC baseline, ablations, and multi-seed CIs."""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
import torch

from dronesim.sim.baseline import RuleBasedController
from dronesim.sim.config import PerturbationConfig, RewardConfig, SimulatorConfig
from dronesim.sim.env import TensorDroneEnv
from dronesim.sim.planners import EnvController
from dronesim.sim.scenario import FleetScenario
from dronesim.training.behavior import policy_actions
from dronesim.training.buffer import TeacherBuffer
from dronesim.training.config import CurriculumStage, ModelConfig, PPOConfig
from dronesim.training.curriculum import build_curriculum_env
from dronesim.training.inference import ensure_local_map_observation
from dronesim.training.model import CloudBrainActorCritic
from dronesim.training.ppo import PPOOptimizer

# Strictly disjoint seed bands isolating train, validation, and held-out test scenarios.
DATASET_SPLITS: dict[str, int] = {
    "train": 42,
    "val": 3_000_043,
    "test": 5_000_043,
}


@dataclass(frozen=True, slots=True)
class DetailedBenchmarkReport:
    policy_name: str
    split: str
    scenario_hash: str
    stage_name: str
    episodes: int
    ablation_type: str
    completion_rate: float | None
    on_time_rate: float | None
    safe_on_time_fleet_rate: float | None
    collisions_per_1000_flight_hours: float | None
    collision_episode_rate: float | None
    separation_violation_duration_s: float
    separation_pair_event_count: float
    no_fly_violation_rate: float | None
    mean_wait_s: float | None
    p95_wait_s: float | None
    mean_unreleased_wait_s: float | None
    mean_capacity_blocked_s: float | None
    mean_policy_wait_s: float | None
    never_launched_rate: float | None
    throughput_per_hour: float | None
    energy_per_delivered_task: float | None
    mean_inference_ms: float | None
    p95_inference_ms: float | None
    denominators: dict[str, float | int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def scenario_batch_hash(scenarios: Sequence[FleetScenario]) -> str:
    """Compute a deterministic SHA-256 hash over scenario maps, drones, caps, and tasks."""
    payload = [
        {
            "name": s.name,
            "map": s.map_data.to_dict(),
            "drone_pad_ids": list(s.drone_pad_ids),
            "max_active_tasks": int(s.max_active_tasks),
            "tasks": [t.to_dict() for t in s.tasks],
        }
        for s in scenarios
    ]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_split_scenarios(
    stage: CurriculumStage,
    *,
    split: str = "test",
    episodes: int = 16,
    seed_override: int | None = None,
) -> tuple[list[FleetScenario], int, str]:
    """Generate isolated scenarios for train/val/test split and return `(scenarios, seed, hash)`."""
    if split not in DATASET_SPLITS and seed_override is None:
        raise ValueError(f"unknown split '{split}'; choose from {sorted(DATASET_SPLITS)}")
    base_seed = DATASET_SPLITS[split] if seed_override is None else int(seed_override)
    env = build_curriculum_env(stage, episodes, base_seed, "cpu")
    try:
        scenarios = list(env.scenarios)
    finally:
        env.close()
    return scenarios, base_seed, scenario_batch_hash(scenarios)


class PolicyControllerAdapter:
    """Wrap a `CloudBrainActorCritic` as an `EnvController` with optional inference masking."""

    def __init__(
        self,
        model: CloudBrainActorCritic,
        *,
        deterministic: bool = True,
        inference_variant: str = "control",
    ) -> None:
        self.model = model
        self.deterministic = deterministic
        self.inference_variant = inference_variant
        self.model.eval()

    @torch.no_grad()
    def act(self, env: TensorDroneEnv) -> torch.Tensor:
        obs = ensure_local_map_observation(env, env.observe(), self.model)
        if self.inference_variant in ("no_map", "no_peers"):
            return policy_actions(self.model, obs, self.inference_variant).float()
        action, _, _, _ = self.model.act(obs, deterministic=self.deterministic)
        return action.float()


def permute_scenario_drones(
    scenario: FleetScenario, permutation: Sequence[int]
) -> FleetScenario:
    """Apply a bijective drone-index permutation to initial pads and tasks."""
    n = len(scenario.drone_pad_ids)
    if sorted(permutation) != list(range(n)):
        raise ValueError("permutation must be a bijection on 0..num_drones-1")
    inverse = [0] * n
    for new_idx, old_idx in enumerate(permutation):
        inverse[old_idx] = new_idx
    new_pads = tuple(scenario.drone_pad_ids[old_idx] for old_idx in permutation)
    new_tasks = tuple(
        replace(t, drone_id=inverse[t.drone_id]) if t.drone_id is not None else t
        for t in scenario.tasks
    )
    return replace(scenario, drone_pad_ids=new_pads, tasks=new_tasks)


def swap_task_attribute(
    scenario: FleetScenario, field: str, drone_a: int = 0, drone_b: int = 1
) -> FleetScenario:
    """Swap priority or deadline values between two drones' head tasks for causal ablations."""
    if field not in ("priority", "deadline"):
        raise ValueError("field must be 'priority' or 'deadline'")
    # A drone's chain runs in listed order, so its first listed task is the head. Later legs
    # keep their own values; changing them too would add a second, unintended intervention.
    heads = [
        next((i for i, t in enumerate(scenario.tasks) if t.drone_id == drone), None)
        for drone in (drone_a, drone_b)
    ]
    if heads[0] is None or heads[1] is None:
        return scenario
    tasks = list(scenario.tasks)
    head_a, head_b = tasks[heads[0]], tasks[heads[1]]
    tasks[heads[0]] = replace(head_a, **{field: getattr(head_b, field)})
    tasks[heads[1]] = replace(head_b, **{field: getattr(head_a, field)})
    return replace(scenario, tasks=tuple(tasks))


@torch.no_grad()
def evaluate_controller_detailed(
    controller: EnvController,
    scenarios: Sequence[FleetScenario],
    *,
    policy_name: str,
    stage_name: str,
    split: str = "test",
    seed: int = 5_000_043,
    ablation_type: str = "none",
    episode_seconds: float = 540.0,
    num_envs: int = 16,
    device: str = "cpu",
    local_obs_grid_size: int = 0,
    local_obs_radius_m: float = 50.0,
    perturbation: PerturbationConfig | None = None,
    reward: RewardConfig | None = None,
) -> DetailedBenchmarkReport:
    """Evaluate a controller on fixed scenarios and report full metrics & denominators."""
    if not scenarios:
        raise ValueError("scenarios cannot be empty")
    sc_hash = scenario_batch_hash(scenarios)
    resolved_device = torch.device(device)
    sim_cfg = SimulatorConfig(
        max_episode_steps=math.ceil(episode_seconds / 0.1),
        local_obs_grid_size=local_obs_grid_size,
        local_obs_radius_m=local_obs_radius_m,
        perturbation=perturbation or PerturbationConfig(),
        reward=reward or RewardConfig(),
    )

    total_tasks = 0
    total_completed = 0
    total_on_time = 0
    total_collisions = 0
    collision_episodes = 0
    no_fly_episodes = 0
    safe_on_time_episodes = 0
    total_flight_time_s = 0.0
    total_elapsed_s = 0.0
    total_energy = 0.0
    total_sep_duration_s = 0.0
    total_sep_pair_events = 0
    total_active_drones = 0
    never_launched_drones = 0

    wait_samples: list[float] = []
    unreleased_samples: list[float] = []
    cap_blocked_samples: list[float] = []
    policy_wait_samples: list[float] = []
    step_latencies_ms: list[float] = []

    episodes = len(scenarios)
    for offset in range(0, episodes, num_envs):
        chunk = scenarios[offset : offset + num_envs]
        env = TensorDroneEnv(chunk, config=sim_cfg, device=resolved_device)
        try:
            env.reset(seed + offset * 1009)
            if hasattr(controller, "reset_cache"):
                controller.reset_cache()
            for _ in range(env.config.max_episode_steps):
                if resolved_device.type == "cuda":
                    torch.cuda.synchronize(resolved_device)
                t0 = time.perf_counter()
                actions = controller.act(env)
                if resolved_device.type == "cuda":
                    torch.cuda.synchronize(resolved_device)
                step_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                _, _, done, info = env.step(actions.float())
                if done.all().item():
                    break

            m = env.metrics()
            events = info["events"]
            mask = env.scenario_batch.drone_mask
            for i in range(len(chunk)):
                ep_total = int(m["total_tasks"][i].item())
                ep_comp = int(m["completed_tasks"][i].item())
                ep_late = int(m["late_delivery_count"][i].item())
                ep_on_time = ep_comp - ep_late
                ep_col = int(m["collision_count"][i].item())
                ep_nfz = int(m["no_fly_violation_count"][i].item())
                ep_alt = int(m["altitude_violation_count"][i].item())
                ep_bnd = int(m["boundary_violation_count"][i].item())
                ep_sep_steps = int(m["separation_violation_steps"][i].item())
                ep_depleted = bool(events["energy_depleted"][i].any().item())

                total_tasks += ep_total
                total_completed += ep_comp
                total_on_time += ep_on_time
                total_collisions += ep_col
                collision_episodes += int(ep_col > 0)
                no_fly_episodes += int(ep_nfz > 0)
                is_safe_on_time = (
                    ep_total > 0
                    and ep_on_time == ep_total
                    and (ep_col + ep_nfz + ep_alt + ep_bnd + ep_sep_steps) == 0
                    and not ep_depleted
                )
                safe_on_time_episodes += int(is_safe_on_time)
                total_flight_time_s += float(m["flight_time"][i].item())
                total_elapsed_s += float(m["elapsed_time"][i].item())
                total_energy += float(m["energy_consumed"][i].item())
                total_sep_duration_s += float(m["separation_violation_duration_s"][i].item())
                total_sep_pair_events += int(m["separation_pair_event_count"][i].item())

                active_drones = mask[i].nonzero(as_tuple=False).squeeze(-1).tolist()
                total_active_drones += len(active_drones)
                for d in active_drones:
                    u_w = float(env.unreleased_wait_time[i, d].item())
                    c_w = float(env.capacity_blocked_time[i, d].item())
                    p_w = float(env.policy_wait_time[i, d].item())
                    unreleased_samples.append(u_w)
                    cap_blocked_samples.append(c_w)
                    policy_wait_samples.append(p_w)
                    # Wait after task release = capacity_blocked + policy_wait.
                    wait_samples.append(c_w + p_w)
                    if int(env.liftoff_count[i, d].item()) == 0:
                        never_launched_drones += 1
        finally:
            env.close()

    total_flight_hours = total_flight_time_s / 3600.0
    total_elapsed_hours = total_elapsed_s / 3600.0

    def _safe_div(num: float, den: float) -> float | None:
        return None if den <= 0.0 else float(num / den)

    return DetailedBenchmarkReport(
        policy_name=policy_name,
        split=split,
        scenario_hash=sc_hash,
        stage_name=stage_name,
        episodes=episodes,
        ablation_type=ablation_type,
        completion_rate=_safe_div(total_completed, total_tasks),
        on_time_rate=_safe_div(total_on_time, total_tasks),
        safe_on_time_fleet_rate=_safe_div(safe_on_time_episodes, episodes),
        collisions_per_1000_flight_hours=(
            None
            if total_flight_hours <= 0.0
            else float(total_collisions / total_flight_hours * 1000.0)
        ),
        collision_episode_rate=_safe_div(collision_episodes, episodes),
        separation_violation_duration_s=float(total_sep_duration_s / max(1, episodes)),
        separation_pair_event_count=float(total_sep_pair_events / max(1, episodes)),
        no_fly_violation_rate=_safe_div(no_fly_episodes, episodes),
        mean_wait_s=float(np.mean(wait_samples)) if wait_samples else None,
        p95_wait_s=float(np.percentile(wait_samples, 95)) if wait_samples else None,
        mean_unreleased_wait_s=(
            float(np.mean(unreleased_samples)) if unreleased_samples else None
        ),
        mean_capacity_blocked_s=(
            float(np.mean(cap_blocked_samples)) if cap_blocked_samples else None
        ),
        mean_policy_wait_s=float(np.mean(policy_wait_samples)) if policy_wait_samples else None,
        never_launched_rate=_safe_div(never_launched_drones, total_active_drones),
        throughput_per_hour=_safe_div(total_completed, total_elapsed_hours),
        energy_per_delivered_task=_safe_div(total_energy, total_completed),
        mean_inference_ms=float(np.mean(step_latencies_ms)) if step_latencies_ms else None,
        p95_inference_ms=float(np.percentile(step_latencies_ms, 95)) if step_latencies_ms else None,
        denominators={
            "episodes": episodes,
            "total_tasks": total_tasks,
            "completed_tasks": total_completed,
            "on_time_tasks": total_on_time,
            "total_collisions": total_collisions,
            "total_active_drones": total_active_drones,
            "total_flight_hours": round(total_flight_hours, 6),
            "total_elapsed_hours": round(total_elapsed_hours, 6),
            "inference_steps": len(step_latencies_ms),
        },
    )


def train_bc_baseline(
    stage: CurriculumStage,
    model_config: ModelConfig,
    *,
    num_envs: int = 4,
    rollout_steps: int = 64,
    updates: int = 2,
    epochs: int = 2,
    minibatch_size: int = 64,
    learning_rate: float = 3e-4,
    seed: int = 42,
    device: str = "cpu",
) -> tuple[CloudBrainActorCritic, list[float]]:
    """Pure Behavior Cloning (BC) baseline trained solely by teacher imitation (no PPO)."""
    torch.manual_seed(seed)
    resolved_device = torch.device(device)
    model = CloudBrainActorCritic(model_config).to(resolved_device)
    ppo_cfg = PPOConfig(
        total_env_steps=max(1, num_envs * rollout_steps * updates),
        rollout_steps=rollout_steps,
        learning_rate=learning_rate,
        update_epochs=epochs,
        minibatch_size=minibatch_size,
        mixed_precision=False,
    )
    optimizer = PPOOptimizer(model, ppo_cfg, resolved_device)
    teacher = RuleBasedController()
    env = build_curriculum_env(
        stage,
        num_envs,
        seed,
        resolved_device,
        local_obs_grid_size=model_config.local_obs_grid_size,
        local_obs_radius_m=model_config.local_obs_radius_m,
    )
    losses: list[float] = []
    try:
        obs, _ = env.reset(seed)
        tbuf = TeacherBuffer(
            rollout_steps,
            num_envs,
            env.max_drones,
            model_config.drone_state_size,
            obs["map_feat"],
            obs["drone_mask"],
            local_obs_grid_size=model_config.local_obs_grid_size,
        )
        for _ in range(updates):
            tbuf.clear()
            for _ in range(rollout_steps):
                t_act = teacher.act(env)
                tbuf.add(obs["drones"], t_act, local_maps=obs.get("local_map"))
                obs, _, done, _ = env.step(t_act)
                if done.any().item():
                    obs, _ = env.reset_done(done)
            losses.append(optimizer.imitate(tbuf, minibatch_size=minibatch_size, epochs=epochs))
    finally:
        env.close()
    model.eval()
    return model, losses


def paired_difference_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    confidence: float = 0.95,
    bootstrap_samples: int = 2000,
    seed: int = 0,
) -> dict[str, float | int | None]:
    """Compute paired difference `(B - A)` mean, std, and percentile bootstrap CI across seeds."""
    if len(values_a) != len(values_b):
        raise ValueError("values_a and values_b must have the same number of paired seeds")
    n = len(values_a)
    if n == 0:
        return {"n_seeds": 0, "mean_diff": None, "std_diff": None, "ci_low": None, "ci_high": None}
    diffs = [float(b) - float(a) for a, b in zip(values_a, values_b, strict=True)]
    mean_d = float(np.mean(diffs))
    if n == 1:
        return {
            "n_seeds": 1,
            "mean_diff": mean_d,
            "std_diff": None,
            "ci_low": None,
            "ci_high": None,
        }
    std_d = float(np.std(diffs, ddof=1))
    rng = random.Random(seed)
    boot_means = [
        sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(bootstrap_samples)
    ]
    alpha = (1.0 - confidence) / 2.0
    ci_low = float(np.percentile(boot_means, alpha * 100.0))
    ci_high = float(np.percentile(boot_means, (1.0 - alpha) * 100.0))
    return {
        "n_seeds": n,
        "mean_diff": mean_d,
        "std_diff": std_d,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def run_inference_ablations(
    model: CloudBrainActorCritic,
    scenarios: Sequence[FleetScenario],
    *,
    stage_name: str,
    split: str = "test",
    seed: int = 5_000_043,
    episode_seconds: float = 540.0,
    num_envs: int = 16,
    device: str = "cpu",
) -> dict[str, dict[str, Any]]:
    """Run inference-time input ablations (clearly distinguished from retrained ablations)."""
    n_drones = len(scenarios[0].drone_pad_ids)
    reversed_perm = list(reversed(range(n_drones)))
    permuted = [permute_scenario_drones(s, reversed_perm) for s in scenarios]
    priority_swapped = [swap_task_attribute(s, "priority", 0, 1) for s in scenarios]
    deadline_swapped = [swap_task_attribute(s, "deadline", 0, 1) for s in scenarios]

    grid = model.config.local_obs_grid_size
    radius = model.config.local_obs_radius_m
    runs = [
        ("full", scenarios, "control", "none"),
        ("drone_permutation", permuted, "control", "inference_input_perturbation"),
        ("priority_swap", priority_swapped, "control", "inference_input_perturbation"),
        ("deadline_swap", deadline_swapped, "control", "inference_input_perturbation"),
        ("no_map_masked", scenarios, "no_map", "inference_masking"),
        ("no_peers_masked", scenarios, "no_peers", "inference_masking"),
    ]
    results: dict[str, dict[str, Any]] = {}
    for name, sc_list, variant, abl_type in runs:
        adapter = PolicyControllerAdapter(model, deterministic=True, inference_variant=variant)
        rep = evaluate_controller_detailed(
            adapter,
            sc_list,
            policy_name=name,
            stage_name=stage_name,
            split=split,
            seed=seed,
            ablation_type=abl_type,
            episode_seconds=episode_seconds,
            num_envs=num_envs,
            device=device,
            local_obs_grid_size=grid,
            local_obs_radius_m=radius,
        )
        results[name] = rep.to_dict()
    return results
