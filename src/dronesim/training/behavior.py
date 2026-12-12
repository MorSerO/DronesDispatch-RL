"""Paired, deterministic experiments on autonomous fleet decisions."""

from __future__ import annotations

from dataclasses import replace
from statistics import mean

import torch

from dronesim.sim import FleetScenario, TensorDroneEnv
from dronesim.sim.config import PerturbationConfig, RewardConfig
from dronesim.sim.env import FlightPhase
from dronesim.training.config import CurriculumStage
from dronesim.training.curriculum import build_curriculum_env
from dronesim.training.model import CloudBrainActorCritic

VARIANTS = (
    "control",
    "deadline_0",
    "deadline_1",
    "priority_0",
    "priority_1",
    "shared_pad",
    "no_map",
    "no_peers",
)

CAPACITY_VARIANTS = (
    "cap_control",
    "cap_deadline_0",
    "cap_deadline_1",
    "cap_priority_0",
    "cap_priority_1",
)


def variants(base: FleetScenario, deadline: float) -> dict[str, FleetScenario]:
    """One released task per drone. Never gate launches by index in this study."""
    n = len(base.drone_pad_ids)
    if n < 2 or len(base.tasks) != n:
        raise ValueError("expected at least two drones with one task each")
    tasks = tuple(replace(task, priority=1, deadline=deadline) for task in base.tasks)
    control = replace(base, tasks=tasks, max_active_tasks=n)
    result = dict.fromkeys(VARIANTS, control)
    for i in (0, 1):
        for field, value in (("deadline", deadline / 2), ("priority", 3)):
            changed = tuple(replace(t, **{field: value}) if t.drone_id == i else t for t in tasks)
            result[f"{field}_{i}"] = replace(control, tasks=changed)
    shared = next((p.id for p in base.map_data.pads if p.id not in base.drone_pad_ids), None)
    if shared is None:
        raise ValueError("shared destination requires one unused pad")
    result["shared_pad"] = replace(control, tasks=tuple(replace(t, dest_pad=shared) for t in tasks))
    return result


def capacity_variants(
    base: FleetScenario, deadline: float, max_active: int | None = None
) -> dict[str, FleetScenario]:
    """Paired capacity-constrained scenarios (default cap = max(1, n // 2))."""
    n = len(base.drone_pad_ids)
    if n < 2 or len(base.tasks) != n:
        raise ValueError("expected at least two drones with one task each")
    cap = max(1, n // 2) if max_active is None else max_active
    if not 1 <= cap < n:
        raise ValueError("capacity-constrained study requires 1 <= max_active < num_drones")
    tasks = tuple(replace(task, priority=1, deadline=deadline) for task in base.tasks)
    control = replace(base, tasks=tasks, max_active_tasks=cap)
    result = {"cap_control": control}
    for i in (0, 1):
        for field, value in (("deadline", deadline / 2), ("priority", 3)):
            changed = tuple(replace(t, **{field: value}) if t.drone_id == i else t for t in tasks)
            result[f"cap_{field}_{i}"] = replace(control, tasks=changed)
    return result


def policy_actions(model: CloudBrainActorCritic, observation: dict, variant: str) -> torch.Tensor:
    """Hide information only at inference. Physics and other drones remain active."""
    if variant == "no_map":
        updated = {**observation, "map_feat": torch.zeros_like(observation["map_feat"])}
        if "local_map" in observation:
            updated["local_map"] = torch.zeros_like(observation["local_map"])
        observation = updated
    if variant == "no_peers":
        # Run the same policy on each singleton fleet (including the shared map).
        actions = []
        for i in range(observation["drones"].shape[1]):
            single = {
                "map_feat": observation["map_feat"],
                "drones": observation["drones"][:, i : i + 1],
                "drone_mask": observation["drone_mask"][:, i : i + 1],
            }
            if "local_map" in observation:
                single["local_map"] = observation["local_map"][:, i : i + 1]
            actions.append(model.act(single, deterministic=True)[0])
        return torch.cat(actions, dim=1)
    return model.act(observation, deterministic=True)[0]


@torch.inference_mode()
def _run(
    model: CloudBrainActorCritic,
    env: TensorDroneEnv,
    variant: str,
    seed: int,
) -> list[dict]:
    obs, _ = env.reset(seed)
    launch = torch.full_like(env.task_index, -1)
    arrival = torch.full_like(launch, -1)
    peak = torch.zeros_like(env.step_count)
    peer_hit = torch.zeros_like(env.done)
    building_hit = torch.zeros_like(env.done)
    heights = torch.zeros_like(env.energy)
    duration = torch.zeros_like(env.energy)
    for step in range(env.config.max_episode_steps):
        active = ~env.done
        action = policy_actions(model, obs, variant)
        obs, _, done, info = env.step(action.float())
        events = info["events"]
        launch.masked_fill_(events["liftoff"], step)
        arrival.masked_fill_(events["task_complete"], step + 1)
        flying = (env.phase != FlightPhase.GROUND) & active[:, None]
        peak = torch.maximum(peak, flying.sum(1))
        heights += env.positions[..., 2] * flying
        duration += flying
        peer_hit |= events["drone_collision"].any(1)
        building_hit |= events["building_collision"].any(1)
        if done.all().item():
            break
    m = env.metrics()
    rows = []

    def times(ticks):
        return [None if t < 0 else round(t * env.dt, 5) for t in ticks.tolist()]

    for i, scenario in enumerate(env.scenarios):
        start = times(launch[i])
        end = times(arrival[i])
        rows.append(
            {
                "variant": variant,
                "seed": seed + i * 1009,
                "drones": env.max_drones,
                "max_active_tasks": scenario.max_active_tasks,
                "launch_s": start,
                "arrival_s": end,
                "unreleased_wait_s": [round(x, 5) for x in env.unreleased_wait_time[i].tolist()],
                "capacity_blocked_s": [round(x, 5) for x in env.capacity_blocked_time[i].tolist()],
                "policy_wait_s": [round(x, 5) for x in env.policy_wait_time[i].tolist()],
                "mean_height_m": [
                    float(h / d) if d else None
                    for h, d in zip(heights[i].tolist(), duration[i].tolist(), strict=True)
                ],
                "deadline_s": [t.deadline for t in scenario.tasks],
                "priority": [t.priority for t in scenario.tasks],
                "peak_airborne": int(peak[i]),
                "completed": int(m["completed_tasks"][i]),
                "on_time": int(m["completed_tasks"][i] - m["late_delivery_count"][i]),
                "collision": bool(m["collision_count"][i]),
                "drone_collision": bool(peer_hit[i]),
                "building_collision": bool(building_hit[i]),
                "separation_s": int(m["separation_violation_steps"][i]) * env.dt,
                "elapsed_s": int(env.step_count[i]) * env.dt,
                "energy": float(m["energy_consumed"][i]),
            }
        )
    return rows


def study(
    model: CloudBrainActorCritic,
    stage: CurriculumStage,
    fleets: list[int],
    episodes: int,
    num_envs: int,
    seed: int,
    *,
    include_capacity: bool = False,
    reward: RewardConfig | None = None,
    perturbation: PerturbationConfig | None = None,
) -> list[dict]:
    if not fleets or min(fleets) < 2 or len(set(fleets)) != len(fleets):
        raise ValueError("use distinct fleet sizes >= 2")
    if min(episodes, num_envs) < 1:
        raise ValueError("episodes and num_envs must be positive")
    device = next(model.parameters()).device
    model.eval()
    rows = []
    # Equal geometry and ordered task prefixes even across fleet sizes.
    pads = max(stage.pads, max(fleets) + 1)
    for n in fleets:
        setup = replace(stage, drones=n, pads=pads, tasks_per_drone=1, max_active_tasks=n)
        for offset in range(0, episodes, num_envs):
            first = seed + offset * 1009
            count = min(num_envs, episodes - offset)
            template = build_curriculum_env(
                setup,
                count,
                first,
                device,
                local_obs_grid_size=model.config.local_obs_grid_size,
                local_obs_radius_m=model.config.local_obs_radius_m,
                reward=reward,
                perturbation=perturbation,
            )
            try:
                cases = [variants(s, stage.deadline_per_leg) for s in template.scenarios]
                variant_names: list[str] = list(VARIANTS)
                if include_capacity:
                    for case, scenario in zip(cases, template.scenarios, strict=True):
                        case.update(capacity_variants(scenario, stage.deadline_per_leg))
                    variant_names.extend(CAPACITY_VARIANTS)
                for variant in variant_names:
                    env = TensorDroneEnv(
                        [c[variant] for c in cases], config=template.config, device=device
                    )
                    try:
                        rows.extend(_run(model, env, variant, first))
                    finally:
                        env.close()
            finally:
                template.close()
    return rows


def _summarize_paired(
    by_variant: dict[str, dict[int, dict]],
    prefix: str,
    control_name: str,
) -> dict:
    paired = {}
    for field in ("deadline", "priority"):
        effects = []
        first_in_both = 0
        for seed, first in by_variant[f"{prefix}{field}_0"].items():
            a, b = first["launch_s"][:2], by_variant[f"{prefix}{field}_1"][seed]["launch_s"][:2]
            if None not in a + b:
                effects.append(((b[0] - a[0]) + (a[1] - b[1])) / 2)
                first_in_both += int(a[0] < a[1] and b[1] < b[0])
        paired[field] = {
            "complete_pairs": len(effects),
            "excluded_pairs": len(by_variant[control_name]) - len(effects),
            "mean_advance_s": mean(effects) if effects else None,
            "urgent_first_both_rate": first_in_both / len(effects) if effects else None,
        }
    return paired


def summarize(rows: list[dict]) -> dict:
    """Pair within seed. Report censored launches separately from valid zero effects."""
    result = {}
    present_variants = {r["variant"] for r in rows}
    ordered = [v for v in (*VARIANTS, *CAPACITY_VARIANTS) if v in present_variants]
    for size in sorted({r["drones"] for r in rows}):
        by_variant = {
            v: {r["seed"]: r for r in rows if r["drones"] == size and r["variant"] == v}
            for v in ordered
        }
        groups = {}
        for variant, group in by_variant.items():
            launches = [t for r in group.values() for t in r["launch_s"] if t is not None]
            groups[variant] = {
                "episodes": len(group),
                "mean_launch_s": mean(launches) if launches else None,
                "never_launched_rate": 1 - len(launches) / (size * len(group)),
                "mean_peak_airborne": mean(r["peak_airborne"] for r in group.values()),
                "on_time_rate": mean(r["on_time"] / size for r in group.values()),
                "collision_rate": mean(r["collision"] for r in group.values()),
                "separation_rate": mean(r["separation_s"] > 0 for r in group.values()),
            }
        entry: dict = {
            "groups": groups,
            "paired": _summarize_paired(by_variant, "", "control"),
        }
        if all(v in by_variant for v in CAPACITY_VARIANTS):
            entry["paired_capacity"] = _summarize_paired(by_variant, "cap_", "cap_control")
        result[str(size)] = entry
    return result
