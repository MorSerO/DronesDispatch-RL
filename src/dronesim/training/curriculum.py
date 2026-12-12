"""Procedural environment construction for gradual curriculum stages."""

from __future__ import annotations

import math
import random
from dataclasses import replace

import torch

from dronesim.maps import MapBounds, RandomMapConfig, generate_random_map
from dronesim.sim.config import PerturbationConfig, RewardConfig, SimulatorConfig
from dronesim.sim.env import TensorDroneEnv
from dronesim.sim.scenario import generate_scenario
from dronesim.sim.tasks import TaskStreamConfig
from dronesim.training.config import CurriculumStage


def build_curriculum_env(
    stage: CurriculumStage,
    num_envs: int,
    seed: int,
    device: str | torch.device,
    *,
    local_obs_grid_size: int = 0,
    local_obs_radius_m: float = 50.0,
    perturbation: PerturbationConfig | None = None,
    reward: RewardConfig | None = None,
) -> TensorDroneEnv:
    scenarios = []
    building_min = max(6.0, stage.map_size * 0.018)
    building_max = max(building_min + 1.0, stage.map_size * 0.065)
    no_fly_min = max(12.0, stage.map_size * 0.035)
    no_fly_max = max(no_fly_min + 1.0, stage.map_size * 0.1)
    for env_index in range(num_envs):
        scenario_seed = seed + env_index * 1009
        map_config = RandomMapConfig(
            bounds=MapBounds(0.0, 0.0, stage.map_size, stage.map_size),
            building_count=stage.buildings,
            pad_count=stage.pads,
            no_fly_zone_count=stage.no_fly_zones,
            building_width_range=(building_min, building_max),
            building_depth_range=(building_min, building_max),
            building_height_range=(8.0, 130.0),
            no_fly_size_range=(no_fly_min, no_fly_max),
            pad_edge_margin=max(8.0, stage.map_size * 0.03),
            pad_clearance=max(5.0, stage.map_size * 0.015),
            pad_min_separation=max(15.0, stage.map_size * 0.08),
            layout="street_grid" if stage.buildings >= 12 else "random",
            ensure_reachable=True,
        )
        map_data = generate_random_map(
            map_config, scenario_seed, name=f"{stage.name}-{scenario_seed}"
        )
        stream = TaskStreamConfig(
            mode=stage.task_stream_mode,
            rate=stage.task_rate,
            max_active=stage.max_active_tasks,
        )
        scenario = generate_scenario(
            map_data,
            num_drones=stage.drones,
            tasks_per_drone=stage.tasks_per_drone,
            seed=scenario_seed,
            name=f"{stage.name}-{scenario_seed}",
            task_stream=stream,
            deadline_per_leg=stage.deadline_per_leg,
        )
        if stage.min_deadline_fraction < 1:
            # One factor per chain preserves deadline order and leaves routes unchanged.
            rng = random.Random(f"deadlines-{scenario_seed}")
            fractions = [rng.uniform(stage.min_deadline_fraction, 1) for _ in range(stage.drones)]
            tasks = tuple(
                replace(
                    t, deadline=t.generation_time
                    + fractions[t.drone_id] * (t.deadline - t.generation_time),
                )
                for t in scenario.tasks
            )
            scenario = replace(scenario, tasks=tasks)
        scenarios.append(scenario)
    simulator_config = SimulatorConfig(
        max_episode_steps=math.ceil(stage.episode_seconds / 0.1),
        local_obs_grid_size=local_obs_grid_size,
        local_obs_radius_m=local_obs_radius_m,
        perturbation=perturbation or PerturbationConfig(),
        reward=reward or RewardConfig(),
    )
    return TensorDroneEnv(scenarios, config=simulator_config, device=device)
