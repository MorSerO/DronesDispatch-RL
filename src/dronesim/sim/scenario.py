"""Fleet scenario definitions and padded task tensors."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from dronesim.maps.io import load_map, save_map
from dronesim.maps.models import MapData
from dronesim.sim.tasks import (
    TaskStreamConfig,
    TransportTask,
    _validate_pad_ids,
    generate_task_chains,
    load_tasks,
    save_tasks,
)


@dataclass(frozen=True, slots=True)
class FleetScenario:
    map_data: MapData
    drone_pad_ids: tuple[int, ...]
    tasks: tuple[TransportTask, ...]
    name: str = "scenario"
    max_active_tasks: int = 20

    def __post_init__(self) -> None:
        object.__setattr__(self, "drone_pad_ids", tuple(self.drone_pad_ids))
        object.__setattr__(self, "tasks", tuple(self.tasks))
        if not self.drone_pad_ids:
            raise ValueError("scenario needs at least one drone")
        if self.max_active_tasks <= 0:
            raise ValueError("max_active_tasks must be positive")
        pad_ids = {pad.id for pad in self.map_data.pads}
        if any(pad_id not in pad_ids for pad_id in self.drone_pad_ids):
            raise ValueError("drone references an unknown initial pad")
        _validate_pad_ids(self.map_data, self.tasks)
        self._validate_task_chains()

    def _validate_task_chains(self) -> None:
        chains: list[list[TransportTask]] = [[] for _ in self.drone_pad_ids]
        unassigned: list[TransportTask] = []
        for task in self.tasks:
            if task.drone_id is None:
                unassigned.append(task)
            elif task.drone_id >= len(chains):
                raise ValueError(f"task {task.id} references an unknown drone")
            else:
                chains[task.drone_id].append(task)
        for task in unassigned:
            candidates = [
                index
                for index, chain in enumerate(chains)
                if (chain[-1].dest_pad if chain else self.drone_pad_ids[index]) == task.origin_pad
            ]
            if not candidates:
                raise ValueError(f"unassigned task {task.id} cannot continue any drone chain")
            chains[min(candidates, key=lambda index: len(chains[index]))].append(task)
        for drone_id, chain in enumerate(chains):
            expected_origin = self.drone_pad_ids[drone_id]
            for task in chain:
                if task.origin_pad != expected_origin:
                    raise ValueError(
                        f"task {task.id} breaks drone {drone_id} chain at pad {expected_origin}"
                    )
                expected_origin = task.dest_pad


def generate_scenario(
    map_data: MapData,
    num_drones: int,
    tasks_per_drone: int,
    seed: int,
    name: str | None = None,
    task_stream: TaskStreamConfig | None = None,
    deadline_per_leg: float = 600.0,
) -> FleetScenario:
    if num_drones <= 0:
        raise ValueError("num_drones must be positive")
    if not map_data.pads:
        raise ValueError("map needs pads")
    initial = tuple(map_data.pads[index % len(map_data.pads)].id for index in range(num_drones))
    tasks = generate_task_chains(
        map_data,
        initial,
        tasks_per_drone,
        seed,
        deadline_per_leg=deadline_per_leg,
        stream=task_stream,
    )
    return FleetScenario(
        map_data,
        initial,
        tasks,
        name or f"scenario-{seed}",
        max_active_tasks=(task_stream or TaskStreamConfig()).max_active,
    )


@dataclass(frozen=True, slots=True)
class ScenarioTensorBatch:
    drone_mask: Tensor  # [B, N]
    initial_pad_index: Tensor  # [B, N]
    task_origin: Tensor  # [B, N, K]
    task_destination: Tensor  # [B, N, K]
    task_payload: Tensor  # [B, N, K]
    task_deadline: Tensor  # [B, N, K]
    task_priority: Tensor  # [B, N, K]
    task_generation_time: Tensor  # [B, N, K]
    task_count: Tensor  # [B, N]
    max_active_tasks: Tensor  # [B]

    @property
    def device(self) -> torch.device:
        return self.drone_mask.device

    @property
    def num_envs(self) -> int:
        return self.drone_mask.shape[0]

    @property
    def max_drones(self) -> int:
        return self.drone_mask.shape[1]

    @property
    def max_tasks_per_drone(self) -> int:
        return self.task_origin.shape[2]

    @classmethod
    def from_scenarios(
        cls,
        scenarios: Sequence[FleetScenario],
        device: str | torch.device,
        max_drones: int | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> ScenarioTensorBatch:
        if not scenarios:
            raise ValueError("scenarios cannot be empty")
        drone_limit = max_drones or max(len(scenario.drone_pad_ids) for scenario in scenarios)
        if any(len(scenario.drone_pad_ids) > drone_limit for scenario in scenarios):
            raise ValueError("max_drones is smaller than a scenario fleet")

        assigned = [_assigned_chains(scenario) for scenario in scenarios]
        max_tasks = max(1, max((len(chain) for group in assigned for chain in group), default=0))
        batch = len(scenarios)
        mask = torch.zeros((batch, drone_limit), dtype=torch.bool, device=device)
        initial = torch.zeros((batch, drone_limit), dtype=torch.long, device=device)
        origins = torch.zeros((batch, drone_limit, max_tasks), dtype=torch.long, device=device)
        destinations = torch.zeros_like(origins)
        payload = torch.zeros((batch, drone_limit, max_tasks), dtype=dtype, device=device)
        deadline = torch.zeros_like(payload)
        priority = torch.zeros_like(payload)
        generation_time = torch.zeros_like(payload)
        counts = torch.zeros((batch, drone_limit), dtype=torch.long, device=device)
        max_active = torch.tensor(
            [scenario.max_active_tasks for scenario in scenarios],
            dtype=torch.long,
            device=device,
        )

        for env_index, (scenario, chains) in enumerate(zip(scenarios, assigned, strict=True)):
            pad_lookup = {pad.id: index for index, pad in enumerate(scenario.map_data.pads)}
            fleet_size = len(scenario.drone_pad_ids)
            mask[env_index, :fleet_size] = True
            initial[env_index, :fleet_size] = torch.tensor(
                [pad_lookup[pad_id] for pad_id in scenario.drone_pad_ids], device=device
            )
            for drone_id, chain in enumerate(chains):
                counts[env_index, drone_id] = len(chain)
                for task_index, task in enumerate(chain):
                    origins[env_index, drone_id, task_index] = pad_lookup[task.origin_pad]
                    destinations[env_index, drone_id, task_index] = pad_lookup[task.dest_pad]
                    payload[env_index, drone_id, task_index] = task.payload_kg
                    deadline[env_index, drone_id, task_index] = task.deadline
                    priority[env_index, drone_id, task_index] = task.priority
                    generation_time[env_index, drone_id, task_index] = task.generation_time
        return cls(
            mask,
            initial,
            origins,
            destinations,
            payload,
            deadline,
            priority,
            generation_time,
            counts,
            max_active,
        )


def _assigned_chains(scenario: FleetScenario) -> list[list[TransportTask]]:
    chains: list[list[TransportTask]] = [[] for _ in scenario.drone_pad_ids]
    for task in scenario.tasks:
        if task.drone_id is not None:
            chains[task.drone_id].append(task)
    for task in (task for task in scenario.tasks if task.drone_id is None):
        candidates = [
            index
            for index, chain in enumerate(chains)
            if (chain[-1].dest_pad if chain else scenario.drone_pad_ids[index]) == task.origin_pad
        ]
        target = min(candidates, key=lambda index: len(chains[index]))
        chains[target].append(task)
    return chains


def save_scenario(scenario: FleetScenario, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    map_path = destination.with_suffix(".map.json")
    task_path = destination.with_suffix(".tasks.json")
    save_map(scenario.map_data, map_path)
    save_tasks(scenario.tasks, task_path)
    payload = {
        "schema_version": 1,
        "name": scenario.name,
        "map": map_path.name,
        "tasks": task_path.name,
        "drones": [
            {"id": drone_id, "pad": pad_id}
            for drone_id, pad_id in enumerate(scenario.drone_pad_ids)
        ],
        "max_active_tasks": scenario.max_active_tasks,
    }
    temporary = destination.with_name(f".{destination.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    temporary.replace(destination)
    return destination


def load_scenario(path: str | Path) -> FleetScenario:
    source = Path(path)
    with source.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported scenario schema")
    drones = sorted(payload["drones"], key=lambda item: int(item["id"]))
    expected_ids = list(range(len(drones)))
    if [int(item["id"]) for item in drones] != expected_ids:
        raise ValueError("scenario drone ids must be contiguous from zero")
    return FleetScenario(
        map_data=load_map(source.parent / payload["map"]),
        drone_pad_ids=tuple(int(item["pad"]) for item in drones),
        tasks=load_tasks(source.parent / payload["tasks"]),
        name=str(payload.get("name", source.stem)),
        max_active_tasks=int(payload.get("max_active_tasks", 20)),
    )
