"""Transport task schema, manual creation, and deterministic random streams."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dronesim.maps.models import MapData


@dataclass(frozen=True, slots=True)
class TransportTask:
    id: int
    origin_pad: int
    dest_pad: int
    payload_kg: float = 1.0
    deadline: float = 600.0
    priority: int = 1
    drone_id: int | None = None
    generation_time: float = 0.0

    def __post_init__(self) -> None:
        if self.id < 0:
            raise ValueError("task id cannot be negative")
        if self.origin_pad == self.dest_pad:
            raise ValueError("task origin and destination must differ")
        if (
            self.payload_kg < 0
            or self.deadline <= 0
            or self.priority < 1
            or self.generation_time < 0
            or self.generation_time >= self.deadline
        ):
            raise ValueError("invalid task payload, deadline, or priority")
        if self.drone_id is not None and self.drone_id < 0:
            raise ValueError("drone_id cannot be negative")

    def to_dict(self) -> dict[str, int | float | None]:
        return {
            "id": self.id,
            "origin_pad": self.origin_pad,
            "dest_pad": self.dest_pad,
            "payload_kg": self.payload_kg,
            "deadline": self.deadline,
            "priority": self.priority,
            "drone_id": self.drone_id,
            "generation_time": self.generation_time,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> TransportTask:
        drone_id = data.get("drone_id")
        return cls(
            id=int(data["id"]),
            origin_pad=int(data["origin_pad"]),
            dest_pad=int(data["dest_pad"]),
            payload_kg=float(data.get("payload_kg", 1.0)),
            deadline=float(data.get("deadline", 600.0)),
            priority=int(data.get("priority", 1)),
            drone_id=None if drone_id is None else int(drone_id),
            generation_time=float(data.get("generation_time", data.get("release_time", 0.0))),
        )


@dataclass(frozen=True, slots=True)
class TaskStreamConfig:
    mode: Literal["all_at_once", "fixed", "poisson"] = "all_at_once"
    rate: float = 0.1
    max_active: int = 20

    def __post_init__(self) -> None:
        if self.mode not in ("all_at_once", "fixed", "poisson"):
            raise ValueError("invalid task stream mode")
        if self.rate <= 0 or self.max_active <= 0:
            raise ValueError("task stream rate and max_active must be positive")


class ManualTaskBuilder:
    def __init__(self, map_data: MapData) -> None:
        self.map_data = map_data
        self._tasks: list[TransportTask] = []

    def add(
        self,
        origin_pad: int,
        dest_pad: int,
        *,
        drone_id: int | None = None,
        payload_kg: float = 1.0,
        deadline: float = 600.0,
        priority: int = 1,
        generation_time: float = 0.0,
    ) -> ManualTaskBuilder:
        task = TransportTask(
            id=len(self._tasks),
            origin_pad=origin_pad,
            dest_pad=dest_pad,
            payload_kg=payload_kg,
            deadline=deadline,
            priority=priority,
            drone_id=drone_id,
            generation_time=generation_time,
        )
        _validate_pad_ids(self.map_data, (task,))
        self._tasks.append(task)
        return self

    def build(self) -> tuple[TransportTask, ...]:
        return tuple(self._tasks)


def generate_task_chains(
    map_data: MapData,
    initial_pad_ids: tuple[int, ...],
    tasks_per_drone: int,
    seed: int,
    deadline_per_leg: float = 600.0,
    stream: TaskStreamConfig | None = None,
) -> tuple[TransportTask, ...]:
    if len(map_data.pads) < 2:
        raise ValueError("at least two pads are required to generate transport tasks")
    if tasks_per_drone <= 0:
        raise ValueError("tasks_per_drone must be positive")
    rng = random.Random(seed)
    stream_config = stream or TaskStreamConfig()
    pad_ids = [pad.id for pad in map_data.pads]
    tasks: list[TransportTask] = []
    for drone_id, initial_pad in enumerate(initial_pad_ids):
        current_pad = initial_pad
        generation_time = 0.0
        for leg in range(tasks_per_drone):
            if leg > 0 and stream_config.mode == "fixed":
                generation_time += 1.0 / stream_config.rate
            elif leg > 0 and stream_config.mode == "poisson":
                generation_time += rng.expovariate(stream_config.rate)
            destinations = [pad_id for pad_id in pad_ids if pad_id != current_pad]
            destination = rng.choice(destinations)
            tasks.append(
                TransportTask(
                    id=len(tasks),
                    origin_pad=current_pad,
                    dest_pad=destination,
                    payload_kg=rng.uniform(0.5, 5.0),
                    deadline=max(
                        (leg + 1) * deadline_per_leg,
                        generation_time + deadline_per_leg,
                    ),
                    priority=rng.randint(1, 3),
                    drone_id=drone_id,
                    generation_time=generation_time,
                )
            )
            current_pad = destination
    return tuple(tasks)


def _validate_pad_ids(map_data: MapData, tasks: tuple[TransportTask, ...]) -> None:
    pad_ids = {pad.id for pad in map_data.pads}
    for task in tasks:
        if task.origin_pad not in pad_ids or task.dest_pad not in pad_ids:
            raise ValueError(f"task {task.id} references an unknown pad")


def save_tasks(tasks: tuple[TransportTask, ...], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(
            {"schema_version": 1, "tasks": [task.to_dict() for task in tasks]},
            stream,
            ensure_ascii=False,
            indent=2,
        )
        stream.write("\n")
    temporary.replace(destination)
    return destination


def load_tasks(path: str | Path) -> tuple[TransportTask, ...]:
    with Path(path).open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported task schema")
    return tuple(TransportTask.from_dict(item) for item in payload.get("tasks", ()))
