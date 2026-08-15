"""Portable JSON trajectory recording and replay loading."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dronesim.maps.models import MapData


@dataclass(frozen=True, slots=True)
class Recording:
    map_data: MapData
    frames: tuple[dict[str, Any], ...]
    metadata: dict[str, Any]


class TrajectoryRecorder:
    def __init__(self, map_data: MapData, metadata: dict[str, Any] | None = None) -> None:
        self.map_data = map_data
        self.metadata = metadata or {}
        self.frames: list[dict[str, Any]] = []

    def append(self, snapshot: dict[str, Any]) -> None:
        self.frames.append(snapshot)

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.tmp")
        payload = {
            "schema_version": 1,
            "map": self.map_data.to_dict(),
            "metadata": self.metadata,
            "frames": self.frames,
        }
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False)
        temporary.replace(destination)
        return destination


def load_recording(path: str | Path) -> Recording:
    with Path(path).open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported recording schema")
    return Recording(
        map_data=MapData.from_dict(payload["map"]),
        frames=tuple(payload["frames"]),
        metadata=dict(payload.get("metadata", {})),
    )
