"""Stable UTF-8 JSON persistence for maps."""

from __future__ import annotations

import json
from pathlib import Path

from dronesim.maps.models import MapData


def save_map(map_data: MapData, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(map_data.to_dict(), stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    temporary.replace(destination)
    return destination


def load_map(path: str | Path) -> MapData:
    source = Path(path)
    with source.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise ValueError("map JSON root must be an object")
    return MapData.from_dict(payload)
