"""Validated, JSON-friendly map domain models.

The simulation and viewer use these immutable objects as their single source of
truth.  PyTorch is deliberately not imported here so maps can be inspected and
edited without initializing a CUDA runtime.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite
from typing import Any


class MapValidationError(ValueError):
    """Raised when map geometry violates the schema or safety invariants."""


def _finite(values: Iterable[float], label: str) -> None:
    if not all(isfinite(value) for value in values):
        raise MapValidationError(f"{label} must contain only finite numbers")


@dataclass(frozen=True, slots=True)
class MapBounds:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def __post_init__(self) -> None:
        _finite((self.x_min, self.y_min, self.x_max, self.y_max), "bounds")
        if self.x_min >= self.x_max or self.y_min >= self.y_max:
            raise MapValidationError("bounds must have positive width and height")

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        return (
            self.x_min + margin <= x <= self.x_max - margin
            and self.y_min + margin <= y <= self.y_max - margin
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "x_min": self.x_min,
            "y_min": self.y_min,
            "x_max": self.x_max,
            "y_max": self.y_max,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MapBounds:
        return cls(*(float(data[key]) for key in ("x_min", "y_min", "x_max", "y_max")))


@dataclass(frozen=True, slots=True)
class Building:
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    height: float

    def __post_init__(self) -> None:
        _finite((self.x_min, self.y_min, self.x_max, self.y_max, self.height), "building")
        if self.x_min >= self.x_max or self.y_min >= self.y_max:
            raise MapValidationError("building footprint must have positive width and height")
        if self.height < 0:
            raise MapValidationError("building height cannot be negative")

    def contains_xy(self, x: float, y: float, margin: float = 0.0) -> bool:
        return (
            self.x_min - margin <= x <= self.x_max + margin
            and self.y_min - margin <= y <= self.y_max + margin
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "x_min": self.x_min,
            "y_min": self.y_min,
            "x_max": self.x_max,
            "y_max": self.y_max,
            "height": self.height,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Building:
        keys = ("x_min", "y_min", "x_max", "y_max", "height")
        return cls(*(float(data[key]) for key in keys))


@dataclass(frozen=True, slots=True)
class Pad:
    id: int
    x: float
    y: float
    z: float = 0.0
    yaw: float = 0.0

    def __post_init__(self) -> None:
        _finite((self.x, self.y, self.z, self.yaw), "pad")
        if self.id < 0:
            raise MapValidationError("pad id cannot be negative")
        if self.z < 0:
            raise MapValidationError("pad altitude cannot be negative")

    def to_dict(self) -> dict[str, float | int]:
        return {"id": self.id, "x": self.x, "y": self.y, "z": self.z, "yaw": self.yaw}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Pad:
        return cls(
            id=int(data["id"]),
            x=float(data["x"]),
            y=float(data["y"]),
            z=float(data.get("z", 0.0)),
            yaw=float(data.get("yaw", 0.0)),
        )


@dataclass(frozen=True, slots=True)
class NoFlyZone:
    polygon: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        polygon = tuple((float(x), float(y)) for x, y in self.polygon)
        object.__setattr__(self, "polygon", polygon)
        if len(polygon) < 3:
            raise MapValidationError("no-fly polygon needs at least three vertices")
        _finite((coordinate for point in polygon for coordinate in point), "no-fly polygon")
        area_twice = sum(
            x1 * y2 - x2 * y1
            for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1], strict=True)
        )
        if abs(area_twice) < 1e-9:
            raise MapValidationError("no-fly polygon cannot have zero area")

    def contains_xy(self, x: float, y: float) -> bool:
        inside = False
        previous_x, previous_y = self.polygon[-1]
        for current_x, current_y in self.polygon:
            if _point_on_segment(x, y, previous_x, previous_y, current_x, current_y):
                return True
            crosses = (current_y > y) != (previous_y > y)
            if crosses:
                intersection_x = (previous_x - current_x) * (y - current_y) / (
                    previous_y - current_y
                ) + current_x
                if x < intersection_x:
                    inside = not inside
            previous_x, previous_y = current_x, current_y
        return inside

    def to_dict(self) -> dict[str, list[list[float]]]:
        return {"polygon": [[x, y] for x, y in self.polygon]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NoFlyZone:
        raw_polygon: Sequence[Sequence[float]] = data["polygon"]
        return cls(tuple((float(point[0]), float(point[1])) for point in raw_polygon))


def _point_on_segment(
    x: float,
    y: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    tolerance: float = 1e-9,
) -> bool:
    cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
    if abs(cross) > tolerance:
        return False
    return (
        min(x1, x2) - tolerance <= x <= max(x1, x2) + tolerance
        and min(y1, y2) - tolerance <= y <= max(y1, y2) + tolerance
    )


@dataclass(frozen=True, slots=True)
class MapData:
    bounds: MapBounds
    buildings: tuple[Building, ...] = field(default_factory=tuple)
    pads: tuple[Pad, ...] = field(default_factory=tuple)
    no_fly_zones: tuple[NoFlyZone, ...] = field(default_factory=tuple)
    name: str = "unnamed"
    schema_version: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "buildings", tuple(self.buildings))
        object.__setattr__(self, "pads", tuple(self.pads))
        object.__setattr__(self, "no_fly_zones", tuple(self.no_fly_zones))
        if self.schema_version != 1:
            raise MapValidationError(f"unsupported map schema version: {self.schema_version}")
        self.validate()

    def validate(self, pad_clearance: float = 0.0) -> None:
        pad_ids = [pad.id for pad in self.pads]
        if len(pad_ids) != len(set(pad_ids)):
            raise MapValidationError("pad ids must be unique")

        for index, building in enumerate(self.buildings):
            if not (
                self.bounds.contains(building.x_min, building.y_min)
                and self.bounds.contains(building.x_max, building.y_max)
            ):
                raise MapValidationError(f"building {index} lies outside map bounds")

        for index, zone in enumerate(self.no_fly_zones):
            if not all(self.bounds.contains(x, y) for x, y in zone.polygon):
                raise MapValidationError(f"no-fly zone {index} lies outside map bounds")

        for pad in self.pads:
            if not self.bounds.contains(pad.x, pad.y):
                raise MapValidationError(f"pad {pad.id} lies outside map bounds")
            overlaps_building = any(
                building.contains_xy(pad.x, pad.y, pad_clearance) for building in self.buildings
            )
            if overlaps_building:
                raise MapValidationError(f"pad {pad.id} overlaps a building")
            if any(zone.contains_xy(pad.x, pad.y) for zone in self.no_fly_zones):
                raise MapValidationError(f"pad {pad.id} lies inside a no-fly zone")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "bounds": self.bounds.to_dict(),
            "buildings": [building.to_dict() for building in self.buildings],
            "pads": [pad.to_dict() for pad in self.pads],
            "no_fly_zones": [zone.to_dict() for zone in self.no_fly_zones],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MapData:
        return cls(
            schema_version=int(data.get("schema_version", 1)),
            name=str(data.get("name", "unnamed")),
            bounds=MapBounds.from_dict(data["bounds"]),
            buildings=tuple(Building.from_dict(item) for item in data.get("buildings", ())),
            pads=tuple(Pad.from_dict(item) for item in data.get("pads", ())),
            no_fly_zones=tuple(NoFlyZone.from_dict(item) for item in data.get("no_fly_zones", ())),
        )
