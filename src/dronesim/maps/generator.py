"""Deterministic procedural city-block map generation."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal

from dronesim.maps.models import Building, MapBounds, MapData, NoFlyZone, Pad
from dronesim.maps.reachability import all_pads_reachable


class GenerationError(RuntimeError):
    """Raised when requested geometry cannot fit within configured constraints."""


@dataclass(frozen=True, slots=True)
class RandomMapConfig:
    bounds: MapBounds = MapBounds(0.0, 0.0, 1000.0, 1000.0)
    building_count: int = 80
    pad_count: int = 8
    no_fly_zone_count: int = 2
    building_width_range: tuple[float, float] = (20.0, 80.0)
    building_depth_range: tuple[float, float] = (20.0, 80.0)
    building_height_range: tuple[float, float] = (10.0, 130.0)
    no_fly_size_range: tuple[float, float] = (30.0, 100.0)
    pad_edge_margin: float = 25.0
    pad_clearance: float = 15.0
    pad_min_separation: float = 50.0
    layout: Literal["random", "street_grid"] = "street_grid"
    ensure_reachable: bool = True
    reachability_grid_size: int = 64
    max_placement_attempts: int = 10_000
    max_scene_attempts: int = 20

    def __post_init__(self) -> None:
        for name in ("building_count", "pad_count", "no_fly_zone_count"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")
        if self.layout not in ("random", "street_grid"):
            raise ValueError("layout must be 'random' or 'street_grid'")
        for name in (
            "building_width_range",
            "building_depth_range",
            "building_height_range",
            "no_fly_size_range",
        ):
            minimum, maximum = getattr(self, name)
            if minimum < 0 or minimum > maximum:
                raise ValueError(f"invalid {name}: {(minimum, maximum)}")
        if self.pad_count and (
            self.bounds.width <= 2 * self.pad_edge_margin
            or self.bounds.height <= 2 * self.pad_edge_margin
        ):
            raise ValueError("pad_edge_margin leaves no usable map area")


def generate_random_map(config: RandomMapConfig, seed: int, name: str | None = None) -> MapData:
    """Generate a reproducible validated map without mutating global RNG state."""

    root_rng = random.Random(seed)
    last_error: Exception | None = None
    for _scene_attempt in range(config.max_scene_attempts):
        rng = random.Random(root_rng.getrandbits(64))
        try:
            pads = _generate_pads(config, rng)
            zones = _generate_no_fly_zones(config, rng, pads)
            buildings = _generate_buildings(config, rng, pads)
            result = MapData(
                bounds=config.bounds,
                buildings=tuple(buildings),
                pads=tuple(pads),
                no_fly_zones=tuple(zones),
                name=name or f"random-{seed}",
            )
            result.validate(pad_clearance=config.pad_clearance)
            if not config.ensure_reachable or all_pads_reachable(
                result, grid_size=config.reachability_grid_size
            ):
                return result
            last_error = GenerationError("generated map failed reachability check")
        except (GenerationError, ValueError) as error:
            last_error = error
    detail = f": {last_error}" if last_error else ""
    raise GenerationError(
        f"could not generate map after {config.max_scene_attempts} scene attempts{detail}"
    )


def _generate_pads(config: RandomMapConfig, rng: random.Random) -> list[Pad]:
    pads: list[Pad] = []
    attempts = 0
    while len(pads) < config.pad_count and attempts < config.max_placement_attempts:
        attempts += 1
        x = rng.uniform(
            config.bounds.x_min + config.pad_edge_margin,
            config.bounds.x_max - config.pad_edge_margin,
        )
        y = rng.uniform(
            config.bounds.y_min + config.pad_edge_margin,
            config.bounds.y_max - config.pad_edge_margin,
        )
        if all(math.hypot(x - pad.x, y - pad.y) >= config.pad_min_separation for pad in pads):
            pads.append(Pad(len(pads), x, y, 0.0, rng.uniform(-math.pi, math.pi)))
    if len(pads) != config.pad_count:
        raise GenerationError(f"placed {len(pads)} of {config.pad_count} pads")
    return pads


def _generate_no_fly_zones(
    config: RandomMapConfig, rng: random.Random, pads: list[Pad]
) -> list[NoFlyZone]:
    zones: list[NoFlyZone] = []
    attempts = 0
    while len(zones) < config.no_fly_zone_count and attempts < config.max_placement_attempts:
        attempts += 1
        width = rng.uniform(*config.no_fly_size_range)
        height = rng.uniform(*config.no_fly_size_range)
        if width >= config.bounds.width or height >= config.bounds.height:
            continue
        x_min = rng.uniform(config.bounds.x_min, config.bounds.x_max - width)
        y_min = rng.uniform(config.bounds.y_min, config.bounds.y_max - height)
        zone = NoFlyZone(
            (
                (x_min, y_min),
                (x_min + width, y_min),
                (x_min + width, y_min + height),
                (x_min, y_min + height),
            )
        )
        if any(zone.contains_xy(pad.x, pad.y) for pad in pads):
            continue
        zones.append(zone)
    if len(zones) != config.no_fly_zone_count:
        raise GenerationError(f"placed {len(zones)} of {config.no_fly_zone_count} no-fly zones")
    return zones


def _generate_buildings(
    config: RandomMapConfig, rng: random.Random, pads: list[Pad]
) -> list[Building]:
    buildings: list[Building] = []
    attempts = 0
    grid_columns, grid_rows = _grid_dimensions(config)
    while len(buildings) < config.building_count and attempts < config.max_placement_attempts:
        attempts += 1
        width = rng.uniform(*config.building_width_range)
        depth = rng.uniform(*config.building_depth_range)
        height = rng.uniform(*config.building_height_range)
        if width >= config.bounds.width or depth >= config.bounds.height:
            continue
        if config.layout == "street_grid":
            x_min, y_min, width, depth = _grid_position(
                config, rng, width, depth, grid_columns, grid_rows
            )
        else:
            x_min = rng.uniform(config.bounds.x_min, config.bounds.x_max - width)
            y_min = rng.uniform(config.bounds.y_min, config.bounds.y_max - depth)
        candidate = Building(x_min, y_min, x_min + width, y_min + depth, height)
        if any(candidate.contains_xy(pad.x, pad.y, config.pad_clearance) for pad in pads):
            continue
        if any(_rectangles_overlap(candidate, existing, gap=2.0) for existing in buildings):
            continue
        buildings.append(candidate)
    if len(buildings) != config.building_count:
        raise GenerationError(f"placed {len(buildings)} of {config.building_count} buildings")
    return buildings


def _grid_dimensions(config: RandomMapConfig) -> tuple[int, int]:
    if not config.building_count:
        return 1, 1
    aspect = config.bounds.width / config.bounds.height
    columns = max(1, math.ceil(math.sqrt(config.building_count * aspect)))
    rows = max(1, math.ceil(config.building_count / columns))
    return columns, rows


def _grid_position(
    config: RandomMapConfig,
    rng: random.Random,
    width: float,
    depth: float,
    columns: int,
    rows: int,
) -> tuple[float, float, float, float]:
    column = rng.randrange(columns)
    row = rng.randrange(rows)
    cell_x = config.bounds.x_min + column * config.bounds.width / columns
    cell_y = config.bounds.y_min + row * config.bounds.height / rows
    cell_width = config.bounds.width / columns
    cell_height = config.bounds.height / rows
    width = min(width, max(1.0, cell_width - 8.0))
    depth = min(depth, max(1.0, cell_height - 8.0))
    x_min = cell_x + rng.uniform(4.0, max(4.0, cell_width - width - 4.0))
    y_min = cell_y + rng.uniform(4.0, max(4.0, cell_height - depth - 4.0))
    return x_min, y_min, width, depth


def _rectangles_overlap(first: Building, second: Building, gap: float) -> bool:
    return not (
        first.x_max + gap <= second.x_min
        or second.x_max + gap <= first.x_min
        or first.y_max + gap <= second.y_min
        or second.y_max + gap <= first.y_min
    )
