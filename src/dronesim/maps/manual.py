"""Programmatic builder used by the future 2D editor and scripts."""

from __future__ import annotations

from dronesim.maps.models import Building, MapBounds, MapData, NoFlyZone, Pad


class ManualMapBuilder:
    """Mutable construction façade that emits an immutable validated MapData."""

    def __init__(self, bounds: MapBounds, name: str = "manual") -> None:
        self.bounds = bounds
        self.name = name
        self._buildings: list[Building] = []
        self._pads: list[Pad] = []
        self._no_fly_zones: list[NoFlyZone] = []

    def add_building(
        self, x_min: float, y_min: float, x_max: float, y_max: float, height: float
    ) -> ManualMapBuilder:
        self._buildings.append(Building(x_min, y_min, x_max, y_max, height))
        return self

    def add_pad(
        self, pad_id: int, x: float, y: float, z: float = 0.0, yaw: float = 0.0
    ) -> ManualMapBuilder:
        self._pads.append(Pad(pad_id, x, y, z, yaw))
        return self

    def add_no_fly_zone(self, polygon: list[tuple[float, float]]) -> ManualMapBuilder:
        self._no_fly_zones.append(NoFlyZone(tuple(polygon)))
        return self

    def build(self) -> MapData:
        return MapData(
            bounds=self.bounds,
            buildings=tuple(self._buildings),
            pads=tuple(self._pads),
            no_fly_zones=tuple(self._no_fly_zones),
            name=self.name,
        )
