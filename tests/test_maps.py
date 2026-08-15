from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from dronesim.maps import (
    ManualMapBuilder,
    MapBounds,
    RandomMapConfig,
    generate_random_map,
    load_map,
    save_map,
)
from dronesim.maps.models import Building, MapData, MapValidationError, Pad
from dronesim.maps.reachability import all_pads_reachable


class MapModelTests(unittest.TestCase):
    def test_manual_builder_and_json_round_trip(self) -> None:
        map_data = (
            ManualMapBuilder(MapBounds(0, 0, 100, 100), name="fixture")
            .add_building(20, 20, 40, 40, 45)
            .add_pad(0, 10, 10)
            .add_pad(1, 90, 90, yaw=1.5)
            .add_no_fly_zone([(60, 10), (80, 10), (80, 30), (60, 30)])
            .build()
        )
        with tempfile.TemporaryDirectory() as directory:
            path = save_map(map_data, Path(directory) / "map.json")
            loaded = load_map(path)
            payload = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(loaded, map_data)
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["pads"][1]["yaw"], 1.5)

    def test_pad_cannot_overlap_building(self) -> None:
        with self.assertRaisesRegex(MapValidationError, "overlaps a building"):
            MapData(
                bounds=MapBounds(0, 0, 100, 100),
                buildings=(Building(20, 20, 40, 40, 30),),
                pads=(Pad(0, 30, 30),),
            )

    def test_random_generation_is_reproducible(self) -> None:
        config = RandomMapConfig(
            bounds=MapBounds(0, 0, 300, 300),
            building_count=16,
            pad_count=5,
            no_fly_zone_count=2,
            building_width_range=(10, 25),
            building_depth_range=(10, 25),
            pad_min_separation=25,
            pad_clearance=8,
        )
        first = generate_random_map(config, seed=2026)
        second = generate_random_map(config, seed=2026)
        third = generate_random_map(config, seed=2027)

        self.assertEqual(first, second)
        self.assertNotEqual(first, third)
        self.assertEqual(len(first.buildings), 16)
        self.assertEqual(len(first.pads), 5)
        self.assertTrue(all_pads_reachable(first))

    def test_reachability_detects_ceiling_height_wall(self) -> None:
        blocked = MapData(
            bounds=MapBounds(0, 0, 100, 100),
            buildings=(Building(45, 0, 55, 100, 100),),
            pads=(Pad(0, 10, 50), Pad(1, 90, 50)),
        )
        self.assertFalse(all_pads_reachable(blocked, grid_size=32))


if __name__ == "__main__":
    unittest.main()
