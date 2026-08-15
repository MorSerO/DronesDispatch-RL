"""Generate a deterministic map JSON using the M1.1 API."""

from pathlib import Path

from dronesim.maps import RandomMapConfig, generate_random_map, save_map

map_data = generate_random_map(RandomMapConfig(), seed=42, name="city-block-demo")
output = save_map(map_data, Path("artifacts") / "maps" / "city-block-demo.json")
print(f"saved {output} ({len(map_data.buildings)} buildings, {len(map_data.pads)} pads)")
