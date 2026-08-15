"""Coarse reachability checks for map generation and curriculum filtering."""

from __future__ import annotations

from collections import deque

from dronesim.maps.models import MapData


def all_pads_reachable(
    map_data: MapData,
    grid_size: int = 64,
    altitude_limit: float = 100.0,
) -> bool:
    """Return whether every pad shares a horizontal path below altitude_limit.

    Buildings reaching the altitude ceiling and all no-fly polygons are treated
    as impassable. Lower buildings can be overflown and therefore remain free.
    This is a conservative 2D topology check, not a trajectory planner.
    """

    if len(map_data.pads) < 2:
        return True
    if grid_size < 4:
        raise ValueError("grid_size must be at least 4")

    bounds = map_data.bounds
    blocked = [[False for _ in range(grid_size)] for _ in range(grid_size)]
    for row in range(grid_size):
        y = bounds.y_min + (row + 0.5) * bounds.height / grid_size
        for column in range(grid_size):
            x = bounds.x_min + (column + 0.5) * bounds.width / grid_size
            blocked[row][column] = any(
                building.height >= altitude_limit and building.contains_xy(x, y)
                for building in map_data.buildings
            ) or any(zone.contains_xy(x, y) for zone in map_data.no_fly_zones)

    cells = [_nearest_free_cell(map_data, pad.x, pad.y, blocked) for pad in map_data.pads]
    if any(cell is None for cell in cells):
        return False

    start = cells[0]
    assert start is not None
    visited = {start}
    queue = deque([start])
    while queue:
        row, column = queue.popleft()
        for next_row, next_column in (
            (row - 1, column),
            (row + 1, column),
            (row, column - 1),
            (row, column + 1),
        ):
            candidate = (next_row, next_column)
            if (
                0 <= next_row < grid_size
                and 0 <= next_column < grid_size
                and not blocked[next_row][next_column]
                and candidate not in visited
            ):
                visited.add(candidate)
                queue.append(candidate)

    return all(cell in visited for cell in cells)


def _nearest_free_cell(
    map_data: MapData,
    x: float,
    y: float,
    blocked: list[list[bool]],
) -> tuple[int, int] | None:
    size = len(blocked)
    column = min(size - 1, max(0, int((x - map_data.bounds.x_min) / map_data.bounds.width * size)))
    row = min(size - 1, max(0, int((y - map_data.bounds.y_min) / map_data.bounds.height * size)))
    if not blocked[row][column]:
        return row, column
    for radius in range(1, 4):
        for next_row in range(max(0, row - radius), min(size, row + radius + 1)):
            for next_column in range(max(0, column - radius), min(size, column + radius + 1)):
                if not blocked[next_row][next_column]:
                    return next_row, next_column
    return None
