"""Spatio-temporal planning baseline and comparison-only fixed-launch control wrapper."""

from __future__ import annotations

import heapq
import math
import weakref
from typing import Protocol

import torch
from torch import Tensor

from dronesim.maps.models import MapData
from dronesim.sim.env import FlightPhase, TensorDroneEnv


class EnvController(Protocol):
    def act(self, env: TensorDroneEnv) -> Tensor: ...


def _point_in_polygon(x: float, y: float, polygon: tuple[tuple[float, float], ...]) -> bool:
    inside = False
    px, py = polygon[-1]
    for cx, cy in polygon:
        if ((cy > y) != (py > y)) and (x < (px - cx) * (y - cy) / (py - cy + 1e-12) + cx):
            inside = not inside
        px, py = cx, cy
    return inside


def _dist_point_to_segment(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    t = 0.0 if denom <= 1e-12 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
    cx, cy = ax + t * dx, ay + t * dy
    return math.hypot(px - cx, py - cy)


def _point_near_nfz(x: float, y: float, map_data: MapData, clearance: float) -> bool:
    for zone in map_data.no_fly_zones:
        poly = zone.polygon
        if _point_in_polygon(x, y, poly):
            return True
        if clearance > 0.0:
            for (ax, ay), (bx, by) in zip(poly, poly[1:] + poly[:1], strict=True):
                if _dist_point_to_segment(x, y, ax, ay, bx, by) <= clearance:
                    return True
    return False


def _build_blocked_grid(
    map_data: MapData,
    grid_n: int,
    cruise_altitude: float,
    clearance_m: float,
) -> list[list[bool]]:
    bounds = map_data.bounds
    dx = (bounds.x_max - bounds.x_min) / grid_n
    dy = (bounds.y_max - bounds.y_min) / grid_n
    blocked = [[False] * grid_n for _ in range(grid_n)]
    for iy in range(grid_n):
        cy = bounds.y_min + (iy + 0.5) * dy
        for ix in range(grid_n):
            cx = bounds.x_min + (ix + 0.5) * dx
            hit = False
            for b in map_data.buildings:
                if (
                    b.height + 3.0 >= cruise_altitude
                    and b.x_min - clearance_m <= cx <= b.x_max + clearance_m
                    and b.y_min - clearance_m <= cy <= b.y_max + clearance_m
                ):
                    hit = True
                    break
            if not hit and _point_near_nfz(cx, cy, map_data, clearance_m):
                hit = True
            blocked[iy][ix] = hit
    return blocked


def _astar_2d(
    map_data: MapData,
    blocked: list[list[bool]],
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
) -> list[tuple[float, float]]:
    grid_n = len(blocked)
    bounds = map_data.bounds
    dx = (bounds.x_max - bounds.x_min) / grid_n
    dy = (bounds.y_max - bounds.y_min) / grid_n

    def to_cell(x: float, y: float) -> tuple[int, int]:
        ix = max(0, min(grid_n - 1, int((x - bounds.x_min) / dx)))
        iy = max(0, min(grid_n - 1, int((y - bounds.y_min) / dy)))
        return ix, iy

    def to_world(ix: int, iy: int) -> tuple[float, float]:
        return bounds.x_min + (ix + 0.5) * dx, bounds.y_min + (iy + 0.5) * dy

    start = to_cell(*start_xy)
    goal = to_cell(*goal_xy)
    if start == goal:
        return [goal_xy]

    open_heap: list[tuple[float, float, tuple[int, int]]] = [(0.0, 0.0, start)]
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_score: dict[tuple[int, int], float] = {start: 0.0}
    neighbors = (
        (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
        (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142),
    )

    found = False
    while open_heap:
        _, g_cur, cur = heapq.heappop(open_heap)
        if cur == goal:
            found = True
            break
        if g_cur > g_score.get(cur, float("inf")) + 1e-9:
            continue
        cx, cy = cur
        for ox, oy, step_cost in neighbors:
            nx, ny = cx + ox, cy + oy
            if not (0 <= nx < grid_n and 0 <= ny < grid_n):
                continue
            nxt = (nx, ny)
            if nxt != goal and blocked[ny][nx]:
                continue
            if ox != 0 and oy != 0 and (blocked[cy][nx] or blocked[ny][cx]):
                continue
            tentative = g_cur + step_cost
            if tentative < g_score.get(nxt, float("inf")):
                came_from[nxt] = cur
                g_score[nxt] = tentative
                h = math.hypot(goal[0] - nx, goal[1] - ny)
                heapq.heappush(open_heap, (tentative + h, tentative, nxt))

    if not found:
        return [goal_xy]

    cells = [goal]
    cur = goal
    while cur in came_from:
        cur = came_from[cur]
        cells.append(cur)
    cells.reverse()
    # Simplify collinear intermediate cells, always ending at exact goal_xy.
    waypoints = [to_world(ix, iy) for ix, iy in cells[1:-1]]
    waypoints.append(goal_xy)
    return waypoints


_STRAIGHT_LINE_MARGIN_M = 6.0


def _clearance_costs(
    map_data: MapData, grid_n: int, clearance_m: float
) -> tuple[list[float], list[float]]:
    """Per-cell traversal cost, rising near obstacles and the boundary, and obstacle distance.

    Every building counts regardless of height: climbing and descending aircraft are
    below cruise altitude. Cells touching an obstacle stay traversable at a prohibitive
    cost so that a drone starting inside the clearance margin still gets a way out.
    """
    bounds = map_data.bounds
    dx = (bounds.x_max - bounds.x_min) / grid_n
    dy = (bounds.y_max - bounds.y_min) / grid_n
    contact = 3.0
    costs: list[float] = []
    distances: list[float] = []
    for iy in range(grid_n):
        cy = bounds.y_min + (iy + 0.5) * dy
        for ix in range(grid_n):
            cx = bounds.x_min + (ix + 0.5) * dx
            distance = min(
                (
                    math.hypot(
                        max(b.x_min - cx, 0.0, cx - b.x_max), max(b.y_min - cy, 0.0, cy - b.y_max)
                    )
                    for b in map_data.buildings
                ),
                default=float("inf"),
            )
            near_zone = _point_near_nfz(cx, cy, map_data, _STRAIGHT_LINE_MARGIN_M)
            distances.append(0.0 if near_zone else distance)
            if distance < contact or _point_near_nfz(cx, cy, map_data, contact):
                costs.append(200.0)
                continue
            cost = 1.0
            if distance < clearance_m:
                cost += 8.0 * (1.0 - distance / clearance_m)
            edge = min(cx - bounds.x_min, bounds.x_max - cx, cy - bounds.y_min, bounds.y_max - cy)
            if edge < 6.0 or _point_near_nfz(cx, cy, map_data, clearance_m):
                cost += 4.0
            costs.append(cost)
    return costs, distances


def _line_is_clear(distances: list[float], grid_n: int, start: int, end: int) -> bool:
    """Whether a straight flight between two cells keeps its distance from every obstacle.

    The margin shrinks to what the endpoints themselves have, so a pad close to a building
    can still be approached straight from its open side.
    """
    required = max(1.5, min(_STRAIGHT_LINE_MARGIN_M, distances[start], distances[end]))
    y0, x0 = divmod(start, grid_n)
    y1, x1 = divmod(end, grid_n)
    samples = 2 * max(abs(x1 - x0), abs(y1 - y0), 1)
    for k in range(samples + 1):
        ix = int(x0 + (x1 - x0) * k / samples + 0.5)
        iy = int(y0 + (y1 - y0) * k / samples + 0.5)
        if distances[iy * grid_n + ix] < required:
            return False
    return True


def _next_cells(costs: list[float], grid_n: int, goal: int) -> list[int]:
    """Dijkstra from the goal: for every cell, the neighbor on its cheapest route there."""
    best = [float("inf")] * (grid_n * grid_n)
    following = list(range(grid_n * grid_n))
    best[goal] = 0.0
    heap = [(0.0, goal)]
    while heap:
        cost, cell = heapq.heappop(heap)
        if cost > best[cell]:
            continue
        cy, cx = divmod(cell, grid_n)
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                nx, ny = cx + ox, cy + oy
                if (ox == 0 and oy == 0) or not (0 <= nx < grid_n and 0 <= ny < grid_n):
                    continue
                neighbor = ny * grid_n + nx
                length = 1.4142 if ox and oy else 1.0
                candidate = cost + length * 0.5 * (costs[cell] + costs[neighbor])
                if candidate < best[neighbor]:
                    best[neighbor] = candidate
                    following[neighbor] = cell
                    heapq.heappush(heap, (candidate, neighbor))
    return following


class SpatioTemporalPlannerController:
    """A* obstacle-aware path planner paired with 3D CPA spatio-temporal deconfliction.

    Uses only the scenario map geometry and fleet kinematic state at the same 10 Hz
    control rate as learned policies. Intended as a strong non-RL planning baseline.

    With `replan=True` the route is looked up from the drone's current position at every
    step instead of being fixed when the task starts. The action then depends only on the
    current state, which is what a teacher labeling student-visited states needs. It heads
    straight for the goal whenever that line is clear, so a detour always means an obstacle
    rather than a grid artifact. The default keeps the published baseline behavior.
    """

    def __init__(
        self,
        *,
        cruise_altitude: float = 34.0,
        cruise_speed: float = 12.0,
        grid_resolution: int = 32,
        obstacle_clearance_m: float = 12.0,
        cpa_horizon_s: float = 4.0,
        cpa_horizontal_margin_m: float = 14.0,
        cpa_vertical_margin_m: float = 8.0,
        replan: bool = False,
    ) -> None:
        self.cruise_altitude = cruise_altitude
        self.cruise_speed = cruise_speed
        self.grid_resolution = grid_resolution
        self.obstacle_clearance_m = obstacle_clearance_m
        self.cpa_horizon_s = cpa_horizon_s
        self.cpa_horizontal_margin_m = cpa_horizontal_margin_m
        self.cpa_vertical_margin_m = cpa_vertical_margin_m
        self._grid_cache: dict[int, list[list[bool]]] = {}
        self._route_cache: dict[tuple[int, int, int], list[tuple[float, float]]] = {}
        self._waypoint_cursor: dict[tuple[int, int, int], int] = {}
        self.replan = replan
        self._field_env: weakref.ref[TensorDroneEnv] | None = None
        self._cost_cache: dict[int, tuple[list[float], list[float]]] = {}
        self._replan_cache: dict[tuple[int, int, int], int] = {}
        self._field_cache: dict[tuple[int, int], list[int]] = {}

    def reset_cache(self) -> None:
        self._field_env = None
        self._cost_cache.clear()
        self._replan_cache.clear()
        self._field_cache.clear()
        self._grid_cache.clear()
        self._route_cache.clear()
        self._waypoint_cursor.clear()

    def _get_route(
        self,
        env: TensorDroneEnv,
        env_idx: int,
        drone_idx: int,
        task_idx: int,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
    ) -> list[tuple[float, float]]:
        map_data = env.scenarios[env_idx].map_data
        map_key = id(map_data)
        if map_key not in self._grid_cache:
            self._grid_cache[map_key] = _build_blocked_grid(
                map_data,
                self.grid_resolution,
                self.cruise_altitude,
                self.obstacle_clearance_m,
            )
        route_key = (map_key, drone_idx, task_idx)
        if route_key not in self._route_cache:
            self._route_cache[route_key] = _astar_2d(
                map_data, self._grid_cache[map_key], start_xy, goal_xy
            )
            self._waypoint_cursor[route_key] = 0
        return self._route_cache[route_key]

    def _replanned_waypoint(
        self,
        env: TensorDroneEnv,
        env_idx: int,
        xy: tuple[float, float],
        goal_xy: tuple[float, float],
    ) -> tuple[float, float]:
        """The goal if it can be reached straight, else the farthest visible point on the route."""
        bounds = env.scenarios[env_idx].map_data.bounds
        grid_n = self.grid_resolution
        dx = (bounds.x_max - bounds.x_min) / grid_n
        dy = (bounds.y_max - bounds.y_min) / grid_n

        def cell_of(point: tuple[float, float]) -> int:
            ix = max(0, min(grid_n - 1, int((point[0] - bounds.x_min) / dx)))
            iy = max(0, min(grid_n - 1, int((point[1] - bounds.y_min) / dy)))
            return iy * grid_n + ix

        goal = cell_of(goal_xy)
        if env_idx not in self._cost_cache:
            self._cost_cache[env_idx] = _clearance_costs(
                env.scenarios[env_idx].map_data, grid_n, self.obstacle_clearance_m
            )
        costs, distances = self._cost_cache[env_idx]
        start = cell_of(xy)
        waypoint = self._replan_cache.get((env_idx, goal, start))
        if waypoint is None:
            waypoint = goal
            if not _line_is_clear(distances, grid_n, start, goal):
                field = self._field_cache.get((env_idx, goal))
                if field is None:
                    field = _next_cells(costs, grid_n, goal)
                    self._field_cache[(env_idx, goal)] = field
                # Keep at least 8 m of look-ahead, then extend while the point stays visible.
                waypoint = field[start]
                sy, sx = divmod(start, grid_n)
                while waypoint != goal:
                    following = field[waypoint]
                    wy, wx = divmod(waypoint, grid_n)
                    reached = math.hypot((wx - sx) * dx, (wy - sy) * dy) >= 8.0
                    if following == waypoint or (
                        reached and not _line_is_clear(distances, grid_n, start, following)
                    ):
                        break
                    waypoint = following
            self._replan_cache[(env_idx, goal, start)] = waypoint
        if waypoint == goal:
            return goal_xy
        iy, ix = divmod(waypoint, grid_n)
        return bounds.x_min + (ix + 0.5) * dx, bounds.y_min + (iy + 0.5) * dy

    @torch.no_grad()
    def act(self, env: TensorDroneEnv) -> Tensor:
        if self.replan and (self._field_env is None or self._field_env() is not env):
            # Fields are keyed by environment index, so they never outlive their maps.
            self.reset_cache()
            self._field_env = weakref.ref(env)
        device = env.device
        dtype = env.maps.bounds.dtype
        positions = env.positions.detach().cpu()
        velocities = env.velocities.detach().cpu()
        targets = env.target_positions.detach().cpu()
        phases = env.phase.detach().cpu()
        yaws = env.yaw.detach().cpu()
        mask = env.scenario_batch.drone_mask.detach().cpu()
        task_valid = env._task_valid().detach().cpu()
        task_index = env.task_index.detach().cpu()
        max_h_speed = env.config.dynamics.horizontal_speed_max
        max_v_speed = env.config.dynamics.vertical_speed_max
        alt_limit = env.config.dynamics.altitude_limit
        actions = torch.zeros((env.num_envs, env.max_drones, 3), dtype=torch.float32)

        for b in range(env.num_envs):
            map_key = id(env.scenarios[b].map_data)
            # First compute desired 3D velocity from A* route for each valid drone.
            desired_vel = torch.zeros((env.max_drones, 3), dtype=torch.float32)
            active_list: list[int] = []
            for i in range(env.max_drones):
                if not bool(mask[b, i]) or not bool(task_valid[b, i]):
                    continue
                active_list.append(i)
                px, py, pz = float(positions[b, i, 0]), float(positions[b, i, 1]), float(
                    positions[b, i, 2]
                )
                gx, gy, gz = float(targets[b, i, 0]), float(targets[b, i, 1]), float(
                    targets[b, i, 2]
                )
                if self.replan:
                    wx, wy = self._replanned_waypoint(env, b, (px, py), (gx, gy))
                else:
                    t_idx = int(task_index[b, i])
                    route = self._get_route(env, b, i, t_idx, (px, py), (gx, gy))
                    route_key = (map_key, i, t_idx)
                    cursor = self._waypoint_cursor.get(route_key, 0)
                    while cursor < len(route) - 1:
                        wx, wy = route[cursor]
                        if math.hypot(wx - px, wy - py) < 8.0:
                            cursor += 1
                        else:
                            break
                    self._waypoint_cursor[route_key] = cursor
                    wx, wy = route[cursor]
                dist_goal = math.hypot(gx - px, gy - py)
                dx, dy = wx - px, wy - py
                dist_wp = math.hypot(dx, dy)

                if int(phases[b, i]) == int(FlightPhase.GROUND):
                    desired_vel[i, 2] = max_v_speed * 0.8
                    continue

                # Layer slightly by drone_id modulo 3 within safe cruise band for deconfliction.
                cruise_alt = min(alt_limit - 12.0, self.cruise_altitude + (i % 3) * 8.0)
                if dist_goal < 25.0:
                    target_z = gz + max(0.0, (dist_goal - env.config.dynamics.pad_radius) * 0.35)
                    if dist_goal <= env.config.dynamics.pad_radius * 0.85:
                        target_z = gz - 1.5
                else:
                    target_z = cruise_alt

                vz = max(-max_v_speed, min(max_v_speed, (target_z - pz) * 0.8))
                speed = min(self.cruise_speed, max_h_speed)
                if dist_goal < 25.0:
                    speed = min(speed, max(1.5, dist_goal * 0.4))
                if pz < 6.0:
                    speed = min(speed, 4.0)
                if dist_wp > 1e-4:
                    desired_vel[i, 0] = speed * (dx / dist_wp)
                    desired_vel[i, 1] = speed * (dy / dist_wp)
                desired_vel[i, 2] = vz

            # Spatio-temporal 3D CPA conflict resolution between airborne drones.
            adjusted_vel = desired_vel.clone()
            airborne = [i for i in active_list if int(phases[b, i]) != int(FlightPhase.GROUND)]
            for idx_a, i in enumerate(airborne):
                pi = positions[b, i]
                vi = velocities[b, i]
                avoid_xy = torch.zeros(2, dtype=torch.float32)
                avoid_z = 0.0
                slowdown = 1.0
                for j in airborne:
                    if i == j:
                        continue
                    pj = positions[b, j]
                    vj = velocities[b, j]
                    rel_p = pi - pj
                    rel_v = vi - vj
                    v_sq = float((rel_v * rel_v).sum())
                    if v_sq > 1e-6:
                        t_cpa = max(
                            0.0, min(self.cpa_horizon_s, -float((rel_p * rel_v).sum()) / v_sq)
                        )
                    else:
                        t_cpa = 0.0
                    cpa_rel = rel_p + rel_v * t_cpa
                    cpa_h = math.hypot(float(cpa_rel[0]), float(cpa_rel[1]))
                    cpa_z = abs(float(cpa_rel[2]))
                    if cpa_h < self.cpa_horizontal_margin_m and cpa_z < self.cpa_vertical_margin_m:
                        urgency = (1.0 - cpa_h / self.cpa_horizontal_margin_m) / (t_cpa + 0.35)
                        rx, ry = float(cpa_rel[0]), float(cpa_rel[1])
                        norm_r = math.hypot(rx, ry)
                        if norm_r < 1e-4:
                            angle = 0.7 * (idx_a + 1)
                            ux, uy = math.cos(angle), math.sin(angle)
                        else:
                            ux, uy = rx / norm_r, ry / norm_r
                        avoid_xy[0] += urgency * (ux + 0.5 * uy) * 3.5
                        avoid_xy[1] += urgency * (uy - 0.5 * ux) * 3.5
                        z_sign = 1.0 if float(pi[2]) >= float(pj[2]) else -1.0
                        avoid_z += z_sign * min(3.0, urgency * 2.5)
                        slowdown = min(slowdown, 0.5)
                vx = float(desired_vel[i, 0]) * slowdown + float(avoid_xy[0])
                vy = float(desired_vel[i, 1]) * slowdown + float(avoid_xy[1])
                vz = float(desired_vel[i, 2]) + avoid_z
                adjusted_vel[i, 0] = vx
                adjusted_vel[i, 1] = vy
                adjusted_vel[i, 2] = max(-max_v_speed, min(max_v_speed, vz))

            for i in active_list:
                vx, vy, vz = (
                    float(adjusted_vel[i, 0]),
                    float(adjusted_vel[i, 1]),
                    float(adjusted_vel[i, 2]),
                )
                spd = min(max_h_speed, math.hypot(vx, vy))
                cur_yaw = float(yaws[b, i])
                hdg = math.atan2(vy, vx) if spd > 1e-4 else cur_yaw
                # Slow down when heading error is large so yaw-rate limit doesn't overshoot corners.
                if spd > 1e-4:
                    yaw_err = abs(math.atan2(math.sin(hdg - cur_yaw), math.cos(hdg - cur_yaw)))
                    spd *= max(0.15, math.cos(yaw_err))
                actions[b, i, 0] = hdg
                actions[b, i, 1] = spd
                actions[b, i, 2] = vz

        return actions.to(device=device, dtype=dtype)


class FixedLaunchControlWrapper:
    """Comparison-only control enforcing a fixed staggered launch schedule.

    This wrapper is STRICTLY for controlled ablation studies comparing autonomous
    launch timing against fixed-schedule launch timing on identical tasks. It MUST
    NOT be used during formal student training or autonomous student evaluation.
    """

    comparison_only: bool = True

    def __init__(self, base_controller: EnvController, *, stagger_seconds: float = 4.0) -> None:
        if stagger_seconds < 0.0:
            raise ValueError("stagger_seconds cannot be negative")
        self.base_controller = base_controller
        self.stagger_seconds = float(stagger_seconds)

    @torch.no_grad()
    def act(self, env: TensorDroneEnv) -> Tensor:
        actions = self.base_controller.act(env).clone()
        on_ground = env.phase == FlightPhase.GROUND
        task_valid = env._task_valid()
        gen_time = env._current_task_value(env.scenario_batch.task_generation_time)
        drone_idx = torch.arange(env.max_drones, device=env.device, dtype=gen_time.dtype)[None, :]
        scheduled_launch = gen_time + drone_idx * self.stagger_seconds
        hold_ground = on_ground & task_valid & (env.elapsed_time[:, None] < scheduled_launch)
        force_launch = on_ground & task_valid & (env.elapsed_time[:, None] >= scheduled_launch)
        # Hold on ground until fixed launch time; once reached, command positive climb.
        actions[:, :, 1] = torch.where(
            hold_ground, torch.zeros_like(actions[:, :, 1]), actions[:, :, 1]
        )
        actions[:, :, 2] = torch.where(
            hold_ground, torch.zeros_like(actions[:, :, 2]), actions[:, :, 2]
        )
        min_climb = env.config.dynamics.liftoff_vertical_speed_threshold + 1.5
        actions[:, :, 2] = torch.where(
            force_launch,
            torch.maximum(actions[:, :, 2], torch.full_like(actions[:, :, 2], min_climb)),
            actions[:, :, 2],
        )
        return actions
