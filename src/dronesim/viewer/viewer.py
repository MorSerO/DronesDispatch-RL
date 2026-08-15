"""Matplotlib top-down renderer shared by live simulation and replay."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle

from dronesim.maps.models import MapData

PHASE_NAMES = ("ground", "takeoff", "cruise", "landing")


class MatplotlibViewer:
    def __init__(self, map_data: MapData, trail_length: int = 200) -> None:
        self.map_data = map_data
        self.trail_length = trail_length
        self.figure, self.axis = plt.subplots(figsize=(10, 8))
        self.figure.canvas.manager.set_window_title("DroneSim 2D Viewer")
        self.trajectories: dict[int, deque[tuple[float, float]]] = defaultdict(
            lambda: deque(maxlen=trail_length)
        )
        self.selected_drone: int | None = None
        self._latest_snapshot: dict[str, Any] | None = None
        self.figure.canvas.mpl_connect("button_press_event", self._on_click)

    def set_map(self, map_data: MapData) -> None:
        self.map_data = map_data
        self.trajectories.clear()
        self.selected_drone = None

    def draw(self, snapshot: dict[str, Any], mode: str = "human") -> np.ndarray | None:
        if mode not in ("human", "rgb_array"):
            raise ValueError("render mode must be 'human' or 'rgb_array'")
        self._latest_snapshot = snapshot
        self._update_trajectories(snapshot)
        self.axis.clear()
        self._draw_map()
        self._draw_fleet(snapshot)
        self._draw_panel(snapshot)
        bounds = self.map_data.bounds
        self.axis.set_xlim(bounds.x_min, bounds.x_max)
        self.axis.set_ylim(bounds.y_min, bounds.y_max)
        self.axis.set_aspect("equal", adjustable="box")
        self.axis.set_xlabel("X / m (East)")
        self.axis.set_ylabel("Y / m (North)")
        self.axis.set_title(f"DroneSim — t={snapshot['time']:.1f}s")
        self.figure.tight_layout()
        self.figure.canvas.draw()
        if mode == "human":
            plt.show(block=False)
            self.figure.canvas.flush_events()
            return None
        rgba = np.asarray(self.figure.canvas.buffer_rgba())
        return rgba[:, :, :3].copy()

    def close(self) -> None:
        plt.close(self.figure)

    def _draw_map(self) -> None:
        for building in self.map_data.buildings:
            shade = min(0.85, 0.25 + building.height / 160.0)
            self.axis.add_patch(
                Rectangle(
                    (building.x_min, building.y_min),
                    building.x_max - building.x_min,
                    building.y_max - building.y_min,
                    facecolor=(shade, shade, shade),
                    edgecolor="black",
                    linewidth=0.6,
                )
            )
        for zone in self.map_data.no_fly_zones:
            self.axis.add_patch(
                Polygon(
                    zone.polygon,
                    closed=True,
                    facecolor="tab:red",
                    edgecolor="darkred",
                    alpha=0.25,
                    hatch="//",
                )
            )
        if self.map_data.pads:
            x = [pad.x for pad in self.map_data.pads]
            y = [pad.y for pad in self.map_data.pads]
            self.axis.scatter(x, y, marker="s", s=55, c="limegreen", edgecolors="black", zorder=4)
            for pad in self.map_data.pads:
                self.axis.text(pad.x, pad.y, f" P{pad.id}", fontsize=7, zorder=5)

    def _draw_fleet(self, snapshot: dict[str, Any]) -> None:
        mask = snapshot["drone_mask"]
        positions = np.asarray(snapshot["positions"], dtype=float)[mask]
        yaw = np.asarray(snapshot["yaw"], dtype=float)[mask]
        targets = np.asarray(snapshot["targets"], dtype=float)[mask]
        active_indices = np.flatnonzero(mask)
        for drone_id in active_indices:
            trail = self.trajectories[int(drone_id)]
            if len(trail) > 1:
                trail_array = np.asarray(trail)
                self.axis.plot(trail_array[:, 0], trail_array[:, 1], linewidth=0.8, alpha=0.55)
        if not len(positions):
            return
        self.axis.scatter(
            positions[:, 0],
            positions[:, 1],
            c=positions[:, 2],
            cmap="viridis",
            vmin=0,
            vmax=100,
            s=55,
            edgecolors="black",
            zorder=7,
        )
        self.axis.quiver(
            positions[:, 0],
            positions[:, 1],
            np.cos(yaw),
            np.sin(yaw),
            angles="xy",
            scale_units="xy",
            scale=0.06,
            width=0.003,
            zorder=8,
        )
        for local_index, drone_id in enumerate(active_indices):
            self.axis.plot(
                (positions[local_index, 0], targets[local_index, 0]),
                (positions[local_index, 1], targets[local_index, 1]),
                linestyle=":",
                linewidth=0.6,
                alpha=0.35,
                color="tab:blue",
            )
            self.axis.text(
                positions[local_index, 0],
                positions[local_index, 1],
                f" D{drone_id}",
                fontsize=7,
                zorder=9,
            )

    def _draw_panel(self, snapshot: dict[str, Any]) -> None:
        metrics = snapshot["metrics"]
        lines = [
            f"tasks: {int(metrics['completed_tasks'])}/{int(metrics['total_tasks'])}",
            f"throughput: {metrics['throughput_per_hour']:.1f}/h",
            f"collisions: {int(metrics['collision_count'])}",
            f"alt/boundary/nofly: {int(metrics['altitude_violation_count'])}/"
            f"{int(metrics['boundary_violation_count'])}/{int(metrics['no_fly_violation_count'])}",
            f"late deliveries: {int(metrics['late_delivery_count'])} ",
            f"total lateness: {metrics['total_lateness']:.1f}s",
            f"energy used: {metrics['energy_consumed']:.2f}",
        ]
        if self.selected_drone is not None and snapshot["drone_mask"][self.selected_drone]:
            drone_id = self.selected_drone
            position = snapshot["positions"][drone_id]
            velocity = snapshot["velocities"][drone_id]
            speed = float(np.linalg.vector_norm(velocity))
            phase = PHASE_NAMES[int(snapshot["phase"][drone_id])]
            lines.extend(
                (
                    "",
                    f"selected D{drone_id}",
                    f"xyz: {position[0]:.1f}, {position[1]:.1f}, {position[2]:.1f}",
                    f"speed: {speed:.1f} m/s",
                    f"phase: {phase}",
                    f"energy: {snapshot['energy'][drone_id]:.1f}",
                )
            )
        self.axis.text(
            1.01,
            0.99,
            "\n".join(lines),
            transform=self.axis.transAxes,
            va="top",
            fontsize=8,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
        )

    def _update_trajectories(self, snapshot: dict[str, Any]) -> None:
        for drone_id, active in enumerate(snapshot["drone_mask"]):
            if active:
                position = snapshot["positions"][drone_id]
                self.trajectories[drone_id].append((position[0], position[1]))

    def _on_click(self, event: Any) -> None:
        if event.inaxes is not self.axis or self._latest_snapshot is None:
            return
        positions = np.asarray(self._latest_snapshot["positions"], dtype=float)
        mask = np.asarray(self._latest_snapshot["drone_mask"], dtype=bool)
        if not mask.any():
            return
        distances = np.linalg.vector_norm(
            positions[:, :2] - np.asarray((event.xdata, event.ydata)), axis=1
        )
        distances[~mask] = np.inf
        self.selected_drone = int(np.argmin(distances))
