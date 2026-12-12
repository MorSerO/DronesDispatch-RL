"""Side-by-side synchronized replay of two real JSON recordings on the same scenario."""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle

from dronesim.maps.models import MapData
from dronesim.sim.config import SimulatorConfig
from dronesim.sim.env import TensorDroneEnv
from dronesim.sim.planners import EnvController
from dronesim.sim.scenario import FleetScenario
from dronesim.viewer.recording import Recording, TrajectoryRecorder, load_recording


def _draw_static_map(axis: Any, map_data: MapData) -> None:
    for building in map_data.buildings:
        shade = min(0.85, 0.25 + building.height / 160.0)
        axis.add_patch(
            Rectangle(
                (building.x_min, building.y_min),
                building.x_max - building.x_min,
                building.y_max - building.y_min,
                facecolor=(shade, shade, shade),
                edgecolor="black",
                linewidth=0.6,
            )
        )
    for zone in map_data.no_fly_zones:
        axis.add_patch(
            Polygon(
                zone.polygon,
                closed=True,
                facecolor="tab:red",
                edgecolor="darkred",
                alpha=0.25,
                hatch="//",
            )
        )
    if map_data.pads:
        x = [pad.x for pad in map_data.pads]
        y = [pad.y for pad in map_data.pads]
        axis.scatter(x, y, marker="s", s=45, c="limegreen", edgecolors="black", zorder=4)


def _frame_at_time(recording: Recording, target_time: float) -> dict[str, Any]:
    frames = recording.frames
    if not frames:
        raise ValueError("recording contains no frames")
    selected = frames[0]
    for frame in frames:
        if float(frame["time"]) <= target_time + 1e-6:
            selected = frame
        else:
            break
    return selected


def _assert_compatible_maps(map_a: MapData, map_b: MapData) -> None:
    if map_a.bounds != map_b.bounds or len(map_a.buildings) != len(map_b.buildings):
        raise ValueError(
            "Dual-policy synchronized replay requires two recordings from the same scenario map"
        )


class DualPolicyReplayViewer:
    """Render two real JSON trajectory recordings side-by-side at synchronized timestamps."""

    def __init__(
        self,
        recording_a: Recording,
        recording_b: Recording,
        *,
        label_a: str | None = None,
        label_b: str | None = None,
        trail_length: int = 200,
    ) -> None:
        _assert_compatible_maps(recording_a.map_data, recording_b.map_data)
        self.recording_a = recording_a
        self.recording_b = recording_b
        self.label_a = label_a or str(recording_a.metadata.get("policy", "Policy A"))
        self.label_b = label_b or str(recording_b.metadata.get("policy", "Policy B"))
        self.trail_length = trail_length
        self.figure, (self.ax_a, self.ax_b) = plt.subplots(1, 2, figsize=(15, 7))
        self.trails_a: dict[int, deque[tuple[float, float]]] = defaultdict(
            lambda: deque(maxlen=trail_length)
        )
        self.trails_b: dict[int, deque[tuple[float, float]]] = defaultdict(
            lambda: deque(maxlen=trail_length)
        )

    @property
    def timeline(self) -> list[float]:
        times = sorted({round(float(f["time"]), 5) for f in self.recording_a.frames}
                       | {round(float(f["time"]), 5) for f in self.recording_b.frames})
        return times

    def draw_at_time(self, timestamp: float, *, mode: str = "rgb_array") -> np.ndarray | None:
        if mode not in ("human", "rgb_array"):
            raise ValueError("render mode must be 'human' or 'rgb_array'")
        frame_a = _frame_at_time(self.recording_a, timestamp)
        frame_b = _frame_at_time(self.recording_b, timestamp)
        self._draw_panel(self.ax_a, self.recording_a.map_data, frame_a, self.trails_a, self.label_a)
        self._draw_panel(self.ax_b, self.recording_b.map_data, frame_b, self.trails_b, self.label_b)
        m_a = frame_a["metrics"]
        m_b = frame_b["metrics"]
        delta_done = int(m_b["completed_tasks"]) - int(m_a["completed_tasks"])
        delta_col = int(m_b["collision_count"]) - int(m_a["collision_count"])
        self.figure.suptitle(
            f"Dual-Policy Synchronized Replay — t={timestamp:.1f}s | "
            f"Δcompleted({self.label_b}-{self.label_a})={delta_done:+d}, "
            f"Δcollisions={delta_col:+d}",
            fontsize=11,
        )
        self.figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
        self.figure.canvas.draw()
        if mode == "human":
            plt.show(block=False)
            self.figure.canvas.flush_events()
            return None
        rgba = np.asarray(self.figure.canvas.buffer_rgba())
        return rgba[:, :, :3].copy()

    def save_keyframe_png(self, timestamp: float, output_path: str | Path) -> Path:
        self.draw_at_time(timestamp, mode="rgb_array")
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.figure.savefig(dest, dpi=120)
        return dest

    def close(self) -> None:
        plt.close(self.figure)

    def _draw_panel(
        self,
        axis: Any,
        map_data: MapData,
        snapshot: dict[str, Any],
        trails: dict[int, deque[tuple[float, float]]],
        label: str,
    ) -> None:
        axis.clear()
        _draw_static_map(axis, map_data)
        mask = snapshot["drone_mask"]
        positions = np.asarray(snapshot["positions"], dtype=float)
        yaw = np.asarray(snapshot["yaw"], dtype=float)
        targets = np.asarray(snapshot["targets"], dtype=float)
        active = np.flatnonzero(mask)
        for drone_id in active:
            pos = positions[drone_id]
            trails[int(drone_id)].append((float(pos[0]), float(pos[1])))
            trail = trails[int(drone_id)]
            if len(trail) > 1:
                arr = np.asarray(trail)
                axis.plot(arr[:, 0], arr[:, 1], linewidth=0.9, alpha=0.6)
        if len(active):
            act_pos = positions[active]
            act_yaw = yaw[active]
            axis.scatter(
                act_pos[:, 0],
                act_pos[:, 1],
                c=act_pos[:, 2],
                cmap="viridis",
                vmin=0,
                vmax=100,
                s=50,
                edgecolors="black",
                zorder=7,
            )
            axis.quiver(
                act_pos[:, 0],
                act_pos[:, 1],
                np.cos(act_yaw),
                np.sin(act_yaw),
                angles="xy",
                scale_units="xy",
                scale=0.06,
                width=0.003,
                zorder=8,
            )
            for idx, drone_id in enumerate(active):
                axis.plot(
                    (act_pos[idx, 0], targets[drone_id, 0]),
                    (act_pos[idx, 1], targets[drone_id, 1]),
                    linestyle=":",
                    linewidth=0.6,
                    alpha=0.35,
                    color="tab:blue",
                )
                axis.text(act_pos[idx, 0], act_pos[idx, 1], f" D{drone_id}", fontsize=7, zorder=9)

        m = snapshot["metrics"]
        hud = "\n".join(
            [
                f"tasks: {int(m['completed_tasks'])}/{int(m['total_tasks'])}",
                f"collisions: {int(m['collision_count'])}",
                f"sep_s: {float(m.get('separation_violation_duration_s', 0.0)):.1f}s",
                f"late: {int(m['late_delivery_count'])}",
                f"energy: {float(m['energy_consumed']):.2f}",
                f"wait(p/c): {float(m.get('policy_wait_time', 0.0)):.1f}s/"
                f"{float(m.get('capacity_blocked_time', 0.0)):.1f}s",
            ]
        )
        axis.text(
            0.02,
            0.98,
            hud,
            transform=axis.transAxes,
            va="top",
            ha="left",
            fontsize=8,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "gray"},
        )
        bounds = map_data.bounds
        axis.set_xlim(bounds.x_min, bounds.x_max)
        axis.set_ylim(bounds.y_min, bounds.y_max)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("X / m")
        axis.set_ylabel("Y / m")
        axis.set_title(f"{label} (t={float(snapshot['time']):.1f}s)")


def record_scenario_trajectory(
    scenario: FleetScenario,
    controller: EnvController,
    output_path: str | Path,
    *,
    policy_name: str,
    sim_config: SimulatorConfig | None = None,
    seed: int = 42,
    max_steps: int | None = None,
    device: str = "cpu",
) -> Path:
    """Run one controller on a scenario and save a real JSON trajectory recording."""
    env = TensorDroneEnv([scenario], config=sim_config, device=device)
    try:
        env.reset(seed)
        recorder = TrajectoryRecorder(
            scenario.map_data,
            metadata={"policy": policy_name, "scenario": scenario.name, "seed": seed},
        )
        recorder.append(env.snapshot(0))
        limit = max_steps or env.config.max_episode_steps
        for _ in range(limit):
            actions = controller.act(env)
            _, _, done, _ = env.step(actions)
            recorder.append(env.snapshot(0))
            if done.all().item():
                break
        return recorder.save(output_path)
    finally:
        env.close()


def record_dual_policy_comparison(
    scenario: FleetScenario,
    controller_a: EnvController,
    controller_b: EnvController,
    output_dir: str | Path,
    *,
    label_a: str = "policy_a",
    label_b: str = "policy_b",
    sim_config: SimulatorConfig | None = None,
    seed: int = 42,
    max_steps: int | None = None,
    device: str = "cpu",
) -> tuple[Path, Path]:
    """Record two policies on the exact same scenario into portable JSON recordings."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path_a = record_scenario_trajectory(
        scenario,
        controller_a,
        out / f"{label_a}.json",
        policy_name=label_a,
        sim_config=sim_config,
        seed=seed,
        max_steps=max_steps,
        device=device,
    )
    path_b = record_scenario_trajectory(
        scenario,
        controller_b,
        out / f"{label_b}.json",
        policy_name=label_b,
        sim_config=sim_config,
        seed=seed,
        max_steps=max_steps,
        device=device,
    )
    return path_a, path_b


def load_dual_replay(
    path_a: str | Path,
    path_b: str | Path,
    *,
    label_a: str | None = None,
    label_b: str | None = None,
) -> DualPolicyReplayViewer:
    return DualPolicyReplayViewer(
        load_recording(path_a), load_recording(path_b), label_a=label_a, label_b=label_b
    )
