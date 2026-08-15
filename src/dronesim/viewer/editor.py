"""Small click-based editor for map geometry and manual transport tasks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

from dronesim.maps.io import save_map
from dronesim.maps.models import Building, MapBounds, MapData, NoFlyZone, Pad
from dronesim.sim.tasks import TransportTask, save_tasks


class MapEditor:
    def __init__(
        self,
        bounds: MapBounds,
        output_path: str | Path = "artifacts/maps/manual-map.json",
    ) -> None:
        self.bounds = bounds
        self.output_path = Path(output_path)
        self.buildings: list[Building] = []
        self.pads: list[Pad] = []
        self.zones: list[NoFlyZone] = []
        self.tasks: list[TransportTask] = []
        self.mode = "pad"
        self.building_height = 40.0
        self.pending_point: tuple[float, float] | None = None
        self.pending_polygon: list[tuple[float, float]] = []
        self.pending_task_pad: int | None = None
        self.status = "Click to place a pad"
        self.figure, self.axis = plt.subplots(figsize=(10, 8))
        self.figure.canvas.manager.set_window_title("DroneSim Map Editor")
        self.figure.canvas.mpl_connect("button_press_event", self._on_click)
        self.figure.canvas.mpl_connect("key_press_event", self._on_key)
        self._draw()

    def run(self) -> None:
        print(
            "editor: P pad | B building (2 clicks) | F no-fly polygon + Enter | "
            "T task (2 pads) | +/- height | Backspace undo | S save | Q quit"
        )
        plt.show()

    def build_map(self) -> MapData:
        return MapData(
            bounds=self.bounds,
            buildings=tuple(self.buildings),
            pads=tuple(self.pads),
            no_fly_zones=tuple(self.zones),
            name=self.output_path.stem,
        )

    def save(self) -> tuple[Path, Path]:
        map_path = save_map(self.build_map(), self.output_path)
        task_path = self.output_path.with_suffix(".tasks.json")
        save_tasks(tuple(self.tasks), task_path)
        return map_path, task_path

    def _on_click(self, event: Any) -> None:
        if event.inaxes is not self.axis or event.xdata is None or event.ydata is None:
            return
        point = (float(event.xdata), float(event.ydata))
        try:
            if self.mode == "pad":
                self.pads.append(Pad(len(self.pads), *point))
                self.status = f"Placed pad P{len(self.pads) - 1}"
            elif self.mode == "building":
                if self.pending_point is None:
                    self.pending_point = point
                    self.status = "Click opposite building corner"
                else:
                    x1, y1 = self.pending_point
                    x2, y2 = point
                    self.buildings.append(
                        Building(
                            min(x1, x2),
                            min(y1, y2),
                            max(x1, x2),
                            max(y1, y2),
                            self.building_height,
                        )
                    )
                    self.pending_point = None
                    self.status = f"Placed {self.building_height:.0f}m building"
            elif self.mode == "no_fly":
                self.pending_polygon.append(point)
                self.status = (
                    f"No-fly polygon: {len(self.pending_polygon)} vertices; Enter finishes"
                )
            elif self.mode == "task":
                pad_id = self._nearest_pad(*point)
                if pad_id is None:
                    self.status = "Place pads first"
                elif self.pending_task_pad is None:
                    self.pending_task_pad = pad_id
                    self.status = f"Task origin P{pad_id}; click destination pad"
                elif pad_id == self.pending_task_pad:
                    self.status = "Task destination must differ"
                else:
                    self.tasks.append(
                        TransportTask(
                            len(self.tasks), self.pending_task_pad, pad_id, deadline=600.0
                        )
                    )
                    self.status = f"Task P{self.pending_task_pad} → P{pad_id}"
                    self.pending_task_pad = None
        except ValueError as error:
            self.status = str(error)
            self.pending_point = None
        self._draw()

    def _on_key(self, event: Any) -> None:
        key = (event.key or "").lower()
        if key == "p":
            self._set_mode("pad", "Click to place a pad")
        elif key == "b":
            self._set_mode("building", "Click two opposite building corners")
        elif key == "f":
            self._set_mode("no_fly", "Click polygon vertices; Enter finishes")
        elif key == "t":
            self._set_mode("task", "Click origin and destination pads")
        elif key == "enter" and self.mode == "no_fly":
            try:
                self.zones.append(NoFlyZone(tuple(self.pending_polygon)))
                self.pending_polygon.clear()
                self.status = "No-fly zone completed"
            except ValueError as error:
                self.status = str(error)
        elif key in ("+", "="):
            self.building_height = min(150.0, self.building_height + 5.0)
            self.status = f"Building height: {self.building_height:.0f}m"
        elif key in ("-", "_"):
            self.building_height = max(5.0, self.building_height - 5.0)
            self.status = f"Building height: {self.building_height:.0f}m"
        elif key == "backspace":
            self._undo()
        elif key == "s":
            try:
                map_path, task_path = self.save()
                self.status = f"Saved {map_path} and {task_path}"
                print(self.status)
            except ValueError as error:
                self.status = f"Cannot save: {error}"
        elif key in ("q", "escape"):
            plt.close(self.figure)
        self._draw()

    def _set_mode(self, mode: str, status: str) -> None:
        self.mode = mode
        self.pending_point = None
        self.pending_polygon.clear()
        self.pending_task_pad = None
        self.status = status

    def _undo(self) -> None:
        collection = {
            "pad": self.pads,
            "building": self.buildings,
            "no_fly": self.zones,
            "task": self.tasks,
        }[self.mode]
        if collection:
            collection.pop()
            self.status = f"Removed last {self.mode} item"

    def _nearest_pad(self, x: float, y: float) -> int | None:
        if not self.pads:
            return None
        return min(self.pads, key=lambda pad: (pad.x - x) ** 2 + (pad.y - y) ** 2).id

    def _draw(self) -> None:
        self.axis.clear()
        for building in self.buildings:
            self.axis.add_patch(
                Rectangle(
                    (building.x_min, building.y_min),
                    building.x_max - building.x_min,
                    building.y_max - building.y_min,
                    facecolor="gray",
                    edgecolor="black",
                    alpha=0.7,
                )
            )
        for zone in self.zones:
            self.axis.add_patch(
                Polygon(zone.polygon, closed=True, facecolor="red", alpha=0.25, hatch="//")
            )
        if len(self.pending_polygon) > 1:
            x, y = zip(*self.pending_polygon, strict=True)
            self.axis.plot(x, y, "r--o")
        for pad in self.pads:
            self.axis.scatter(pad.x, pad.y, marker="s", c="limegreen", edgecolors="black")
            self.axis.text(pad.x, pad.y, f" P{pad.id}")
        for task in self.tasks:
            origin = self.pads[task.origin_pad]
            destination = self.pads[task.dest_pad]
            self.axis.annotate(
                "",
                xy=(destination.x, destination.y),
                xytext=(origin.x, origin.y),
                arrowprops={"arrowstyle": "->", "color": "tab:blue", "alpha": 0.6},
            )
        self.axis.set_xlim(self.bounds.x_min, self.bounds.x_max)
        self.axis.set_ylim(self.bounds.y_min, self.bounds.y_max)
        self.axis.set_aspect("equal", adjustable="box")
        self.axis.set_title(
            f"Mode: {self.mode} | building height: {self.building_height:.0f}m\n{self.status}"
        )
        self.axis.set_xlabel("P/B/F/T switch mode · S save · Q quit")
        self.figure.canvas.draw_idle()
