"""Interactive editor for maps, fleet starts, and timed transport tasks."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.widgets import Button, TextBox

from dronesim.maps.io import save_map
from dronesim.maps.models import Building, MapBounds, MapData, NoFlyZone, Pad
from dronesim.sim.scenario import FleetScenario, load_scenario, save_scenario
from dronesim.sim.tasks import TransportTask, save_tasks


class _ResizeSafeTextBox(TextBox):
    """Work around Matplotlib 3.11 treating ResizeEvent as a location event."""

    def _resize(self, _event: Any) -> None:
        self.stop_typing()


class MapEditor:
    def __init__(
        self,
        bounds: MapBounds,
        output_path: str | Path = "artifacts/maps/manual-map.json",
        scenario: FleetScenario | None = None,
    ) -> None:
        self.bounds = bounds
        self.output_path = Path(output_path)
        map_data = scenario.map_data if scenario is not None else None
        self.buildings = list(map_data.buildings) if map_data else []
        self.pads = list(map_data.pads) if map_data else []
        self.zones = list(map_data.no_fly_zones) if map_data else []
        self.tasks = list(scenario.tasks) if scenario else []
        self.drone_pad_ids = list(scenario.drone_pad_ids) if scenario else []
        self.max_active_tasks = scenario.max_active_tasks if scenario else 20
        self.mode = "pad"
        self.building_height = 40.0
        self.selected_drone = 0
        self.task_generation_time = 0.0
        self.task_deadline = 600.0
        self.task_payload = 1.0
        self.task_priority = 1
        self.selected_task_index: int | None = 0 if self.tasks else None
        self.pending_point: tuple[float, float] | None = None
        self.pending_polygon: list[tuple[float, float]] = []
        self.pending_task_pad: int | None = None
        self.last_scenario_path: Path | None = None
        self.status = "Click to place a pad"
        self.figure, self.axis = plt.subplots(figsize=(14, 8))
        self.figure.subplots_adjust(left=0.06, right=0.70, top=0.88, bottom=0.08)
        self.figure.canvas.manager.set_window_title("DroneSim Scenario Editor")
        self._create_task_controls()
        if self.selected_task_index is None:
            self._prepare_new_task_form()
        else:
            self._load_task_form()
        self.figure.canvas.mpl_connect("button_press_event", self._on_click)
        self.figure.canvas.mpl_connect("key_press_event", self._on_key)
        self._draw()

    @classmethod
    def from_scenario(
        cls,
        scenario_path: str | Path,
        output_path: str | Path | None = None,
    ) -> MapEditor:
        source = Path(scenario_path)
        scenario = load_scenario(source)
        destination = output_path or source.with_name(f"{source.stem}.edited-map.json")
        return cls(scenario.map_data.bounds, destination, scenario=scenario)

    def run(self) -> None:
        print(
            "editor: use the right-side task form for exact values; P pad | B building | "
            "F no-fly | D drone | T click task | Backspace undo | S save | Q quit"
        )
        plt.show()

    def _create_task_controls(self) -> None:
        self.task_panel_text = self.figure.text(
            0.735,
            0.95,
            "Task editor",
            va="top",
            fontsize=10,
            fontweight="bold",
        )
        field_specs = (
            ("drone", "Drone", 0.84),
            ("origin", "Origin pad", 0.77),
            ("destination", "Destination", 0.70),
            ("generation", "Generated s", 0.63),
            ("deadline", "Deadline s", 0.56),
            ("payload", "Payload kg", 0.49),
            ("priority", "Priority", 0.42),
        )
        self.task_fields: dict[str, TextBox] = {}
        self.task_field_axes = []
        for name, label, y in field_specs:
            axis = self.figure.add_axes((0.82, y, 0.15, 0.045))
            self.task_field_axes.append(axis)
            self.task_fields[name] = _ResizeSafeTextBox(axis, f"{label}  ", initial="")

        button_specs = (
            ("previous", "Previous", 0.73, 0.32, self._previous_task),
            ("next", "Next", 0.855, 0.32, self._next_task),
            ("new", "New", 0.73, 0.25, self._prepare_new_task_form),
            ("apply", "Apply", 0.855, 0.25, self._apply_task_form),
            ("delete", "Delete", 0.792, 0.18, self._delete_selected_task),
        )
        self.task_buttons: dict[str, Button] = {}
        for name, label, x, y, callback in button_specs:
            width = 0.115 if name != "delete" else 0.125
            axis = self.figure.add_axes((x, y, width, 0.05))
            button = Button(axis, label)
            button.on_clicked(callback)
            self.task_buttons[name] = button

        self.figure.text(
            0.735,
            0.12,
            "Exact task editing:\n"
            "New → enter values → Apply\n"
            "Changing an origin automatically\n"
            "links the adjacent task/initial pad.",
            va="top",
            fontsize=8,
        )

    def build_map(self) -> MapData:
        return MapData(
            bounds=self.bounds,
            buildings=tuple(self.buildings),
            pads=tuple(self.pads),
            no_fly_zones=tuple(self.zones),
            name=self.output_path.stem,
        )

    def build_scenario(self) -> FleetScenario:
        if not self.drone_pad_ids:
            raise ValueError("place at least one drone with D before saving a scenario")
        return FleetScenario(
            map_data=self.build_map(),
            drone_pad_ids=tuple(self.drone_pad_ids),
            tasks=tuple(self.tasks),
            name=self.output_path.stem,
            max_active_tasks=self.max_active_tasks,
        )

    def save(self) -> tuple[Path, Path]:
        map_path = save_map(self.build_map(), self.output_path)
        task_path = self.output_path.with_suffix(".tasks.json")
        save_tasks(tuple(self.tasks), task_path)
        self.last_scenario_path = None
        if self.drone_pad_ids:
            scenario_path = self.output_path.with_suffix(".scenario.json")
            self.last_scenario_path = save_scenario(self.build_scenario(), scenario_path)
        return map_path, task_path

    def _set_task_form(self, values: dict[str, int | float]) -> None:
        for name, value in values.items():
            text = f"{value:g}" if isinstance(value, float) else str(value)
            self.task_fields[name].set_val(text)

    def _load_task_form(self) -> None:
        if self.selected_task_index is None or not self.tasks:
            self._prepare_new_task_form()
            return
        self.selected_task_index = max(0, min(self.selected_task_index, len(self.tasks) - 1))
        task = self.tasks[self.selected_task_index]
        self.selected_drone = task.drone_id if task.drone_id is not None else 0
        self._set_task_form(
            {
                "drone": self.selected_drone,
                "origin": task.origin_pad,
                "destination": task.dest_pad,
                "generation": task.generation_time,
                "deadline": task.deadline,
                "payload": task.payload_kg,
                "priority": task.priority,
            }
        )
        self.status = f"Editing T{task.id}; change exact values and click Apply"
        self._draw()

    def _prepare_new_task_form(self, _event: Any = None) -> None:
        self.selected_task_index = None
        drone_id = min(self.selected_drone, max(0, len(self.drone_pad_ids) - 1))
        if self.drone_pad_ids:
            origin = self._expected_task_origin(drone_id)
        else:
            origin = self.pads[0].id if self.pads else 0
        destination = next((pad.id for pad in self.pads if pad.id != origin), origin + 1)
        self._set_task_form(
            {
                "drone": drone_id,
                "origin": origin,
                "destination": destination,
                "generation": self.task_generation_time,
                "deadline": self.task_deadline,
                "payload": self.task_payload,
                "priority": self.task_priority,
            }
        )
        self.status = "New task: enter exact values in the right panel, then click Apply"
        self._draw()

    def _previous_task(self, _event: Any = None) -> None:
        if not self.tasks:
            self._prepare_new_task_form()
            return
        current = self.selected_task_index if self.selected_task_index is not None else 0
        self.selected_task_index = (current - 1) % len(self.tasks)
        self._load_task_form()

    def _next_task(self, _event: Any = None) -> None:
        if not self.tasks:
            self._prepare_new_task_form()
            return
        current = self.selected_task_index if self.selected_task_index is not None else -1
        self.selected_task_index = (current + 1) % len(self.tasks)
        self._load_task_form()

    def _parse_task_form(self) -> TransportTask:
        try:
            drone_id = int(self.task_fields["drone"].text)
            origin = int(self.task_fields["origin"].text)
            destination = int(self.task_fields["destination"].text)
            generation = float(self.task_fields["generation"].text)
            deadline = float(self.task_fields["deadline"].text)
            payload = float(self.task_fields["payload"].text)
            priority = int(self.task_fields["priority"].text)
        except ValueError as error:
            raise ValueError("task fields must contain valid numbers") from error
        if not 0 <= drone_id < len(self.drone_pad_ids):
            raise ValueError(f"drone must be between 0 and {len(self.drone_pad_ids) - 1}")
        pad_ids = {pad.id for pad in self.pads}
        if origin not in pad_ids or destination not in pad_ids:
            raise ValueError("origin and destination must reference existing pad IDs")
        task_id = (
            self.selected_task_index if self.selected_task_index is not None else len(self.tasks)
        )
        return TransportTask(
            id=task_id,
            origin_pad=origin,
            dest_pad=destination,
            payload_kg=payload,
            deadline=deadline,
            priority=priority,
            drone_id=drone_id,
            generation_time=generation,
        )

    def _apply_task_form(self, _event: Any = None) -> None:
        previous_tasks = list(self.tasks)
        previous_drone_pads = list(self.drone_pad_ids)
        try:
            task = self._parse_task_form()
            old_drone = None
            if self.selected_task_index is None:
                task_index = len(self.tasks)
                self.tasks.append(task)
            else:
                task_index = self.selected_task_index
                old_drone = self.tasks[task_index].drone_id
                self.tasks[task_index] = task
            if old_drone is not None and old_drone != task.drone_id:
                self._normalize_task_chain(old_drone)
            self._anchor_task_chain(task_index)
            self._reindex_tasks()
            self.build_scenario()
        except ValueError as error:
            self.tasks = previous_tasks
            self.drone_pad_ids = previous_drone_pads
            self.status = f"Cannot apply task: {error}"
            self._draw()
            return
        self.selected_task_index = task_index
        self.selected_drone = task.drone_id or 0
        self.status = (
            f"Applied T{task_index}: D{task.drone_id} P{task.origin_pad}→P{task.dest_pad}, "
            f"generated {task.generation_time:g}s, deadline {task.deadline:g}s"
        )
        self._load_task_form()

    def _delete_selected_task(self, _event: Any = None) -> None:
        if self.selected_task_index is None or not self.tasks:
            self.status = "Select an existing task before deleting"
            self._draw()
            return
        task = self.tasks.pop(self.selected_task_index)
        if task.drone_id is not None:
            self._normalize_task_chain(task.drone_id)
        self._reindex_tasks()
        self.status = f"Deleted T{task.id}"
        if self.tasks:
            self.selected_task_index = min(self.selected_task_index, len(self.tasks) - 1)
            self._load_task_form()
        else:
            self._prepare_new_task_form()

    def _anchor_task_chain(self, task_index: int) -> None:
        task = self.tasks[task_index]
        if task.drone_id is None:
            return
        chain = [index for index, item in enumerate(self.tasks) if item.drone_id == task.drone_id]
        position = chain.index(task_index)
        if position == 0:
            self.drone_pad_ids[task.drone_id] = task.origin_pad
        else:
            previous_index = chain[position - 1]
            self.tasks[previous_index] = replace(
                self.tasks[previous_index], dest_pad=task.origin_pad
            )
        if position + 1 < len(chain):
            next_index = chain[position + 1]
            self.tasks[next_index] = replace(self.tasks[next_index], origin_pad=task.dest_pad)

    def _normalize_task_chain(self, drone_id: int) -> None:
        expected_origin = self.drone_pad_ids[drone_id]
        for index, task in enumerate(self.tasks):
            if task.drone_id != drone_id:
                continue
            self.tasks[index] = replace(task, origin_pad=expected_origin)
            expected_origin = task.dest_pad

    def _on_click(self, event: Any) -> None:
        if event.inaxes is not self.axis or event.xdata is None or event.ydata is None:
            return
        point = (float(event.xdata), float(event.ydata))
        try:
            if self.mode == "pad":
                self.pads.append(Pad(len(self.pads), *point))
                self.status = f"Placed pad P{len(self.pads) - 1}"
            elif self.mode == "building":
                self._place_building(point)
            elif self.mode == "no_fly":
                self.pending_polygon.append(point)
                self.status = (
                    f"No-fly polygon: {len(self.pending_polygon)} vertices; Enter finishes"
                )
            elif self.mode == "drone":
                self._place_drone(point)
            elif self.mode == "task":
                self._place_task_endpoint(point)
        except ValueError as error:
            self.status = str(error)
            self.pending_point = None
            self.pending_task_pad = None
        self._draw()

    def _place_building(self, point: tuple[float, float]) -> None:
        if self.pending_point is None:
            self.pending_point = point
            self.status = "Click opposite building corner"
            return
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

    def _place_drone(self, point: tuple[float, float]) -> None:
        pad_id = self._nearest_pad(*point)
        if pad_id is None:
            raise ValueError("place pads first")
        self.drone_pad_ids.append(pad_id)
        self.selected_drone = len(self.drone_pad_ids) - 1
        self.status = f"Placed D{self.selected_drone} at P{pad_id}"

    def _place_task_endpoint(self, point: tuple[float, float]) -> None:
        if not self.drone_pad_ids:
            raise ValueError("place a drone first with D")
        self.selected_drone = min(self.selected_drone, len(self.drone_pad_ids) - 1)
        pad_id = self._nearest_pad(*point)
        if pad_id is None:
            raise ValueError("place pads first")
        expected_origin = self._expected_task_origin(self.selected_drone)
        if self.pending_task_pad is None:
            if pad_id != expected_origin:
                raise ValueError(
                    f"D{self.selected_drone}'s next task must start at P{expected_origin}"
                )
            self.pending_task_pad = pad_id
            self.status = f"Task origin P{pad_id}; click destination pad"
            return
        if pad_id == self.pending_task_pad:
            raise ValueError("task destination must differ")
        task = TransportTask(
            len(self.tasks),
            self.pending_task_pad,
            pad_id,
            payload_kg=self.task_payload,
            deadline=self.task_deadline,
            priority=self.task_priority,
            drone_id=self.selected_drone,
            generation_time=self.task_generation_time,
        )
        self.tasks.append(task)
        self.selected_task_index = len(self.tasks) - 1
        self.status = (
            f"T{task.id}: D{self.selected_drone} P{task.origin_pad}→P{task.dest_pad}, "
            f"generated {task.generation_time:.0f}s, deadline {task.deadline:.0f}s"
        )
        self.pending_task_pad = None
        self._load_task_form()

    def _on_key(self, event: Any) -> None:
        if any(getattr(field, "capturekeystrokes", False) for field in self.task_fields.values()):
            return
        key = (event.key or "").lower()
        if key == "p":
            self._set_mode("pad", "Click to place a pad")
        elif key == "b":
            self._set_mode("building", "Click two opposite building corners")
        elif key == "f":
            self._set_mode("no_fly", "Click polygon vertices; Enter finishes")
        elif key == "d":
            self._set_mode("drone", "Click a pad to place a drone")
        elif key == "t":
            self._set_mode("task", "Click task origin and destination pads")
        elif key == "enter" and self.mode == "no_fly":
            self._finish_no_fly_zone()
        elif key in ("+", "="):
            self.building_height = min(150.0, self.building_height + 5.0)
            self.status = f"Building height: {self.building_height:.0f}m"
        elif key in ("-", "_"):
            self.building_height = max(5.0, self.building_height - 5.0)
            self.status = f"Building height: {self.building_height:.0f}m"
        elif key in ("[", "{"):
            self._select_drone(-1)
        elif key in ("]", "}"):
            self._select_drone(1)
        elif key == "up":
            self._change_task_generation(10.0)
        elif key == "down":
            self._change_task_generation(-10.0)
        elif key == "right":
            self._change_task_deadline(30.0)
        elif key == "left":
            self._change_task_deadline(-30.0)
        elif key == "pageup":
            self.task_payload = min(50.0, self.task_payload + 0.5)
            self.status = f"Task payload: {self.task_payload:.1f}kg"
        elif key == "pagedown":
            self.task_payload = max(0.0, self.task_payload - 0.5)
            self.status = f"Task payload: {self.task_payload:.1f}kg"
        elif key == "home":
            self.task_priority = min(9, self.task_priority + 1)
            self.status = f"Task priority: {self.task_priority}"
        elif key == "end":
            self.task_priority = max(1, self.task_priority - 1)
            self.status = f"Task priority: {self.task_priority}"
        elif key == "a":
            self.max_active_tasks += 1
            self.status = f"Max active tasks: {self.max_active_tasks}"
        elif key == "z":
            self.max_active_tasks = max(1, self.max_active_tasks - 1)
            self.status = f"Max active tasks: {self.max_active_tasks}"
        elif key == "backspace":
            self._undo()
        elif key == "s":
            self._save_from_ui()
        elif key in ("q", "escape"):
            plt.close(self.figure)
        self._draw()

    def _finish_no_fly_zone(self) -> None:
        try:
            self.zones.append(NoFlyZone(tuple(self.pending_polygon)))
            self.pending_polygon.clear()
            self.status = "No-fly zone completed"
        except ValueError as error:
            self.status = str(error)

    def _save_from_ui(self) -> None:
        try:
            map_path, task_path = self.save()
            if self.last_scenario_path:
                self.status = f"Saved scenario {self.last_scenario_path}"
            else:
                self.status = f"Saved {map_path} and {task_path}; add a drone for scenario JSON"
            print(self.status)
        except ValueError as error:
            self.status = f"Cannot save: {error}"

    def _change_task_generation(self, delta: float) -> None:
        self.task_generation_time = max(0.0, self.task_generation_time + delta)
        self.task_deadline = max(self.task_deadline, self.task_generation_time + 10.0)
        self.status = f"Task generation: {self.task_generation_time:.0f}s"

    def _change_task_deadline(self, delta: float) -> None:
        self.task_deadline = max(self.task_generation_time + 10.0, self.task_deadline + delta)
        self.status = f"Task deadline: {self.task_deadline:.0f}s"

    def _select_drone(self, delta: int) -> None:
        if not self.drone_pad_ids:
            self.status = "No drones; use D to place one"
            return
        self.selected_drone = (self.selected_drone + delta) % len(self.drone_pad_ids)
        self.pending_task_pad = None
        self.status = f"Selected D{self.selected_drone}"
        if self.selected_task_index is None:
            self._prepare_new_task_form()

    def _set_mode(self, mode: str, status: str) -> None:
        self.mode = mode
        self.pending_point = None
        self.pending_polygon.clear()
        self.pending_task_pad = None
        self.status = status

    def _undo(self) -> None:
        if self.mode == "drone":
            if not self.drone_pad_ids:
                return
            removed_id = len(self.drone_pad_ids) - 1
            self.drone_pad_ids.pop()
            self.tasks = [task for task in self.tasks if task.drone_id != removed_id]
            self._reindex_tasks()
            self.selected_drone = max(0, min(self.selected_drone, len(self.drone_pad_ids) - 1))
            self.status = f"Removed D{removed_id} and its tasks"
            return
        if self.mode == "pad" and self.pads:
            pad_id = self.pads[-1].id
            referenced = pad_id in self.drone_pad_ids or any(
                task.origin_pad == pad_id or task.dest_pad == pad_id for task in self.tasks
            )
            if referenced:
                self.status = f"Cannot remove P{pad_id}; a drone or task still references it"
                return
        collection = {
            "pad": self.pads,
            "building": self.buildings,
            "no_fly": self.zones,
            "task": self.tasks,
        }.get(self.mode)
        if collection:
            collection.pop()
            if self.mode == "task":
                self._reindex_tasks()
                self.selected_task_index = len(self.tasks) - 1 if self.tasks else None
            self.status = f"Removed last {self.mode} item"

    def _reindex_tasks(self) -> None:
        self.tasks = [
            TransportTask(
                id=index,
                origin_pad=task.origin_pad,
                dest_pad=task.dest_pad,
                payload_kg=task.payload_kg,
                deadline=task.deadline,
                priority=task.priority,
                drone_id=task.drone_id,
                generation_time=task.generation_time,
            )
            for index, task in enumerate(self.tasks)
        ]

    def _expected_task_origin(self, drone_id: int) -> int:
        assigned = [task for task in self.tasks if task.drone_id == drone_id]
        return assigned[-1].dest_pad if assigned else self.drone_pad_ids[drone_id]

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
        pad_by_id = {pad.id: pad for pad in self.pads}
        for pad in self.pads:
            self.axis.scatter(pad.x, pad.y, marker="s", c="limegreen", edgecolors="black")
            self.axis.text(pad.x, pad.y, f" P{pad.id}")
        for drone_id, pad_id in enumerate(self.drone_pad_ids):
            pad = pad_by_id[pad_id]
            color = "gold" if drone_id == self.selected_drone else "tab:orange"
            self.axis.scatter(pad.x, pad.y, marker="^", s=85, c=color, edgecolors="black", zorder=7)
            self.axis.text(pad.x, pad.y - 2.0, f" D{drone_id}", fontsize=8, zorder=8)
        for task in self.tasks:
            origin = pad_by_id[task.origin_pad]
            destination = pad_by_id[task.dest_pad]
            self.axis.annotate(
                "",
                xy=(destination.x, destination.y),
                xytext=(origin.x, origin.y),
                arrowprops={"arrowstyle": "->", "color": "tab:blue", "alpha": 0.65},
            )
            label_x = (origin.x + destination.x) * 0.5
            label_y = (origin.y + destination.y) * 0.5 + 1.5 + (task.id % 3) * 1.2
            self.axis.text(
                label_x,
                label_y,
                f"T{task.id} D{task.drone_id} [{task.generation_time:.0f},{task.deadline:.0f}]",
                fontsize=7,
                color="tab:blue",
                ha="center",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.7, "pad": 1},
            )
        self.axis.set_xlim(self.bounds.x_min, self.bounds.x_max)
        self.axis.set_ylim(self.bounds.y_min, self.bounds.y_max)
        self.axis.set_aspect("equal", adjustable="box")
        task_settings = (
            f"D{self.selected_drone} gen={self.task_generation_time:.0f}s "
            f"deadline={self.task_deadline:.0f}s payload={self.task_payload:.1f}kg "
            f"priority={self.task_priority} active≤{self.max_active_tasks}"
        )
        self.axis.set_title(
            f"Mode: {self.mode} | height={self.building_height:.0f}m | {task_settings}\n"
            f"{self.status}"
        )
        self.axis.set_xlabel("P/B/F/D/T mode · [/] drone · arrows task time · S save · Q quit")
        if self.selected_task_index is None:
            task_summary = f"New task | existing: {len(self.tasks)}"
        else:
            task = self.tasks[self.selected_task_index]
            task_summary = (
                f"Task {self.selected_task_index + 1}/{len(self.tasks)}\n"
                f"T{task.id}: D{task.drone_id} P{task.origin_pad} → P{task.dest_pad}\n"
                f"generated={task.generation_time:g}s  deadline={task.deadline:g}s"
            )
        self.task_panel_text.set_text(f"Exact task editor\n{task_summary}")
        self.figure.canvas.draw_idle()
