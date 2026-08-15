"""Interactive simulation loop and keyboard controls."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from dronesim.sim.baseline import RuleBasedController
from dronesim.sim.env import TensorDroneEnv
from dronesim.viewer.recording import TrajectoryRecorder
from dronesim.viewer.viewer import MatplotlibViewer


class SimulationWindow:
    def __init__(
        self,
        env: TensorDroneEnv,
        controller: RuleBasedController | None = None,
        new_scenario: Callable[[], TensorDroneEnv] | None = None,
        record_path: str | Path | None = None,
    ) -> None:
        self.env = env
        self.controller = controller or RuleBasedController()
        self.new_scenario = new_scenario
        self.record_path = Path(record_path) if record_path else None
        self.viewer = MatplotlibViewer(env.scenarios[0].map_data)
        self.paused = False
        self.single_step = False
        self.speed = 1
        self.running = True
        self.recorder = TrajectoryRecorder(env.scenarios[0].map_data)
        self.viewer.figure.canvas.mpl_connect("key_press_event", self._on_key)
        self.viewer.figure.canvas.mpl_connect("close_event", self._on_close)

    def run(self) -> None:
        print(
            "controls: Space pause | Right step | 1/4/6 speed | R reset | "
            "N new map | W save recording | Q quit"
        )
        plt.show(block=False)
        while self.running and plt.fignum_exists(self.viewer.figure.number):
            if not self.paused or self.single_step:
                steps = 1 if self.single_step else self.speed
                for _step in range(steps):
                    _, _, done, _ = self.env.step(self.controller.act(self.env))
                    self.recorder.append(self.env.snapshot(0))
                    if done[0].item():
                        self.paused = True
                        break
                self.single_step = False
            self.viewer.draw(self.env.snapshot(0), mode="human")
            plt.pause(0.01)
        self._save_recording_if_requested()
        self.env.close()

    def _on_key(self, event: Any) -> None:
        key = (event.key or "").lower()
        if key == " ":
            self.paused = not self.paused
        elif key == "right":
            self.paused = True
            self.single_step = True
        elif key == "1":
            self.speed = 1
        elif key == "4":
            self.speed = 4
        elif key == "6":
            self.speed = 16
        elif key == "r":
            self.env.reset()
            self.viewer.trajectories.clear()
            self.paused = False
        elif key == "n" and self.new_scenario is not None:
            old_env = self.env
            self.env = self.new_scenario()
            old_env.close()
            self.viewer.set_map(self.env.scenarios[0].map_data)
            self.recorder = TrajectoryRecorder(self.env.scenarios[0].map_data)
            self.paused = False
        elif key == "w":
            destination = self.record_path or Path("artifacts/recordings/latest.json")
            print(f"recording saved to {self.recorder.save(destination)}")
        elif key in ("q", "escape"):
            self.running = False
            self.viewer.close()

    def _on_close(self, _event: Any) -> None:
        self.running = False

    def _save_recording_if_requested(self) -> None:
        if self.record_path is not None and self.recorder.frames:
            self.recorder.save(self.record_path)
