from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from dronesim.maps import ManualMapBuilder, MapBounds
from dronesim.maps.models import Pad
from dronesim.sim import TensorDroneEnv, generate_scenario
from dronesim.viewer.editor import MapEditor
from dronesim.viewer.recording import TrajectoryRecorder, load_recording
from dronesim.viewer.viewer import MatplotlibViewer


class ViewerAndRecordingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.map_data = (
            ManualMapBuilder(MapBounds(0, 0, 100, 100))
            .add_building(40, 40, 60, 60, 30)
            .add_pad(0, 10, 10)
            .add_pad(1, 90, 90)
            .build()
        )
        self.env = TensorDroneEnv([generate_scenario(self.map_data, 1, 1, seed=4)], device="cpu")

    def tearDown(self) -> None:
        self.env.close()

    def test_rgb_array_render(self) -> None:
        viewer = MatplotlibViewer(self.map_data)
        frame = viewer.draw(self.env.snapshot(), mode="rgb_array")
        self.assertEqual(frame.ndim, 3)
        self.assertEqual(frame.shape[2], 3)
        viewer.close()

    def test_recording_round_trip(self) -> None:
        recorder = TrajectoryRecorder(self.map_data, {"test": True})
        recorder.append(self.env.snapshot())
        with tempfile.TemporaryDirectory() as directory:
            path = recorder.save(Path(directory) / "recording.json")
            loaded = load_recording(path)
        self.assertEqual(loaded.map_data, self.map_data)
        self.assertEqual(len(loaded.frames), 1)
        self.assertTrue(loaded.metadata["test"])

    def test_editor_saves_map_and_task_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            editor = MapEditor(MapBounds(0, 0, 100, 100), Path(directory) / "manual.json")
            editor.pads.extend((Pad(0, 10, 10), Pad(1, 90, 90)))
            map_path, task_path = editor.save()
            editor.figure.clf()
            self.assertTrue(map_path.exists())
            self.assertTrue(task_path.exists())


if __name__ == "__main__":
    unittest.main()
