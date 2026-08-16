from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib.backend_bases import ResizeEvent

from dronesim.maps import ManualMapBuilder, MapBounds
from dronesim.maps.models import Pad
from dronesim.sim import TensorDroneEnv, TransportTask, generate_scenario, load_scenario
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

    def test_editor_saves_and_reloads_full_timed_scenario(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "manual.json"
            editor = MapEditor(MapBounds(0, 0, 100, 100), output)
            editor.pads.extend((Pad(0, 10, 10), Pad(1, 90, 90)))
            editor.drone_pad_ids.append(0)
            editor.tasks.append(
                TransportTask(
                    0,
                    0,
                    1,
                    payload_kg=2.5,
                    deadline=120.0,
                    priority=3,
                    drone_id=0,
                    generation_time=20.0,
                )
            )
            editor.save()
            scenario_path = editor.last_scenario_path
            editor.figure.clf()
            self.assertIsNotNone(scenario_path)
            loaded = load_scenario(scenario_path)
            self.assertEqual(loaded.drone_pad_ids, (0,))
            self.assertEqual(loaded.tasks[0].generation_time, 20.0)
            self.assertEqual(loaded.tasks[0].deadline, 120.0)

            reopened = MapEditor.from_scenario(scenario_path)
            self.assertEqual(reopened.drone_pad_ids, [0])
            self.assertEqual(len(reopened.tasks), 1)
            reopened.figure.clf()

    def test_exact_task_form_edits_times_and_repairs_chain(self) -> None:
        editor = MapEditor(MapBounds(0, 0, 100, 100))
        editor.pads.extend((Pad(0, 10, 10), Pad(1, 50, 50), Pad(2, 90, 90)))
        editor.drone_pad_ids.append(0)

        editor._prepare_new_task_form()
        editor._set_task_form(
            {
                "drone": 0,
                "origin": 0,
                "destination": 1,
                "generation": 12.5,
                "deadline": 88.0,
                "payload": 3.5,
                "priority": 4,
            }
        )
        editor._apply_task_form()
        self.assertEqual(editor.tasks[0].generation_time, 12.5)
        self.assertEqual(editor.tasks[0].deadline, 88.0)

        editor._prepare_new_task_form()
        editor._set_task_form(
            {
                "drone": 0,
                "origin": 2,
                "destination": 0,
                "generation": 100.0,
                "deadline": 180.0,
                "payload": 1.0,
                "priority": 2,
            }
        )
        editor._apply_task_form()
        self.assertEqual(editor.tasks[0].dest_pad, 2)
        self.assertEqual(editor.tasks[1].origin_pad, 2)
        editor.build_scenario()
        editor.figure.clf()

    def test_task_form_handles_resize_event(self) -> None:
        editor = MapEditor(MapBounds(0, 0, 100, 100))
        ResizeEvent("resize_event", editor.figure.canvas)._process()
        editor.figure.clf()


if __name__ == "__main__":
    unittest.main()
