"""Minimal 2D visualization, editing, and replay tools."""

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "dronesim-matplotlib"))

from dronesim.viewer.app import SimulationWindow
from dronesim.viewer.editor import MapEditor
from dronesim.viewer.recording import TrajectoryRecorder, load_recording
from dronesim.viewer.viewer import MatplotlibViewer

__all__ = [
    "MapEditor",
    "MatplotlibViewer",
    "SimulationWindow",
    "TrajectoryRecorder",
    "load_recording",
]
