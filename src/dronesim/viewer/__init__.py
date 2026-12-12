"""Minimal 2D visualization, editing, and replay tools."""

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "dronesim-matplotlib"))

from dronesim.viewer.app import SimulationWindow
from dronesim.viewer.compare_replay import (
    DualPolicyReplayViewer,
    load_dual_replay,
    record_dual_policy_comparison,
    record_scenario_trajectory,
)
from dronesim.viewer.editor import MapEditor
from dronesim.viewer.recording import TrajectoryRecorder, load_recording
from dronesim.viewer.viewer import MatplotlibViewer

__all__ = [
    "DualPolicyReplayViewer",
    "MapEditor",
    "MatplotlibViewer",
    "SimulationWindow",
    "TrajectoryRecorder",
    "load_dual_replay",
    "load_recording",
    "record_dual_policy_comparison",
    "record_scenario_trajectory",
]
