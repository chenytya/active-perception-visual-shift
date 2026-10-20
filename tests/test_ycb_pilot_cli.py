"""CLI checks that run without installing Isaac Sim in the test interpreter."""

import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_ycb_pilot.py"
ASSET_ROOT = "https://assets.example/Assets/Isaac/6.1"


def _install_fake_isaac(
    monkeypatch,
    output_dir: Path,
    *,
    asset_root: str | None = ASSET_ROOT,
    reset_error: str | None = None,
    close_error: str | None = None,
    app_close_exits: bool = True,
) -> dict:
    """Keep real CLI and capture code while replacing only the Isaac runtime."""
    state = {"started": False, "environment_closed": False, "exit_code": None}

    class FakeSimulationApp:
        def __init__(self, config):
            state["started"] = True

        def close(self, exit_code=0):
            state["exit_code"] = exit_code
            state["started"] = False
            if app_close_exits:
                raise SystemExit(exit_code)  # Isaac fast_shutdown behavior

    class FakeEnvironment:
        def __init__(self, simulation_app, asset_uri, resolution, radius_scale):
            self.current_view_id = "FRONT"
            self.camera_position = (0.0, -1.0, 0.0)
            self.camera_orientation = (1.0, 0.0, 0.0, 0.0)

        def reset(self):
            if reset_error is not None:
                raise RuntimeError(reset_error)
            self.current_view_id = "FRONT"
            return np.full((2, 2, 3), 40, dtype=np.uint8)

        def step(self, action):
            self.current_view_id = action.value
            return np.full((2, 2, 3), 80, dtype=np.uint8)

        def close(self):
            state["environment_closed"] = True
            if close_error is not None:
                raise RuntimeError(close_error)

    fake_isaac = ModuleType("isaacsim")
    fake_isaac.SimulationApp = FakeSimulationApp
    fake_storage = ModuleType("isaacsim.storage")
    fake_native = ModuleType("isaacsim.storage.native")
    fake_native.get_assets_root_path = lambda: asset_root
    fake_native.path_join = lambda root, path: root.rstrip("/") + "/" + path.lstrip("/")
    fake_environment = ModuleType("simulation.isaac_ycb_environment")

    def environment_attribute(name):
        if not state["started"]:
            raise RuntimeError("Environment imported before SimulationApp started")
        if name == "IsaacYcbEnvironment":
            return FakeEnvironment
        raise AttributeError(name)

    fake_environment.__getattr__ = environment_attribute
    monkeypatch.setitem(sys.modules, "isaacsim", fake_isaac)
    monkeypatch.setitem(sys.modules, "isaacsim.storage", fake_storage)
    monkeypatch.setitem(sys.modules, "isaacsim.storage.native", fake_native)
    monkeypatch.setitem(sys.modules, "simulation.isaac_ycb_environment", fake_environment)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--output-dir", str(output_dir)])
    return state


def test_pilot_help_is_available_without_isaac_sim():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--output-dir" in result.stdout


def test_pilot_command_captures_default_four_views(tmp_path, monkeypatch):
    state = _install_fake_isaac(monkeypatch, tmp_path)

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(SCRIPT), run_name="__main__")

    assert exit_info.value.code == 0
    metadata = json.loads((tmp_path / "capture.json").read_text(encoding="utf-8"))
    assert metadata["asset_uri"] == (
        f"{ASSET_ROOT}/Isaac/Props/YCB/Axis_Aligned/025_mug.usd"
    )
    assert [frame["view_id"] for frame in metadata["frames"]] == [
        "FRONT", "LEFT", "TOP", "CLOSER",
    ]
    assert len(list(tmp_path.glob("*.png"))) == 4
    assert state["environment_closed"]
    assert state["exit_code"] == 0


def test_pilot_command_captures_requested_right_and_back_views(tmp_path, monkeypatch):
    _install_fake_isaac(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT), "--output-dir", str(tmp_path), "--actions", "RIGHT", "BACK", "TOP",
    ])

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(SCRIPT), run_name="__main__")

    assert exit_info.value.code == 0
    metadata = json.loads((tmp_path / "capture.json").read_text(encoding="utf-8"))
    assert [frame["view_id"] for frame in metadata["frames"]] == [
        "FRONT", "RIGHT", "BACK", "TOP",
    ]
    assert (tmp_path / "frame_01_right.png").is_file()
    assert (tmp_path / "frame_02_back.png").is_file()


def test_capture_failure_is_not_hidden_by_fast_shutdown(tmp_path, monkeypatch, capsys):
    state = _install_fake_isaac(monkeypatch, tmp_path, reset_error="render failed")

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(SCRIPT), run_name="__main__")

    assert exit_info.value.code == 1
    assert state["exit_code"] == 1
    assert state["environment_closed"]
    assert "RuntimeError: render failed" in capsys.readouterr().err


def test_capture_failure_exits_nonzero_if_app_close_returns(tmp_path, monkeypatch):
    state = _install_fake_isaac(
        monkeypatch, tmp_path, reset_error="render failed", app_close_exits=False
    )

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(SCRIPT), run_name="__main__")

    assert exit_info.value.code == 1
    assert state["exit_code"] == 1


def test_missing_asset_root_exits_with_error(tmp_path, monkeypatch, capsys):
    state = _install_fake_isaac(monkeypatch, tmp_path, asset_root=None)

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(SCRIPT), run_name="__main__")

    assert exit_info.value.code == 1
    assert state["exit_code"] == 1
    assert "RuntimeError: Isaac Sim asset root is unavailable" in capsys.readouterr().err


def test_environment_cleanup_failure_exits_with_error(tmp_path, monkeypatch, capsys):
    state = _install_fake_isaac(monkeypatch, tmp_path, close_error="cleanup failed")

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(SCRIPT), run_name="__main__")

    assert exit_info.value.code == 1
    assert state["exit_code"] == 1
    assert "RuntimeError: cleanup failed" in capsys.readouterr().err
