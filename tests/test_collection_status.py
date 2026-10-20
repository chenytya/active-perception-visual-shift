"""Completion is published only after the native renderer exits successfully."""

import json

import pytest


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def test_failed_renderer_exit_cannot_publish_complete_even_after_capture(tmp_path):
    from simulation.collection_status import finalize_collection

    _write(tmp_path / "status.json", {"state": "CAPTURED", "mode": "dataset_collection"})
    _write(tmp_path / "dataset_summary.json", {"state": "CAPTURED"})
    assert finalize_collection(tmp_path, 1) == 1
    assert json.loads((tmp_path / "status.json").read_text())["state"] == "FAILED"
    assert json.loads((tmp_path / "dataset_summary.json").read_text())["state"] == "FAILED"


def test_zero_exit_cannot_promote_an_incomplete_capture(tmp_path):
    from simulation.collection_status import finalize_collection

    _write(tmp_path / "status.json", {"state": "RUNNING", "mode": "asset_preview"})
    assert finalize_collection(tmp_path, 0) == 1
    assert json.loads((tmp_path / "status.json").read_text())["state"] == "FAILED"


def test_successful_native_exit_promotes_captured_preview(tmp_path):
    from simulation.collection_status import finalize_collection

    _write(tmp_path / "status.json", {"state": "CAPTURED", "mode": "asset_preview"})
    assert finalize_collection(tmp_path, 0) == 0
    assert json.loads((tmp_path / "status.json").read_text())["state"] == "COMPLETE"
