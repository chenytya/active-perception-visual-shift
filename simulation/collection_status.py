"""Publish completion after the launcher observes the renderer's exit code."""

import json
from pathlib import Path


def record_failure(directory: Path, error: str) -> None:
    status_path = directory / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    status.update({"state": "FAILED", "error": error})
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    summary_path = directory / "dataset_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary.update({"state": "FAILED", "error": error})
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def finalize_collection(directory: Path, process_exit_code: int) -> int:
    if process_exit_code != 0:
        record_failure(directory, f"Renderer process exited with code {process_exit_code}")
        return process_exit_code
    status_path = directory / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    if status.get("state") != "CAPTURED":
        record_failure(directory, "Renderer exited without a complete capture")
        return 1
    summary_path = directory / "dataset_summary.json"
    if status.get("mode") == "dataset_collection":
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("state") != "CAPTURED" or summary["indexed_images"] != status["indexed_images"]:
            record_failure(directory, "Capture summary and progress disagree")
            return 1
        if status.get("schema_version") == 2:
            try:
                from simulation.dataset_validation import verify_dataset
                report = verify_dataset(directory)
                if report["state"] != "PASS" or report["valid_images"] != 7200:
                    raise ValueError("Dataset quality/inventory verification failed")
            except Exception as error:
                record_failure(directory, "Dataset verification failed: " + str(error))
                return 1
        summary["state"] = "COMPLETE"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    status.update({"state": "COMPLETE", "renderer_exit_code": 0})
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    return 0
