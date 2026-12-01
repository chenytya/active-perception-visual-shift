"""Conservative geometry-copy screening and source-to-USD conversion receipts."""

import hashlib
import json
from pathlib import Path

import numpy as np

CAPTURE_DEPENDENCIES = (
    "simulation/dataset_protocol.py", "simulation/dataset_collection.py",
    "simulation/isaac_ycb_environment.py", "simulation/camera_views.py",
    "simulation/asset_integrity.py", "scripts/collect_six_class_dataset.py",
)


def capture_software_fingerprint(root: Path) -> dict:
    return {name:file_sha256(root/name) for name in CAPTURE_DEPENDENCIES}


def verify_asset_bundle(instance: dict, root: Path) -> dict:
    source=root/instance["source_asset"];output=root/instance["asset_path"]
    if file_sha256(source)!=instance["source_sha256"] or file_sha256(output)!=instance["usd_sha256"]:
        raise ValueError("Source/USD asset checksum changed")
    receipt_path=output.with_suffix(".conversion.json")
    receipt=json.loads(receipt_path.read_text(encoding="utf-8"))
    if not conversion_is_current(output,instance["source_sha256"],receipt["settings"]):
        raise ValueError("Converted asset dependencies changed or are missing")
    if instance.get("conversion_receipt_sha256") and file_sha256(receipt_path)!=instance["conversion_receipt_sha256"]:
        raise ValueError("Conversion dependency receipt changed")
    return {"receipt_sha256":file_sha256(receipt_path),"dependency_files":receipt["files"]}


def geometry_fingerprint(points: np.ndarray) -> str:
    """Rotation/translation/scale invariant covariance and radial signature.

    Equal signatures conservatively reject a candidate as copied or ambiguous.
    They are a screening criterion, not proof that arbitrary meshes are identical.
    Material-split duplicate vertices do not create a distinct point cloud.
    """
    vertices = np.unique(np.round(np.asarray(points, dtype=np.float64), 8), axis=0)
    centered = vertices - vertices.mean(axis=0)
    rms = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))
    if not np.isfinite(rms) or rms <= 0:
        raise ValueError("Invalid geometry for duplicate screening")
    normalized = centered / rms
    covariance = normalized.T @ normalized / len(normalized)
    eigenvalues = np.round(np.linalg.eigvalsh(covariance), 4).astype("<f8")
    radial_distribution = np.sort(np.round(np.linalg.norm(normalized, axis=1), 4)).astype("<f8")
    signature = len(vertices).to_bytes(8, "little") + eigenvalues.tobytes() + radial_distribution.tobytes()
    return hashlib.sha256(signature).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def conversion_is_current(output: Path, source_sha256: str, settings: dict) -> bool:
    receipt_path = output.with_suffix(".conversion.json")
    if not output.is_file() or not receipt_path.is_file():
        return False
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt["source_sha256"] != source_sha256 or receipt["settings"] != settings:
            return False
        for record in receipt["files"]:
            path = output.parent / record["path"]
            if not path.resolve().is_relative_to(output.parent.resolve()):
                return False
            if not path.is_file() or file_sha256(path) != record["sha256"]:
                return False
        return any(record["path"] == output.name for record in receipt["files"])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def write_conversion_receipt(output: Path, source_sha256: str, settings: dict) -> None:
    receipt_path = output.with_suffix(".conversion.json")
    files = [
        {"path": path.relative_to(output.parent).as_posix(), "sha256": file_sha256(path)}
        for path in sorted(output.parent.rglob("*"))
        if path.is_file() and path != receipt_path
    ]
    receipt_path.write_text(json.dumps({"source_sha256": source_sha256,
                                      "settings": settings, "files": files}, indent=2) + "\n", encoding="utf-8")
