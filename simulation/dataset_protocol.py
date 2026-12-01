"""Instance-disjoint data validation and deterministic, paired capture settings."""

from dataclasses import dataclass
import hashlib
from collections.abc import Sequence

import numpy as np


CONDITIONS = ("iid_normal", "low_light", "partial_occlusion")
SPLITS = ("train", "val", "test")
SEEDS = (11, 23, 37)
CLASS_NAMES = ("mug", "bottle", "can", "bowl", "camera", "laptop")
OFFLINE_VIEWS = ("FRONT", "LEFT", "RIGHT", "TOP", "BACK", "CLOSER")
MODELS_PER_CLASS = {"train": 6, "val": 2, "test": 2}
STARTS_PER_SPLIT = {"train": 20, "val": 10, "test": 10}
BASE_SEED = 20261007
SCHEMA_VERSION = 2


def validate_instances(instances: Sequence[dict], class_names: Sequence[str], *, expected_per_class: dict | None = None) -> None:
    """Reject missing classes, split leakage, and copied source geometry."""
    if not class_names or len(set(class_names)) != len(class_names):
        raise ValueError("class_names must contain unique labels")
    seen = {key: set() for key in ("instance_id", "uid", "source_sha256", "geometry_sha256")}
    coverage = {(name, split): 0 for name in class_names for split in SPLITS}
    for instance in instances:
        name, split = instance.get("class_name"), instance.get("split")
        if (name, split) not in coverage:
            raise ValueError(f"Unknown class or split: {name}/{split}")
        for key, values in seen.items():
            value = instance.get(key)
            if not value:
                raise ValueError(f"Missing {key} for {instance.get('instance_id')}")
            if value in values:
                raise ValueError(f"duplicate {key}: {value}")
            values.add(value)
        if not instance.get("asset_path"):
            raise ValueError("Missing asset_path")
        coverage[name, split] += 1
    missing = [f"{name}/{split}" for (name, split), count in coverage.items() if count == 0]
    if missing:
        raise ValueError("Missing instance partitions: " + ", ".join(missing))
    if expected_per_class is not None:
        wrong = [f"{name}/{split}: {count}, expected {expected_per_class[split]}"
                 for (name, split), count in coverage.items() if count != expected_per_class[split]]
        if wrong:
            raise ValueError("Wrong instance counts: " + "; ".join(wrong))


@dataclass(frozen=True)
class CaptureSetup:
    condition: str
    seed: int
    start_yaw_degrees: float
    radius_scale: float
    light_scale: float
    occlusion_enabled: bool
    start_index: int = 0
    start_count: int = 1


def make_capture_setup(instance_id: str, seed: int, condition: str, *, start_index: int | None = None, start_count: int | None = None) -> CaptureSetup:
    """The seed and identity select a start; a shift changes just its own factor."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    identity_seed = int.from_bytes(hashlib.sha256(instance_id.encode()).digest()[:8], "little")
    if start_index is None:
        rng = np.random.default_rng(np.random.SeedSequence([identity_seed, seed]))
        yaw, radius = float(rng.uniform(0.0, 360.0)), float(rng.uniform(4.0, 5.4))
    else:
        if start_count is None or not 0 <= start_index < start_count:
            raise ValueError("Invalid start index/count")
        rng = np.random.default_rng(np.random.SeedSequence([identity_seed, seed - start_index]))
        phase = rng.uniform(0.0, 360.0)
        yaw_jitter = rng.uniform(-0.15, 0.15, start_count)
        distance_bins = rng.permutation(start_count)
        distance_jitter = rng.uniform(0.2, 0.8, start_count)
        yaw = float((phase + (start_index + 0.5 + yaw_jitter[start_index]) * 360.0 / start_count) % 360.0)
        radius = float(4.0 + 1.4 * (distance_bins[start_index] + distance_jitter[start_index]) / start_count)
    return CaptureSetup(
        condition=condition,
        seed=seed,
        start_yaw_degrees=yaw,
        radius_scale=radius,
        light_scale=0.1 if condition == "low_light" else 1.0,
        occlusion_enabled=condition == "partial_occlusion",
        start_index=start_index or 0,
        start_count=start_count or 1,
    )


def group_jobs(instances: Sequence[dict]):
    for instance in instances:
        count = STARTS_PER_SPLIT[instance["split"]]
        conditions = CONDITIONS if instance["split"] == "test" else ("iid_normal",)
        for index in range(count):
            for condition in conditions:
                yield {"instance_id": instance["instance_id"], "class_name": instance["class_name"],
                       "split": instance["split"], "start_index": index, "start_count": count,
                       "seed": BASE_SEED + index, "condition": condition}


def expected_counts(instances: Sequence[dict]) -> dict:
    from collections import Counter
    jobs = list(group_jobs(instances))
    return {"groups": len(jobs), "images": len(jobs) * 6,
            "groups_per_split": dict(Counter(job["split"] for job in jobs)),
            "images_per_split": {split:sum(job["split"] == split for job in jobs)*6 for split in SPLITS}}
