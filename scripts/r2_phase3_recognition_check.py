"""R2 Phase 3, task 1: does the tabletop size change the frozen recognizer's predictions?

Runs the frozen Methodology v3 ResNet18 (original preprocessing, temperature from the frozen
calibration file) on the eye-in-hand images that the Phase 3 stage-1 run saved during viewpoint
verification (``<environment>/<object>/six_views/<view>.png``), and compares T1-B and T2 with the
reference pedestal T0 on matched samples (same object, same view, yaw 0).

Nothing is rendered, moved or trained. The images captured after motion execution are not used,
the locked final test is not read, and no earlier result is written to::

    python scripts/r2_phase3_recognition_check.py run
    python scripts/r2_phase3_recognition_check.py verify
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

V3 = Path("D:/robot_rl/YCB_Camera_Demo/outputs/methodology_v3_formal_20261020")
STAGE1 = ROOT / "outputs" / "r2_phase3_tabletop"
STAGE1_PUBLISHED = ROOT / "docs" / "results" / "r2_phase3_tabletop"
DEFAULT_OUTPUT = ROOT / "outputs" / "r2_phase3_recognition_check"
DEFAULT_PUBLISH = ROOT / "docs" / "results" / "r2_phase3_recognition_check"
ENVIRONMENTS = ("T0", "T1_B", "T2")        # reference first
REFERENCE = "T0"
VIEW_IDS = ("FRONT", "LEFT", "RIGHT", "TOP", "BACK", "CLOSER")
CLASS_NAMES = ("mug", "bottle", "can", "bowl", "camera", "laptop")
EXPECTED_TEMPERATURE = 1.330
BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED = 10000, 0
CODE_FILES = ("scripts/r2_phase3_recognition_check.py", "vision/inference.py", "vision/preprocessing.py", "vision/model.py",
              "vision/uncertainty.py")


def sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1), encoding="utf-8")


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else ("" if v is None else v)) for k, v in row.items()})


def entropy(p) -> float:
    p = np.asarray(p, dtype=float)
    return float(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0))))


# --------------------------------------------------------------------------- samples

def collect_samples(stage1: Path, environments=ENVIRONMENTS, published_checksums: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Viewpoint-verification images of the stage-1 run, located through its capture records.

    Returns (samples, exclusions). A sample is one saved image of one environment, object and view.
    Only captures with context ``view_verification`` are used; the images taken after executed
    transitions are ignored. Each image is checked against the mean RGB the run recorded for it, and
    each ``pair_summary.json`` against the checksum published with the stage-1 results.
    """
    samples, exclusions = [], []
    for env_id in environments:
        for summary_path in sorted((stage1 / env_id).glob("*/pair_summary.json")):
            pair = json.loads(summary_path.read_text(encoding="utf-8"))
            relative = summary_path.relative_to(stage1).as_posix()
            recorded = (published_checksums or {}).get(relative)
            summary_ok = None if recorded is None else sha256(summary_path) == recorded
            if abs(float(pair["object"]["yaw_deg"])) > 1e-9:
                raise ValueError(f"{relative}: object yaw is not 0")
            captures = {c["view_id"]: c for c in pair["captures"] if c["context"] == "view_verification"}
            for view in VIEW_IDS:
                base = {"env_id": env_id, "instance_id": pair["instance_id"], "class_name": pair["class_name"], "view_id": view,
                        "yaw_deg": float(pair["object"]["yaw_deg"])}
                record = (pair["views"] or {}).get(view)
                if record is None or not record["feasible"] or view not in captures:
                    reason = "view not reachable in this environment" if record is None or not record["feasible"] else "no capture record"
                    exclusions.append({**base, "reason": reason, "failure_type": (record or {}).get("failure_type", "")})
                    continue
                capture = captures[view]
                image_path = summary_path.parent / capture["image"]
                if not image_path.exists():
                    exclusions.append({**base, "reason": "image file missing", "failure_type": ""})
                    continue
                samples.append({**base, "image_path": image_path, "image": f"{env_id}/{pair['instance_id']}/{capture['image']}",
                                "recorded_mean_rgb": capture["image_mean_rgb"], "pair_summary_checksum_ok": summary_ok,
                                "run_fingerprint": pair["provenance_fingerprint"],
                                "camera_position_error_m": capture["camera_position_error_m"],
                                "camera_orientation_error_deg": capture["camera_orientation_error_deg"]})
    return samples, exclusions


def match_samples(samples: list[dict], exclusions: list[dict], environments=ENVIRONMENTS) -> tuple[list[dict], list[dict]]:
    """Keep only (object, view) keys that have an image in every environment; report the rest."""
    by_key: dict[tuple, dict] = {}
    for sample in samples:
        by_key.setdefault((sample["instance_id"], sample["view_id"]), {})[sample["env_id"]] = sample
    matched, dropped = [], []
    for key, group in sorted(by_key.items()):
        if all(e in group for e in environments):
            matched.extend(group[e] for e in environments)
        else:
            missing = [e for e in environments if e not in group]
            reasons = [x["reason"] for x in exclusions if (x["instance_id"], x["view_id"]) == key and x["env_id"] in missing]
            any_sample = next(iter(group.values()))
            dropped.append({"instance_id": key[0], "class_name": any_sample["class_name"], "view_id": key[1],
                            "missing_in": missing, "available_in": sorted(group), "reason": "; ".join(sorted(set(reasons))) or "missing",
                            "images_not_used": len(group)})
    return matched, dropped


# --------------------------------------------------------------------------- paired statistics

def paired_statistics(reference: list[dict], other: list[dict]) -> dict:
    """Paired comparison of two prediction lists in the same (object, view) order."""
    if [(r["instance_id"], r["view_id"]) for r in reference] != [(r["instance_id"], r["view_id"]) for r in other]:
        raise ValueError("Samples are not matched")
    n = len(reference)
    if n == 0:
        return {"n": 0}
    p0 = np.array([r["probabilities"] for r in reference], dtype=float)
    p1 = np.array([r["probabilities"] for r in other], dtype=float)
    c0 = np.array([r["correct"] for r in reference], dtype=bool)
    c1 = np.array([r["correct"] for r in other], dtype=bool)
    pred0 = np.array([r["predicted_class"] for r in reference])
    pred1 = np.array([r["predicted_class"] for r in other])
    h0 = np.array([r["entropy_nats"] for r in reference])
    h1 = np.array([r["entropy_nats"] for r in other])
    t0 = np.array([r["p_true"] for r in reference])
    t1 = np.array([r["p_true"] for r in other])
    return {
        "n": n,
        "accuracy_reference": float(c0.mean()), "accuracy": float(c1.mean()), "accuracy_difference": float(c1.mean() - c0.mean()),
        "correct_reference": int(c0.sum()), "correct": int(c1.sum()),
        "mean_entropy_reference_nats": float(h0.mean()), "mean_entropy_nats": float(h1.mean()),
        "entropy_difference_nats": float((h1 - h0).mean()), "entropy_difference_median_nats": float(np.median(h1 - h0)),
        "entropy_abs_difference_mean_nats": float(np.abs(h1 - h0).mean()), "entropy_abs_difference_max_nats": float(np.abs(h1 - h0).max()),
        "mean_p_true_reference": float(t0.mean()), "mean_p_true": float(t1.mean()), "p_true_difference": float((t1 - t0).mean()),
        "p_true_abs_difference_mean": float(np.abs(t1 - t0).mean()), "p_true_abs_difference_max": float(np.abs(t1 - t0).max()),
        "prediction_disagreements": int((pred0 != pred1).sum()), "prediction_disagreement_rate": float((pred0 != pred1).mean()),
        "mean_abs_probability_change": float(np.abs(p1 - p0).mean()),
        "mean_total_variation": float(0.5 * np.abs(p1 - p0).sum(axis=1).mean()),
        "max_total_variation": float(0.5 * np.abs(p1 - p0).sum(axis=1).max()),
        "correct_to_incorrect": int((c0 & ~c1).sum()), "incorrect_to_correct": int((~c0 & c1).sum()),
        "correct_in_both": int((c0 & c1).sum()), "incorrect_in_both": int((~c0 & ~c1).sum()),
    }


def object_bootstrap(reference: list[dict], other: list[dict], samples: int = BOOTSTRAP_SAMPLES, seed: int = BOOTSTRAP_SEED) -> dict:
    """Percentile intervals of the paired mean differences, resampling whole objects (views of one object are not independent).

    Descriptive only: with 12 objects the intervals are wide and are not used to declare equivalence.
    """
    objects = sorted({r["instance_id"] for r in reference})
    index = {o: [i for i, r in enumerate(reference) if r["instance_id"] == o] for o in objects}
    d_entropy = np.array([b["entropy_nats"] - a["entropy_nats"] for a, b in zip(reference, other)])
    d_true = np.array([b["p_true"] - a["p_true"] for a, b in zip(reference, other)])
    d_correct = np.array([float(b["correct"]) - float(a["correct"]) for a, b in zip(reference, other)])
    rng = np.random.default_rng(seed)
    draws = {"entropy_difference_nats": [], "p_true_difference": [], "accuracy_difference": []}
    for _ in range(samples):
        rows = np.concatenate([index[objects[k]] for k in rng.integers(0, len(objects), len(objects))])
        draws["entropy_difference_nats"].append(d_entropy[rows].mean())
        draws["p_true_difference"].append(d_true[rows].mean())
        draws["accuracy_difference"].append(d_correct[rows].mean())
    return {"method": f"percentile bootstrap over {len(objects)} objects, {samples} resamples, seed {seed}",
            **{k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()}}


def analyze(predictions: list[dict], environments=ENVIRONMENTS, reference_env: str = REFERENCE) -> dict:
    """All paired comparisons against the reference environment: overall, by class, by view, by object."""
    by_env = {e: sorted((r for r in predictions if r["env_id"] == e), key=lambda r: (r["instance_id"], VIEW_IDS.index(r["view_id"])))
              for e in environments}
    base = by_env[reference_env]
    out = {"reference": reference_env, "matched_keys": len(base), "images": len(predictions), "comparisons": {}, "per_environment": {}}
    for env_id in environments:
        rows = by_env[env_id]
        out["per_environment"][env_id] = {
            "n": len(rows), "accuracy": float(np.mean([r["correct"] for r in rows])), "correct": int(sum(r["correct"] for r in rows)),
            "mean_entropy_nats": float(np.mean([r["entropy_nats"] for r in rows])),
            "mean_p_true": float(np.mean([r["p_true"] for r in rows])),
            "share_entropy_le_0.7": float(np.mean([r["entropy_nats"] <= 0.7 for r in rows]))}
    for env_id in environments:
        if env_id == reference_env:
            continue
        other = by_env[env_id]

        def split(field, values):
            return {v: paired_statistics([r for r in base if r[field] == v], [r for r in other if r[field] == v]) for v in values}

        out["comparisons"][env_id] = {
            "overall": paired_statistics(base, other),
            "bootstrap": object_bootstrap(base, other),
            "by_class": split("class_name", CLASS_NAMES),
            "by_view": split("view_id", VIEW_IDS),
            "by_object": split("instance_id", sorted({r["instance_id"] for r in base})),
            "changed_predictions": [
                {"instance_id": a["instance_id"], "class_name": a["class_name"], "view_id": a["view_id"],
                 "predicted_reference": a["predicted_class"], "predicted": b["predicted_class"],
                 "correct_reference": a["correct"], "correct": b["correct"], "p_true_reference": a["p_true"], "p_true": b["p_true"]}
                for a, b in zip(base, other) if a["predicted_class"] != b["predicted_class"]],
        }
    return out


# --------------------------------------------------------------------------- run

PREDICTION_COLUMNS = ["env_id", "class_name", "instance_id", "view_id", "yaw_deg", "true_class", "predicted_class", "correct", "p_true",
                      "entropy_nats", *(f"p_{c}" for c in CLASS_NAMES), "image", "image_sha256", "image_mean_rgb_matches_run",
                      "pair_summary_checksum_ok", "camera_position_error_m", "camera_orientation_error_deg"]
COMPARISON_COLUMNS = ["comparison", "group", "value", "n", "accuracy_reference", "accuracy", "accuracy_difference",
                      "mean_entropy_reference_nats", "mean_entropy_nats", "entropy_difference_nats", "mean_p_true_reference", "mean_p_true",
                      "p_true_difference", "prediction_disagreements", "prediction_disagreement_rate", "mean_abs_probability_change",
                      "mean_total_variation", "max_total_variation", "correct_to_incorrect", "incorrect_to_correct"]


def git_state() -> dict:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()
        return {"commit": commit, "working_tree_clean": not status, "status": status.splitlines()[:20]}
    except Exception as error:
        return {"commit": "unknown", "working_tree_clean": None, "status": [str(error)]}


def comparison_rows(analysis: dict) -> list[dict]:
    rows = []
    for env_id, comparison in analysis["comparisons"].items():
        label = f"{env_id} vs {analysis['reference']}"
        rows.append({"comparison": label, "group": "overall", "value": "all", **comparison["overall"]})
        for group in ("by_class", "by_view", "by_object"):
            for value, stats in comparison[group].items():
                rows.append({"comparison": label, "group": group[3:], "value": value, **stats})
    return rows


def run(args) -> int:
    from PIL import Image

    from vision.inference import ResNet18Recognizer

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    checkpoint, calibration = V3 / "recognizer" / "best.pt", V3 / "recognizer" / "calibration.json"
    frozen = json.loads((V3 / "benchmark" / "selection_frozen.json").read_text(encoding="utf-8"))["recognizer"]
    hashes = {"checkpoint_sha256": sha256(checkpoint), "calibration_sha256": sha256(calibration)}
    if hashes["checkpoint_sha256"] != frozen["checkpoint_sha256"] or hashes["calibration_sha256"] != frozen["calibration_sha256"]:
        raise SystemExit(f"Recognizer files differ from the v3 freeze: {hashes} vs {frozen}")
    recognizer = ResNet18Recognizer(checkpoint, device="cpu", calibration_path=calibration)   # also checks the calibration's checkpoint hash
    if abs(recognizer.temperature - EXPECTED_TEMPERATURE) > 5e-4 or tuple(recognizer.class_names) != CLASS_NAMES:
        raise SystemExit(f"Unexpected temperature {recognizer.temperature} or class order {recognizer.class_names}")

    published = json.loads((STAGE1_PUBLISHED / "raw_log_checksums.json").read_text(encoding="utf-8"))["sha256"]
    stage1_provenance = json.loads((args.stage1 / "provenance.json").read_text(encoding="utf-8"))
    samples, exclusions = collect_samples(args.stage1, published_checksums=published)
    matched, dropped = match_samples(samples, exclusions)
    predictions = []
    for sample in matched:
        with Image.open(sample["image_path"]) as image:
            rgb = np.asarray(image.convert("RGB"))
        mean_ok = bool(np.allclose(rgb.reshape(-1, 3).mean(axis=0), sample["recorded_mean_rgb"], atol=1e-6))
        result = recognizer.predict(rgb)
        p = np.asarray(result.class_probabilities, dtype=float)
        truth = CLASS_NAMES.index(sample["class_name"])
        predictions.append({
            **{k: sample[k] for k in ("env_id", "class_name", "instance_id", "view_id", "yaw_deg", "image", "pair_summary_checksum_ok",
                                      "camera_position_error_m", "camera_orientation_error_deg")},
            "true_class": sample["class_name"], "predicted_class": CLASS_NAMES[int(np.argmax(p))], "correct": bool(int(np.argmax(p)) == truth),
            "p_true": float(p[truth]), "entropy_nats": float(result.uncertainty), "probabilities": p.tolist(),
            **{f"p_{c}": float(v) for c, v in zip(CLASS_NAMES, p)},
            "image_sha256": sha256(sample["image_path"]), "image_shape": list(rgb.shape), "image_mean_rgb_matches_run": mean_ok,
            "run_fingerprint": sample["run_fingerprint"]})
    analysis = analyze(predictions)
    provenance = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "git": git_state(),
        "recognizer": {"checkpoint": str(checkpoint), "calibration": str(calibration), **hashes, "matches_v3_freeze": True,
                       "temperature": recognizer.temperature, "image_size": recognizer.image_size, "device": "cpu",
                       "class_names": list(CLASS_NAMES)},
        "code_sha256": {f: text_sha(ROOT / f) for f in CODE_FILES},
        "stage1": {"folder": str(args.stage1), "fingerprint": stage1_provenance["fingerprint"],
                   "all_pairs_have_this_fingerprint": all(p["run_fingerprint"] == stage1_provenance["fingerprint"] for p in predictions),
                   "published_checksums": "docs/results/r2_phase3_tabletop/raw_log_checksums.json"},
        "images": {"candidates": len(samples), "matched": len(predictions), "matched_keys": analysis["matched_keys"],
                   "not_matched_images": len(samples) - len(predictions),
                   "all_image_means_match_run_records": all(p["image_mean_rgb_matches_run"] for p in predictions),
                   "all_pair_summaries_match_published_checksums": all(p["pair_summary_checksum_ok"] is True for p in predictions),
                   "image_shapes": sorted({tuple(p["image_shape"]) for p in predictions}),
                   "context_used": "view_verification only (images captured after executed transitions are not read)",
                   "note": "the stage-1 run recorded each image's mean RGB but no image checksum; the SHA-256 values in "
                           "predictions.csv were computed by this script"},
        "final_test_accessed": False,
    }
    write_csv(out / "predictions.csv", predictions, PREDICTION_COLUMNS)
    write_json(out / "predictions.json", predictions)
    write_json(out / "analysis.json", analysis)
    write_csv(out / "comparison.csv", comparison_rows(analysis), COMPARISON_COLUMNS)
    write_csv(out / "excluded_viewpoints.csv", dropped, ["instance_id", "class_name", "view_id", "missing_in", "available_in", "reason", "images_not_used"])
    write_json(out / "provenance.json", provenance)
    figure(out, predictions, analysis)
    print(f"candidate images {len(samples)}; matched keys {analysis['matched_keys']}; matched images {len(predictions)}; "
          f"excluded keys {len(dropped)} {[(d['instance_id'][-6:], d['view_id'], d['missing_in']) for d in dropped]}")
    print(f"provenance: image means match {provenance['images']['all_image_means_match_run_records']}, pair summaries match published "
          f"checksums {provenance['images']['all_pair_summaries_match_published_checksums']}, temperature {recognizer.temperature:.4f}")
    for env_id, e in analysis["per_environment"].items():
        print(f"{env_id:5s} n {e['n']} accuracy {e['accuracy']:.4f} ({e['correct']}/{e['n']}) entropy {e['mean_entropy_nats']:.4f} p_true {e['mean_p_true']:.4f}")
    for env_id, c in analysis["comparisons"].items():
        o = c["overall"]
        print(f"{env_id} vs T0: d_acc {o['accuracy_difference']:+.4f} d_entropy {o['entropy_difference_nats']:+.4f} d_p_true {o['p_true_difference']:+.4f} "
              f"disagree {o['prediction_disagreements']}/{o['n']} mean|dp| {o['mean_abs_probability_change']:.4f} TV {o['mean_total_variation']:.4f} "
              f"c->i {o['correct_to_incorrect']} i->c {o['incorrect_to_correct']}")
    if args.publish_results:
        args.publish_results.mkdir(parents=True, exist_ok=True)
        for name in ("predictions.csv", "predictions.json", "analysis.json", "comparison.csv", "excluded_viewpoints.csv", "provenance.json",
                     "prediction_changes.png"):
            if (out / name).exists():
                shutil.copy(out / name, args.publish_results / name)
        print(f"Published to {args.publish_results}")
    return 0


def figure(out: Path, predictions: list[dict], analysis: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"T1_B": "#e0a030", "T2": "#d04a4a"}
    by = {(r["env_id"], r["instance_id"], r["view_id"]): r for r in predictions}
    keys = sorted({(r["instance_id"], r["view_id"]) for r in predictions}, key=lambda k: (k[0], VIEW_IDS.index(k[1])))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for env_id in ENVIRONMENTS[1:]:
        base = [by[(REFERENCE, *k)] for k in keys]
        other = [by[(env_id, *k)] for k in keys]
        changed = np.array([a["predicted_class"] != b["predicted_class"] for a, b in zip(base, other)])
        x, y = np.array([a["p_true"] for a in base]), np.array([b["p_true"] for b in other])
        axes[0].scatter(x[~changed], y[~changed], s=14, alpha=0.6, color=colors[env_id], label=f"{env_id} (same prediction)")
        axes[0].scatter(x[changed], y[changed], s=60, marker="x", color=colors[env_id], label=f"{env_id} (prediction changed)")
    axes[0].plot([0, 1], [0, 1], color="#555", linewidth=0.8)
    axes[0].set_xlabel("P(true class) on T0")
    axes[0].set_ylabel("P(true class) on the larger tabletop")
    axes[0].set_title("Same object and view, T0 vs larger tabletop")
    axes[0].legend(fontsize=7)
    width = 0.38
    for offset, env_id in zip((-width / 2, width / 2), ENVIRONMENTS[1:]):
        values = [analysis["comparisons"][env_id]["by_view"][v].get("entropy_difference_nats", np.nan) for v in VIEW_IDS]
        axes[1].bar(np.arange(6) + offset, values, width, color=colors[env_id], label=f"{env_id} - T0")
    axes[1].axhline(0, color="#555", linewidth=0.8)
    axes[1].set_xticks(range(6), VIEW_IDS)
    axes[1].set_ylabel("mean entropy difference (nats)")
    axes[1].set_title("Entropy change by view")
    axes[1].legend(fontsize=8)
    for offset, env_id in zip((-width / 2, width / 2), ENVIRONMENTS[1:]):
        values = [analysis["comparisons"][env_id]["by_class"][c].get("p_true_difference", np.nan) for c in CLASS_NAMES]
        axes[2].bar(np.arange(6) + offset, values, width, color=colors[env_id], label=f"{env_id} - T0")
    axes[2].axhline(0, color="#555", linewidth=0.8)
    axes[2].set_xticks(range(6), CLASS_NAMES)
    axes[2].set_ylabel("mean change of P(true class)")
    axes[2].set_title("Change of P(true class) by object class")
    axes[2].legend(fontsize=8)
    fig.suptitle(f"Frozen ResNet18 on matched eye-in-hand images ({analysis['matched_keys']} object-view pairs per environment)")
    fig.tight_layout()
    fig.savefig(out / "prediction_changes.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- verify

def verify(args) -> int:
    """Recompute every reported number from the saved predictions and compare with the saved analysis and tables."""
    folder = args.results
    predictions = json.loads((folder / "predictions.json").read_text(encoding="utf-8"))
    saved = json.loads((folder / "analysis.json").read_text(encoding="utf-8"))
    problems = []
    for row in predictions:
        p = np.asarray(row["probabilities"], dtype=float)
        truth = CLASS_NAMES.index(row["true_class"])
        if abs(p.sum() - 1.0) > 1e-5:
            problems.append(f"probabilities do not sum to 1: {row['image']}")
        if CLASS_NAMES[int(p.argmax())] != row["predicted_class"] or bool(int(p.argmax()) == truth) != row["correct"]:
            problems.append(f"prediction fields inconsistent: {row['image']}")
        if abs(p[truth] - row["p_true"]) > 1e-12 or abs(entropy(p) - row["entropy_nats"]) > 1e-6:
            problems.append(f"p_true or entropy inconsistent: {row['image']}")
    recomputed = analyze(predictions)
    if json.loads(json.dumps(recomputed)) != saved:
        problems.append("analysis.json differs from the statistics recomputed from predictions.json")
    with open(folder / "predictions.csv", newline="", encoding="utf-8") as handle:
        table = list(csv.DictReader(handle))
    if len(table) != len(predictions) or any(abs(float(t["p_true"]) - r["p_true"]) > 1e-12 or t["predicted_class"] != r["predicted_class"]
                                             for t, r in zip(table, predictions)):
        problems.append("predictions.csv differs from predictions.json")
    counts = {e: sum(r["env_id"] == e for r in predictions) for e in ENVIRONMENTS}
    keys = {e: {(r["instance_id"], r["view_id"]) for r in predictions if r["env_id"] == e} for e in ENVIRONMENTS}
    if len(set(counts.values())) != 1 or not all(keys[e] == keys[REFERENCE] for e in ENVIRONMENTS):
        problems.append(f"environments are not matched: {counts}")
    images_checked = images_ok = 0
    if args.stage1.exists():
        for row in predictions:
            path = args.stage1 / row["image"]
            images_checked += 1
            images_ok += path.exists() and sha256(path) == row["image_sha256"]
        if images_ok != images_checked:
            problems.append(f"{images_checked - images_ok} image(s) missing or changed since inference")
    result = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "predictions": len(predictions), "per_environment": counts,
              "statistics_recomputed_match": "analysis.json differs from the statistics recomputed from predictions.json" not in problems,
              "images_checked": images_checked, "images_unchanged": images_ok, "problems": problems, "passed": not problems}
    write_json(folder / "verification.json", result)
    print(json.dumps(result, indent=1))
    return 0 if not problems else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("run")
    p.add_argument("--stage1", type=Path, default=STAGE1)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--publish-results", type=Path, default=DEFAULT_PUBLISH)
    p = sub.add_parser("verify")
    p.add_argument("--results", type=Path, default=DEFAULT_PUBLISH)
    p.add_argument("--stage1", type=Path, default=STAGE1)
    args = parser.parse_args()
    return run(args) if args.mode == "run" else verify(args)


if __name__ == "__main__":
    raise SystemExit(main())
