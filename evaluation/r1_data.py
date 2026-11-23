"""Inputs of the R1 pipeline stages (scripts/run_r1.py): banks, heads, energies, quality features, splits.

Three datasets, all built from the frozen v3 banks (docs/r1_fusion.md, "Data roles"):

    strict_train   strict bank, split train, Normal: fitting only
    policy_val     production bank, split val, Normal: every selection
    dev_test       production bank, split test, all conditions: evaluation only (after the freeze)

``dev_test`` is materialized only by ``R1Inputs.dataset("dev_test")``, which refuses to run before
``selection_frozen.json`` exists. Nothing here can read the final test.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from evaluation import r1_sanity as s
from policy.feature_bank import load_feature_bank
from policy.pipeline import file_sha
from policy.r1_reliability_model import energy_table, extra_table, head_logits
from policy.strict_oof import KIND
from vision.quality_features import QUALITY_FEATURES

DATASETS = dict(strict_train=("strict", "train"), policy_val=("production", "val"), dev_test=("production", "test"))


@dataclass
class Dataset:
    """Scenes of one dataset, aligned row by row."""

    name: str
    groups: list
    probabilities: np.ndarray        # [G, 6, 6] calibrated
    raw_probabilities: np.ndarray    # [G, 6, 6] softmax of the logits at T = 1
    embeddings: np.ndarray           # [G, 6, 512]
    energy: np.ndarray               # [G, 6]
    quality: np.ndarray | None       # [G, 6, Q] or None
    bank: object                     # the split-filtered FeatureBank (for OfflineEpisode)

    @property
    def labels(self) -> np.ndarray:
        return np.asarray([g["class_index"] for g in self.groups], dtype=np.int64)

    @property
    def objects(self) -> np.ndarray:
        return np.asarray([g["instance_id"] for g in self.groups])

    @property
    def conditions(self) -> np.ndarray:
        return np.asarray([g["condition"] for g in self.groups])

    @property
    def folds(self) -> np.ndarray:
        return np.asarray([(g.get("oof") or {}).get("outer_fold", -1) for g in self.groups])

    def extra(self, *, energy: bool, quality: bool) -> np.ndarray:
        """Per-view extra columns [G, 6, E] for the reliability model: energy, then quality."""
        if quality and self.quality is None:
            raise ValueError("quality features are not available")
        return extra_table(self.energy if energy else None, self.quality if quality else None, len(self.groups))


def require_sanity(output_dir) -> dict:
    """The Step 1 gate must have passed on this formal run before any R1 stage."""
    path = Path(output_dir) / "sanity.json"
    if not path.exists():
        raise SystemExit(f"{path} not found: run scripts/r1_sanity.py first (plan Step 1)")
    report = json.loads(path.read_text(encoding="utf-8"))
    if not report.get("passed"):
        failed = [name for name, check in report.get("checks", {}).items() if not check.get("passed")]
        raise SystemExit(f"the Step 1 sanity gate did not pass ({', '.join(failed)}); R1 stages stay blocked")
    return report


def _heads(art):
    """Production head (W, b, T) and the fold heads keyed by outer fold, each verified against its record."""
    calibration = json.loads(art["recognizer_calibration"].read_text(encoding="utf-8"))
    state = s.load_checkpoint_state(art["recognizer_checkpoint"])
    production = (state[s.FC_WEIGHT], state[s.FC_BIAS], float(calibration["temperature"]))
    folds, shas = {}, {}
    for record in json.loads(art["fold_records"].read_text(encoding="utf-8")):
        directory = art["fold_recognizers"] / f"fold_{record['outer_fold']}"
        if (file_sha(directory / "best.pt") != record["recognizer_checkpoint_sha256"]
                or file_sha(directory / "calibration.json") != record["calibration_sha256"]):
            raise SystemExit(f"fold {record['outer_fold']} recognizer differs from its fold record")
        fold_state = s.load_checkpoint_state(directory / "best.pt")
        folds[record["outer_fold"]] = (fold_state[s.FC_WEIGHT], fold_state[s.FC_BIAS], float(record["temperature"]))
        shas[f"fold_{record['outer_fold']}"] = record["recognizer_checkpoint_sha256"]
    shas["production"] = file_sha(art["recognizer_checkpoint"])
    return production, folds, shas


class R1Inputs:
    """Everything the stages read from one formal run, loaded once."""

    def __init__(self, cfg: dict, formal_run, output_dir, *, quality_path=None) -> None:
        if cfg.get("track") != "A" or not cfg.get("normal_only"):
            raise SystemExit("R1 runs under track A (normal_only: true)")
        self.cfg, self.root, self.output_dir = cfg, Path(formal_run), Path(output_dir)
        self.sanity = require_sanity(self.output_dir)
        self.art = {key: self.root / value for key, value in cfg["artifacts"].items()}
        missing = [f"{key}: {path}" for key, path in self.art.items() if not path.exists()]
        if missing:
            raise SystemExit("Formal-run artifacts not found (pass --formal-run <dir>):\n  " + "\n  ".join(missing))
        self.banks = dict(production=load_feature_bank(self.art["production_bank"]),
                          strict=load_feature_bank(self.art["strict_bank"]))
        for name, bank in self.banks.items():
            s.assert_no_final_test(bank, f"{name} bank")
        self.production_head, self.fold_heads, self.head_shas = _heads(self.art)
        self.quality_path = Path(quality_path) if quality_path else self.output_dir / "quality_bank.npz"
        self.has_quality = self.quality_path.exists()
        self.freeze_path = self.output_dir / "selection_frozen.json"
        self._cache: dict[str, Dataset] = {}

    def fingerprints(self) -> dict:
        return {name: bank.fingerprint for name, bank in self.banks.items()}

    def input_hashes(self) -> dict:
        return dict(bank_fingerprints=self.fingerprints(), heads=self.head_shas,
                    quality_bank=file_sha(self.quality_path) if self.has_quality else None,
                    benchmark_episodes=file_sha(self.art["benchmark_episodes"]),
                    benchmark_freeze=file_sha(self.art["benchmark_freeze"]))

    def dataset(self, name: str) -> Dataset:
        if name not in DATASETS:
            raise ValueError(f"unknown dataset {name}")
        if name == "dev_test" and not self.freeze_path.exists():
            raise SystemExit("dev_test is evaluation only: run the select stage (selection_frozen.json) first")
        if name in self._cache:
            return self._cache[name]
        bank_name, split = DATASETS[name]
        part = self.banks[bank_name].for_split(split)
        keep = [i for i, g in enumerate(part.groups) if name == "dev_test" or g["condition"] == "iid_normal"]
        if not keep:
            raise SystemExit(f"no groups for {name}")
        if name == "strict_train" and any((part.groups[i].get("oof") or {}).get("kind") != KIND for i in keep):
            raise SystemExit("strict bank: some train groups lack a strict out-of-fold prediction")
        if len(keep) != len(part.groups):
            part = type(part)([part.groups[i] for i in keep],
                              **{k: getattr(part, k)[keep] for k in ("probabilities", "embeddings", "positions", "radii")},
                              manifest=part.manifest)
        heads = self.fold_heads if name == "strict_train" else {}
        energy = energy_table(part, self.production_head, heads)
        raw = np.zeros_like(np.asarray(part.probabilities, dtype=np.float64))
        for g, group in enumerate(part.groups):
            fold = (group.get("oof") or {}).get("outer_fold")
            weight, bias, _ = heads[fold] if fold is not None and heads else self.production_head
            raw[g] = s.softmax(head_logits(part.embeddings[g], weight, bias), 1.0)
        quality = None
        if self.has_quality:
            from scripts.r1_quality_bank import load_quality_bank

            quality, names = load_quality_bank(self.quality_path, part)
            if tuple(names) != QUALITY_FEATURES:
                raise SystemExit("quality bank feature names differ from vision.quality_features")
        data = Dataset(name, list(part.groups), np.asarray(part.probabilities, dtype=np.float64), raw,
                       np.asarray(part.embeddings, dtype=np.float64), energy, quality, part)
        self._cache[name] = data
        return data

    def benchmark_freeze(self) -> dict:
        return json.loads(self.art["benchmark_freeze"].read_text(encoding="utf-8"))


def resolve_model_path(path: str, formal_run: Path) -> Path:
    """A recorded checkpoint path, or the same path re-rooted at ``formal_run`` if the run moved."""
    candidate = Path(path)
    if candidate.exists():
        return candidate
    parts = Path(str(path).replace("\\", "/")).parts
    if formal_run.name in parts:
        moved = formal_run.joinpath(*parts[parts.index(formal_run.name) + 1:])
        if moved.exists():
            return moved
    raise SystemExit(f"frozen policy checkpoint not found: {path}")


def frozen_policies(inputs: R1Inputs) -> dict:
    """(method, seed) -> policy for every frozen BC / PPO checkpoint of the benchmark, sha-verified."""
    from policy.train_bc import LearnedBCPolicy
    from policy.train_ppo import LearnedPPOPolicy

    policies = {}
    for key, item in inputs.benchmark_freeze().get("models", {}).items():
        method, seed = key.rsplit(":", 1)
        path = resolve_model_path(item["path"], inputs.root)
        if file_sha(path) != item["sha256"]:
            raise SystemExit(f"frozen policy checkpoint changed: {key}")
        policies[(method, int(seed))] = LearnedPPOPolicy(path) if method.startswith("ppo") else LearnedBCPolicy(path)
    return policies
