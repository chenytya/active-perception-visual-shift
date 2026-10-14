"""Stages of the shift-robust v3 experiment: recognizer, bank, protocol, BC, PPO, benchmark.

Every stage lives in its own directory under the output root, writes a recipe
first, reuses a completed result only when the recipe matches, and never reads
test labels before ``benchmark/selection_frozen.json`` exists. The real test
renders are evaluated once, in the final stage.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

from evaluation.bc_report import select_stop_threshold
from evaluation.robustness import _metrics, _save_rows, random_scene_seed
from evaluation.stop_diagnostics import AlwaysStopPolicy
from policy.feature_bank import load_feature_bank
from policy.offline import (CoveragePolicy, FixedSequencePolicy, OfflineEpisode, OraclePolicy, RandomPolicy,
                            ShiftProtocol as EpisodeProtocol, generate_demonstrations, run_episode)
from policy.pipeline import file_sha, json_sha, write_json
from policy.shift_bank import build_shift_bank
from policy.train_bc import VARIANTS, LearnedBCPolicy, train_bc
from policy.train_ppo import LearnedPPOPolicy, train_ppo, validate_config as validate_ppo
from vision.dataset import prepare_dataset
from vision.train import run_training

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("prepare", "recognizer", "bank", "protocol", "bc", "ppo", "benchmark")
BASELINES = ("front_only", "coverage", "fixed_sequence", "random", "oracle")
CODE_DEPENDENCIES = ("policy/shift_pipeline.py", "policy/shift_bank.py", "policy/offline.py", "policy/train_bc.py",
                     "policy/train_ppo.py", "policy/ppo.py", "policy/behavioral_cloning.py", "policy/feature_bank.py",
                     "policy/oof.py", "simulation/offline_ppo_environment.py", "simulation/camera_views.py",
                     "evaluation/bc_report.py", "evaluation/robustness.py", "evaluation/stop_diagnostics.py",
                     "vision/train.py", "vision/calibration.py", "vision/inference.py", "vision/dataset.py")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _status(root, stage, **fields):
    write_json(Path(root) / "status.json", dict(stage=stage, time=time.time(), **fields))
    print(stage, json.dumps(fields), flush=True)


def _stage_dir(root, stage):
    path = Path(root) / stage
    path.mkdir(parents=True, exist_ok=True)
    return path


def _claim(directory, recipe):
    """Write the stage recipe or verify an identical one; return True if a receipt already certifies completion."""
    recipe_path = directory / "stage_recipe.json"
    if recipe_path.exists():
        if _read(recipe_path) != recipe:
            raise ValueError(f"{directory.name}: stage recipe changed; use a new output root")
    else:
        write_json(recipe_path, recipe)
    receipt = directory / "complete.json"
    if receipt.exists():
        record = _read(receipt)
        if record.get("recipe_sha256") != json_sha(recipe):
            raise ValueError(f"{directory.name}: completion recipe mismatch")
        for name, digest in record["artifacts_sha256"].items():
            if not (directory / name).is_file() or file_sha(directory / name) != digest:
                raise ValueError(f"{directory.name}: completed artifact changed: {name}")
        print(f"REUSED {directory.name}", flush=True)
        return True
    return False


def _complete(directory, recipe, artifacts):
    write_json(directory / "complete.json", dict(recipe_sha256=json_sha(recipe),
               artifacts_sha256={name: file_sha(directory / name) for name in artifacts}))


def _code_hashes():
    return {name: file_sha(ROOT / name) for name in CODE_DEPENDENCIES}


def _supplement_dir(root, cfg):
    """The prepared real-shift supplement, or None when the experiment uses synthetic shifts only."""
    return Path(root) / "supplement_cache" if cfg.get("supplement_source") else None


def stage_prepare(root, cfg):
    """Prepare the real shifted train/validation renders as a cache next to the primary one."""
    source = cfg.get("supplement_source")
    if not source:
        print("PREPARE skipped: no real shifted supplement configured", flush=True)
        return dict(state="SKIPPED")
    manifest = prepare_dataset(source, _supplement_dir(root, cfg), image_size=224, supplement=True)
    return dict(state="COMPLETE", counts=manifest["counts"], fingerprint=manifest["fingerprint"])


def stage_recognizer(root, cfg):
    directory = _stage_dir(root, "recognizer")
    config = dict(cfg["recognizer"])
    summary = run_training(cfg["prepared_dir"], directory, config, device=cfg["device"], resume=True,
                           supplement_dir=_supplement_dir(root, cfg))
    if summary.get("state") != "COMPLETE":
        raise RuntimeError("Recognizer training did not complete")
    return summary


def stage_bank(root, cfg):
    recognizer = Path(root) / "recognizer"
    return build_shift_bank(cfg["prepared_dir"], recognizer / "best.pt", recognizer / "calibration.json",
                            Path(root) / "bank", device=cfg["device"], low_light_scale=cfg["low_light_scale"],
                            oof_config=cfg["oof"], supplement_dir=_supplement_dir(root, cfg),
                            synthetic=cfg.get("synthetic_shifts", True))


def _baseline_policies(seeds):
    policies = [("front_only", 0, AlwaysStopPolicy()), ("coverage", 0, CoveragePolicy()),
                ("fixed_sequence", 0, FixedSequencePolicy())]
    policies += [("random", seed, None) for seed in seeds]
    return policies


def _replay(bank, protocol, policies, split, *, oracle_diagnostics=False):
    records = []
    for index, group in enumerate(bank.groups):
        for method, seed, policy in policies:
            env = OfflineEpisode(bank, index, protocol)
            selected = (RandomPolicy(random_scene_seed(seed, group)) if method == "random"
                        else OraclePolicy(env) if method == "oracle" else policy)
            record = run_episode(env, selected, oracle_diagnostics=oracle_diagnostics)
            record.update(method=method, policy_seed=seed, split=split)
            records.append(record)
    return records


def _utility(records, cost_weight):
    correct = np.mean([r["prediction"] == r["class_index"] for r in records])
    cost = np.mean([r["total_cost_normalized"] for r in records])
    return float(correct - cost_weight * cost), float(correct), float(cost), float(np.mean([r["num_views"] for r in records]))


def stage_protocol(root, cfg):
    """Select threshold, fusion and minimum views on validation only, before any policy is trained."""
    directory = _stage_dir(root, "protocol")
    bank = load_feature_bank(Path(root) / "bank")
    recipe = dict(bank_fingerprint=bank.fingerprint, fusion_candidates=list(cfg["fusion_candidates"]),
                  min_views_candidates=list(cfg["min_views_candidates"]), seeds=list(cfg["seeds"]),
                  oracle_cost_weight=cfg["oracle_cost_weight"], utility_cost_weight=cfg["utility_cost_weight"],
                  max_views=cfg["max_views"], selection="max mean validation utility of front/coverage/fixed/random baselines",
                  code_sha256=_code_hashes())
    if _claim(directory, recipe):
        return _read(directory / "selection.json")
    val = bank.for_split("val")
    threshold = select_stop_threshold(val)
    candidates = []
    for fusion in cfg["fusion_candidates"]:
        for min_views in cfg["min_views_candidates"]:
            protocol = EpisodeProtocol(threshold["threshold"], cfg["oracle_cost_weight"], cfg["max_views"], fusion, min_views)
            per_method = {}
            for method in ("front_only", "coverage", "fixed_sequence", "random"):
                policies = [p for p in _baseline_policies(cfg["seeds"]) if p[0] == method]
                utility, accuracy, cost, views = _utility(_replay(val, protocol, policies, "val"), cfg["utility_cost_weight"])
                per_method[method] = dict(utility=utility, accuracy=accuracy, cost=cost, views=views)
            candidates.append(dict(fusion=fusion, min_views=min_views, per_method=per_method,
                                   mean_baseline_utility=float(np.mean([m["utility"] for m in per_method.values()]))))
            _status(root, "PROTOCOL_CANDIDATE", fusion=fusion, min_views=min_views,
                    mean_baseline_utility=candidates[-1]["mean_baseline_utility"])
    order = {(f, m): i for i, (f, m) in enumerate((f, m) for f in cfg["fusion_candidates"] for m in cfg["min_views_candidates"])}
    chosen = max(candidates, key=lambda c: (round(c["mean_baseline_utility"], 10), -order[c["fusion"], c["min_views"]]))
    protocol = EpisodeProtocol(threshold["threshold"], cfg["oracle_cost_weight"], cfg["max_views"], chosen["fusion"], chosen["min_views"])
    selection = dict(selection_split="val", validation_groups=len(val.groups),
                     validation_conditions=sorted({g["condition"] for g in val.groups}),
                     stop_threshold=threshold, candidates=candidates, chosen=dict(fusion=chosen["fusion"], min_views=chosen["min_views"]),
                     protocol=asdict(protocol), utility_cost_weight=cfg["utility_cost_weight"],
                     teacher_protocol=asdict(EpisodeProtocol(threshold["threshold"], cfg["teacher_cost_weight"], cfg["max_views"],
                                                             chosen["fusion"], chosen["min_views"])))
    write_json(directory / "selection.json", selection)
    _complete(directory, recipe, ["selection.json"])
    return selection


def _protocols(root, cfg):
    selection = _read(Path(root) / "protocol" / "selection.json")
    return EpisodeProtocol(**selection["protocol"]), EpisodeProtocol(**selection["teacher_protocol"]), selection


def stage_bc(root, cfg):
    directory = _stage_dir(root, "bc")
    bank = load_feature_bank(Path(root) / "bank")
    evaluation, teacher, _ = _protocols(root, cfg)
    recipe = dict(bank_fingerprint=bank.fingerprint, teacher=asdict(teacher), seeds=list(cfg["seeds"]),
                  training=dict(cfg["bc"]["training"]), variants=list(VARIANTS), code_sha256=_code_hashes())
    if _claim(directory, recipe):
        return _read(directory / "summary.json")
    data = {}
    for split in ("train", "val"):
        path = directory / f"{split}_demonstrations.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as archive:
                data[split] = {name: archive[name] for name in archive.files}
        else:
            _status(root, "DEMONSTRATIONS", split=split)
            data[split] = generate_demonstrations(bank.for_split(split), teacher)
            np.savez(path, **data[split])
        counts = np.bincount(data[split]["actions"], minlength=6).tolist() if len(data[split]["actions"]) else [0] * 6
        print(f"{split}: {len(data[split]['actions'])} decision states, action counts {counts}", flush=True)
    if not len(data["train"]["actions"]) or not len(data["val"]["actions"]):
        raise RuntimeError("Teacher produced no decision states; the protocol stops every scene at once")
    runs = []
    for variant in VARIANTS:
        for seed in cfg["seeds"]:
            _status(root, "TRAINING_BC", variant=variant, seed=seed)
            destination = directory / "models" / variant / f"seed_{seed}"
            run = train_bc(data["train"], data["val"], destination, variant=variant, seed=seed,
                           config=dict(cfg["bc"]["training"]), identity=dict(stage="shift_v3_bc", bank_fingerprint=bank.fingerprint))
            runs.append(dict(run, variant=variant, seed=seed, checkpoint=str(destination / "best.pt")))
    summary = dict(state="COMPLETE", train_states=int(len(data["train"]["actions"])), val_states=int(len(data["val"]["actions"])),
                   train_action_counts=np.bincount(data["train"]["actions"], minlength=6).tolist(),
                   teacher=asdict(teacher), runs=runs)
    write_json(directory / "summary.json", summary)
    _complete(directory, recipe, ["summary.json", "train_demonstrations.npz", "val_demonstrations.npz"]
              + [str(Path(r["checkpoint"]).relative_to(directory).as_posix()) for r in runs])
    return summary


def stage_ppo(root, cfg):
    directory = _stage_dir(root, "ppo")
    bank = load_feature_bank(Path(root) / "bank")
    evaluation, _, _ = _protocols(root, cfg)
    ppo_cfg = validate_ppo(dict(cfg["ppo"]))
    bc_summary = _read(Path(root) / "bc" / "summary.json")
    checkpoints = {r["seed"]: r["checkpoint"] for r in bc_summary["runs"] if r["variant"] == "full"}
    recipe = dict(bank_fingerprint=bank.fingerprint, protocol=asdict(evaluation), seeds=list(cfg["seeds"]), config=ppo_cfg,
                  bc_checkpoints={str(s): file_sha(checkpoints[s]) for s in cfg["seeds"]}, code_sha256=_code_hashes())
    if _claim(directory, recipe):
        return _read(directory / "selection.json")
    train, val = bank.for_split("train"), bank.for_split("val")
    runs = []
    for seed in cfg["seeds"]:
        _status(root, "TRAINING_PPO", seed=seed)
        runs.append(train_ppo(train, val, checkpoints[seed], directory / f"seed_{seed}", seed=seed, protocol=evaluation,
                              config=ppo_cfg, identity=dict(stage="shift_v3_ppo", bank_fingerprint=bank.fingerprint)))
    selection = dict(selection_split="val", cost_weight=ppo_cfg["cost_weight"], training_updates=ppo_cfg["updates"],
                     best_updates=[r["best_update"] for r in runs],
                     validation_metrics={str(s): r["validation_metrics"] for s, r in zip(cfg["seeds"], runs)},
                     checkpoints={str(s): dict(path=str(directory / f"seed_{s}" / "best.pt"), sha256=file_sha(directory / f"seed_{s}" / "best.pt"))
                                  for s in cfg["seeds"]})
    write_json(directory / "selection.json", selection)
    _complete(directory, recipe, ["selection.json"] + [f"seed_{s}/best.pt" for s in cfg["seeds"]])
    return selection


def stage_benchmark(root, cfg):
    """Freeze every selection, then replay all methods on validation and, once, on the real test renders."""
    directory = _stage_dir(root, "benchmark")
    bank = load_feature_bank(Path(root) / "bank")
    evaluation, teacher, protocol_selection = _protocols(root, cfg)
    bc_summary, ppo_selection = _read(Path(root) / "bc" / "summary.json"), _read(Path(root) / "ppo" / "selection.json")
    models = {}
    for run in bc_summary["runs"]:
        models[f"bc_{run['variant']}", run["seed"]] = Path(run["checkpoint"])
    for seed in cfg["seeds"]:
        models["ppo", seed] = Path(ppo_selection["checkpoints"][str(seed)]["path"])
    method_seeds = [(m, 0) for m in ("front_only", "coverage", "fixed_sequence", "oracle")]
    method_seeds += [("random", s) for s in cfg["seeds"]]
    method_seeds += [(f"bc_{v}", s) for v in VARIANTS for s in cfg["seeds"]] + [("ppo", s) for s in cfg["seeds"]]
    recipe = dict(bank_fingerprint=bank.fingerprint, protocol=asdict(evaluation), utility_cost_weight=cfg["utility_cost_weight"],
                  methods=[list(p) for p in method_seeds], models={f"{m}:{s}": file_sha(p) for (m, s), p in models.items()},
                  ppo_best_updates=ppo_selection["best_updates"], ppo_training_updates=ppo_selection["training_updates"],
                  runtime=dict(python=sys.version, torch=str(torch.__version__), numpy=np.__version__, platform=platform.platform()),
                  code_sha256=_code_hashes())
    if _claim(directory, recipe):
        return _read(directory / "summary.json")
    frozen = dict(selection_split="val", no_test_selection=True, recipe_sha256=json_sha(recipe), protocol=asdict(evaluation),
                  teacher=asdict(teacher), protocol_selection=protocol_selection["chosen"],
                  stop_threshold=protocol_selection["stop_threshold"]["threshold"],
                  models={f"{m}:{s}": dict(path=str(p), sha256=file_sha(p)) for (m, s), p in models.items()},
                  ppo_best_updates=ppo_selection["best_updates"], oracle_privileged_future_views=True)
    freeze = directory / "selection_frozen.json"
    if freeze.exists():
        if _read(freeze) != frozen:
            raise ValueError("Frozen benchmark selection changed")
    else:
        if (directory / "episodes.jsonl").exists():
            raise ValueError("Episodes exist before the selection freeze")
        write_json(freeze, frozen)
    policies = {key: (LearnedPPOPolicy(path) if key[0] == "ppo" else LearnedBCPolicy(path)) for key, path in models.items()}
    policies.update({("front_only", 0): AlwaysStopPolicy(), ("coverage", 0): CoveragePolicy(),
                     ("fixed_sequence", 0): FixedSequencePolicy()})
    records = []
    with (directory / "episodes.jsonl").open("w", encoding="utf-8") as stream:
        for split in ("val", "test"):
            selected = bank.for_split(split)
            for method, seed in method_seeds:
                _status(root, "BENCHMARK", split=split, method=method, seed=seed, episodes=len(records))
                policy = policies.get((method, seed))
                for index, group in enumerate(selected.groups):
                    env = OfflineEpisode(selected, index, evaluation)
                    chosen = (RandomPolicy(random_scene_seed(seed, group)) if method == "random"
                              else OraclePolicy(env) if method == "oracle" else policy)
                    record = run_episode(env, chosen, oracle_diagnostics=True)
                    record.update(method=method, policy_seed=seed, group_metadata=group)
                    records.append(record)
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
    expected = len(method_seeds) * (len(bank.for_split("val").groups) + len(bank.for_split("test").groups))
    if len(records) != expected:
        raise RuntimeError("Benchmark episode population incomplete")
    reports = _metrics(records, evaluation.stop_threshold)
    for name, rows in reports.items():
        _save_rows(directory, name, rows)
    summary = dict(state="COMPLETE", schema_version=3, recipe_sha256=json_sha(recipe), benchmark="repeated benchmark",
                   unseen_definition="train-disjoint object instances", episodes=len(records),
                   validation_episodes=len(method_seeds) * len(bank.for_split("val").groups),
                   test_episodes=len(method_seeds) * len(bank.for_split("test").groups),
                   protocol=asdict(evaluation), teacher=asdict(teacher), utility_cost_weight=cfg["utility_cost_weight"],
                   methods=[list(p) for p in method_seeds], oracle_privileged_future_views=True, selection=frozen,
                   recognizer=_read(Path(root) / "recognizer" / "training_summary.json"),
                   bc=dict(train_states=bc_summary["train_states"], val_states=bc_summary["val_states"],
                           train_action_counts=bc_summary["train_action_counts"]),
                   ppo=dict(best_updates=ppo_selection["best_updates"], training_updates=ppo_selection["training_updates"]),
                   **reports,
                   limitations=["Test bank was previously evaluated; this is a repeated benchmark.",
                                "Validation (real normal light plus synthetic shifts) was reused for every selection.",
                                "Synthetic low light and occlusion approximate the real renders; the real shifts exist only for test instances.",
                                "Seed dispersion is sample SD, not a confidence interval.",
                                "Front, coverage, fixed sequence and oracle have one deterministic seed; random and learned methods have three."])
    write_json(directory / "summary.json", summary)
    artifacts = [p.relative_to(directory).as_posix() for p in directory.iterdir() if p.is_file() and p.name not in ("complete.json", "status.json")]
    _complete(directory, recipe, artifacts)
    return summary


STAGE_FUNCTIONS = dict(prepare=stage_prepare, recognizer=stage_recognizer, bank=stage_bank, protocol=stage_protocol,
                       bc=stage_bc, ppo=stage_ppo, benchmark=stage_benchmark)


def run_stages(output_root, cfg, stages=STAGES):
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "config.json", cfg)
    results = {}
    for stage in stages:
        if stage not in STAGE_FUNCTIONS:
            raise ValueError(f"unknown stage: {stage}")
        _status(root, "START_" + stage.upper())
        results[stage] = STAGE_FUNCTIONS[stage](root, cfg)
        _status(root, "DONE_" + stage.upper())
    return results
