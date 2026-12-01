"""Stages of the shift-robust v3/v4, diversity-v3 and methodology-v2 experiments.

Stages: prepare, recognizer, bank, oof_recognizers and strict_bank (methodology v2 only;
skipped unless ``oof_mode: strict``), protocol, BC, PPO, benchmark (validation plus the
development benchmark), and a separate, guarded final stage for the final-test evaluation that only
runs with allow_final_test=True after the benchmark has frozen every selection.

Methodology-v2 options, all off by default so older configs behave exactly as before:
``oof_mode: strict`` trains BC and PPO on a strict out-of-fold training bank
(``policy.strict_oof``); ``unified_oracle: true`` makes the BC teacher the benchmark oracle;
``ppo_variants`` trains named PPO runs that share every ``ppo`` setting except ``init`` and
``allow_stop``.

Methodology-v3 options (also off by default): ``development_source`` (24 new Normal-only objects:
recognizer_val drives recognizer early stopping, calibration fits the temperature, so the
policy_val objects in split ``val`` serve policy selection only); ``normal_only`` (training and
every selection use Normal renders only); ``shared_policy_normalization`` (BC and every PPO variant
standardize embeddings with one statistic from the strict training bank); ``movement_cost_weight``
(teacher, oracle, PPO and utility must all use it); ``bc.training.belief_state`` /
``ppo.belief_state`` (the 531-d policy state, required to agree).

Every stage lives in its own directory under the output root, writes a recipe
first, reuses a completed result only when the recipe matches, and never reads
test labels before ``benchmark/selection_frozen.json`` exists. The real test
renders are evaluated once, in the final stage.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import multiprocessing
from pathlib import Path
import platform
import re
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
from policy.shift_bank import build_final_test_bank, build_shift_bank
from policy.strict_oof import DEFAULT_SEED as STRICT_OOF_SEED, build_strict_bank, strict_folds, train_fold_recognizers
from policy.train_ppo import embedding_normalization
from simulation.methodology_v3 import DEVELOPMENT_SPLITS
from policy.train_bc import VARIANTS, LearnedBCPolicy, train_bc
from policy.train_ppo import LearnedPPOPolicy, train_ppo, validate_config as validate_ppo
from simulation.diversity_v3 import final_test_instance_ids
from vision.dataset import FINAL_TEST_SPLIT, FinalTestAccessError, prepare_dataset
from vision.train import run_training

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("prepare", "recognizer", "bank", "oof_recognizers", "strict_bank", "protocol", "bc", "ppo", "benchmark")
OOF_MODES = ("shared", "strict")
BASELINES = ("front_only", "coverage", "fixed_sequence", "random", "oracle")
CODE_DEPENDENCIES = ("policy/shift_pipeline.py", "policy/shift_bank.py", "policy/offline.py", "policy/train_bc.py",
                     "policy/train_ppo.py", "policy/ppo.py", "policy/behavioral_cloning.py", "policy/feature_bank.py",
                     "policy/oof.py", "simulation/offline_ppo_environment.py", "simulation/camera_views.py",
                     "evaluation/bc_report.py", "evaluation/robustness.py", "evaluation/stop_diagnostics.py",
                     "vision/train.py", "vision/calibration.py", "vision/inference.py", "vision/dataset.py",
                     "simulation/diversity_v3.py", "policy/strict_oof.py", "simulation/methodology_v3.py")
NORMAL = ("iid_normal",)
DEFAULT_LIMITATIONS = ["Test bank was previously evaluated; this is a repeated benchmark.",
                       "Validation (real normal light plus synthetic shifts) was reused for every selection.",
                       "Synthetic low light and occlusion approximate the real renders; the real shifts exist only for test instances.",
                       "Seed dispersion is sample SD, not a confidence interval.",
                       "Front, coverage, fixed sequence and oracle have one deterministic seed; random and learned methods have three."]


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


def _supplement_sources(cfg):
    """v4 configs name one supplement_source; diversity-v3 configs list supplement_sources."""
    if cfg.get("supplement_sources"):
        return list(cfg["supplement_sources"])
    return [cfg["supplement_source"]] if cfg.get("supplement_source") else []


def _supplement_dir(root, cfg):
    """Prepared supplement caches (None when the experiment uses synthetic shifts only)."""
    sources = _supplement_sources(cfg)
    if not sources:
        return None
    if not cfg.get("supplement_sources"):
        return [Path(root) / "supplement_cache"]
    return [Path(root) / f"supplement_cache_{index}" for index in range(len(sources))]


def _final_ids(cfg):
    """Instance IDs of the final test (empty for configs without a diversity manifest)."""
    if not cfg.get("manifest"):
        return frozenset()
    return final_test_instance_ids(_read(cfg["manifest"]))


def _development_ids(cfg):
    """Instance IDs of the recognizer_val and calibration objects (empty without a v3 manifest)."""
    if not cfg.get("manifest"):
        return frozenset()
    return frozenset(i["instance_id"] for i in _read(cfg["manifest"])["instances"] if i["split"] in DEVELOPMENT_SPLITS)


def _train_conditions(cfg):
    return NORMAL if cfg.get("normal_only") else None


def _assert_selection_clean(groups, cfg, context):
    """Methodology v3: no development object and, with normal_only, no shifted train/val group."""
    development = _development_ids(cfg)
    if any(g["instance_id"] in development for g in groups):
        raise ValueError(f"{context}: a recognizer_val/calibration object entered a policy bank")
    if cfg.get("normal_only") and any(g["split"] in ("train", "val") and g["condition"] not in NORMAL for g in groups):
        raise ValueError(f"{context}: low-light or occlusion data entered a training or selection split")


def _check_costs(cfg):
    """With movement_cost_weight, the teacher, oracle, PPO reward and utility must all use it."""
    weight = cfg.get("movement_cost_weight")
    if weight is None:
        return
    used = dict(teacher=_teacher_cost_weight(cfg), oracle=cfg["oracle_cost_weight"], ppo=cfg["ppo"]["cost_weight"],
                utility=cfg["utility_cost_weight"])
    if any(value != weight for value in used.values()):
        raise ValueError(f"movement_cost_weight {weight} differs from {used}")


def _check_state_definition(cfg):
    """BC and PPO must consume the same policy state (525-d or the 531-d belief state)."""
    bc = bool(cfg.get("bc", {}).get("training", {}).get("belief_state", False))
    ppo = bool(cfg.get("ppo", {}).get("belief_state", False))
    if bc != ppo:
        raise ValueError("bc.training.belief_state and ppo.belief_state must agree")
    return bc


def _assert_no_final_test(groups, cfg, context):
    excluded = _final_ids(cfg)
    leaked = [g["instance_id"] for g in groups if g["split"] == FINAL_TEST_SPLIT or g["instance_id"] in excluded]
    if leaked:
        raise FinalTestAccessError(f"{context}: final-test objects present: {sorted(set(leaked))[:3]}")


def _development_dir(root, cfg):
    return Path(root) / "development_cache" if cfg.get("development_source") else None


def stage_prepare(root, cfg):
    """Prepare each train/validation supplement (real shifts, new objects) as its own cache,
    and the methodology-v3 development objects (recognizer_val, calibration) as another."""
    sources = _supplement_sources(cfg)
    if not sources and not cfg.get("development_source"):
        print("PREPARE skipped: no supplement configured", flush=True)
        return dict(state="SKIPPED")
    results = []
    for source, directory in zip(sources, _supplement_dir(root, cfg) or []):
        manifest = prepare_dataset(source, directory, image_size=224, supplement=True)
        results.append(dict(source=str(source), counts=manifest["counts"], fingerprint=manifest["fingerprint"]))
    if cfg.get("development_source"):
        manifest = prepare_dataset(cfg["development_source"], _development_dir(root, cfg), image_size=224, development=True)
        results.append(dict(source=str(cfg["development_source"]), counts=manifest["counts"], fingerprint=manifest["fingerprint"],
                            role="development"))
    return dict(state="COMPLETE", supplements=results)


def stage_recognizer(root, cfg):
    directory = _stage_dir(root, "recognizer")
    config = dict(cfg["recognizer"])
    summary = run_training(cfg["prepared_dir"], directory, config, device=cfg["device"], resume=True,
                           supplement_dir=_supplement_dir(root, cfg), exclude_instance_ids=sorted(_final_ids(cfg)),
                           development_dir=_development_dir(root, cfg), train_conditions=_train_conditions(cfg))
    if summary.get("state") != "COMPLETE":
        raise RuntimeError("Recognizer training did not complete")
    return summary


def stage_bank(root, cfg):
    recognizer = Path(root) / "recognizer"
    return build_shift_bank(cfg["prepared_dir"], recognizer / "best.pt", recognizer / "calibration.json",
                            Path(root) / "bank", device=cfg["device"], low_light_scale=cfg["low_light_scale"],
                            oof_config=cfg["oof"], supplement_dir=_supplement_dir(root, cfg),
                            synthetic=cfg.get("synthetic_shifts", True), exclude_instance_ids=sorted(_final_ids(cfg)),
                            train_val_conditions=_train_conditions(cfg))


def _oof_mode(cfg):
    mode = cfg.get("oof_mode", "shared")
    if mode not in OOF_MODES:
        raise ValueError(f"oof_mode must be one of {OOF_MODES}")
    return mode


def _strict_seed(cfg):
    options = cfg.get("strict_oof") or {}
    if set(options) - {"seed"}:
        raise ValueError("strict_oof accepts only seed; fold recognizers use the recognizer config unchanged")
    return int(options.get("seed", STRICT_OOF_SEED))


def _policy_bank_dir(root, cfg):
    """The bank whose training split trains BC and PPO: strict OOF, or the production bank."""
    return Path(root) / ("strict_bank" if _oof_mode(cfg) == "strict" else "bank")


def stage_oof_recognizers(root, cfg):
    """Strict OOF: one recognizer per outer fold, trained without that fold's held-out instances."""
    if _oof_mode(cfg) != "strict":
        print("OOF_RECOGNIZERS skipped: oof_mode is shared", flush=True)
        return dict(state="SKIPPED")
    directory = _stage_dir(root, "oof_recognizers")
    bank = load_feature_bank(Path(root) / "bank")
    _assert_no_final_test(bank.groups, cfg, "oof_recognizers")
    folds = strict_folds(bank.groups, _strict_seed(cfg))
    supplements = _supplement_dir(root, cfg)
    _assert_selection_clean(bank.groups, cfg, "oof_recognizers")
    recipe = dict(kind="strict_oof_recognizers_v1", bank_fingerprint=bank.fingerprint, folds=folds,
                  recognizer=dict(cfg["recognizer"]), prepared_dir=str(cfg["prepared_dir"]),
                  supplements=[str(d) for d in supplements or []], code_sha256=_code_hashes())
    if _development_dir(root, cfg) is not None:
        recipe["development_dir"] = str(_development_dir(root, cfg))
    if _train_conditions(cfg) is not None:
        recipe["train_conditions"] = list(_train_conditions(cfg))
    names = [f"fold_{f['outer_fold']}_record.json" for f in folds]
    if _claim(directory, recipe):
        return dict(state="COMPLETE", folds=[_read(directory / name) for name in names])
    records = train_fold_recognizers(directory, cfg["prepared_dir"], folds, dict(cfg["recognizer"]), device=cfg["device"],
                                     supplement_dir=supplements, exclude_instance_ids=_final_ids(cfg),
                                     development_dir=_development_dir(root, cfg), train_conditions=_train_conditions(cfg))
    write_json(directory / "folds.json", folds)
    _complete(directory, recipe, ["folds.json"] + names
              + [f"fold_{f['outer_fold']}/{name}" for f in folds for name in ("best.pt", "calibration.json")])
    return dict(state="COMPLETE", folds=records)


def stage_strict_bank(root, cfg):
    """Strict OOF training bank: production bank with every training group from its fold recognizer."""
    if _oof_mode(cfg) != "strict":
        print("STRICT_BANK skipped: oof_mode is shared", flush=True)
        return dict(state="SKIPPED")
    recognizers = Path(root) / "oof_recognizers"
    if not (recognizers / "complete.json").exists():
        raise RuntimeError("Run the oof_recognizers stage before strict_bank")
    folds = _read(recognizers / "folds.json")
    records = [_read(recognizers / f"fold_{f['outer_fold']}_record.json") for f in folds]
    prepared = [cfg["prepared_dir"]] + list(_supplement_dir(root, cfg) or [])
    bank = build_strict_bank(Path(root) / "bank", records, prepared, Path(root) / "strict_bank", device=cfg["device"])
    _assert_no_final_test(bank.groups, cfg, "strict_bank")
    _assert_selection_clean(bank.groups, cfg, "strict_bank")
    return dict(state="COMPLETE", groups=len(bank.groups), fingerprint=bank.fingerprint)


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


def _teacher_cost_weight(cfg):
    """The BC teacher's oracle cost weight; with ``unified_oracle`` it is the benchmark oracle's own."""
    if cfg.get("unified_oracle"):
        if "teacher_cost_weight" in cfg and cfg["teacher_cost_weight"] != cfg["oracle_cost_weight"]:
            raise ValueError("unified_oracle requires teacher_cost_weight to equal oracle_cost_weight (or be omitted)")
        return cfg["oracle_cost_weight"]
    return cfg["teacher_cost_weight"]


def stage_protocol(root, cfg):
    """Select threshold, fusion and minimum views on validation only, before any policy is trained.

    With ``fixed_protocol`` in the config the rule is frozen (no re-selection); validation is
    replayed only to record the non-learned baselines under that rule.
    """
    directory = _stage_dir(root, "protocol")
    bank = load_feature_bank(Path(root) / "bank")
    _assert_no_final_test(bank.groups, cfg, "protocol")
    _assert_selection_clean(bank.groups, cfg, "protocol")
    _check_costs(cfg)
    fixed = cfg.get("fixed_protocol")
    recipe = dict(bank_fingerprint=bank.fingerprint, fusion_candidates=list(cfg.get("fusion_candidates", [])),
                  min_views_candidates=list(cfg.get("min_views_candidates", [])), seeds=list(cfg["seeds"]),
                  oracle_cost_weight=cfg["oracle_cost_weight"], utility_cost_weight=cfg["utility_cost_weight"],
                  max_views=cfg["max_views"], fixed_protocol=fixed,
                  selection=("frozen rule, not re-selected" if fixed else
                             "max mean validation utility of front/coverage/fixed/random baselines"),
                  code_sha256=_code_hashes())
    if cfg.get("unified_oracle"):
        recipe["unified_oracle"] = True
    if _claim(directory, recipe):
        return _read(directory / "selection.json")
    val = bank.for_split("val")
    if fixed:
        threshold = dict(threshold=float(fixed["stop_threshold"]), fixed=True, fallback=False,
                         note="frozen rule from the earlier experiment; not re-selected")
    else:
        threshold = select_stop_threshold(val)
    candidates = []
    fusions = [fixed["fusion"]] if fixed else cfg["fusion_candidates"]
    minimums = [int(fixed["min_views"])] if fixed else cfg["min_views_candidates"]
    for fusion in fusions:
        for min_views in minimums:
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
    order = {(f, m): i for i, (f, m) in enumerate((f, m) for f in fusions for m in minimums)}
    chosen = max(candidates, key=lambda c: (round(c["mean_baseline_utility"], 10), -order[c["fusion"], c["min_views"]]))
    protocol = EpisodeProtocol(threshold["threshold"], cfg["oracle_cost_weight"], cfg["max_views"], chosen["fusion"], chosen["min_views"])
    selection = dict(selection_split="val", validation_groups=len(val.groups),
                     validation_conditions=sorted({g["condition"] for g in val.groups}),
                     stop_threshold=threshold, candidates=candidates, chosen=dict(fusion=chosen["fusion"], min_views=chosen["min_views"]),
                     protocol=asdict(protocol), utility_cost_weight=cfg["utility_cost_weight"],
                     teacher_protocol=asdict(EpisodeProtocol(threshold["threshold"], _teacher_cost_weight(cfg), cfg["max_views"],
                                                             chosen["fusion"], chosen["min_views"])))
    if cfg.get("unified_oracle"):
        if selection["teacher_protocol"] != selection["protocol"]:
            raise RuntimeError("Unified oracle: the BC teacher protocol differs from the benchmark protocol")
        selection["teacher_matches_oracle"] = True
    write_json(directory / "selection.json", selection)
    _complete(directory, recipe, ["selection.json"])
    return selection


def _protocols(root, cfg):
    selection = _read(Path(root) / "protocol" / "selection.json")
    return EpisodeProtocol(**selection["protocol"]), EpisodeProtocol(**selection["teacher_protocol"]), selection


def stage_bc(root, cfg):
    directory = _stage_dir(root, "bc")
    bank = load_feature_bank(_policy_bank_dir(root, cfg))
    evaluation, teacher, _ = _protocols(root, cfg)
    if cfg.get("unified_oracle") and teacher != evaluation:
        raise RuntimeError("Unified oracle: the BC teacher protocol differs from the benchmark protocol")
    _assert_no_final_test(bank.groups, cfg, "bc")
    _assert_selection_clean(bank.groups, cfg, "bc")
    _check_costs(cfg)
    _check_state_definition(cfg)
    normalization = _shared_normalization(root, cfg, bank)
    variants = list(cfg["bc"].get("variants", VARIANTS))
    if not variants or any(v not in VARIANTS for v in variants):
        raise ValueError(f"Unknown BC variants: {variants}")
    recipe = dict(bank_fingerprint=bank.fingerprint, teacher=asdict(teacher), seeds=list(cfg["seeds"]),
                  training=dict(cfg["bc"]["training"]), variants=variants, code_sha256=_code_hashes())
    if normalization is not None:
        recipe["shared_policy_normalization_sha256"] = _normalization_file_sha(root)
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
            data[split] = generate_demonstrations(bank.for_split(split), teacher,
                                                  class_probabilities=_check_state_definition(cfg))
            np.savez(path, **data[split])
        counts = np.bincount(data[split]["actions"], minlength=6).tolist() if len(data[split]["actions"]) else [0] * 6
        print(f"{split}: {len(data[split]['actions'])} decision states, action counts {counts}", flush=True)
    if not len(data["train"]["actions"]) or not len(data["val"]["actions"]):
        raise RuntimeError("Teacher produced no decision states; the protocol stops every scene at once")
    runs = []
    for variant in variants:
        for seed in cfg["seeds"]:
            _status(root, "TRAINING_BC", variant=variant, seed=seed)
            destination = directory / "models" / variant / f"seed_{seed}"
            run = train_bc(data["train"], data["val"], destination, variant=variant, seed=seed,
                           config=dict(cfg["bc"]["training"]), identity=dict(stage="shift_v3_bc", bank_fingerprint=bank.fingerprint),
                           normalization=normalization)
            runs.append(dict(run, variant=variant, seed=seed, checkpoint=str(destination / "best.pt")))
    summary = dict(state="COMPLETE", train_states=int(len(data["train"]["actions"])), val_states=int(len(data["val"]["actions"])),
                   train_action_counts=np.bincount(data["train"]["actions"], minlength=6).tolist(),
                   teacher=asdict(teacher), runs=runs)
    write_json(directory / "summary.json", summary)
    _complete(directory, recipe, ["summary.json", "train_demonstrations.npz", "val_demonstrations.npz"]
              + [str(Path(r["checkpoint"]).relative_to(directory).as_posix()) for r in runs])
    return summary


NORMALIZATION_FILE = Path("normalization") / "policy_normalization.pt"


def _normalization_file_sha(root):
    return file_sha(Path(root) / NORMALIZATION_FILE)


def _shared_normalization(root, cfg, bank):
    """With shared_policy_normalization: one embedding mean/SD for BC and every PPO variant.

    Computed once from every view embedding of the policy bank's training split (the strict
    Normal training features in methodology v3), saved with its hash, and reused verbatim.
    """
    if not cfg.get("shared_policy_normalization"):
        return None
    path = Path(root) / NORMALIZATION_FILE
    mean, std = embedding_normalization(bank.for_split("train"))
    record = dict(embedding_mean=mean, embedding_std=std, source="every view embedding of the policy bank training split",
                  bank_fingerprint=bank.fingerprint, std_floor=1e-4)
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (saved["bank_fingerprint"] != bank.fingerprint or not torch.equal(saved["embedding_mean"], mean)
                or not torch.equal(saved["embedding_std"], std)):
            raise ValueError("Shared policy normalization changed; use a new output root")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(record, path)
    return mean, std


def _load_shared_normalization(root, cfg):
    if not cfg.get("shared_policy_normalization"):
        return None
    saved = torch.load(Path(root) / NORMALIZATION_FILE, map_location="cpu", weights_only=True)
    return saved["embedding_mean"], saved["embedding_std"]


def _map_seeds(function, jobs, parallel):
    """Apply ``function`` to each job, in separate spawned processes when ``parallel``; keep job order."""
    jobs = list(jobs)
    if not parallel or len(jobs) < 2:
        return [function(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=len(jobs), mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(function, jobs))


def _ppo_seed_worker(job):
    """Train one PPO seed. Runs in its own process: the bank is loaded there, not pickled.

    Same banks, seed, protocol, config and identity as the sequential path, so the result is
    the same; train_ppo pins its own CPU thread count and RNG state per seed.
    """
    bank_dir, output_dir, seed, checkpoint, protocol, ppo_cfg, bank_fingerprint, normalization = job
    bank = load_feature_bank(bank_dir)
    if bank.fingerprint != bank_fingerprint:
        raise ValueError("Bank changed between PPO dispatch and training")
    return train_ppo(bank.for_split("train"), bank.for_split("val"), checkpoint, Path(output_dir),
                     seed=seed, protocol=EpisodeProtocol(**protocol), config=ppo_cfg,
                     identity=dict(stage="shift_v3_ppo", bank_fingerprint=bank_fingerprint), normalization=normalization)


def _ppo_variants(cfg):
    """Named PPO runs (method names ``ppo_*``) that share every ``ppo`` setting but init and allow_stop.

    Returns None for configs without ``ppo_variants`` (one run, method ``ppo``, as before).
    """
    variants = cfg.get("ppo_variants")
    if variants is None:
        return None
    if not isinstance(variants, dict) or not variants:
        raise ValueError("ppo_variants must be a nonempty mapping of name to {init, allow_stop}")
    if {"init", "allow_stop"} & set(cfg["ppo"]):
        raise ValueError("With ppo_variants, init and allow_stop belong to the variants, not the shared ppo block")
    result = {}
    for name, spec in variants.items():
        if not isinstance(name, str) or not re.fullmatch(r"ppo_[a-z0-9_]+", name):
            raise ValueError(f"PPO variant names must look like ppo_<name>: {name!r}")
        if not isinstance(spec, dict) or set(spec) != {"init", "allow_stop"}:
            raise ValueError(f"PPO variant {name} must set exactly init and allow_stop; every other setting is shared")
        result[name] = validate_ppo(dict(cfg["ppo"], **spec))
    return result


def _is_ppo(method):
    return method == "ppo" or method.startswith("ppo_")


def _train_ppo_run(root, cfg, directory, ppo_cfg, variant=None):
    """Train the configured seeds of one PPO run into ``directory`` with its own stage receipt."""
    directory.mkdir(parents=True, exist_ok=True)
    bank_dir = _policy_bank_dir(root, cfg)
    bank = load_feature_bank(bank_dir)
    evaluation, _, _ = _protocols(root, cfg)
    if ppo_cfg["init"] == "bc":
        bc_summary = _read(Path(root) / "bc" / "summary.json")
        checkpoints = {r["seed"]: r["checkpoint"] for r in bc_summary["runs"] if r["variant"] == "full"}
        bc_hashes = {str(s): file_sha(checkpoints[s]) for s in cfg["seeds"]}
    else:
        checkpoints, bc_hashes = {s: None for s in cfg["seeds"]}, None      # no BC dependency at all
    parallel = bool(cfg.get("ppo_parallel_seeds", False))
    _check_costs(cfg)
    _check_state_definition(cfg)
    _assert_selection_clean(bank.groups, cfg, "ppo")
    normalization = _load_shared_normalization(root, cfg)
    recipe = dict(bank_fingerprint=bank.fingerprint, protocol=asdict(evaluation), seeds=list(cfg["seeds"]), config=ppo_cfg,
                  bc_checkpoints=bc_hashes, code_sha256=_code_hashes(), parallel_seeds=parallel)
    if variant is not None:
        recipe.update(variant=variant, policy_bank=bank_dir.name)
    if normalization is not None:
        recipe["shared_policy_normalization_sha256"] = _normalization_file_sha(root)
    if _claim(directory, recipe):
        return _read(directory / "selection.json")
    _assert_no_final_test(bank.groups, cfg, "ppo")
    _status(root, "TRAINING_PPO", variant=variant, seeds=list(cfg["seeds"]), parallel=parallel)
    jobs = [(str(bank_dir), str(directory / f"seed_{seed}"), seed, checkpoints[seed], asdict(evaluation), ppo_cfg,
             bank.fingerprint, normalization) for seed in cfg["seeds"]]
    runs = _map_seeds(_ppo_seed_worker, jobs, parallel)
    selection = dict(selection_split="val", cost_weight=ppo_cfg["cost_weight"], training_updates=ppo_cfg["updates"],
                     best_updates=[r["best_update"] for r in runs],
                     validation_metrics={str(s): r["validation_metrics"] for s, r in zip(cfg["seeds"], runs)},
                     checkpoints={str(s): dict(path=str(directory / f"seed_{s}" / "best.pt"), sha256=file_sha(directory / f"seed_{s}" / "best.pt"))
                                  for s in cfg["seeds"]})
    if variant is not None:
        selection.update(variant=variant, init=ppo_cfg["init"], allow_stop=ppo_cfg["allow_stop"])
    write_json(directory / "selection.json", selection)
    _complete(directory, recipe, ["selection.json"] + [f"seed_{s}/best.pt" for s in cfg["seeds"]])
    return selection


def stage_ppo(root, cfg, only=None):
    """Train PPO: the single configured run, or the named ``ppo_variants`` (all, or ``only`` these)."""
    variants = _ppo_variants(cfg)
    if variants is None:
        if only:
            raise ValueError("Selecting a PPO variant needs ppo_variants in the config")
        return _train_ppo_run(root, cfg, _stage_dir(root, "ppo"), validate_ppo(dict(cfg["ppo"])))
    names = list(only) if only else list(variants)
    unknown = [name for name in names if name not in variants]
    if unknown:
        raise ValueError(f"Unknown PPO variants: {unknown}; configured: {list(variants)}")
    return {name: _train_ppo_run(root, cfg, _stage_dir(root, "ppo") / name, variants[name], variant=name) for name in names}


def _ppo_models(root, cfg):
    """(method, seed) -> selected PPO checkpoint, best updates per run, and the shared update count."""
    variants = _ppo_variants(cfg)
    if variants is None:
        selection = _read(Path(root) / "ppo" / "selection.json")
        models = {("ppo", seed): Path(selection["checkpoints"][str(seed)]["path"]) for seed in cfg["seeds"]}
        return models, selection["best_updates"], selection["training_updates"]
    models, best, updates = {}, {}, set()
    for name in variants:
        directory = Path(root) / "ppo" / name
        if not (directory / "complete.json").exists():
            raise RuntimeError(f"PPO variant {name} has not completed; train every variant before the benchmark")
        selection = _read(directory / "selection.json")
        models.update({(name, seed): Path(selection["checkpoints"][str(seed)]["path"]) for seed in cfg["seeds"]})
        best[name], updates = selection["best_updates"], updates | {selection["training_updates"]}
    if len(updates) != 1:
        raise ValueError("PPO variants must share one update budget")
    return models, best, updates.pop()


def _methodology(root, cfg):
    """Methodology-v2 settings bound into the benchmark recipe and freeze (None for older configs)."""
    variants = _ppo_variants(cfg)
    if _oof_mode(cfg) == "shared" and not cfg.get("unified_oracle") and variants is None:
        return None
    extra = {}
    if cfg.get("development_source"):
        extra = dict(normal_only=bool(cfg.get("normal_only")), development_source=str(cfg["development_source"]),
                     movement_cost_weight=cfg.get("movement_cost_weight"), belief_state=_check_state_definition(cfg),
                     shared_policy_normalization_sha256=(_normalization_file_sha(root) if cfg.get("shared_policy_normalization") else None))
    return extra | dict(oof_mode=_oof_mode(cfg), policy_bank_fingerprint=load_feature_bank(_policy_bank_dir(root, cfg)).fingerprint,
                unified_oracle=bool(cfg.get("unified_oracle")),
                ppo_variants=None if variants is None else {name: dict(init=v["init"], allow_stop=v["allow_stop"])
                                                            for name, v in variants.items()})


def stage_benchmark(root, cfg):
    """Freeze every selection, then replay all methods on validation and, once, on the real test renders."""
    directory = _stage_dir(root, "benchmark")
    bank = load_feature_bank(Path(root) / "bank")
    evaluation, teacher, protocol_selection = _protocols(root, cfg)
    bc_summary = _read(Path(root) / "bc" / "summary.json")
    ppo_models, ppo_best_updates, ppo_training_updates = _ppo_models(root, cfg)
    models = {}
    for run in bc_summary["runs"]:
        models[f"bc_{run['variant']}", run["seed"]] = Path(run["checkpoint"])
    models.update(ppo_models)
    method_seeds = [(m, 0) for m in ("front_only", "coverage", "fixed_sequence", "oracle")]
    method_seeds += [("random", s) for s in cfg["seeds"]]
    trained = [v for v in VARIANTS if any(r["variant"] == v for r in bc_summary["runs"])]
    method_seeds += [(f"bc_{v}", s) for v in trained for s in cfg["seeds"]] + list(ppo_models)
    recipe = dict(bank_fingerprint=bank.fingerprint, protocol=asdict(evaluation), utility_cost_weight=cfg["utility_cost_weight"],
                  methods=[list(p) for p in method_seeds], models={f"{m}:{s}": file_sha(p) for (m, s), p in models.items()},
                  ppo_best_updates=ppo_best_updates, ppo_training_updates=ppo_training_updates,
                  runtime=dict(python=sys.version, torch=str(torch.__version__), numpy=np.__version__, platform=platform.platform()),
                  code_sha256=_code_hashes())
    methodology = _methodology(root, cfg)
    if methodology is not None:
        recipe["methodology"] = methodology
    if _claim(directory, recipe):
        return _read(directory / "summary.json")
    _assert_no_final_test(bank.groups, cfg, "benchmark")
    recognizer_dir = Path(root) / "recognizer"
    frozen = dict(selection_split="val", no_test_selection=True, recipe_sha256=json_sha(recipe), protocol=asdict(evaluation),
                  recognizer=dict(checkpoint_sha256=file_sha(recognizer_dir / "best.pt"),
                                  calibration_sha256=file_sha(recognizer_dir / "calibration.json")),
                  final_test_evaluated=False, final_test_instances=len(_final_ids(cfg)),
                  teacher=asdict(teacher), protocol_selection=protocol_selection["chosen"],
                  stop_threshold=protocol_selection["stop_threshold"]["threshold"],
                  models={f"{m}:{s}": dict(path=str(p), sha256=file_sha(p)) for (m, s), p in models.items()},
                  ppo_best_updates=ppo_best_updates, oracle_privileged_future_views=True)
    if methodology is not None:
        frozen["methodology"] = methodology
    freeze = directory / "selection_frozen.json"
    if freeze.exists():
        if _read(freeze) != frozen:
            raise ValueError("Frozen benchmark selection changed")
    else:
        if (directory / "episodes.jsonl").exists():
            raise ValueError("Episodes exist before the selection freeze")
        write_json(freeze, frozen)
    policies = {key: (LearnedPPOPolicy(path) if _is_ppo(key[0]) else LearnedBCPolicy(path)) for key, path in models.items()}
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
                   ppo=dict(best_updates=ppo_best_updates, training_updates=ppo_training_updates),
                   **reports, limitations=list(cfg.get("limitations", DEFAULT_LIMITATIONS)))
    write_json(directory / "summary.json", summary)
    artifacts = [p.relative_to(directory).as_posix() for p in directory.iterdir() if p.is_file() and p.name not in ("complete.json", "status.json")]
    _complete(directory, recipe, artifacts)
    return summary


def verify_freeze(root):
    """Re-hash every frozen artifact; return the freeze record and its SHA-256, or raise."""
    root = Path(root)
    benchmark = root / "benchmark"
    receipt, freeze_path = benchmark / "complete.json", benchmark / "selection_frozen.json"
    if not receipt.exists() or not freeze_path.exists():
        raise FinalTestAccessError("The development benchmark must complete (and freeze every selection) before the final test")
    record = _read(receipt)
    for name, digest in record["artifacts_sha256"].items():
        if file_sha(benchmark / name) != digest:
            raise FinalTestAccessError(f"Benchmark artifact changed after the freeze: {name}")
    frozen = _read(freeze_path)
    for key, item in frozen["models"].items():
        if file_sha(item["path"]) != item["sha256"]:
            raise FinalTestAccessError(f"Frozen policy checkpoint changed: {key}")
    recognizer = root / "recognizer"
    if (file_sha(recognizer / "best.pt") != frozen["recognizer"]["checkpoint_sha256"]
            or file_sha(recognizer / "calibration.json") != frozen["recognizer"]["calibration_sha256"]):
        raise FinalTestAccessError("Frozen recognizer or calibration changed")
    selection = _read(root / "protocol" / "selection.json")
    if selection["protocol"] != frozen["protocol"]:
        raise FinalTestAccessError("Frozen protocol changed")
    return frozen, file_sha(freeze_path)


def stage_final(root, cfg, *, allow_final_test=False):
    """Final-test evaluation, once per output root, with everything frozen by the benchmark stage."""
    if not allow_final_test:
        raise FinalTestAccessError("The final test runs only with --allow-final-test")
    if not cfg.get("final_test_source"):
        raise ValueError("No final_test_source configured")
    frozen, freeze_sha = verify_freeze(root)
    directory = _stage_dir(root, "final_test")
    evaluation = EpisodeProtocol(**frozen["protocol"])
    recognizer = Path(root) / "recognizer"
    method_seeds = [tuple(m) for m in _read(Path(root) / "benchmark" / "summary.json")["methods"]]
    recipe = dict(freeze_sha256=freeze_sha, final_test_source=str(cfg["final_test_source"]), protocol=frozen["protocol"],
                  methods=[list(m) for m in method_seeds], code_sha256=_code_hashes())
    if _claim(directory, recipe):
        return _read(directory / "summary.json")
    _status(root, "FINAL_TEST_PREPARE")
    prepare_dataset(cfg["final_test_source"], Path(root) / "final_test_cache", image_size=224,
                    final_test=True, allow_final_test=True)
    bank = build_final_test_bank(Path(root) / "final_test_cache", recognizer / "best.pt", recognizer / "calibration.json",
                                 Path(root) / "final_test_bank", allow_final_test=True, device=cfg["device"],
                                 frozen_receipt_sha256=freeze_sha)
    final = bank.for_split(FINAL_TEST_SPLIT, allow_final_test=True)
    expected_ids = _final_ids(cfg)
    if expected_ids and {g["instance_id"] for g in final.groups} != set(expected_ids):
        raise ValueError("Final-test renders do not match the manifest's final-test objects")
    models = {tuple(key.rsplit(":", 1)): item["path"] for key, item in frozen["models"].items()}
    policies = {(m, int(s)): (LearnedPPOPolicy(p) if _is_ppo(m) else LearnedBCPolicy(p)) for (m, s), p in models.items()}
    policies.update({("front_only", 0): AlwaysStopPolicy(), ("coverage", 0): CoveragePolicy(),
                     ("fixed_sequence", 0): FixedSequencePolicy()})
    records = []
    with (directory / "episodes.jsonl").open("w", encoding="utf-8") as stream:
        for method, seed in method_seeds:
            _status(root, "FINAL_TEST", method=method, seed=seed, episodes=len(records))
            for index, group in enumerate(final.groups):
                env = OfflineEpisode(final, index, evaluation)
                chosen = (RandomPolicy(random_scene_seed(seed, group)) if method == "random"
                          else OraclePolicy(env) if method == "oracle" else policies[method, seed])
                record = run_episode(env, chosen, oracle_diagnostics=True)
                record.update(method=method, policy_seed=seed, group_metadata=group)
                records.append(record)
                stream.write(json.dumps(record, allow_nan=False) + "\n")
    if len(records) != len(method_seeds) * len(final.groups):
        raise RuntimeError("Final-test episode population incomplete")
    reports = _metrics(records, evaluation.stop_threshold, paired_splits=(FINAL_TEST_SPLIT,))
    for name, rows in reports.items():
        _save_rows(directory, name, rows)
    summary = dict(state="COMPLETE", recipe_sha256=json_sha(recipe), benchmark="final-test evaluation",
                   freeze_sha256=freeze_sha, episodes=len(records), final_test_groups=len(final.groups),
                   final_test_objects=len({g["instance_id"] for g in final.groups}),
                   protocol=frozen["protocol"], methods=[list(m) for m in method_seeds],
                   utility_cost_weight=cfg["utility_cost_weight"], oracle_privileged_future_views=True, **reports)
    write_json(directory / "summary.json", summary)
    artifacts = [p.relative_to(directory).as_posix() for p in directory.iterdir() if p.is_file() and p.name not in ("complete.json", "status.json")]
    _complete(directory, recipe, artifacts)
    return summary


STAGE_FUNCTIONS = dict(prepare=stage_prepare, recognizer=stage_recognizer, bank=stage_bank,
                       oof_recognizers=stage_oof_recognizers, strict_bank=stage_strict_bank, protocol=stage_protocol,
                       bc=stage_bc, ppo=stage_ppo, benchmark=stage_benchmark)


def run_stages(output_root, cfg, stages=STAGES, *, allow_final_test=False, ppo_variants=None):
    """Run the requested stages. 'final' is never part of the default stages and needs the flag.

    ``ppo_variants`` restricts the ppo stage to those named variants (default: all configured).
    """
    if ppo_variants and "ppo" not in stages:
        raise ValueError("PPO variants can only be selected for the ppo stage")
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "config.json", cfg)
    results = {}
    for stage in stages:
        if stage != "final" and stage not in STAGE_FUNCTIONS:
            raise ValueError(f"unknown stage: {stage}")
        _status(root, "START_" + stage.upper())
        if stage == "final":
            results[stage] = stage_final(root, cfg, allow_final_test=allow_final_test)
        elif stage == "ppo":
            results[stage] = stage_ppo(root, cfg, only=ppo_variants)
        else:
            results[stage] = STAGE_FUNCTIONS[stage](root, cfg)
        _status(root, "DONE_" + stage.upper())
    return results
