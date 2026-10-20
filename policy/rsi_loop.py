"""Three frozen BC development rounds, with checked artifacts and OS ownership.

This controller selects an experimental incumbent; it never deploys a model.
Validation is reused for development and is not untouched-test evidence.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import errno
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path, PureWindowsPath
import statistics
import sys
import traceback

SEEDS = (11, 23, 37)
CLASSES = ("mug", "bottle", "can", "bowl", "camera", "laptop")
ACTIONS = ("LEFT", "RIGHT", "TOP", "BACK", "CLOSER", "STOP")
METRICS = ("accuracy", "macro_f1", "mean_views", "mean_cost_normalized", "wrong_policy_stop_count", "episodes")
BASE_CONFIG = dict(objective="entropy", cost_weight=.05, sampling="archive", min_stop_views=1)
TOL = 1e-10
RULES = dict(maximum_rounds=3, maximum_fits=15, stop_after_no_improvement_rounds=2,
             seeds=list(SEEDS), episodes_per_seed=120, train_states=6668, val_states=787,
             optimizer_updates_per_seed=27, minimum_accuracy_gain=.01,
             minimum_improving_seeds=2, maximum_single_seed_accuracy_loss=1 / 120,
             minimum_macro_f1_gain=0., maximum_class_accuracy_loss=.05,
             maximum_views_increase=.25, maximum_normalized_cost_increase=.5,
             numeric_tolerance=TOL, tie_break=["accuracy_desc", "views_asc", "cost_asc", "candidate_id_asc"],
             baseline=BASE_CONFIG,
             round_changes={"1": [{"objective": "entropy", "cost_weight": 0.},
                                   {"objective": "true_probability", "cost_weight": .05}],
                            "2": [{"min_stop_views": 2}], "3": [{"sampling": "instance_balanced"}]},
             test_evaluated=False, deploy=False,
             round3_interpretation="Joint sampling and fitted embedding normalization change")


def _json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _safe_relative(root, name):
    if (not isinstance(name, str) or not name or PureWindowsPath(name).drive
            or PureWindowsPath(name).root or ".." in PureWindowsPath(name).parts):
        raise ValueError(f"Unsafe receipt path: {name!r}")
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Receipt path escapes its directory: {name}")
    return path


def _verify_hashes(root, hashes):
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("Missing artifact hashes")
    for name, checksum in hashes.items():
        path = _safe_relative(root, name)
        if not path.is_file() or _file_sha(path) != checksum:
            raise ValueError(f"Artifact checksum mismatch: {name}")


def _source_hashes():
    root = Path(__file__).resolve().parents[1]
    names = ("policy/rsi_loop.py", "policy/rsi_experiments.py", "policy/train_bc.py",
             "policy/behavioral_cloning.py", "policy/offline.py", "policy/actions.py",
             "policy/inference.py", "policy/feature_bank.py", "policy/pipeline.py",
             "vision/uncertainty.py", "evaluation/oracle_diagnostics.py", "evaluation/bc_report.py")
    return {name: _file_sha(root / name) for name in names}


def _runtime_versions():
    return dict(torch_version=importlib.metadata.version("torch"), numpy_version=importlib.metadata.version("numpy"),
                python_version=sys.version)


def _input_hashes(root):
    names = ["oof_bank/feature_bank_manifest.json", "oof_bank/groups.json",
             "experiment/protocol.json", "experiment/selection_frozen.json", "experiment/complete.json"]
    manifest = _read(root / names[0])
    for item in manifest.get("files", {}).values():
        path = _safe_relative(root / "oof_bank", item["path"])
        if _file_sha(path) != item["sha256"]:
            raise ValueError("Source feature bank checksum mismatch")
        names.append(path.relative_to(root).as_posix())
    receipt = _read(root / "experiment/complete.json")
    for name in ("train_demonstrations.npz", "val_demonstrations.npz", "pipeline_recipe.json"):
        path = root / "experiment" / name
        if path.exists():
            checksum = receipt.get("artifacts_sha256", {}).get(name)
            if _file_sha(path) != checksum:
                raise ValueError(f"Source experiment checksum mismatch: {name}")
            names.append("experiment/" + name)
    return {name: _file_sha(_safe_relative(root, name)) for name in sorted(set(names))}


def _config(value):
    if (not isinstance(value, dict) or set(value) != set(BASE_CONFIG)
            or value["objective"] not in ("entropy", "true_probability")
            or isinstance(value["cost_weight"], bool) or value["cost_weight"] not in (0, .05)
            or value["sampling"] not in ("archive", "instance_balanced")
            or type(value["min_stop_views"]) is not int or value["min_stop_views"] not in (1, 2)):
        raise ValueError("Invalid registered candidate configuration")


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Metrics must be finite numbers")
    return float(value)


def _close(actual, expected, name):
    if not math.isclose(_number(actual), _number(expected), abs_tol=TOL, rel_tol=TOL):
        raise ValueError(f"Inconsistent metric: {name}")


def _validate_summary(value):
    if (type(value.get("schema_version")) is not int or value.get("schema_version") != 1 or value.get("state") != "COMPLETE"
            or value.get("seeds") != list(SEEDS) or value.get("train_states") != 6668
            or value.get("val_states") != 787 or value.get("test_evaluated") is not False
            or any(value.get("checks", {}).get(k) is not True for k in ("named_actions", "max4", "stop_no_image", "no_test"))):
        raise ValueError("Invalid candidate schema, population, or protocol checks")
    _config(value["config"])
    rows = value.get("per_seed", [])
    if len(rows) != 3 or any(type(r.get("seed")) is not int for r in rows) or [r.get("seed") for r in rows] != list(SEEDS):
        raise ValueError("Candidate must contain exactly the three ordered seeds")
    instances = set(rows[0].get("per_instance", {}))
    if len(instances) != 12:
        raise ValueError("Expected twelve validation instances")
    for row in rows:
        if row.get("episodes") != 120 or row.get("optimizer_updates") != 27:
            raise ValueError("Episode population or optimizer budget differs")
        if set(row.get("per_class", {})) != set(CLASSES) or set(row.get("per_instance", {})) != instances:
            raise ValueError("Inconsistent class or instance keys")
        for name in METRICS:
            if _number(row[name]) < 0:
                raise ValueError("Negative metric")
        if (not 0 <= row["accuracy"] <= 1 or not 0 <= row["macro_f1"] <= 1
                or not 1 <= row["mean_views"] <= 4 or not 0 <= row["wrong_policy_stop_count"] <= 120):
            raise ValueError("Metric outside its valid range")
        for mapping in (row["per_class"], row["per_instance"]):
            if any(not 0 <= _number(v) <= 1 for v in mapping.values()):
                raise ValueError("Accuracy outside [0,1]")
    for metric in METRICS:
        numbers = [r[metric] for r in rows]
        _close(value["aggregate"][metric + "_mean"], statistics.mean(numbers), metric)
        if metric + "_sample_sd" in value["aggregate"]:
            _close(value["aggregate"][metric + "_sample_sd"], statistics.stdev(numbers), metric + " SD")
    for name in ("checkpoint_paths", "episode_paths"):
        if set(value.get(name, {})) != {str(s) for s in SEEDS}:
            raise ValueError("Missing seed artifact paths")
    return value


def compare_summaries(incumbent, candidate):
    """Return all fixed retention gates and paired differences (candidate minus old)."""
    old, new = _validate_summary(incumbent), _validate_summary(candidate)
    if set(old["per_seed"][0]["per_instance"]) != set(new["per_seed"][0]["per_instance"]):
        raise ValueError("Candidates use different validation instances")
    paired = [dict(seed=a["seed"], **{k: b[k] - a[k] for k in METRICS})
              for a, b in zip(old["per_seed"], new["per_seed"])]
    deltas = {k: statistics.mean(r[k] for r in paired) for k in METRICS}
    class_deltas = {c: statistics.mean(b["per_class"][c] - a["per_class"][c]
                                     for a, b in zip(old["per_seed"], new["per_seed"])) for c in CLASSES}
    instance_deltas = {i: statistics.mean(b["per_instance"][i] - a["per_instance"][i]
                                        for a, b in zip(old["per_seed"], new["per_seed"]))
                       for i in sorted(old["per_seed"][0]["per_instance"])}
    gates = [(deltas["accuracy"] + TOL >= .01, "mean accuracy gain below 1 percentage point"),
             (sum(r["accuracy"] > TOL for r in paired) >= 2, "fewer than two seeds improve accuracy"),
             (min(r["accuracy"] for r in paired) + TOL >= -1 / 120, "a seed loses more than one of 120 scenes"),
             (deltas["macro_f1"] + TOL >= 0, "mean macro F1 decreases"),
             (min(class_deltas.values()) + TOL >= -.05, "a class loses more than 5 percentage points"),
             (deltas["mean_views"] <= .25 + TOL, "mean observations increase by more than 0.25"),
             (deltas["mean_cost_normalized"] <= .5 + TOL, "mean normalized cost increases by more than 0.5")]
    reasons = [reason for passed, reason in gates if not passed]
    return dict(retain=not reasons, reasons=reasons, deltas=deltas, paired_seed_deltas=paired,
                per_class_deltas=class_deltas, per_instance_deltas=instance_deltas)


class LoopLock:
    """A persistent lock file; kernel ownership vanishes when the process exits."""

    def __init__(self, output_dir):
        self.path = Path(output_dir) / "loop.lock"
        self.stream = None

    def acquire(self):
        if self.stream is not None:
            raise RuntimeError("Lock already acquired")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.resolve().is_relative_to(self.path.parent.resolve()):
            raise ValueError("Lock file escapes output directory")
        stream = self.path.open("a+b")
        if self.path.stat().st_size == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            stream.close()
            if error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                return False
            raise
        self.stream = stream
        return True

    def release(self):
        if self.stream is None:
            return
        try:
            self.stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        finally:
            self.stream.close()
            self.stream = None


def _run_experiment(v2_root, candidate_dir, config):
    from policy.rsi_experiments import run_experiment
    return run_experiment(v2_root, candidate_dir, config)


def _groups(root):
    groups = [g for g in _read(root / "oof_bank/groups.json") if g["split"] == "val"]
    counts = Counter(g["instance_id"] for g in groups)
    if (len(groups) != 120 or len({g["group_id"] for g in groups}) != 120
            or len(counts) != 12 or set(counts.values()) != {10}
            or Counter(g["class_name"] for g in groups) != Counter({c: 20 for c in CLASSES})
            or any(g["condition"] != "iid_normal" or CLASSES[g["class_index"]] != g["class_name"] for g in groups)):
        raise ValueError("Frozen validation scene population differs")
    return {g["group_id"]: g for g in groups}


def _episode_metrics(records, expected, seed, threshold):
    if len(records) != 120 or {r["group_id"] for r in records} != set(expected):
        raise ValueError("Validation episode identities differ or are duplicated")
    confusion = [[0] * 6 for _ in range(6)]
    for row in records:
        group = expected[row["group_id"]]
        keys = ("group_id", "instance_id", "class_index", "class_name", "split", "condition", "start_index", "seed")
        if any(row.get(k) != group[k] for k in keys) or row.get("policy_seed") != seed or row.get("method") != "full":
            raise ValueError("Validation scene truth or seed changed")
        trace = row["trace"]
        views = [t["view_id"] for t in trace]
        if (not 1 <= len(trace) == row["num_views"] <= 4 or views[0] != "FRONT"
                or len(set(views)) != len(views) or not set(views) <= {"FRONT", *ACTIONS[:-1]}):
            raise ValueError("Invalid observation history or four-view budget")
        for index, step in enumerate(trace):
            action = step["action"]
            if action is not None and action not in ACTIONS:
                raise ValueError("Unknown named action")
            if index < len(trace) - 1:
                if action != views[index + 1] or action in views[:index + 1] or step["uncertainty"] <= threshold:
                    raise ValueError("Illegal movement or automatic confidence gate bypass")
            elif action not in (None, "STOP"):
                raise ValueError("Final action acquires an unrecorded image")
            if action in (None, "STOP"):
                _close(step["movement_cost_m"], 0, "STOP/no-action cost")
                _close(step["movement_cost_normalized"], 0, "STOP/no-action cost")
            probabilities = step["probabilities"]
            if len(probabilities) != 6 or any(_number(p) < 0 or p > 1 for p in probabilities):
                raise ValueError("Invalid class probabilities")
            if not math.isclose(sum(probabilities), 1., abs_tol=1e-6):
                raise ValueError("Unnormalized class probabilities")
            if step["prediction"] != max(range(6), key=probabilities.__getitem__):
                raise ValueError("Trace prediction disagrees with probabilities")
        reason = "budget_exhausted" if len(trace) == 4 else (
            "confidence_threshold" if trace[-1]["uncertainty"] <= threshold else "policy_stop")
        if row["termination_reason"] != reason or (reason == "policy_stop") != (trace[-1]["action"] == "STOP"):
            raise ValueError("Incorrect termination gate precedence")
        if row["prediction"] != trace[-1]["prediction"]:
            raise ValueError("Final prediction differs from trace")
        _close(row["total_cost_normalized"], sum(t["movement_cost_normalized"] for t in trace), "episode cost")
        _close(row["total_cost_m"], sum(t["movement_cost_m"] for t in trace), "episode metric cost")
        confusion[row["class_index"]][row["prediction"]] += 1
    correct = lambda r: r["prediction"] == r["class_index"]
    f1 = [2 * confusion[k][k] / (sum(confusion[k]) + sum(r[k] for r in confusion)) for k in range(6)]
    return dict(accuracy=statistics.mean(correct(r) for r in records), macro_f1=statistics.mean(f1),
                mean_views=statistics.mean(r["num_views"] for r in records),
                mean_cost_normalized=statistics.mean(r["total_cost_normalized"] for r in records), episodes=len(records),
                wrong_policy_stop_count=sum(not correct(r) and r["termination_reason"] == "policy_stop" for r in records),
                per_class={c: statistics.mean(correct(r) for r in records if r["class_name"] == c) for c in CLASSES},
                per_instance={i: statistics.mean(correct(r) for r in records if r["instance_id"] == i)
                              for i in sorted({r["instance_id"] for r in records})})


def _load_candidate(directory, config, recipe, groups, threshold):
    receipt, worker_recipe = _read(directory / "complete.json"), _read(directory / "run_recipe.json")
    if receipt.get("schema_version") != 1 or receipt.get("recipe_sha256") != _json_sha(worker_recipe):
        raise ValueError("Candidate completion recipe mismatch")
    hashes = receipt.get("artifacts_sha256", {})
    _verify_hashes(directory, hashes)
    files = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file() and p.name != "complete.json"}
    if set(hashes) != files or not {"run_recipe.json", "summary.json"} <= set(hashes):
        raise ValueError("Candidate receipt does not cover every artifact")
    if worker_recipe.get("config") != config:
        raise ValueError("Candidate recipe configuration differs")
    if any(worker_recipe.get(k) != recipe["runtime"][k] for k in ("torch_version", "numpy_version")):
        raise ValueError("Candidate runtime differs from the frozen loop")
    expected_code = {name: checksum for name, checksum in recipe["code_sha256"].items() if name != "policy/rsi_loop.py"}
    if worker_recipe.get("code_sha256") != expected_code:
        raise ValueError("Candidate code differs from the frozen loop or its binding is missing")
    source_names = ("experiment/train_demonstrations.npz", "experiment/val_demonstrations.npz",
                    "experiment/protocol.json", "experiment/pipeline_recipe.json",
                    "experiment/complete.json", "oof_bank/feature_bank_manifest.json")
    expected_input = {name: recipe["input_sha256"][name] for name in source_names}
    if worker_recipe.get("source_sha256") != expected_input or worker_recipe.get("source_root") != recipe["source_root"]:
        raise ValueError("Candidate source differs from the frozen loop or its binding is missing")
    budget = dict(epochs=1, train_states=6668, val_states=787, batch_size=256, optimizer_updates_per_seed=27)
    if (worker_recipe.get("schema_version") != 1 or worker_recipe.get("seeds") != list(SEEDS)
            or worker_recipe.get("registered_budget") != budget):
        raise ValueError("Candidate recipe training budget differs")
    summary = _validate_summary(_read(directory / "summary.json"))
    if summary["config"] != config:
        raise ValueError("Candidate summary configuration differs")
    for row in summary["per_seed"]:
        normalization = row.get("normalization_sha256", {})
        if set(normalization) != {"mean", "std"} or any(
                not isinstance(v, str) or len(v) != 64 or any(c not in "0123456789abcdef" for c in v)
                for v in normalization.values()):
            raise ValueError("Missing training normalization hashes")
        if config["sampling"] == "archive" and row.get("normalization_changed") is not False:
            raise ValueError("Archive training changed normalization")
        seed = str(row["seed"])
        for field in ("checkpoint_paths", "episode_paths"):
            path = Path(summary[field][seed])
            if not path.is_absolute() or not path.resolve().is_relative_to(directory.resolve()):
                raise ValueError("Candidate artifact path escapes its directory")
            if path.resolve().relative_to(directory.resolve()).as_posix() not in hashes:
                raise ValueError("Unreceipted seed artifact")
        records = [json.loads(line) for line in Path(summary["episode_paths"][seed]).read_text(encoding="utf-8").splitlines() if line]
        actual = _episode_metrics(records, groups, row["seed"], threshold)
        for metric in METRICS:
            _close(row[metric], actual[metric], metric)
        for field in ("per_class", "per_instance"):
            if set(row[field]) != set(actual[field]):
                raise ValueError("Candidate summary population differs from episodes")
            for key in actual[field]:
                _close(row[field][key], actual[field][key], key)
    return summary


def _candidate_configs(round_number, incumbent):
    names = {1: ("round1_cost0", "round1_true_probability"), 2: ("round2_min_stop_views2",), 3: ("round3_instance_balanced",)}
    return [(name, incumbent | changes) for name, changes in zip(names[round_number], RULES["round_changes"][str(round_number)])]


def _reference(candidate_id, config, output):
    return dict(candidate_id=candidate_id, config=config, summary_path=str(output / "candidates" / candidate_id / "summary.json"))


def _report(output, state):
    lines = ["# BC RSI 实验进度", "", f"状态：{state['stage']}；完成轮次：{state['completed_rounds']}。",
             "", "入选模型仅作为下一轮的实验起点，不部署或覆盖原模型。验证集被反复用于开发选择，不能当作未触碰测试集证据。",
             "实例均衡候选同时改变采样与训练标准化；本循环只做每种子 27 次更新的短预算筛查。", ""]
    if state.get("incumbent"):
        lines += [f"当前实验起点：`{state['incumbent']['candidate_id']}`。", ""]
    for number in state["completed_rounds"]:
        ledger = _read(output / "rounds" / f"round_{number}.json")
        lines += [f"## 第 {number} 轮", "", "| 候选 | 准确率变化（百分点） | 观察数变化 | 归一化成本变化 | 保留标准 |",
                  "|---|---:|---:|---:|---|"]
        for item in ledger["candidates"]:
            d = item["comparison"]["deltas"]
            result = "通过" if item["comparison"]["retain"] else "; ".join(item["comparison"]["reasons"])
            lines.append(f"| {item['candidate_id']} | {100*d['accuracy']:.3f} | {d['mean_views']:.3f} | {d['mean_cost_normalized']:.3f} | {result} |")
        lines += ["", f"本轮选中：`{ledger['selected_candidate']}`。", ""]
    if state.get("error"):
        lines += ["## 停止原因", "", state["error"]["message"]]
    temporary = output / "report.md.tmp"
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(temporary, output / "report.md")


def run_next_round(v2_root, output_dir):
    """Advance at most one registered round; first call also fits the baseline."""
    root, output = Path(v2_root).resolve(), Path(output_dir).resolve()
    if root == output or root.is_relative_to(output) or output.is_relative_to(root):
        raise ValueError("Input and output must be separate, non-overlapping directories")
    lock = LoopLock(output)
    if not lock.acquire():
        return dict(stage="BUSY", stop_reason="another_process_owns_lock")
    # Inspect only after gaining ownership: another owner may be creating its
    # initial recipe. Unknown user data is rejected without adopting the folder.
    if not (output / "loop_recipe.json").exists():
        unknown = {p.name for p in output.iterdir()} - {"loop.lock", "PAUSE"}
        if unknown:
            lock.release()
            raise ValueError(f"Unknown output artifacts: {sorted(unknown)}")
    state = dict(schema_version=1, stage="READY", next_round=1, completed_rounds=[], incumbent=None,
                 no_improvement_rounds=0, stop_reason=None, experimental_only=True)
    try:
        if (output / "loop_state.json").exists():
            state = _read(output / "loop_state.json")
        if (state.get("schema_version") != 1 or state.get("stage") not in
                ("READY", "RUNNING", "PAUSED", "COMPLETE", "FAILED") or state.get("experimental_only") is not True):
            raise ValueError("Invalid loop state schema")
        if state["stage"] == "FAILED":
            return state
        allowed = {"loop.lock", "PAUSE", "loop_recipe.json", "loop_state.json", "active_run.json",
                   "candidates", "rounds", "report.md", "automation.json", "loop_state.json.tmp", "report.md.tmp",
                   "active_run.json.tmp"}
        if {p.name for p in output.iterdir()} - allowed:
            raise ValueError("Unknown artifacts in frozen loop output")
        if any(not p.resolve().is_relative_to(output) for p in output.rglob("*")):
            raise ValueError("Output contains a path escaping its directory")
        recipe = dict(schema_version=1, source_root=str(root), output_root=str(output), rules=RULES,
                      code_sha256=_source_hashes(), input_sha256=_input_hashes(root), runtime=_runtime_versions())
        recipe_path = output / "loop_recipe.json"
        if recipe_path.exists():
            if _read(recipe_path) != recipe:
                raise ValueError("Frozen loop recipe changed; preserve this directory and choose a new output directory")
        else:
            _write(recipe_path, recipe)
        _write(output / "active_run.json", dict(pid=os.getpid(), started_at=datetime.now(timezone.utc).isoformat()))
        groups = _groups(root)
        threshold = _read(root / "experiment/protocol.json")["stop_threshold"]
        summaries = {}

        def obtain(candidate_id, config, *, allow_run=True):
            directory = output / "candidates" / candidate_id
            if (directory / "complete.json").exists():
                # Validate before asking the worker to reconstruct its complete
                # expected recipe. Its completed path returns without fitting.
                _load_candidate(directory, config, recipe, groups, threshold)
                _run_experiment(root, directory, dict(config))
            else:
                if not allow_run:
                    raise ValueError(f"Missing completed candidate: {candidate_id}")
                _run_experiment(root, directory, dict(config))
            summaries[candidate_id] = _load_candidate(directory, config, recipe, groups, threshold)
            return summaries[candidate_id]

        # Reconstruct prior decisions from verified artifacts instead of trusting mutable state.
        incumbent = None
        no_improvement = 0
        completed = state["completed_rounds"]
        if completed not in ([], [1], [1, 2], [1, 2, 3]):
            raise ValueError("Invalid completed-round history")
        if completed or state.get("incumbent"):
            obtain("baseline", BASE_CONFIG, allow_run=False)
            incumbent = _reference("baseline", BASE_CONFIG.copy(), output)
        for number in completed:
            old = _read(output / "rounds" / f"round_{number}.json")
            ledger, chosen = evaluate_round(number, incumbent, obtain, summaries, output, allow_run=False)
            if old != ledger:
                raise ValueError("Saved round ledger disagrees with verified candidate evidence")
            no_improvement = 0 if chosen["candidate_id"] != incumbent["candidate_id"] else no_improvement + 1
            incumbent = chosen
        if completed and (state["incumbent"] != incumbent or state["no_improvement_rounds"] != no_improvement):
            raise ValueError("Saved loop state disagrees with verified round history")
        if state["stage"] == "COMPLETE":
            if len(completed) != 3 and no_improvement < 2:
                raise ValueError("Premature COMPLETE state")
            return state
        if (output / "PAUSE").exists():
            state.update(stage="PAUSED", stop_reason="pause_file")
            _write(output / "loop_state.json", state)
            _report(output, state)
            return state
        number = len(completed) + 1
        if number > 3 or no_improvement >= 2:
            raise ValueError("Loop state attempts work beyond its registered bound")
        state.update(stage="RUNNING", stop_reason=None, next_round=number)
        _write(output / "loop_state.json", state)
        if incumbent is None:
            obtain("baseline", BASE_CONFIG)
            incumbent = _reference("baseline", BASE_CONFIG.copy(), output)
            state["incumbent"] = incumbent
            _write(output / "loop_state.json", state)
        ledger, chosen = evaluate_round(number, incumbent, obtain, summaries, output)
        ledger_path = output / "rounds" / f"round_{number}.json"
        if ledger_path.exists() and _read(ledger_path) != ledger:
            raise ValueError("Existing round evidence differs; refusing to overwrite")
        _write(ledger_path, ledger)
        no_improvement = 0 if chosen["candidate_id"] != incumbent["candidate_id"] else no_improvement + 1
        done = number == 3 or no_improvement >= 2
        state.update(stage="COMPLETE" if done else "READY", next_round=number + 1,
                     completed_rounds=completed + [number], incumbent=chosen, no_improvement_rounds=no_improvement,
                     stop_reason=("maximum_rounds" if number == 3 else "two_rounds_without_improvement") if done else None)
        _write(output / "loop_state.json", state)
        _report(output, state)
        return state
    except Exception as error:
        state.update(stage="FAILED", stop_reason="execution_or_integrity_failure",
                     error=dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc()))
        _write(output / "loop_state.json", state)
        # A corrupted ledger must not prevent the failure state from being persisted.
        try:
            _report(output, state)
        except Exception:
            pass
        return state
    finally:
        (output / "active_run.json").unlink(missing_ok=True)
        lock.release()


def evaluate_round(number, incumbent, obtain, summaries, output, *, allow_run=True):
    """Compare all candidates to one fixed starting model, then choose once."""
    reference = summaries[incumbent["candidate_id"]]
    candidates = []
    for candidate_id, config in _candidate_configs(number, incumbent["config"]):
        candidate = obtain(candidate_id, config, allow_run=allow_run)
        if number < 3:
            for old, new in zip(reference["per_seed"], candidate["per_seed"]):
                if old.get("normalization_sha256") != new.get("normalization_sha256"):
                    raise ValueError("Round one/two changed the training normalization")
        candidates.append(dict(candidate_id=candidate_id, config=config, comparison_incumbent=incumbent["candidate_id"],
                               comparison=compare_summaries(reference, candidate)))
    eligible = [item for item in candidates if item["comparison"]["retain"]]
    def rank(item):
        metrics = summaries[item["candidate_id"]]["aggregate"]
        return (-metrics["accuracy_mean"], metrics["mean_views_mean"], metrics["mean_cost_normalized_mean"], item["candidate_id"])
    chosen = incumbent
    if eligible:
        winner = min(eligible, key=rank)
        chosen = _reference(winner["candidate_id"], winner["config"], output)
    return dict(schema_version=1, round=number, starting_incumbent=incumbent, candidates=candidates,
                selected_candidate=chosen["candidate_id"], experimental_only=True), chosen
