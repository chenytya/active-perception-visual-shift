"""One registered six-run task pilot; freeze selection before matched test replay."""
from __future__ import annotations
import argparse
from collections import defaultdict, Counter
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SEEDS = (11, 23, 37)
DEFAULT_V2 = Path("D:/robot_rl/YCB_Camera_Demo/outputs/issue3_bc_oof_v2_20261008")
DEFAULT_PPO = Path("D:/robot_rl/YCB_Camera_Demo/outputs/ppo_bc_pilot_20261011")
DEFAULT_BC = Path("D:/robot_rl/YCB_Camera_Demo/outputs/rsi_bc_loop_recovered_20261009/candidates/round1_cost0")
DEFAULT_OUTPUT = Path("D:/robot_rl/YCB_Camera_Demo/outputs/task_views_20261012")
DEFAULT_LABELS = ROOT / "data/feature_visibility_pilot.json"


class TaskWrapper:
    def __init__(self, policy): self.policy = policy
    def select(self, state, task): return self.policy.select(state)


def pilot_bank(bank):
    from policy.feature_bank import FeatureBank, ARRAY_SHAPES
    indices = np.asarray([i for i, g in enumerate(bank.groups) if g["start_index"] == 0], dtype=np.int64)
    result = FeatureBank([bank.groups[i] for i in indices],
                         **{n: getattr(bank, n)[indices] for n in ARRAY_SHAPES}, manifest=bank.manifest)
    if {s: len(result.for_split(s).groups) for s in ("train", "val", "test")} != {"train":36,"val":12,"test":36}:
        raise ValueError("Task pilot requires frozen 36/12/36 groups")
    return result


def metrics(records):
    from vision.calibration import classification_metrics
    probabilities = np.asarray([r["trace"][-1]["probabilities"] for r in records])
    stats = classification_metrics(np.log(np.maximum(probabilities, 1e-30)), [r["class_index"] for r in records])
    return dict(episodes=len(records), success=float(np.mean([r["success"] for r in records])),
                class_accuracy=stats["accuracy"], macro_f1=stats["macro_f1"],
                feature_ceiling=float(np.mean([not r["feature_unreachable"] for r in records])),
                mean_views=float(np.mean([r["num_views"] for r in records])),
                mean_cost_m=float(np.mean([r["total_cost_m"] for r in records])),
                mean_cost_normalized=float(np.mean([r["total_cost_normalized"] for r in records])),
                utility=float(np.mean([r["utility"] for r in records])),
                termination_counts=dict(Counter(r["termination_reason"] for r in records)),
                wrong_stop_count=sum(not r["success"] and r["termination_reason"] == "policy_stop" for r in records))


def summarize(records):
    rows = []
    for fields in (("method","task"), ("method","task","condition"),
                   ("method","task","policy_seed"), ("method","task","class_name"),
                   ("method","task","instance_id")):
        groups = defaultdict(list)
        for r in records: groups[tuple(r[f] for f in fields)].append(r)
        for key, values in sorted(groups.items()):
            rows.append(dict(scope="by_" + "_".join(fields[1:]), **dict(zip(fields,key)), **metrics(values)))
    return rows


def evaluate(bank, protocol, labels, policies, cost_weight):
    from policy.offline import RandomPolicy
    from policy.task_views import TASKS, run_task_episode
    from scripts.run_ppo_pipeline import random_scene_seed
    records = []
    for method, seed, policy in policies:
        for index, group in enumerate(bank.groups):
            for task in TASKS:
                chosen = TaskWrapper(RandomPolicy(random_scene_seed(seed, group))) if method == "random" else policy
                records.append(dict(run_task_episode(chosen, bank, index, protocol, labels, task, cost_weight),
                                    method=method, policy_seed=seed))
    validate_records(records, bank, policies)
    return records


def validate_records(records, bank, policies):
    from policy.task_views import TASKS
    expected = {(m,s,g["group_id"],t) for m,s,_ in policies for g in bank.groups for t in TASKS}
    actual = [(r["method"],r["policy_seed"],r["group_id"],r["task"]) for r in records]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Task replay population mismatch or duplicate episode")


def verify_source_binding(v2_root, ppo_root, bc_root, bank, protocol, ppo_receipt, bc_receipt):
    """Connect intact old models to these exact current recognizer inputs."""
    from policy.pipeline import file_sha, json_sha
    ppo_recipe = json.loads((ppo_root/"pipeline_recipe.json").read_text())
    bc_recipe = json.loads((bc_root/"run_recipe.json").read_text())
    for name, recipe, receipt in (("PPO",ppo_recipe,ppo_receipt),("BC",bc_recipe,bc_receipt)):
        if receipt.get("recipe_sha256") != json_sha(recipe):
            raise ValueError(f"{name} source recipe receipt mismatch")
        if recipe.get("bank_fingerprint") != bank.fingerprint or recipe.get("protocol") != asdict(protocol):
            raise ValueError(f"{name} source fingerprint or protocol differs from current v2")
        if recipe.get("seeds") != list(SEEDS):
            raise ValueError(f"{name} source seed population mismatch")
    if Path(bc_recipe.get("source_root","")).resolve() != v2_root:
        raise ValueError("BC source directory differs from current v2")
    if bc_recipe.get("config") != dict(objective="entropy",cost_weight=0.,sampling="archive",min_stop_views=1):
        raise ValueError("BC source is not the retained round1_cost0 configuration")
    source_hashes=bc_recipe.get("source_sha256",{})
    if not {"oof_bank/feature_bank_manifest.json","experiment/protocol.json"} <= set(source_hashes):
        raise ValueError("BC source recipe omits required v2 provenance")
    for relative,digest in source_hashes.items():
        path=(v2_root/relative).resolve()
        if not path.is_relative_to(v2_root) or not path.is_file() or file_sha(path)!=digest:
            raise ValueError(f"BC source artifact differs from current v2: {relative}")
    ppo_sources=ppo_recipe.get("source_hashes",{})
    required={str((v2_root/"oof_bank/feature_bank_manifest.json").resolve()),str((v2_root/"experiment/protocol.json").resolve()),
              str((bc_root/"complete.json").resolve()),*[str((bc_root/f"seeds/seed_{seed}/model/best.pt").resolve()) for seed in SEEDS]}
    normalized={str(Path(p).resolve()):digest for p,digest in ppo_sources.items()}
    if not required<=set(normalized):
        raise ValueError("PPO source recipe differs from current v2 or retained BC paths")
    for path,digest in normalized.items():
        if not Path(path).is_file() or file_sha(path)!=digest:
            raise ValueError(f"PPO source artifact changed: {path}")


def publish_status(output, **changes):
    from policy.pipeline import write_json
    path=Path(output)/"status.json"
    previous=json.loads(path.read_text()) if path.exists() else {}
    write_json(path,previous|changes)


def _run_pipeline(v2_root, ppo_root, bc_root, label_path, output, config):
    from policy.feature_bank import load_feature_bank, MANIFEST_NAME
    from policy.offline import EpisodeProtocol, CoveragePolicy
    from policy.pipeline import file_sha, json_sha, write_json
    from policy.task_views import load_feature_labels
    from policy.train_bc import LearnedBCPolicy
    from policy.train_ppo import LearnedPPOPolicy, CODE_DEPENDENCIES
    from policy.train_task_views import train_task_views, LearnedTaskPolicy, validate_config
    from evaluation.stop_diagnostics import AlwaysStopPolicy
    from scripts.run_ppo_pipeline import verify_receipt, validate_output, runtime_identity
    v2_root,ppo_root,bc_root,label_path,output = map(lambda x:Path(x).resolve(), (v2_root,ppo_root,bc_root,label_path,output))
    validate_output(output,[v2_root,ppo_root,bc_root])
    ppo_complete = verify_receipt(ppo_root)
    bc_complete = verify_receipt(bc_root)
    selected = json.loads((ppo_root/"selection.json").read_text())
    if selected.get("selection_split") != "val" or set(selected.get("checkpoints",{})) != set(map(str,SEEDS)):
        raise ValueError("Frozen PPO selection population mismatch")
    checkpoints = {}
    for seed in SEEDS:
        record = selected["checkpoints"][str(seed)]
        path = Path(record["path"]).resolve()
        if path != (ppo_root/f"models/seed_{seed}/best.pt").resolve() or file_sha(path) != record["sha256"]:
            raise ValueError("Selected PPO checkpoint changed")
        checkpoints[seed] = path
    bc_paths = {s:bc_root/f"seeds/seed_{s}/model/best.pt" for s in SEEDS}
    bank = pilot_bank(load_feature_bank(v2_root/"oof_bank"))
    labels = load_feature_labels(label_path, bank, verify_sources=True)
    protocol_record = json.loads((v2_root/"experiment/protocol.json").read_text())
    protocol = EpisodeProtocol(protocol_record["stop_threshold"],protocol_record["cost_weight"],protocol_record["max_views"])
    if protocol.stop_threshold != 0.7000000000000001 or protocol.max_views != 4:
        raise ValueError("Frozen task protocol changed")
    verify_source_binding(v2_root,ppo_root,bc_root,bank,protocol,ppo_complete,bc_complete)
    cfg = validate_config(config or {})
    paths = [label_path, v2_root/"oof_bank"/MANIFEST_NAME,v2_root/"experiment/protocol.json",ppo_root/"selection.json",
             ppo_root/"complete.json",ppo_root/"pipeline_recipe.json",bc_root/"complete.json",bc_root/"run_recipe.json", *checkpoints.values(),*bc_paths.values()]
    sources = {str(p):file_sha(p) for p in paths}
    codes = sorted(set(CODE_DEPENDENCIES)|{"policy/task_views.py","policy/train_task_views.py","scripts/run_task_view_pilot.py","evaluation/stop_diagnostics.py","policy/pipeline.py","scripts/run_ppo_pipeline.py"})
    recipe = dict(schema_version=1, config=cfg, seeds=list(SEEDS), tasks=["IDENTIFY","INSPECT_FEATURE"],
                  population={"train":36,"val":12,"test":36}, protocol=asdict(protocol),
                  bank_fingerprint=bank.fingerprint, bank_content_sha256=_bank_content_hash(bank),
                  sources_sha256=sources, code_sha256={p:file_sha(ROOT/p) for p in codes},runtime=runtime_identity())
    recipe_path = output/"pipeline_recipe.json"
    if recipe_path.exists():
        if json.loads(recipe_path.read_text()) != recipe: raise ValueError("Task pipeline identity changed; preserve evidence and use a new output")
    elif any(p.name != ".pipeline.lock" for p in output.iterdir()):
        raise ValueError("Unclaimed task output")
    else: write_json(recipe_path, recipe)
    train,val = bank.for_split("train"),bank.for_split("val")
    policies = []
    run_summaries = []
    for conditioned in (False,True):
        method = "task_conditioned" if conditioned else "task_agnostic"
        for seed in SEEDS:
            candidate = output/f"models/{method}/seed_{seed}"
            if not (output/"complete.json").exists():
                publish_status(output,state="TRAINING",candidate=method,seed=seed,candidates_completed=len(run_summaries),total_candidates=6,child_status=str(candidate/"status.json"))
            summary = train_task_views(train,val,checkpoints[seed],candidate,seed=seed,protocol=protocol,config=cfg,
                                       identity={"pipeline_recipe_sha256":json_sha(recipe),"method":method},
                                       labels=labels,label_path=label_path,conditioned=conditioned)
            run_summaries.append(dict(method=method,**summary))
            policies.append((method,seed,LearnedTaskPolicy(candidate/"best.pt")))
    for seed in SEEDS:
        policies.extend((("ppo",seed,TaskWrapper(LearnedPPOPolicy(checkpoints[seed]))),
                         ("bc",seed,TaskWrapper(LearnedBCPolicy(bc_paths[seed]))),
                         ("random",seed,None)))
    policies.extend((("front_only",0,TaskWrapper(AlwaysStopPolicy())),("coverage",0,TaskWrapper(CoveragePolicy()))))
    frozen = dict(selection_split="val",test_used_for_selection=False,pipeline_recipe_sha256=json_sha(recipe),
                  checkpoints={f"{r['method']}/seed_{r['seed']}":dict(path=str((output/f"models/{r['method']}/seed_{r['seed']}/best.pt").resolve()),
                  sha256=r["best_checkpoint_sha256"],best_update=r["best_update"],validation_metrics=r["validation_metrics"]) for r in run_summaries},
                  shared_checkpoint_sha256={str(p):file_sha(p) for p in [*checkpoints.values(),*bc_paths.values()]})
    frozen_path = output/"selection_receipt.json"
    if frozen_path.exists():
        if json.loads(frozen_path.read_text()) != frozen: raise ValueError("Frozen task selection changed")
    else: write_json(frozen_path, frozen)
    # Completion reuse validates every source, candidate and selected model first.
    if (output/"complete.json").exists():
        receipt=verify_receipt(output)
        if receipt.get("recipe_sha256") != json_sha(recipe): raise ValueError("Task complete recipe mismatch")
        if receipt.get("replay_counts") != {"val":len(val.groups)*2*len(policies),"test":len(bank.for_split("test").groups)*2*len(policies)}:
            raise ValueError("Task completion replay count receipt mismatch")
        for split in ("val","test"):
            records=[json.loads(x) for x in (output/f"{split}_episodes.jsonl").read_text().splitlines()]
            validate_records(records,bank.for_split(split),policies)
        return json.loads((output/"summary.json").read_text())
    all_records = {}
    for split in ("val","test"):
        # No test environment is constructed until all six best checkpoints are frozen.
        publish_status(output,state="EVALUATING",split=split,candidates_completed=6,total_candidates=6,expected_episodes=len(bank.for_split(split).groups)*2*len(policies))
        records=evaluate(bank.for_split(split),protocol,labels,policies,cfg["cost_weight"])
        all_records[split]=records
        (output/f"{split}_episodes.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in records),encoding="utf-8")
    summary=dict(state="COMPLETE",runs=run_summaries,selection_sha256=file_sha(frozen_path),
                 replay_counts={s:len(r) for s,r in all_records.items()},
                 metrics={s:summarize(r) for s,r in all_records.items()},
                 limitations=["504 existing candidate RGB images; start_index=0 only", "single-observer visibility labels", "reused development validation and previously evaluated test benchmark", "all invisible groups retained"])
    write_json(output/"summary.json",summary)
    publish_status(output,state="COMPLETE",candidates_completed=6,total_candidates=6,replay_counts=summary["replay_counts"])
    if any(file_sha(p)!=h for p,h in sources.items()) or any(file_sha(ROOT/p)!=h for p,h in recipe["code_sha256"].items()):
        raise ValueError("Task source inputs changed during pipeline")
    artifacts=["status.json","pipeline_recipe.json","selection_receipt.json","val_episodes.jsonl","test_episodes.jsonl","summary.json"]
    # Include all candidate artifacts and completion receipts in parent integrity.
    artifacts += [str(p.relative_to(output)) for p in (output/"models").rglob("*") if p.is_file()]
    write_json(output/"complete.json",dict(state="COMPLETE",recipe_sha256=json_sha(recipe),replay_counts=summary["replay_counts"],
                                          artifacts_sha256={p:file_sha(output/p) for p in artifacts}))
    return summary


def _bank_content_hash(bank):
    import hashlib
    from policy.pipeline import json_sha
    h=hashlib.sha256(json_sha(bank.groups).encode())
    for name in ("probabilities","embeddings","positions","radii"):
        a=np.ascontiguousarray(getattr(bank,name));h.update(name.encode()+a.dtype.str.encode()+str(a.shape).encode()+a.tobytes())
    return h.hexdigest()


def run_pipeline(v2_root=DEFAULT_V2,ppo_root=DEFAULT_PPO,bc_root=DEFAULT_BC,label_path=DEFAULT_LABELS,output=DEFAULT_OUTPUT,config=None):
    output=Path(output).resolve()
    from scripts.run_ppo_pipeline import validate_output
    # Reject overlap before creating directories, locks or failure evidence.
    validate_output(output,[v2_root,ppo_root,bc_root])
    output.mkdir(parents=True,exist_ok=True)
    lock=output/".pipeline.lock"
    try: fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError as e: raise RuntimeError("Task pipeline is already active or interrupted; inspect and preserve lock evidence before rerun") from e
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        return _run_pipeline(v2_root,ppo_root,bc_root,label_path,output,config)
    except BaseException as error:
        # Keep COMPLETE receipts immutable even when a later integrity check fails.
        target="failure.json" if (output/"complete.json").exists() else "status.json"
        from policy.pipeline import write_json
        write_json(output/target,dict(state="FAILED",error=f"{type(error).__name__}: {error}",pid=os.getpid()))
        raise
    finally: lock.unlink()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name,default in (("v2-root",DEFAULT_V2),("ppo-root",DEFAULT_PPO),("bc-root",DEFAULT_BC),("labels",DEFAULT_LABELS),("output",DEFAULT_OUTPUT)):
        parser.add_argument(*(["--output","--output-dir"] if name=="output" else ["--"+name]),dest=name.replace("-","_"),type=Path,default=default)
    parser.add_argument("--status",action="store_true",help="Read root and active candidate status without starting work")
    args=parser.parse_args()
    if args.status:
        status_path=args.output/"status.json"
        status=json.loads(status_path.read_text()) if status_path.exists() else dict(state="NOT_STARTED")
        child=Path(status["child_status"]) if status.get("child_status") else None
        if child is not None and child.is_file(): status["candidate_status"]=json.loads(child.read_text())
        print(json.dumps(status));sys.exit(0)
    result=run_pipeline(args.v2_root,args.ppo_root,args.bc_root,args.labels,args.output)
    print(json.dumps(dict(state=result["state"],replay_counts=result["replay_counts"])))
