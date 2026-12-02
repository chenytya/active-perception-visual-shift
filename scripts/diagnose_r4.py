"""Frozen R4 train/validation diagnostics and an explicit no-embedding ablation.

Candidate futures and labels are read only after a deployed policy selects its
action. No final-test cache is loaded. Existing development-test traces are
descriptive evidence, never a source for selecting these experiments.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from policy.actions import ACTIONS, Action
from policy.feature_bank import load_feature_bank, FeatureBank, ARRAY_SHAPES
from policy.offline import OfflineEpisode, ShiftProtocol, FixedSequencePolicy, run_episode
from policy.r4 import MovementOnlyPolicy, candidate_scores
from policy.train_bc import LearnedBCPolicy, train_bc
from scripts.run_r4 import normal_split
from vision.dataset import CLASS_NAMES, VIEW_IDS


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def observed_pair(probabilities):
    pair = sorted(np.argsort(-np.asarray(probabilities), kind="stable")[:2].tolist())
    return "/".join(CLASS_NAMES[i] for i in pair)


def diagnose_decision(env, selected):
    """One-step diagnostics at the actual state, without advancing it."""
    if env.group["split"] not in ("train", "val"):
        raise ValueError("Counterfactual diagnostics accept train/val only")
    if selected == Action.STOP or not env.legal_action_mask[ACTIONS.index(selected)]:
        raise ValueError("R4 diagnostics require a legal movement")
    label = int(env.group["class_index"])
    before = env.output.class_probabilities
    entropy = candidate_scores(env, "entropy")
    task = candidate_scores(env, "gt_logprob")
    legal = np.flatnonzero(np.isfinite(task))
    candidates = []
    for i in legal:
        p = env.peek(ACTIONS[i]).class_probabilities
        candidates.append(dict(action=ACTIONS[i].value, correct=bool(p.argmax() == label),
            true_probability=float(p[label]), cost=env.action_cost(ACTIONS[i]),
            gt_score=float(task[i]), entropy_score=float(entropy[i])))
    chosen = next(r for r in candidates if r["action"] == selected.value)
    correct_candidates = [r for r in candidates if r["correct"]]
    task_best = candidates[int(np.argmax([r["gt_score"] for r in candidates]))]
    before_correct = bool(before.argmax() == label)
    # An unequal Teacher label can still be task-equivalent.
    return dict(instance_id=env.group["instance_id"], group_id=env.group["group_id"],
        true_class=CLASS_NAMES[label], pair=observed_pair(before),
        current=env.current_view_id, history=[VIEW_IDS[i] for i in sorted(env.visited)],
        views=len(env.visited), selected=selected.value, legal=[r["action"] for r in candidates],
        before_correct=before_correct, after_correct=chosen["correct"],
        correction=not before_correct and chosen["correct"], damage=before_correct and not chosen["correct"],
        repairable=not before_correct and bool(correct_candidates),
        missed_repair=not before_correct and bool(correct_candidates) and not chosen["correct"],
        avoidable_wrong=not chosen["correct"] and bool(correct_candidates),
        all_moves_wrong=not bool(correct_candidates), all_moves_correct=len(correct_candidates) == len(candidates),
        entropy_action=ACTIONS[int(entropy.argmax())].value, gt_action=task_best["action"],
        gt_agreement=selected.value == task_best["action"],
        near_gt_optimal=float(task.max() - chosen["gt_score"]) <= .01,
        task_equivalent_to_gt=chosen["correct"] == task_best["correct"],
        gt_regret=max(0., float(task.max() - chosen["gt_score"])),
        candidates=candidates)


def summarize_decisions(rows):
    result = []
    for group_fields in (("method", "seed"), ("method", "seed", "pair"),
                         ("method", "seed", "true_class")):
        buckets = defaultdict(list)
        for r in rows:
            buckets[tuple(r[k] for k in group_fields)].append(r)
        for key, values in sorted(buckets.items()):
            n = len(values)
            row = dict(zip(group_fields, key), grouping="/".join(group_fields), decisions=n)
            for field in ("before_correct", "after_correct", "correction", "damage", "repairable",
                          "missed_repair", "avoidable_wrong", "all_moves_wrong", "all_moves_correct",
                          "gt_agreement", "near_gt_optimal", "task_equivalent_to_gt", "gt_regret"):
                row[field] = float(np.mean([r[field] for r in values]))
            repairable = sum(r["repairable"] for r in values)
            row["missed_repair_count"] = sum(r["missed_repair"] for r in values)
            row["repairable_count"] = repairable
            row["missed_repair_rate"] = row["missed_repair_count"] / repairable if repairable else None
            result.append(row)
    return result


def conditional_action_analysis(rows):
    """Descriptive conditional action variation; no causal or significance claim."""
    buckets = defaultdict(list)
    for r in rows:
        key = (r["method"], r["seed"], r["current"], tuple(r["history"]))
        buckets[key].append(r)
    result = []
    for key, group in sorted(buckets.items()):
        pairs = defaultdict(Counter)
        for r in group:
            pairs[r["pair"]][r["selected"]] += 1
        # Keep denominators and only describe sufficiently populated pair strata.
        eligible = {p: c for p, c in pairs.items() if sum(c.values()) >= 5}
        if len(eligible) < 2:
            continue
        overall = Counter(r["selected"] for r in group)
        baseline = np.asarray([overall[a.value] / len(group) for a in ACTIONS[:-1]])
        variation = sum(sum(c.values()) * .5 * np.abs(
            np.asarray([c[a.value] / sum(c.values()) for a in ACTIONS[:-1]]) - baseline).sum()
            for c in eligible.values()) / sum(sum(c.values()) for c in eligible.values())
        result.append(dict(method=key[0], seed=key[1], current=key[2], history=list(key[3]),
            decisions=len(group), eligible_pairs=len(eligible),
            conditional_action_total_variation=float(variation),
            pair_actions={p: dict(c) for p, c in eligible.items()}))
    return result


class WithoutEmbedding:
    """Remove image embedding by feeding its training mean, hence normalized zeros."""
    def __init__(self, policy):
        self.policy = policy

    def select(self, state):
        return self.policy.select(replace(state, visual_embedding=self.policy.mean.cpu().numpy().copy()))


def embedding_diagnostics(strict, production):
    if [g["group_id"] for g in strict.groups] != [g["group_id"] for g in production.groups]:
        raise ValueError("Embedding comparison requires paired groups")
    result = []
    for split in ("train", "val"):
        selected = np.asarray([i for i, g in enumerate(strict.groups) if g["split"] == split])
        a = strict.embeddings[selected].reshape(-1, 512).astype(np.float64)
        b = production.embeddings[selected].reshape(-1, 512).astype(np.float64)
        cosine = np.sum(a * b, axis=1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
        result.append(dict(split=split, view_rows=len(a), paired_cosine_mean=float(cosine.mean()),
            paired_cosine_p10=float(np.quantile(cosine, .1)), paired_cosine_p90=float(np.quantile(cosine, .9)),
            exact_equal=bool(np.array_equal(a, b))))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("diagnose", "ablate"), default="diagnose")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    original = json.loads((args.run / "recipe.json").read_text())
    protocol = ShiftProtocol(**original["protocol"])
    plan = dict(kind="r4_followup_v1", source_recipe_sha256=sha(args.run / "recipe.json"),
        source_complete_sha256=sha(args.run / "r4_complete.json"),
        code_sha256={name:sha(ROOT / name) for name in ("scripts/diagnose_r4.py", "policy/r4.py",
            "policy/train_bc.py", "policy/behavioral_cloning.py", "policy/offline.py")},
        selection="Normal validation only; no hyperparameter search", seeds=[11,23,37],
        ablation="GT BC with image embedding replaced by shared mean, same network and settings",
        small_fit="128 fixed random training decisions; train=val intentionally, optimization check only",
        final_test_evaluated=False)
    receipt = args.output / "plan.json"
    if receipt.exists() and json.loads(receipt.read_text()) != plan:
        raise ValueError("Changed follow-up plan: use another output directory")
    write(receipt, plan)
    for name,digest in json.loads((args.run / "prepared.json").read_text()).items():
        if sha(args.run / name) != digest:
            raise ValueError(f"Source prepared artifact changed: {name}")
    production = load_feature_bank(args.data / "bank")
    strict = load_feature_bank(args.data / "strict_bank")
    if (production.fingerprint != original["eval_bank"] or strict.fingerprint != original["train_bank"] or
            any(g["split"] == "final_test" for b in (production,strict) for g in b.groups)):
        raise ValueError("Different source banks or final-test groups")
    val = normal_split(production, "val")
    if args.stage == "diagnose":
        write(args.output / "embedding_comparison.json", embedding_diagnostics(strict, production))
        baseline = json.loads((args.run / "baselines.json").read_text())
        policies = [("fixed_sequence",0,FixedSequencePolicy(tuple(Action(a) for a in baseline["fixed_order"])))]
        for method in ("bc_entropy", "bc_gt", "bc_gt_pair", "bc_gt_capacity_control"):
            for seed in plan["seeds"]:
                policies.append((method,seed,LearnedBCPolicy(args.run / method / f"seed_{seed}" / "best.pt")))
        decisions = []
        for method, seed, policy in policies:
            for index in range(len(val.groups)):
                env = OfflineEpisode(val,index,protocol); env.reset()
                while len(env.visited) < protocol.max_views:
                    chosen = MovementOnlyPolicy(policy).select(env.state())  # before privileged access
                    row = diagnose_decision(env, chosen); row.update(method=method,seed=seed)
                    decisions.append(row); env.step(chosen)
            print(f"DIAGNOSED {method} seed={seed}",flush=True)
        write(args.output / "val_decisions.json", decisions)
        write(args.output / "counterfactual_summary.json", summarize_decisions(decisions))
        write(args.output / "conditional_actions.json", conditional_action_analysis(decisions))
        # Existing test traces are described, never used to set model parameters.
        traces = json.loads((args.run / "episodes.json").read_text())
        buckets = defaultdict(list)
        for r in traces:
            if r["split"] == "test":
                buckets[r["method"],r["policy_seed"],r["condition"],CLASS_NAMES[r["class_index"]]].append(r)
        class_rows = []
        for key, group in sorted(buckets.items()):
            class_rows.append(dict(method=key[0],seed=key[1],condition=key[2],true_class=key[3],
                episodes=len(group),correct=sum(r["prediction"]==r["class_index"] for r in group)))
        write(args.output / "existing_dev_per_class.json",class_rows)
        print("DIAGNOSIS COMPLETE; no new test selection or training",flush=True)
    else:
        if not (args.output / "embedding_comparison.json").exists():
            raise ValueError("Run diagnosis before the ablation")
        data={}
        for split in ("train","val"):
            with np.load(args.run / f"{split}_gt_logprob.npz",allow_pickle=False) as archive:
                data[split]=dict(archive)
        with np.load(args.run / "normalization.npz") as norm:
            mean,std=norm["mean"],norm["std"]
        subset_indices=np.random.default_rng(20261123).choice(len(data["train"]["actions"]),128,replace=False)
        subset={k:v[subset_indices].copy() for k,v in data["train"].items()}
        small=train_bc(subset,subset,args.output/"small_fit",variant="full",seed=11,
            config=dict(belief_state=True,epochs=100,patience=100,batch_size=128),
            identity=dict(diagnostic="train equals val intentionally; not generalization",plan=plan),normalization=(mean,std))
        write(args.output/"small_fit_result.json",dict(agreement=small["val_agreement"],
            loss=small["val_loss"],best_epoch=small["best_epoch"],states=128,
            selection_or_generalization_evidence=False))
        for split in data:
            data[split]["embedding"][:]=mean
        for seed in plan["seeds"]:
            train_bc(data["train"],data["val"],args.output/"bc_gt_no_embedding"/f"seed_{seed}",
                variant="full",seed=seed,config=dict(belief_state=True,epochs=60),
                identity=dict(experiment="r4_no_embedding",plan=plan),normalization=(mean,std))
        # Prespecified development reporting, after all three validation selections are complete.
        records=[]
        for split in ("val","test"):
            bank=production.for_split(split)
            for seed in plan["seeds"]:
                policy=MovementOnlyPolicy(WithoutEmbedding(LearnedBCPolicy(
                    args.output/"bc_gt_no_embedding"/f"seed_{seed}"/"best.pt")))
                for index in range(len(bank.groups)):
                    r=run_episode(OfflineEpisode(bank,index,protocol),policy)
                    r.update(method="bc_gt_no_embedding",policy_seed=seed); records.append(r)
        from evaluation.bc_report import summarize_episodes
        rows=summarize_episodes(records,protocol.stop_threshold)
        for r in rows:r["utility"]=r["accuracy"]-protocol.cost_weight*r["mean_cost_normalized"]
        write(args.output/"no_embedding_summary.json",rows)
        write(args.output/"no_embedding_episodes.json",records)
        write(args.output/"complete.json",dict(state="COMPLETE",ablation_models=3,
            episodes=len(records),final_test_evaluated=False,artifacts_sha256={p.name:sha(p)
                for p in args.output.glob("*.json") if p.name!="complete.json"}))
        print("ABLATION COMPLETE: 3 seeds, no final-test evaluation",flush=True)


if __name__ == "__main__":
    main()
