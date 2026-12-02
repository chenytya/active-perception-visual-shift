"""Matched hard/soft Teacher-label experiment; temperature fixed before training."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import torch

from policy.feature_bank import load_feature_bank
from policy.offline import OfflineEpisode,ShiftProtocol,run_episode
from policy.r4 import MovementOnlyPolicy
from policy.train_bc import train_bc,LearnedBCPolicy,soft_action_targets
from scripts.diagnose_r4 import WithoutEmbedding
from evaluation.bc_report import summarize_episodes


def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--previous",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--stage",choices=("train","evaluate","all"),default="train")
    args=p.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True,exist_ok=True)
    source=read(args.run/"recipe.json")
    plan=dict(kind="r4_soft_targets_v1",source_recipe_sha256=sha(args.run/"recipe.json"),
        previous_complete_sha256=sha(args.previous/"complete.json"),
        methods={"hard":None,"soft":.1},seeds=[11,23,37],epochs=60,patience=10,
        input="embedding replaced by shared training mean; fused posterior/entropy/view/history retained",
        training_soft_target="softmax(GT log-probability gain minus 0.02 travel, temperature=0.1)",
        checkpoint_selection="same hard-label validation cross-entropy for both methods",
        temperature_selection="fixed before fitting; no grid or test-based selection",
        train_bank=source["train_bank"],eval_bank=source["eval_bank"],protocol=source["protocol"],
        code_sha256={name:sha(ROOT/name) for name in ("scripts/run_r4_soft_targets.py","policy/train_bc.py",
            "policy/behavioral_cloning.py","scripts/diagnose_r4.py","policy/offline.py")},
        final_test_evaluated=False)
    receipt=args.output/"plan.json"
    if receipt.exists() and read(receipt)!=plan:raise ValueError("Changed plan; use new output directory")
    write(receipt,plan)
    for name,digest in read(args.run/"prepared.json").items():
        if sha(args.run/name)!=digest:raise ValueError("Changed prepared data")
    if args.stage in ("train","all"):
        data={}
        with np.load(args.run/"normalization.npz") as norm:mean,std=norm["mean"],norm["std"]
        for split in ("train","val"):
            with np.load(args.run/f"{split}_gt_logprob.npz",allow_pickle=False) as archive:data[split]=dict(archive)
            data[split]["embedding"][:]=mean
        scores=torch.tensor(data["train"]["action_scores"],dtype=torch.float32)
        legal=torch.tensor(data["train"]["legal_action_mask"])
        q=soft_action_targets(scores,legal,.1).numpy()
        stats=dict(states=len(q),temperature=.1,mean_max_probability=float(q.max(1).mean()),
            mean_target_entropy=float(-(q*np.log(np.maximum(q,1e-30))).sum(1).mean()),
            mean_actions_above_10_percent=float((q>=.1).sum(1).mean()),
            illegal_target_mass=float(q[~legal.numpy()].sum()))
        write(args.output/"target_statistics.json",stats)
        controls=[]
        for method,temperature in plan["methods"].items():
            for seed in plan["seeds"]:
                out=args.output/method/f"seed_{seed}"
                train_bc(data["train"],data["val"],out,variant="full",seed=seed,
                    config=dict(belief_state=True,epochs=60,soft_target_temperature=temperature),
                    identity=dict(experiment="r4_soft_targets",method=method,plan=plan),normalization=(mean,std))
                if method=="hard":
                    a=torch.load(out/"best.pt",weights_only=True)
                    b=torch.load(args.previous/"bc_gt_no_embedding"/f"seed_{seed}"/"best.pt",weights_only=True)
                    equal=all(torch.equal(a["model_state"][key],b["model_state"][key]) for key in a["model_state"])
                    controls.append(dict(seed=seed,network_weights_bit_identical=equal,
                        normalization_bit_identical=bool(torch.equal(a["embedding_mean"],b["embedding_mean"]) and
                            torch.equal(a["embedding_std"],b["embedding_std"])),
                        best_epoch_matches=a["epoch"]==b["epoch"]))
        write(args.output/"hard_control_reproduction.json",controls)
    if args.stage in ("evaluate","all"):
        # Training is complete for every method and seed before development testing.
        for method in plan["methods"]:
            for seed in plan["seeds"]:
                out=args.output/method/f"seed_{seed}";summary=read(out/"summary.json")
                if summary["state"]!="COMPLETE":raise ValueError("Incomplete training")
                if sha(out/"best.pt")!=summary["best_checkpoint_sha256"]:raise ValueError("Changed checkpoint")
        bank=load_feature_bank(args.data/"bank")
        if bank.fingerprint!=source["eval_bank"] or any(g["split"]=="final_test" for g in bank.groups):
            raise ValueError("Different bank or final-test groups")
        protocol=ShiftProtocol(**plan["protocol"])
        records=[]
        for split in ("val","test"):
            selected=bank.for_split(split)
            for method in plan["methods"]:
                for seed in plan["seeds"]:
                    policy=MovementOnlyPolicy(WithoutEmbedding(LearnedBCPolicy(args.output/method/f"seed_{seed}"/"best.pt")))
                    for index in range(len(selected.groups)):
                        row=run_episode(OfflineEpisode(selected,index,protocol),policy)
                        row.update(method=method,policy_seed=seed);records.append(row)
        summary=summarize_episodes(records,protocol.stop_threshold)
        for row in summary:row["utility"]=row["accuracy"]-protocol.cost_weight*row["mean_cost_normalized"]
        write(args.output/"summary.json",summary)
        write(args.output/"episodes.json",records)
        write(args.output/"complete.json",dict(state="COMPLETE",models=6,episodes=len(records),
            final_test_evaluated=False,artifacts_sha256={p.name:sha(p) for p in args.output.glob("*.json") if p.name!="complete.json"}))
        print("COMPLETE: matched 6 models, no final-test evaluation",flush=True)


if __name__=="__main__":main()
