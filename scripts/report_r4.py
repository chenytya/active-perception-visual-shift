"""Render the English R4 report from committed compact evidence; no training."""
import argparse
import json
from pathlib import Path
import statistics as stats

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/r4_results.md")
    args = parser.parse_args()
    follow = read(ROOT / "docs/results/r4_followup_20261123/evidence.json")
    soft = read(ROOT / "docs/results/r4_soft_targets_20261123/evidence.json")
    lines = ["# R4 viewpoint selection experiments", "",
        "Experiments executed on 23 November 2026. English public-release packaging: 2 December 2026.", "",
        "## Findings", "",
        "GT-aware one-step demonstrations improved privileged classification evidence, but the original BC students did not consistently inherit the advantage. Removing the direct image embedding improved this development benchmark. Soft action targets added small, condition-dependent gains. The validation-selected fixed sequence still led all learned variants. These results do not establish an ambiguity-aware selector advantage, statistical significance, or new final-test generalization.", "",
        "## Data and controlled protocol", "",
        "- Frozen Methodology v3 recognizer, calibration, six classes and six authored views; no ResNet retraining.",
        "- Training: 72 objects, 1,440 Normal scenes, strict out-of-fold features. Selection: 18 validation objects, 180 Normal scenes.",
        "- Development evaluation: 12 repeatedly evaluated objects, 120 matched scenes per condition: Normal, Low Light and Partial Occlusion.",
        "- Exactly four observations including FRONT, mean probability fusion, learned STOP masked, and normalized camera-travel cost coefficient 0.02.",
        "- This is an R4-only fixed-budget protocol, not the original v3 automatic-stop protocol or the R2 robot protocol. Their absolute results must not be interchanged.",
        "- Utility = final accuracy - 0.02 * normalized camera travel. Candidate futures and labels are used only by training teachers or offline diagnostics.",
        "- No final-test bank was used. These CPU replay experiments are not Isaac Sim or hardware closed-loop evaluations.", "",
        "## Teachers and initial BC comparison", "",
        "The entropy teacher maximizes entropy reduction minus movement cost. The GT-aware teacher maximizes the increase in log probability of the true class minus the same cost, with probabilities floored at 1e-8. Both choose a legal movement: stopping is outside this experiment. The GT-aware teacher is privileged and one-step greedy, not a deployable policy or an optimal ceiling.", "",
        "At the same 4,680 exhaustive validation decision states:", "",
        "| Teacher | Correct after next view | Wrong-to-right / all states | Right-to-wrong / all states |",
        "| --- | ---: | ---: | ---: |"]
    for r in follow["teachers"]:
        if r["split"] == "val":
            lines.append(f"| {r['teacher']} | {r['after_accuracy']*100:.2f}% | {r['correction_fraction']*100:.2f}% | {r['damage_fraction']*100:.2f}% |")
    lines += ["", "These are privileged next-view diagnostics, not final four-view student accuracy.", "",
        "Five initial BC variants were trained with seeds 11, 23 and 37: entropy labels, GT-aware labels, GT-aware labels plus a class-pair residual branch, a constant-input branch with the same parameter count, and a no-class-probability ablation. The residual branch reads the 15 observed posterior products p_i * p_j. The constant branch controls parameter count, but not identical effective function capacity.", "",
        "## Final development accuracy", "",
        "BC and random rows are seed means. Fixed sequence and pair lookup are deterministic. All rows use the same four-view budget.", "",
        "| Method | Normal | Low Light | Partial Occlusion | Mean utility |",
        "| --- | ---: | ---: | ---: | ---: |"]
    initial = follow["metrics"]
    for method in ("bc_entropy", "bc_gt", "bc_gt_pair", "bc_gt_capacity_control", "bc_gt_no_probs",
                   "bc_gt_no_embedding", "fixed_sequence", "pair_lookup", "random"):
        group = {r["condition"]: r for r in initial if r["method"] == method and r["split"] == "test"}
        values = [group[c]["accuracy"] for c in ("iid_normal", "low_light", "partial_occlusion")]
        lines.append(f"| {method} | " + " | ".join(f"{v*100:.2f}%" for v in values) +
                     f" | {stats.mean(r['utility'] for r in group.values()):.4f} |")
    group = {r["condition"]: r for r in soft["metrics"] if r["method"] == "soft" and r["split"] == "test"}
    lines.append("| bc_gt_no_embedding_soft | " + " | ".join(f"{group[c]['accuracy']*100:.2f}%" for c in
        ("iid_normal", "low_light", "partial_occlusion")) + f" | {stats.mean(r['utility'] for r in group.values()):.4f} |")
    lines += ["", "The strong fixed sequence is FRONT -> CLOSER -> RIGHT -> TOP, selected from 60 movement permutations on Normal validation only. It is not the old v3 default sequence. Random uses matched per-scene seeds across shifts. The pair lookup uses training-only average GT-aware gains conditioned on the observed top-two classes and current view.", "",
        "## Student counterfactual diagnosis", "",
        "Each policy first selected its action from observed information. Only then did the diagnostic inspect legal next-view candidates. Thirteen policy/seed combinations, 180 Normal validation scenes and three decisions per scene produced 7,020 decisions.", "",
        "| Method | Exact GT-action agreement | Same next-view classification correctness as GT action | Avoidable wrong / all states | Missed repair / repairable states |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for r in follow["counterfactual"]:
        lines.append(f"| {r['method']} | " + " | ".join(f"{r[k]*100:.2f}%" for k in
            ("gt_agreement", "task_equivalent_to_gt", "avoidable_wrong", "missed_repair_rate")) + " |")
    lines += ["", "A different teacher label often has the same immediate classification outcome. This does not imply equal probabilities, movement costs or long-term value. Approximately 85% of visited states had correct next-view classification for every legal movement, and about 7% had no correct immediate movement. Different policies visit different state distributions, so the aggregate rows are not a same-state causal comparison. A state with no immediate repair may still be repairable after multiple views.", "",
        "## Class-pair and action analysis", "",
        "An ambiguity pair is the unordered top-two classes of the observed fused posterior, not the true class. After conditioning on current view and visited-view set, each pair stratum required at least five decisions. The following descriptive total-variation statistic measures action association with pairs, not successful disambiguation or causality.", "",
        "| Method | Eligible strata including seeds | Mean conditional action total variation |", "| --- | ---: | ---: |"]
    for r in follow["conditional_actions"]:
        lines.append(f"| {r['method']} | {r['strata']} | {r['mean_conditional_tv']:.4f} |")
    lines += ["", "The explicit pair branch did not establish a unique advantage. Ordinary BC already has observed posterior and image inputs; object identity, continuous probabilities and image quality remain potential confounders.", "",
        "| Observed pair for class-pair BC | Decisions across seeds | Correct after selected view | Avoidable wrong / pair states |",
        "| --- | ---: | ---: | ---: |"]
    for r in follow["validation_pair_diagnostics"]:
        if r["decisions_across_seeds"] >= 30:
            lines.append(f"| {r['pair']} | {r['decisions_across_seeds']} | {r['after_accuracy']*100:.2f}% | {r['avoidable_wrong']*100:.2f}% |")
    lines += ["", "Counts across seeds are not independent objects. This sample did not make mug/bowl the hardest observed pair. The compact evidence also retains descriptive true-class results from already-existing development traces; those traces did not select the follow-up model settings.", "",
        "## Optimization and embedding checks", "",
        f"A fixed random subset of 128 training decisions reached {follow['small_fit']['agreement']*100:.2f}% action agreement after 100 epochs (loss {follow['small_fit']['loss']:.5f}). Training and validation were intentionally the same subset: this checks fitting ability, not generalization.", "",
        "The paired training embeddings from strict OOF and production banks had mean cosine similarity approximately 1.0. Validation embeddings were identical. The maximum absolute difference was " +
        f"{follow['embedding_magnitude']['max_absolute_difference']:.3g}, and mean relative L2 difference was {follow['embedding_magnitude']['mean_relative_l2']:.3g}. " +
        "This does not support the previously suspected representation misalignment. It does not rule out instance-distribution shifts, posterior-calibration differences or overfitting.", "",
        "All 15 initial runs selected epoch 1 and stopped at epoch 11 as validation loss rose. A separate three-seed ablation replaced every image embedding with the shared training mean at training and inference, giving normalized zeros while retaining posterior, entropy, view and history. The architecture and parameter count were unchanged. Best epochs moved to 4-6; Normal, Low Light and Occlusion accuracy became 98.06%, 93.89% and 97.22%. Posterior inputs still originate from images, so this is not a vision-free policy. It improves this configuration but does not uniquely identify the mechanism.", "",
        "## Matched hard versus soft action targets", "",
        "Six new no-embedding models used the same network, normalization, AdamW, learning rate 0.001, batch size 256, maximum 60 epochs, patience 10 and three seeds. Both objectives selected checkpoints with the same hard-label validation cross-entropy.", "",
        "Hard labels use the GT-aware argmax. Soft targets are q(a|s) = softmax(score(a)/0.1) over legal movements. The temperature was fixed before fitting, without a grid or test-based selection. Illegal actions and STOP have zero target mass. Soft cross-entropy masks illegal log probabilities before multiplication to avoid 0 * -infinity.", "",
        f"Mean maximum target mass was {soft['target_statistics']['mean_max_probability']:.4f}; on average {soft['target_statistics']['mean_actions_above_10_percent']:.2f} actions received at least 10% mass. All three hard controls reproduced the previous weights, normalization and best epoch bit-for-bit.", "",
        "| Condition | Hard accuracy +/- seed SD | Soft accuracy +/- seed SD | Hard utility | Soft utility |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for condition in ("iid_normal", "low_light", "partial_occlusion"):
        a = next(r for r in soft["metrics"] if r["method"] == "hard" and r["split"] == "test" and r["condition"] == condition)
        b = next(r for r in soft["metrics"] if r["method"] == "soft" and r["split"] == "test" and r["condition"] == condition)
        lines.append(f"| {condition} | {a['accuracy']*100:.2f}% +/- {a['accuracy_sd']*100:.2f} pp | " +
            f"{b['accuracy']*100:.2f}% +/- {b['accuracy_sd']*100:.2f} pp | {a['utility']:.4f} | {b['utility']:.4f} |")
    lines += ["", "Soft targets improved four, tied three and worsened two of nine paired seed/condition accuracy comparisons. Normal gains came from one seed; low-light changes had mixed signs. Average normalized travel increased by about 3.7%. This is a mixed result at one fixed temperature, not evidence that soft targets always help or that the ambiguity problem is solved.", "",
        "## Limitations and remaining work", "",
        "- The development benchmark has been reused. Twelve objects and multiple correlated starts cannot establish new final-test generalization.",
        "- Seed SD measures policy-initialization variation, not object-population confidence intervals. No statistical-significance claim is made.",
        "- Fixed four-view results do not establish fewer observations, shorter robot execution time or improvement under R2/R3 protocols.",
        "- Explicit class-pair conditioning remains unproven. No PPO reward shaping, action-value predictor or R1/R2/R3 integration was executed in these R4 runs.",
        "- The constant-input parameter control does not equate effective function capacity. One-step diagnostics do not identify globally optimal plans.", "",
        "## Evidence and reproduction", "",
        "- [Initial runs, diagnostics and input ablation](results/r4_followup_20261123/evidence.json)",
        "- [Matched hard/soft objective experiment](results/r4_soft_targets_20261123/evidence.json)",
        "- [Execution and packaging guide](r4_implementation.md)", "",
        "The evidence preserves historical run hashes from the original development repository. Public packaging and report translation are not new model runs. Full banks, weights and per-episode logs remain external; the source path names in evidence are provenance, not bundled files or available download URLs.", "",
        "Regenerate this English report from committed compact evidence, without training:", "",
        "```bash", "python scripts/report_r4.py", "```", ""]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
