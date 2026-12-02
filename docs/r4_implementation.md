# R4 implementation and execution guide

R4 studies where to observe next when the current class belief is ambiguous. This public branch adds the executed R4 offline experiments to the curated Methodology v3/R2 release. It does not replace the robot pipeline or change its published results.

See [R4 experiment results](r4_results.md) before interpreting improvements. Fixed four-view R4 results are a separate protocol from the original automatic-stop v3 and the R2 robot evaluations.

## Included components

| File | Responsibility |
| --- | --- |
| `policy/r4.py` | Matched movement-only entropy/GT-aware demonstrations, pair lookup, fixed-sequence selection and STOP masking |
| `policy/behavioral_cloning.py` | Optional 15-class-pair residual branch and constant-input parameter control; default architecture unchanged |
| `policy/train_bc.py` | Optional soft Teacher targets; default hard-label loss and legacy checkpoint loading preserved |
| `scripts/run_r4.py` | Preparation, initial five BC variants and matched replay evaluation |
| `scripts/diagnose_r4.py` | Validation-only counterfactuals, conditional pair analysis, tiny fitting check and no-embedding ablation |
| `scripts/run_r4_soft_targets.py` | Six-model matched hard/soft-label experiment and exact hard-control reproduction |
| `scripts/report_r4.py` | English report regenerated from committed compact evidence, without training |

Teacher labels and candidate images are privileged training/diagnostic information. A deployed selector receives only acquired-image evidence, current view, history and legal actions. GT-aware scores are log true-class-probability gain minus normalized movement cost, not a globally optimal planner.

## Required external artifacts

Use the complete matching `strict_bank/` and `bank/` from one verified Methodology v3 run. Each needs its manifest, group metadata, probability/embedding arrays and camera positions/radii. The strict bank must point to the production bank fingerprint and retain strict OOF group provenance. Do not pass a bank containing `final_test` groups.

Expected original populations: 72 train objects / 1,440 Normal scenes; 18 validation objects / 180 Normal scenes; 12 development-test objects / 120 scenes in each of three conditions. The test split is a repeated development benchmark, not a fresh final test. No public artifact download is supplied by this contribution.

All current R4 BC training uses CPU and cached features. Raw RGB assets, ResNet retraining, CUDA and Isaac Sim are unnecessary for these replay experiments. They are required for other parts of the larger project.

## Initial five-variant experiment

Run from the repository root in an environment satisfying the Python requirements. Replace paths with your local bank locations. Use new output directories after source/config changes; historical recipes are bound to original file hashes and should not be overwritten or resumed under a different packaged revision.

```powershell
$bankRoot = '/path/to/methodology_v3_formal_run'
$round1 = 'outputs/r4_round1'
$r4Args = @('--train-bank', "$bankRoot/strict_bank", '--eval-bank', "$bankRoot/bank", '--output', $round1)
python scripts/run_r4.py @r4Args --stage prepare
python scripts/run_r4.py @r4Args --stage train
python scripts/run_r4.py @r4Args --stage evaluate
python scripts/r4_receipt.py --run $round1
```

The default stage is preparation only. For a smoke run use a separate output directory and add `--seeds 11 --epochs 2` to every stage. Formal defaults are seeds 11/23/37, at most 60 epochs and validation early stopping.

Initial variants: entropy BC, GT-aware BC, GT-aware pair-branch BC, equal-parameter constant-branch BC and GT-aware BC without class probabilities. Baselines: random, training-only pair lookup and a sequence selected from 60 permutations on Normal validation only.

## Diagnosis and embedding removal

```powershell
$followup = 'outputs/r4_followup'
python scripts/diagnose_r4.py --run $round1 --data $bankRoot --output $followup --stage diagnose
python scripts/diagnose_r4.py --run $round1 --data $bankRoot --output $followup --stage ablate
```

Diagnosis reads train/validation counterfactuals and descriptively summarizes existing development traces. The tiny 128-state train-equals-validation fit is an optimization check only. The no-embedding intervention supplies the shared mean so the 512 normalized image-feature inputs are zero at training and inference; posterior-derived visual information remains available.

The follow-up runner requires the round-one `r4_complete.json` checksum receipt, created in the initial-stage commands above. The receipt helper verifies the models, prepared artifacts and matched evaluation populations; it is not a substitute for evaluation. It refuses to overwrite a historical receipt.

## Matched soft-target experiment

```powershell
python scripts/run_r4_soft_targets.py --run $round1 --previous $followup --data $bankRoot --output outputs/r4_soft_targets --stage all
```

This retrains three hard controls and three soft-target policies, fixes temperature at 0.1 before training, and uses the same hard-label validation loss for checkpoint selection in both groups. It does not search temperatures on test scenes. All three hard controls should reproduce the earlier no-embedding networks.

## Tests and boundaries

```bash
python -m pytest -q tests/test_r4.py tests/test_r4_followup.py tests/test_r4_soft_targets.py tests/test_bc_training.py tests/test_policy.py tests/test_offline_policy.py tests/test_live_policy.py
python scripts/report_r4.py
```

Small evidence JSON files and English documentation are committed. Checkpoints, raw banks, extensive episode logs and outputs are excluded. Archived hashes in the compact evidence describe the executed development revisions, not these translated documents.

R1 integration would require a shared recognizer/fusion version. R2 integration requires shared feasibility/cost semantics and a worker capable of loading the new policy. R3 integration requires one shared stopping protocol for every selector. Those integrations and PPO shaping have not been performed by this R4 contribution.
