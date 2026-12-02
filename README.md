# Learning Next-Best-View Policies under Visual Distribution Shift

**Uncertainty-aware active object recognition with free-camera policies and closed-loop robot motion in Isaac Sim**

This repository is a curated research-code and evaluation-evidence release for an ECE 780T Robot Learning project. It studies how a vision system should choose its next viewpoint—and when it should stop observing—when object appearance changes under low light or partial occlusion.

The project has two connected experimental settings:

1. **Free-camera active perception:** compare random and fixed viewpoint sequences, behavioral cloning (BC), and proximal policy optimization (PPO) using a common perception stack and controlled object-level splits.
2. **Robot closed-loop active perception (R2):** execute viewpoint decisions with a simulated Franka Panda eye-in-hand RGB camera, collision-checked motion, feasibility masks, adaptive stopping, and motion-cost-aware view selection.

> **Release scope.** This is a curated snapshot of the Free-Camera Methodology v3 and R2 robot work, not an archive of every development experiment. Independent R1 and R3 training/diagnostic branches are not included. This branch additionally includes the R4 fixed-budget offline experiments, English report, and compact evidence; these are separate from the final R2 robot evaluation. One frozen risk-model artifact originating from R3 is included because the final R2 experiments depend on it. The included compact results can be inspected without rerunning Isaac Sim; full end-to-end reproduction requires additional assets and model checkpoints that are **not** in this repository.

## Overview

- **Task:** recognize one of six object classes—mug, bottle, can, bowl, camera, or laptop.
- **Views:** `FRONT`, `BACK`, `LEFT`, `RIGHT`, `TOP`, and `CLOSER`; each episode begins at `FRONT` and permits at most **four RGB observations**.
- **Visual shift:** Normal, Low Light, and Partial Occlusion.
- **Perception:** fine-tuned ResNet18, temperature calibration, mean fusion of observed class probabilities, and predictive entropy.
- **Policies:** random, fixed/coverage heuristics, BC, PPO, and a privileged one-step teacher for offline demonstrations. Privileged information is not available to a deployed policy.
- **Robot:** simulated Panda arm with an eye-in-hand camera, reachable-view masking, collision-checked planning, Risk-Cost STOP, and optional planned-motion-time reranking.

### Closed-loop robot workflow

```text
Initial FRONT RGB image
        |
        v
ResNet18 -> calibrated class probabilities -> mean fusion / uncertainty
        |
        v
Policy selects candidate view (or STOP)
        |
        v
Feasibility mask -> candidate motion planning -> Risk-Cost STOP decision
        |
        +--> STOP: output fused object prediction
        |
        +--> MOVE: collision-checked robot execution -> next RGB observation
                   (repeat until STOP or four-view budget)
```

## Main results: final robot evaluation

The robot final evaluation used **30 held-out-for-robot-evaluation objects × 3 visual conditions × 4 frozen methods = 360 episodes**. Each method was evaluated on 90 matched scenes. Motion time is simulated executed robot-motion time per scheduled episode, not workstation wall time.

| Method | View selector | STOP rule | Correct / 90 | Task success | Mean robot motion |
| --- | --- | --- | ---: | ---: | ---: |
| **F0** | Fixed sequence | Risk-Cost | 81 | **90.0%** | **2.30 s** |
| **F1** | Frozen PPO-BC-NoSTOP | Entropy | 76 | 84.4% | 5.60 s |
| **F2** | Frozen PPO-BC-NoSTOP | Risk-Cost | 77 | 85.6% | 2.71 s |
| **F3** | PPO with online motion-cost reranking | Risk-Cost | 78 | 86.7% | 2.40 s |

Against F1, changing the PPO STOP rule to Risk-Cost (F2) reduced mean motion time by **52%**. Adding online reranking (F3) reduced it by another **11%** relative to F2, for a **57% combined reduction** versus F1 (paired object-clustered 95% bootstrap interval: **50–64% reduction**). Task success was 76/90 for F1 and 78/90 for F3; this does **not** establish superiority or statistical non-inferiority in recognition.

**Important comparisons and limitations:**

- Fixed sequence plus Risk-Cost STOP (F0) remained competitive: it had the highest observed task success and the lowest observed motion time. The evidence does not establish a learned-selector advantage over F0.
- In the 360 final robot episodes, the recorded outcomes included **zero motion failures and zero physical contacts** under the evaluated simulation conditions.
- Neither the learned nor the fixed method met the project's predefined reliability reference on the robot final-test objects. In particular, Partial Occlusion remained difficult.
- The final robot test objects were not entirely *untouched*: they had been evaluated in prior **free-camera** experiments, although they were held out from model fitting and parameter selection for the robot comparison. This was their first robot-protocol evaluation.
- The final robot evaluation used one scene orientation and one run. Rendering is not bitwise reproducible.

![Final robot task success versus motion time](docs/results/r2_phase3_stage3d/task_success_motion_cost.png)

![Robot motion, views, and overhead](docs/results/r2_phase3_stage3d/motion_views_overhead.png)

**Evidence:** [R2 consolidated report](docs/r2_phase3_final_report.md) · [Stage 3D methodology and discussion](docs/r2_phase3_stage3d_final_evaluation.md) · [Final results and provenance](docs/results/r2_phase3_stage3d/README.md)

### Development check versus final evaluation

The committed [`episode_results.csv`](docs/results/r2_phase3_stage3d/episode_results.csv) contains **414 rows**, correctly partitioned as follows:

| `stage` | `split` | Rows | Purpose |
| --- | --- | ---: | --- |
| `development_check` | `policy_val` | 54 | Compare online and lookup-matrix reranking against Risk-Cost PPO |
| `final_evaluation` | `final_test` | 360 | Frozen F0–F3 comparison reported above |

Lookup-matrix reranking was rejected by its prespecified development acceptance rule; it is **not** one of the four final-evaluation methods. Do not combine development and final rows when reproducing final metrics.

## Free-camera methodology (Methodology v3)

The free-camera study provides the frozen perception and policy models later used in the robot experiments. It uses object-instance-disjoint roles for training, recognizer validation, calibration, policy validation, development evaluation, and final-test evaluation; Normal-only training/selection is separated from shifted-condition evaluation.

The implementation includes:

- ResNet18 training and calibration (`vision/`, `scripts/train_resnet18.py`).
- Object manifests and collection protocols (`data/manifests/methodology_v3/`, `simulation/`, `configs/methodology_v3.yaml`).
- Strict out-of-fold recognizer features and an offline observation bank (`policy/strict_oof.py`, `policy/shift_bank.py`).
- BC teacher, BC variants, and PPO variants with or without learned STOP (`policy/`, `scripts/run_shift_pipeline.py`).
- Matched benchmark tables, object-level comparisons, shift breakdowns, termination diagnostics, and evaluation-only clairvoyant ceilings (`evaluation/`, `docs/results/methodology_v3/`).

**Evidence:** [Methodology v3 design](docs/methodology_v3.md) · [Free-camera results](docs/methodology_v3_result.md) · [Compact results and artifact guide](docs/results/methodology_v3/README.md)

## R4 fixed-budget viewpoint selection

This contribution studies entropy versus GT-aware teachers, explicit class-pair BC, an image-embedding input ablation, and matched hard/soft action targets. All R4 selectors use four observations with learned STOP disabled, mean fusion and the same normalized camera-travel cost. These are offline replay experiments on the repeated development benchmark, not the R2 robot protocol or a new final test.

Removing the direct embedding improved the evaluated BC configuration; soft targets added small, condition-dependent gains. The validation-selected fixed sequence remained stronger. The experiments do not establish an ambiguity-aware selector advantage or statistical significance.

- [English R4 experiment report](docs/r4_results.md)
- [R4 implementation and execution guide](docs/r4_implementation.md)
- [Initial runs and diagnostic evidence](docs/results/r4_followup_20261123/evidence.json)
- [Matched hard/soft-label evidence](docs/results/r4_soft_targets_20261123/evidence.json)

R4 uses CPU BC and externally supplied frozen feature banks; no GPU is required for the current cached replay workflow. Model weights and banks are not included. Run `python scripts/report_r4.py` to regenerate the English report from committed compact evidence without training.

## Repository guide

| Path | Contents |
| --- | --- |
| `configs/` | Free-camera and robot protocols, including frozen Risk-Cost configuration |
| `data/manifests/` | Object IDs, split records, provenance, and collection metadata; **not** the complete RGB dataset |
| `vision/` | ResNet18 recognition, calibration, image preprocessing, uncertainty |
| `policy/` | BC/PPO, offline policy state and training, OOF, fusion, STOP rules |
| `simulation/` | Camera view protocols, dataset collection, offline PPO, Panda robot and visual shifts |
| `integration/` | Closed-loop policy/recognizer coordination, adaptive stopping, cost-aware selection |
| `scripts/` | Data construction, training/evaluation entry points, and R2/R4 analyses |
| `evaluation/` | Metrics, robustness and object-level reports, diagnostic ceilings |
| `docs/results/methodology_v3/` | Compact free-camera evidence and frozen selections |
| `docs/results/r2_phase3_stage3d/` | 54 development + 360 final robot episode rows, comparisons, figures and provenance |
| `runtime_bundle/` | Historical **Windows/Isaac Sim** launchers from the original execution environment; paths are machine-specific |
| `tests/` | Unit and protocol tests retained for the curated research code |

## Installation and execution notes

The original training and robot evaluation used a Windows workstation with an NVIDIA RTX 5070 and Isaac Sim 6.1.0. The project mixes normal Python environments with the Isaac Sim Python runtime. The checked-in Windows launchers and multiple code/config defaults contain paths from that machine; **do not assume they work on a fresh machine without configuration changes**.

For the non-Isaac Python portion, the source requirements are listed in [`requirements.txt`](requirements.txt):

```bash
python -m pip install -r requirements.txt
```

This installation command has **not** been revalidated against the curated snapshot on all platforms. GPU training and robot evaluation additionally require a compatible PyTorch/CUDA setup, Isaac Sim, converted object assets, and checkpoints.

### Free-camera entry point

```bash
python scripts/run_shift_pipeline.py \
  --config configs/methodology_v3.yaml \
  --output-root /path/to/methodology_v3_run \
  --status
```

`--status` only reads run status. To rerun actual stages, first replace the machine-specific paths in the config with valid paths to the prepared RGB data, source renders, and frozen asset manifest. See [Methodology v3 protocol](docs/methodology_v3.md) for the stages and final-test access guard. The curated launcher's default was adjusted to Methodology v3; previously recorded run hashes describe the **original executed revision**, not every subsequent packaging edit.

### Robot experiment and results

The original final-evaluation driver is [`scripts/r2_phase3_stage3d_final_evaluation.py`](scripts/r2_phase3_stage3d_final_evaluation.py); the corresponding analysis script is [`scripts/r2_phase3_stage3d_analysis.py`](scripts/r2_phase3_stage3d_analysis.py).

The original experiment follows a frozen stage-3B → stage-3C → stage-3D configuration chain and requires the upstream checkpoints, stage-3C logs, object assets, and Isaac Sim runtime. Read the [stage-3D result guide](docs/results/r2_phase3_stage3d/README.md) **before** attempting to rerun the robot. The checked-in `episode_results.csv`, aggregated CSV tables, figures, manifests and provenance are intended for direct review even without these external files.

## Reproducibility and provenance

**Included:** executable source, configs and frozen manifests, compact evaluation tables, analysis scripts, figures, and run/provenance metadata.

**Not included in the Git repository:** trained `.pt`/`.pth` checkpoints, raw RGB render banks, converted third-party USD objects, full robot episode logs, and local `outputs/` trees. The absent artifacts prevent fully reproducing the original training and robot runs from a fresh clone alone. No public download URL for these missing artifacts is claimed here.

**Frozen-model dependency:** R2 includes `configs/r2_phase3_stage3b_r3_risk_model.json`, the previously fitted nine-feature risk model used at deployment time. The independent R3 training/diagnostic stream is outside this curated release. Readers interested in retraining the risk model need that separate provenance and workflow.

**Tests:** a basic static syntax/import-path audit of the curated draft checked 169 Python files and found no missing local module paths. Full unit tests, CUDA training, and Isaac Sim execution **have not been rerun on the curated snapshot**. A successful static audit is not an execution test. For this R4 addition, 62 targeted tests passed on Windows with CPU PyTorch, covering the new experiment code, BC training, policy masks, offline replay and the live policy interface. The full curated suite, CUDA training and Isaac Sim were not rerun as part of this contribution.

For the exact original evidence, consult [`docs/results/methodology_v3/evidence.json`](docs/results/methodology_v3/evidence.json), [`docs/results/r2_phase3_stage3d/final_manifest.json`](docs/results/r2_phase3_stage3d/final_manifest.json), and the linked methodology/result documents. Original checksums are provenance for the original experiments; modifications during public packaging can produce different hashes.

## Research limitations

This work evaluates simulated active recognition in one discrete-view robot setting, not hardware deployment or arbitrary-camera manipulation. The robot final-test sample is limited to 30 objects and one run; comparison intervals can be wide. Improving motion efficiency does not by itself establish higher recognition reliability. The non-learning fixed selector is a strong reference and should not be omitted from comparisons.

## License and asset usage

No open-source license is bundled in this snapshot yet. **Do not assume redistribution or reuse rights for third-party objects, renders, or model weights.** Before making a public release, the repository owners should choose a code license and independently verify licenses/attributions for all third-party datasets and assets.
