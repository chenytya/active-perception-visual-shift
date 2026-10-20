# BC training and architecture

The next stage after ResNet18 is Phase 1 behavioral cloning, followed by Phase 2
PPO. BC learns from a one-step oracle's action choices. PPO will learn a policy
from interactions and a separately specified reward; it has not been implemented.

## Current data flow

1. Load each complete six-view group from the verified prepared RGB dataset.
2. Freeze the selected ResNet18 and its validation temperature. Cache six-class
   probabilities and 512-dimensional visual features for each candidate.
3. Start at FRONT. Reveal one observation at a time, averaging the probabilities
   of observed views. Its entropy is the shared uncertainty measure.
4. Build policy state from the current image's feature, fused entropy, current
   view and visited views. The full state has 525 learned inputs.
5. MLP: 525 -> 128 -> ReLU -> 6 action scores for full BC. Other variants omit
   entropy and/or visited-mask inputs. The legal mask suppresses repeated views.
6. Select LEFT/RIGHT/TOP/BACK/CLOSER/STOP. These select named absolute candidates,
   not camera turns relative to the latest pose. Up to four images including FRONT.
7. Shared entropy stopping, policy STOP, or budget ends recognition. Save the
   final class, uncertainty, actual travel cost, and the complete observed trace.

The oracle alone can peek at candidate next-view predictions. It labels actions
using entropy reduction minus 0.05 times distance normalized by camera radius.
STOP has zero score. Real labels are excluded from oracle decisions and policy
inputs. This privileged reference is not guaranteed to maximize accuracy.

## Code locations

- `policy/feature_bank.py`: verified frozen recognizer cache.
- `policy/offline.py`: replay, fusion, stopping, oracle, baselines, demonstrations.
- `policy/behavioral_cloning.py`, `policy/train_bc.py`: MLP, four input variants,
  CPU training, validation selection, inference and resumable checkpoints.
- `policy/pipeline.py`: development then frozen selection then test evaluation.
- `evaluation/bc_report.py`: trace-derived metrics, paired conditions and plots.
- `scripts/run_bc_pipeline.py`: command-line entry point.
- `configs/bc.yaml`: executable settings for this experiment. Earlier policy YAML
  describes the initial interface plan; use this executable configuration now.

## Run locally

Double-click `D:\robot_rl\YCB_Camera_Demo\RUN_BC_PIPELINE.bat`.
The wrapper calls the source worktree at `D:\robot_rl\ycb-camera-pilot`.
PowerShell and batch copies are also versioned under `runtime_bundle/`.

```powershell
& 'D:\robot_rl\ycb-camera-pilot\.venv\Scripts\python.exe' `
  'D:\robot_rl\ycb-camera-pilot\scripts\run_bc_pipeline.py' `
  --prepared-dir 'D:\robot_rl\YCB_Camera_Demo\prepared\resnet18_rgb224_v1' `
  --recognizer-dir 'D:\robot_rl\YCB_Camera_Demo\outputs\resnet18_baseline_seed42_final' `
  --output-dir 'D:\robot_rl\YCB_Camera_Demo\outputs\nbv_bc_seedset_v1' --device cuda
```

Read `status.json` and `console.log` in the output directory while running.
Per-run logs are `models/<variant>/seed_<seed>/training.log`. GPU is only used for
feature extraction; cached-feature MLP training runs on CPU. No Isaac UI required.

## Reproducibility and outputs

The bank records classifier/calibration/data/code hashes. Demonstrations enumerate
reachable states of train and validation groups separately. Normalization uses
training features only. Four variants x seeds 11/23/37 produce 12 selected models.
Minimum validation action cross entropy selects each checkpoint. The stopping
threshold is chosen from validation; actual values are written to `protocol.json`.

`selection_frozen.json` is written before the first held-out test rollout. The
same test instances and starts appear under normal, low-light and occluded
conditions; random policies also use paired random streams. Every test instance
is unseen. An additional FRONT-only diagnostic uses one observation.

- `feature_bank/`: probabilities, embeddings, actual poses and provenance.
- `train_demonstrations.npz`, `val_demonstrations.npz`, `demonstrations.json`:
  expert targets, decision inputs, scores and action distribution.
- `models/<variant>/seed_<seed>/`: best.pt, last.pt, metrics.csv, status and logs.
- `episodes.jsonl`: all observed views, probabilities, decisions and movement.
- `reports/`: per-seed metrics, mean/sample-SD summaries, per-instance results,
  paired shift drops, policy comparison, learning curves and example trajectories.
- `summary.json`, `complete.json`: actual results and checked artifact hashes.

Run the same command to resume. Changed recipes require an independent output
directory. Completed runs verify recorded artifacts and return. A corrupted
checkpoint fails explicitly. An interruption between replacing best and last
checkpoints can also fail explicitly rather than recover silently.

Calibration of individual views does not establish calibration after fusion.
Inspect final ECE and wrong confident stops. This is a discrete offline experiment;
continuous-motion safety and online Isaac latency remain future validation work.
