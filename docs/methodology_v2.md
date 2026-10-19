# Methodology v2: strict OOF features, one oracle, a 2x2 PPO design (2026-10-19)

Methodology v2 changes how policies are trained. It does not change the data, the recognizer,
the rule or the evaluation.

| Kept from diversity v3 | |
| --- | --- |
| Data | The 132-object diversity-v3 data and splits |
| Recognizer | Unchanged recipe |
| Rule | The frozen v4 rule: mean fusion, 0.7-nat stop, two views before the confidence stop, four-view budget |
| Policies | BC and PPO architectures and state representation |
| Reward | The PPO reward |
| Baselines and guards | Baselines and final-test guards |

- **Config:** `configs/methodology_v2.yaml`.
- **Output:** a new root, for example `YCB_Camera_Demo/outputs/methodology_v2_<date>`.
- **Tests:** `tests/test_methodology_v2.py`.
- **Historical results stay as they are.** Diversity-v3 artifacts are not touched. Every new
  option defaults to the old behavior.

## 1. Strict out-of-fold recognizer features

**Old: shared trained ResNet embeddings, then OOF linear heads.** The production recognizer
trains on all 72 training objects. Its 512-d embeddings are then used for every training view.
Only the class probabilities of training views are replaced, by linear heads fitted
instance-disjointly on those embeddings (`policy.oof`, `shift_bank.oof_training_probabilities`).

The heads are out-of-fold, but the backbone that made the embeddings has already seen the
held-out objects. In diversity v3 the training views look far easier than unseen objects do:

| | FRONT-view accuracy | Mean FRONT entropy |
| --- | ---: | ---: |
| Training split | 97.3% | 0.07 nats |
| Validation | 88.9% | 0.37 nats |

This is the probable reason PPO learned to stop after one view.

**New: fold-specific recognizers, then held-out embeddings and probabilities**
(`policy/strict_oof.py`).

1. The training objects are split into the same three class-stratified outer folds as before
   (`make_instance_folds`, seed 20261008): 4 objects per class held out per fold.
2. Stage `oof_recognizers`: each fold trains a recognizer with the unchanged recipe on the other
   two thirds of the training objects. `run_training(..., holdout_instance_ids=...)` drops every
   image of the held-out objects, in all conditions and starts. Early stopping and the
   temperature use the validation split only, which never contains a training object.
3. Stage `strict_bank`: each fold recognizer runs on its held-out objects' training scenes to
   give their calibrated probabilities and 512-d embeddings. The three folds are concatenated
   into `strict_bank/`, a copy of the production bank in which every training scene is replaced
   exactly once. Validation and test scenes are copied unchanged.
4. BC demonstrations, BC training and PPO training read the training split of `strict_bank/`.

**Which recognizer does what:**
- The production recognizer (`recognizer/`) still trains on all training objects. It is the
  only recognizer for validation, the development benchmark and the final test.
- The fold recognizers only build training features. They are never deployed or evaluated.

**PPO also trains on the strict bank.** PPO-BC starts from a BC actor that was normalized and
trained on strict features. Overconfident training features are the likely cause of the
diversity-v3 PPO collapse.

**How leakage is prevented and checked:**
- **Trainer guards.** `run_training` raises in three cases: a held-out ID is not a training
  object, it appears in validation (calibration), or it survives the filter. The fold's recipe
  lists the held-out IDs.
- **Fold records.** Each fold writes `oof_recognizers/fold_<k>_record.json` with:
  - its held-out, recognizer-training and calibration instance IDs;
  - the checkpoint and calibration SHA-256 and the temperature;
  - the seed, the recognizer config and the recipe hash;
  - checks recomputed from the ID lists: held-out not in training, held-out not in calibration,
    training equals the fold's complement, training and calibration disjoint.
- **Assembly.** It refuses outputs from any fold that did not hold the scene out. It requires
  exactly one strict prediction per training scene, and that the folds partition the training
  objects. Before inference it re-hashes each fold checkpoint against its record.
- **Saved bank.** `verify_strict_bank` re-checks every training scene's fold annotation and
  recognizer hash.
- **Report.** `strict_bank/strict_oof_report.json` compares strict against shared-embedding OOF
  on the held-out scenes (accuracy, FRONT entropy, NLL). Labels are read only after everything
  is fixed, and the report is not used for any selection.
- **Kept for reproducibility.** The shared-embedding OOF is unchanged and still fills the
  production bank's training probabilities. `oof_mode: shared` (the default) keeps using it.

Strict OOF supports rendered training scenes only. Configs with `synthetic_shifts: true` must
stay on `shared`.

## 2. One cost-aware oracle for the teacher and the benchmark

Diversity v3 used two different oracles:

| | Cost weight |
| --- | ---: |
| BC teacher | 0 |
| Reported oracle and oracle regret | 0.05 |

With `unified_oracle: true`, the teacher protocol is the benchmark protocol. Both use the
existing one-step objective, uncertainty reduction − 0.05 × normalized movement cost, with STOP
scored 0. Three guards enforce this:
- `stage_protocol` refuses a different `teacher_cost_weight` and records
  `teacher_matches_oracle`.
- `stage_bc` re-checks the teacher protocol before generating demonstrations.
- The benchmark freeze stores both protocols.

A test replays every reachable decision state. It checks that the demonstration teacher and the
benchmark `OraclePolicy` give bit-identical action scores and the same action. It also checks
that the old cost-free teacher really differs, so the test is not vacuous.

## 3–4. PPO initialization and learned STOP: one implementation, two options

`policy/train_ppo.py` and `policy/ppo.py` gain two config options; nothing else forks:

| Option | Values | Effect |
| --- | --- | --- |
| `ppo.init` | `bc` (default) | Actor and embedding normalization loaded from the Full BC checkpoint, exactly as before |
| | `random` | Same 525→128→6 actor with default PyTorch initialization, drawn after `torch.manual_seed(seed)`, so it is deterministic. Normalization is the mean and floored SD (1e-4, the BC default) of every view embedding in the training bank. No BC checkpoint may be passed. The recipe records `bc_checkpoint_dependency: false` and `bc_checkpoint_sha256: null`. |
| `ppo.allow_stop` | `true` (default) | STOP is a policy action, as before |
| | `false` | The actor keeps its six outputs. STOP is masked as illegal in sampling, the PPO loss, KL and greedy selection, so episodes end only by the shared confidence threshold or the four-view budget. |

Details shared by both options:
- **Critic.** It stays zero-initialized.
- **RNG.** Both initializations draw the same RNG, so rollouts start from the same RNG state.
- **Checkpoint metadata.** Checkpoints record `init` and `allow_stop`, and `LearnedPPOPolicy`
  restores the mask from them. Older checkpoints load as `bc` with STOP allowed.

## 5. The 2x2 PPO matrix

`ppo_variants` names four runs. Their `ppo` hyperparameters, seeds (11, 23, 37), training and
validation data, reward, update budget (200) and validation selection rule are identical.
Variants may set only `init` and `allow_stop`, and the config validator rejects anything else.

| Run (method name) | Initialization | Learned STOP |
| --- | --- | --- |
| `ppo_bc` | BC | enabled |
| `ppo_bc_nostop` | BC | disabled |
| `ppo_scratch` | random | enabled |
| `ppo_scratch_nostop` | random | disabled |

What each comparison isolates:
- **`ppo_bc` vs `ppo_scratch`** (and the two NoSTOP runs): what BC initialization contributes.
- **`ppo_bc` vs `ppo_bc_nostop`** (and the two Scratch runs): whether learned stopping helps or,
  as in diversity v3, collapses into stopping after one view.
- **The interaction:** whether BC initialization matters only when the policy may stop.

Each variant trains into `ppo/<name>/` with its own receipt and can be run separately. The
benchmark evaluates all four next to the baselines and Full BC. It refuses to run until every
variant is complete. `selection_frozen.json` records the variant settings, the OOF mode, the
policy bank fingerprint and the unified oracle.

## Config options

| Key | Default | Methodology v2 |
| --- | --- | --- |
| `oof_mode` | `shared` | `strict` |
| `strict_oof.seed` | 20261008 | 20261008 |
| `unified_oracle` | false | true (teacher cost weight 0.05) |
| `ppo.init` / `ppo.allow_stop` | `bc` / true | set per variant |
| `ppo_variants` | none (single method `ppo`) | the four runs above |

## Commands

Run these from `D:\robot_rl\ycb-camera-pilot` with the venv. Pick one new output root and reuse
it for every step:

```powershell
$root = 'D:\robot_rl\YCB_Camera_Demo\outputs\methodology_v2_20261019'
# strict OOF and BC: supplements, production recognizer, production bank, 3 fold recognizers, strict bank, rule, Full BC
.venv\Scripts\python.exe scripts\run_shift_pipeline.py --config configs\methodology_v2.yaml --output-root $root --stage prepare,recognizer,bank,oof_recognizers,strict_bank,protocol,bc
# the four PPO runs (any order; each resumes and is receipted on its own)
.venv\Scripts\python.exe scripts\run_shift_pipeline.py --config configs\methodology_v2.yaml --output-root $root --stage ppo --ppo-variant ppo_bc
.venv\Scripts\python.exe scripts\run_shift_pipeline.py --config configs\methodology_v2.yaml --output-root $root --stage ppo --ppo-variant ppo_bc_nostop
.venv\Scripts\python.exe scripts\run_shift_pipeline.py --config configs\methodology_v2.yaml --output-root $root --stage ppo --ppo-variant ppo_scratch
.venv\Scripts\python.exe scripts\run_shift_pipeline.py --config configs\methodology_v2.yaml --output-root $root --stage ppo --ppo-variant ppo_scratch_nostop
# validation + development benchmark (writes selection_frozen.json; never the final test)
.venv\Scripts\python.exe scripts\run_shift_pipeline.py --config configs\methodology_v2.yaml --output-root $root --stage benchmark
```

Expected cost, from the diversity-v3 run times:

| Step | Estimate |
| --- | --- |
| Recognizer | about 6 min on the GPU |
| Three fold recognizers | about 15 min |
| Supplement re-preparation | a few minutes, 3.6 GB of disk |
| BC | seconds |
| Each PPO variant (three seeds in parallel processes) | about 17 min on the CPU |

The final test stays behind `--stage final --allow-final-test` and is not part of these commands.

## Compatibility notes

- **Defaults are unchanged.** A tiny PPO run and a tiny recognizer run were trained with the
  pre-change code and the new code. Weights, selected update, validation metrics and temperature
  are bit-identical. The diversity-v3 freeze still verifies, and its PPO checkpoints load with
  the old defaults.
- **Old output directories cannot be relaunched.** Completed run directories are bound to code
  hashes, so relaunching a diversity-v3 output directory with this code is refused by design.
  Rerunning a historical config needs a new output root.
- **Two new stages in `--stage all`.** `oof_recognizers` and `strict_bank` are part of
  `--stage all` and are skipped (no output) under `oof_mode: shared`. `--stage` also accepts a
  comma-separated list.
- **PPO job layout.** The PPO job tuple now carries the bank and output paths, so a variant can
  train on `strict_bank/`.
- **Diversity report.** `evaluation/diversity_report.py` now also reports the four variants
  (PPO-vs-BC rows and the 2×2 bootstrap pairs). Regenerating the diversity-v3 report with it
  gives byte-identical files.
- **Dry run before the full run.** All 4,320 diversity-v3 training scenes were found in the
  prepared caches with matching image hashes. Recomputing a fold's embeddings with the
  production recognizer matched the bank to within 5e-5.
- **Results.** The full run is reported in [methodology_v2_result.md](methodology_v2_result.md).
