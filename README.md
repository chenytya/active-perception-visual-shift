# Learning Next-Best-View Policies under Visual Distribution Shift

*A comparison of heuristic, imitation-learning, and reinforcement-learning approaches for uncertainty-aware active object recognition*

This is our ECE 780T Robot Learning project and the research core for a possible OpenCV AI Competition 2026 submission. Our question is: **How do non-learning, imitation-learning, and reinforcement-learning viewpoint-selection policies perform under visual distribution shift?** The project contributes a controlled comparison, robustness analysis, and tested method improvements.

## Plan

| Phase | Work | Priority |
| --- | --- | --- |
| 1 — Core system | Random and heuristic policies, one-step lookahead oracle for demonstrations, Behavioral Cloning (BC), IID and shift evaluation | Complete — [results](docs/phase1_results.md) |
| 2 — RL comparison | PPO versus BC with the same observations, actions, visual backbone, uncertainty, and evaluation protocol | Pilot complete — [results](docs/ppo_pilot_result_zh.md) |
| 3 — Task-aware views | Compare task-agnostic and task-conditioned policies for `IDENTIFY` and `INSPECT_FEATURE` | 504-image keystructure visibility pilot |

**Research questions:** (1) Do BC-selected views improve recognition, view efficiency, and movement cost relative to random and heuristic policies? (2) How do these methods and their uncertainty estimates hold up under low light, partial occlusion, and unseen object instances? (3) Later, how does PPO compare with BC in performance, robustness, sample efficiency, and training cost? (4) Later, does task conditioning change which views are useful? Phase 3 focuses on task-specific visual evidence for recognition and feature inspection.

## Planned system

One movable RGB camera in Isaac Sim → multi-view images → OpenCV 5 preprocessing and visual-quality cues → pretrained ResNet18 fine-tuned for closed-set object classification → class probabilities and visual embedding → uncertainty estimate → next-best-view action → camera move and new observation → `STOP` when sufficiently confident or the view budget is exhausted. Start with discrete `LEFT`, `RIGHT`, `TOP`, `BACK`, `CLOSER`, `STOP` actions.

| Component | Role |
| --- | --- |
| Recognizer and uncertainty estimator | Produce class probabilities, embedding, and uncertainty from current and past observations; calibrate on validation instances |
| Privileged one-step entropy-reduction Oracle | Inspect the actual candidate next view in the offline bank and choose the largest resulting reduction in fused predictive entropy minus movement cost (one-step greedy; no ground truth; not optimal and not an upper bound); provides BC demonstrations and an expert reference |
| BC policy | Learn discrete actions from the observed state. Methodology v3 uses the 531-d state: latest view embedding (512), fused class probabilities (6), fused predictive entropy (1), current view (6) and view history (6); the legal-action mask restricts the outputs and is not a network input. Earlier phases used the 525-d state without the probabilities |
| PPO policy | The same state, normalization and action interface as BC; four separate conditions (BC or random initialization × learned STOP on or off) |
| Evaluation | Apply shared scenes, starts, budgets, classifier, uncertainty, and cost definition to each policy |

Isaac Sim is accessed through an environment adapter. The proposed budget is four views, including the initial observation. Record the stop reason and remaining uncertainty separately; details are in the Phase 1 specification.

## Evaluation

Split rendered data by **3D object instance**. Train, validation, and unseen-test instances are disjoint. Compare policies on the same object set, starting viewpoints, discrete actions, view budget, classifier, uncertainty estimator, and movement-cost definition. Evaluate IID, low light, partial occlusion, and unseen instances over multiple instances, starts, and seeds; report mean ± standard deviation where appropriate.

Measure final recognition accuracy, average views, Success@K, total movement cost, uncertainty reduction per view, OOD performance drop, calibration such as Expected Calibration Error, and oracle regret or expert-action agreement where applicable. Use policy comparisons and robustness tests across the project. The BC ablation compares vanilla BC, BC + uncertainty, BC + view history, and full BC. Current view is included in every variant, and the legal-action mask is shared. Implementation contracts and proposed defaults live in [the Phase 1 specification](docs/phase1_spec.md); detailed evaluation definitions are in [the experiment plan](docs/experiment_plan.md).

## Current state and workstreams

The CPU demo adapts the earlier binary defect fixture to named actions and predictive entropy. The Isaac Sim RGB adapter, fixed six-class dataset and trained ResNet18 recognizer are available: see [recognizer training](docs/resnet18_training.md) and [validation results](docs/resnet18_training_result.md). The offline four-view loop includes frozen features, observed probability fusion, oracle demonstrations, random/coverage baselines, four BC variants and matched evaluation. PPO training and full matched robustness evaluation are implemented. The consolidated Phase 1 comparison of random, heuristic, oracle and the four BC variants under normal light, low light and occlusion is in [Phase 1 results](docs/phase1_results.md), with compact evidence under `docs/results/phase1/`. See also the [current roadmap and delivery status](docs/project_roadmap_zh.md), [BC architecture](docs/nbv_bc_training.md), and the historical [first BC run](docs/nbv_bc_result.md). `configs/bc.yaml` and `configs/ppo.yaml` configure the policy experiments.

[Methodology v3](docs/methodology_v3.md) (2026-10-20, `configs/methodology_v3.yaml`) is the standardized protocol for the final study. It is implemented and tested, but not yet run end to end, so it has no results yet.
- **Object roles:** 72 train, 12 new `recognizer_val`, 12 new `calibration` and 18 `policy_val` objects, all Normal only, each set used for one selection role. Low light and occlusion are evaluation only.
- **Training features:** strict out-of-fold features for policy training.
- **Costs:** a single movement-cost coefficient of 0.02.
- **Policy state:** a 531-d belief state (embedding, fused class probabilities, entropy, view one-hot, history).
- **PPO:** one embedding normalization for BC and all four PPO variants.
- **Ceiling:** an evaluation-only clairvoyant task-utility ceiling.

[Methodology v2](docs/methodology_v2.md) (2026-10-19, `configs/methodology_v2.yaml`) adds three changes to the diversity-v3 pipeline, all off by default:
- Strict out-of-fold recognizer features for BC and PPO training, from fold-specific recognizers.
- One cost-aware one-step oracle shared by the BC teacher and the benchmark.
- A 2×2 PPO design: BC or random initialization × learned STOP on or off.

[Results](docs/methodology_v2_result.md):
- **Development benchmark.** Masking learned STOP made PPO beat BC on every seed. The best
  variant came within 1 utility point of the fixed sequence.
- **Final test (30 untouched objects, its third use).** That advantage does not hold:
  - no PPO variant beats the fixed sequence;
  - learned STOP vs no STOP is within noise;
  - no methodology-v2 policy improves on the diversity-v3 Full BC;
  - random view selection remains the most accurate method.
- **BC ablation.** The cost-aware one-step teacher, more than the strict features, is what
  collapses Full BC to FRONT-only behavior.

Evidence is under `docs/results/methodology_v2/`.

The [diversity v3 experiment](docs/diversity_v3_result.md) (2026-10-19; plan in [diversity_v3_plan.md](docs/diversity_v3_plan.md)) expands the dataset to 132 objects: 72 train, 18 validation, the 12 v2 test objects as a repeated development benchmark, and 30 new final-test objects behind an explicit `--allow-final-test` guard. It renders 19,440 new Isaac Sim images, then retrains the recognizer, Full BC and PPO under the frozen v4 rule. On the untouched final test, more diversity raises single-view accuracy from 83–86% to 90–91% and every method's accuracy by 4–10 points. The development-benchmark ranking (the fixed sequence first) does not carry over to the 30 new objects, where Fixed and BC are within noise and random selection is most accurate. PPO equals BC because validation kept its BC initialization. Evidence under `docs/results/diversity_v3/`.

The [shift-robust v4 experiment](docs/shift_v4_result.md) (2026-10-13; plan in [shift_v4_plan.md](docs/shift_v4_plan.md)) renders real low-light and occlusion groups for all training and validation instances in Isaac Sim (1,680 groups, 10,080 images, paired with the existing normal starts) and retrains on them: against v3, Full BC gains 5.8 and 5.3 points and PPO 9.4 and 9.7 points under real low light and occlusion, PPO stops regressing below BC, and validation tracks test twice as closely; the scene-blind fixed sequence is still the best method and one test mug remains unrecognized. Evidence under `docs/results/shift_v4/`.

The [shift-robust v3 experiment](docs/shift_v3_result.md) (2026-10-13; plan in [shift_v3_plan.md](docs/shift_v3_plan.md)) retrains the recognizer with augmentation, adds synthetic low-light and occlusion conditions for training and validation, selects the stopping and fusion rules on validation only, and retrains BC and PPO; real low-light and occlusion accuracy rises by 8 to 15 points for every method, BC gains 10 and 8 points, PPO regresses, and the fixed sequence remains the best method. Launch with `D:\robot_rl\YCB_Camera_Demo\run_shift_v3.ps1`; evidence under `docs/results/shift_v3/`.

A follow-up [investigation of BC and PPO training](docs/bc_ppo_investigation.md) (2026-10-13) locates the shifted-condition ceiling in the frozen recognizer and the shared confidence stop, registers a fixed-sequence baseline that beats both learned policies under occlusion, and shows that a ten-times-longer PPO budget (`configs/ppo_long.yaml`) gives the best learned policy under normal and low light; compact evidence is under `docs/results/benchmark_v2_20261013/`.

Main configs record the executed Phase 1 protocol: a four-view budget, the 0.7 nat validation-selected stop threshold, mean fusion of calibrated probabilities, radius-normalized travel cost and the 0.05 oracle cost weight; `docs/phase1_spec.md` explains each choice. Legacy synthetic values are nested under `legacy_test_fixture`; the demo uses explicit fixture defaults. The [v2 collection protocol](docs/collection_v2.md) defines 60 independent models, frozen 6/2/2 per-class instance splits, and 1200 direct six-view groups / 7200 RGB images. Training and validation use normal light; test includes matched normal, low-light, and occlusion conditions. The [earlier first batch](docs/six_class_collection.md) is preserved separately. Instance splits refer to local assets and images outside Git. CPU tests run in GitHub Actions. See [CONTRIBUTING.md](CONTRIBUTING.md) for the short branch workflow.

The four workstreams are Simulation & Data (`simulation/`), Vision & Uncertainty (`vision/`), Active Perception / Imitation Learning (`policy/`), and Evaluation & Integration (`evaluation/`, `integration/`).

### Issue #3 completion experiment

[BC v2](docs/issue3_oof_training.md) generates instance-disjoint three-fold
demonstrations, with nested calibration and frozen ImageNet feature verification.
Nine classifier heads, twelve BC runs and 12000 matched episodes are complete.
Training decisions increased from 351 to 6668 and now cover all six classes;
shifted recognition accuracy declined while view counts fell. See the
[results and Issue #3 acceptance evidence](docs/issue3_oof_result_zh.md).
The first experiment is preserved. This remains an offline replay benchmark;
the previously evaluated test set is explicitly a repeated benchmark.

[Follow-up diagnosis](docs/issue3_diagnosis_zh.md) separates stopping mistakes,
teacher correctness and effective sample size using training/validation only.
It adds an always-STOP reference and six controlled BC subset fits; existing
models remain unchanged. Launch with `scripts/run_issue3_diagnostics.py`.

[Bounded BC improvement loop](docs/rsi_bc_loop.md) is complete and closed at the
user's request. Its retained and rejected candidates remain preserved; its
heartbeat stays paused. The scripts document the historical controlled experiment.

[BC-initialized PPO pilot](docs/ppo_pilot_result_zh.md) completes three fixed-seed
training runs using the same four-view replay and observed state. PPO improves
validation accuracy and observation cost against matched BC/random baselines.
Run `scripts/run_ppo_pipeline.py`; completed artifacts are checked before reuse.
Results remain development evidence from reused validation scenes.

[Roadmap completion](docs/roadmap_completion_plan.md) adds matching cost0 BC
ablations, 10,080 full benchmark replays, and a task-aware pilot on 504 visually
reviewed candidate images. `scripts/run_roadmap_stage.ps1 -Stage robustness`
or `-Stage task_views` runs the corresponding stage; `-Status` reads progress.
`scripts/run_live_policy_pilot.py` is the separate actual Isaac RGB identification
smoke test, with a CPU recognizer/policy worker and observed probability fusion.
Its integration evidence does not replace formal task feature evaluation.

```bash
python -m pip install -r requirements.txt
python -m integration.demo
python -m pytest -q
```

For the hackathon, the same core can be presented as an agentic active-vision system that chooses another view when the current image is ambiguous. The hackathon presentation may include substantive OpenCV 5 use, meaningful AWS integration, a polished visual demo, a concrete application, quantitative comparisons, and failure-case visualizations.
