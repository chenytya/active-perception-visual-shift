# Dataset and evaluation protocol

## Data and splits

Use closed-set object classes represented by multiple 3D object instances. Partition **3D instances**, not individual rendered images: training instances, validation instances, and unseen test instances. No image of one instance may appear in both training and unseen-instance test sets. Select class coverage for each split so unseen-instance testing is still closed-set recognition. Generate multiple camera starts and repeated observations for each instance. Fix and record instance IDs, starts, lighting, occlusion settings, image processing, and random seeds.

Use IID or normal visual conditions for the in-distribution reference and evaluate low light, partial occlusion, and unseen instances as separate shifts. Low-light and occlusion conditions must be defined reproducibly; avoid changing several factors at once in a single named shift. Train/fine-tune ResNet18 on the training split and use validation instances for hyperparameters, stop threshold, and calibration. Hold unseen test instances out of all tuning and expert-demonstration generation.

## Matched policy comparisons

All methods use the **same object set, starting viewpoints, discrete action space, view budget, classifier, uncertainty estimator, and camera movement-cost definition**. Phase 1 compares random, heuristic, and BC policies. A one-step lookahead oracle may inspect all candidate next views in simulation to select the best action by expected uncertainty reduction minus movement cost. Use it for BC demonstrations and optional upper-bound diagnostics, never as an ordinary deployable test policy. The existing fixed-view helper may remain as an optional diagnostic control, outside the required three-policy comparison.

Phase 2 adds PPO and compares PPO with BC under identical inputs, backbone, actions, and IID/OOD tests. Also report environment interaction samples, training time/compute, and learning curves. Phase 3, only after earlier phases stabilize, compares task-agnostic and task-conditioned policies on `IDENTIFY` and `INSPECT_FEATURE` under a defined task-specific success criterion.

## Metrics and definitions

| Measure | Planned reporting |
| --- | --- |
| Final recognition accuracy | Correct class at termination; also report unresolved or abstained episodes separately |
| Average number of views | Initial view plus subsequent observations; state whether `STOP` consumes an action but no view |
| Success@K | Fraction with correct, sufficiently confident recognition within K observed views; report K and threshold |
| Total camera movement cost | Sum of predeclared transition costs; never infer cost from view count alone |
| Information gain | Uncertainty before minus after each newly observed view; report per view and aggregate |
| OOD performance drop | IID metric minus each shift metric under the same protocol |
| Calibration | Expected Calibration Error on final class confidence, with fixed binning; report calibration by condition |
| Oracle diagnostics | Expert-action agreement on held-out states and/or regret against the same one-step oracle objective, where applicable |

Repeat across object instances, starts, and random seeds. Report mean ± standard deviation where appropriate, paired by matched episodes for policy comparisons, with per-shift results and failure cases. State how `STOP`, invalid actions, budget exhaustion, and uncertain outcomes count in every metric. Use test labels for scoring only.

## Validation structure and ablations

1. **Policy comparison:** random versus heuristic versus BC in Phase 1; add PPO in Phase 2.
2. **Robustness evaluation:** IID versus low light, occlusion, and unseen instances using the same conditions for every compared policy.
3. **Ablations:** test only components we propose or alter. The planned BC study is vanilla BC, BC + uncertainty, BC + view history, and BC + uncertainty + view history. Keep model capacity, training demonstrations, splits, starts, and budget comparable to isolate the added inputs. Emphasize effects under distribution shift.

These are analyses across the project, not three mandatory validation levels repeated in every phase. The current synthetic binary fixture is only an interface check and must not be used to support these research claims.
