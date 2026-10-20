# Dataset and evaluation protocol

Interface definitions and proposed defaults are in [phase1_spec.md](phase1_spec.md). The initial budget is four views, counting the first observation, with proposed Success@K values 1, 2, and 4.

## Data and splits

Use the six closed-set labels in the fixed order `mug`, `bottle`, `can`, `bowl`, `camera`, `laptop`, as defined in `configs/experiment.yaml`. Here `camera` is an object category, separate from the movable RGB sensor. Each class needs multiple independent 3D models. Partition **3D instances** into disjoint training, validation, and unseen test sets, and render images within each partition. Keep every class represented in each split so unseen-instance testing remains closed-set recognition. Rotating, recoloring, or copying one 3D model does not make a new instance. Generate multiple camera starts and repeated observations for each instance. Fix and record instance IDs, starts, lighting, occlusion settings, image processing, and random seeds.

Choose starts and candidate views that test the planned cues: mug handle hidden versus visible; bottle mouth, neck, and body; can outline versus bottle or cup-like shapes; bowl opening from above; distinct faces of the camera object; and laptop screen/keyboard versus its back or side. Keep each laptop's lid at a fixed opening angle during capture so camera movement, rather than a changing object pose, explains the view difference.

Use IID or normal visual conditions for the in-distribution reference and evaluate low light, partial occlusion, and unseen instances as separate shifts. Define reproducible low-light and occlusion conditions and vary one factor per named shift. Train/fine-tune ResNet18 on the training split and use validation instances for hyperparameters, stop threshold, and calibration. Reserve unseen test instances for final evaluation.

## Matched policy comparisons

All methods use the **same object set, starting viewpoints, discrete action space, view budget, classifier, uncertainty estimator, and camera movement-cost definition**. Phase 1 compares random, heuristic, and BC policies. A one-step lookahead oracle may inspect all candidate next views in simulation to select the action with the largest resulting reduction in fused predictive entropy minus movement cost. Use its decisions for BC demonstrations and expert-reference diagnostics. The existing fixed-view helper provides an optional diagnostic control.

Phase 2 adds PPO and compares PPO with BC under identical inputs, backbone, actions, and IID/OOD tests. Also report environment interaction samples, training time/compute, and learning curves. Phase 3 compares task-agnostic and task-conditioned policies on `IDENTIFY` and `INSPECT_FEATURE` under a defined task-specific success criterion.

## Metrics and definitions

| Measure | Planned reporting |
| --- | --- |
| Final recognition accuracy | Correct class at termination; also report unresolved or abstained episodes separately |
| Average number of views | Initial view plus subsequent observations; `STOP` adds no observation |
| Success@K | Fraction with correct, sufficiently confident recognition within K observed views; report K and threshold |
| Total camera movement cost | Sum of predeclared transition costs |
| Information gain | Uncertainty before minus after each newly observed view; report per view and aggregate |
| OOD performance drop | IID metric minus each shift metric under the same protocol |
| Calibration | Expected Calibration Error on final class confidence, with fixed binning; report calibration by condition |
| Oracle diagnostics | Expert-action agreement on held-out states and/or regret against the same one-step oracle objective, where applicable |

Repeat across object instances, starts, and random seeds. Report mean ± standard deviation where appropriate, paired by matched episodes for policy comparisons, with per-shift results and failure cases. Report policy STOP, confidence-threshold termination, budget exhaustion, and no-legal-action termination separately, with an independent unresolved outcome flag. Test labels provide final evaluation scores.

## Validation structure and ablations

1. **Policy comparison:** random versus heuristic versus BC in Phase 1; add PPO in Phase 2.
2. **Robustness evaluation:** IID versus low light, occlusion, and unseen instances using the same conditions for every compared policy.
3. **Ablations:** compare the proposed BC inputs. The planned BC study is vanilla BC, BC + uncertainty, BC + view history, and BC + uncertainty + view history. Keep model capacity, training demonstrations, splits, starts, and budget comparable to isolate the added inputs. Emphasize effects under distribution shift.

The current synthetic binary fixture checks interfaces; reported research results will use the instance-disjoint dataset.
