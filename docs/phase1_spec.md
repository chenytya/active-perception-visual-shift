# Phase 1 specification

Status (2026-10-13): Phase 1 is complete. Every placeholder in the original plan
below has been replaced by the decision that was actually executed; the design
rationale is in [nbv_bc_design.md](nbv_bc_design.md), the executable settings in
`configs/bc.yaml`, and the final matched comparison in
[phase1_results.md](phase1_results.md).

## Task and actions

Closed-set active object recognition in Isaac Sim using one movable RGB camera. The ordered discrete action list is `LEFT`, `RIGHT`, `TOP`, `BACK`, `CLOSER`, `STOP`. Policies predict an action, and the simulator maps movement actions to camera poses. Movement actions select absolute named poses in the scene's original camera frame, not turns relative to the latest pose: the cardinal views sit one camera radius from the object center and `CLOSER` sits on the `FRONT` bearing at half the radius (`simulation/camera_views.py`). The current view is a six-dimensional one-hot over `FRONT, LEFT, RIGHT, TOP, BACK, CLOSER`, and history is the six-dimensional visited mask over the same order.

The proposed default is `max_views: 4`, including the initial observation. A movement produces one new observation; `STOP` produces none. Legal-action masks use the shared action ordering.

The closed-set recognition labels, in class-index order, are `mug`, `bottle`, `can`, `bowl`, `camera`, and `laptop` (indices 0–5). `camera` here means a camera-shaped object being recognized; it is separate from the movable RGB sensor. `configs/experiment.yaml` is the single source for this order, and the vision configuration points to it.

| Class | View-dependent recognition cue |
| --- | --- |
| `mug` | A handle may be hidden from one side and revealed by another view. |
| `bottle` | The mouth, neck, and body shape distinguish it across views. |
| `can` | Its outline can be confused with a bottle or cup from a limited view. |
| `bowl` | The top opening is most apparent from an elevated view. |
| `camera` | Different faces of the camera object reveal different identifying features. |
| `laptop` | Keep the lid at a fixed opening angle; screen and keyboard views differ from the back/side. |

## Interfaces

| Component | Intended contract |
| --- | --- |
| Environment | `reset()` and `step(action)` return an RGB observation; expose current view, visited-view/history mask, and legal-action mask |
| Recognizer | `predict(image)` returns class probabilities, visual embedding, and uncertainty |
| Policy | `select(state)` returns one named action |
| BC model | `forward(embedding, uncertainty, current_view, history_mask, legal_action_mask)` returns masked action logits |
| Controller | Record observations, actions, recognition output, termination reason, and unresolved status |

ResNet18 is pretrained and fine-tuned for closed-set multiclass classification. It returns class probabilities and the 512-dimensional penultimate-layer embedding. OpenCV 5 supplies preprocessing and quality cues. Primary uncertainty is predictive entropy in nats: `U(p) = -sum_i p_i log(p_i)`, with zero-probability terms contributing zero. `1 - max(p)` may be logged as a secondary diagnostic. Calibration is a single temperature fitted on validation instances only and bound to the checkpoint hash. Multi-view fusion is the arithmetic mean of the calibrated probabilities of the observed views, and the entropy is computed on that fused vector. The shared stop threshold is 0.7 nats, selected on 2026-10-08 from validation single-view outputs only (grid 0.0 to 0.8; highest coverage with at least 30 views and at least 95% empirical accuracy); each run records the value it used in `protocol.json`. All policies share this estimator, fusion rule, and threshold.

The full BC state contains visual embedding, uncertainty, current viewpoint representation, visited-view/history mask, and legal-action mask. BC outputs one of the six discrete actions.

| BC variant | Learned inputs |
| --- | --- |
| Vanilla BC | Embedding + current view |
| BC + uncertainty | Embedding + current view + uncertainty |
| BC + view history | Embedding + current view + history |
| Full BC | Embedding + current view + uncertainty + history |

Apply the legal-action mask consistently to every variant. It is common action validation rather than an ablation component.

## Stopping and outcomes

| Termination reason | Meaning |
| --- | --- |
| `policy_stop` | The policy selected `STOP` |
| `confidence_threshold` | The shared confidence/entropy stopping rule was met |
| `budget_exhausted` | The observation count reached `max_views` |
| `no_legal_action` | The environment supplied an empty legal-action set |

`unresolved` is an outcome flag: the final uncertainty remains above the shared threshold. It is independent of the termination reason; a policy STOP or exhausted budget can have an unresolved result. Budget exhaustion records `budget_exhausted`, with no synthetic STOP action or human-intervention assumption. The controller checks the budget before requesting another action, so the final allowed observation can be resolved while retaining the budget stop reason. `STOP` remains legal where a policy can end an episode.

## Oracle and heuristic

The one-step lookahead oracle inspects legal candidate next views in simulation and scores them conceptually as `score(a) = uncertainty_reduction(a) - lambda * movement_cost(a)`. Movement cost is the Euclidean distance in meters between the recorded camera positions, normalized by the scene's camera radius; lambda is 0.05 on the normalized cost. `STOP` scores zero, the oracle stops unless some legal movement scores above zero, and ties between movements follow action order. It supplies BC demonstrations and expert-agreement and regret diagnostics; it is one-step greedy, not an upper bound. This privileged one-step reference is not a deployable policy or a globally optimal planner.

The heuristic uses current and past information. It cannot inspect future candidate images and remains distinct from the oracle. The implemented rule is the coverage policy in `policy/offline.py`: choose the legal view whose bearing is farthest, by angle, from its nearest already-observed bearing, and select `STOP` only when no movement remains legal. Random selection samples uniformly among legal movements and likewise selects `STOP` only when none remains. Both run under the shared confidence stop and view budget, so in practice they are terminated by the threshold or the budget rather than by their own `STOP`.

## Data and evaluation

Use multiple independent 3D models for each of the six classes. Split by 3D object instance into train, validation, and unseen test partitions, with every class represented in each partition. Each instance belongs to one partition; train and unseen-test partitions are disjoint. Rotating, recoloring, or copying one model does not create a new instance. Templates live in `data/manifests/`.

Conditions are IID/normal, low light, partial occlusion, and unseen object instance. Core metrics are final recognition accuracy, average views, Success@K, total movement cost, uncertainty reduction/information gain per view, OOD performance drop, Expected Calibration Error, and expert-action agreement and/or one-step oracle regret where applicable. Proposed K values are 1, 2, and 4. The v2 capture base seed is 20261007, with 20 stratified training starts and ten validation/test starts per model. Each shift has one fixed severity, defined in `configs/collection_v2.yaml`: low light scales both scene lights by 0.1 with automatic exposure off, and partial occlusion places one occluder, fixed in world space per scene, in front of the object (width 0.35, height 0.7, forward offset 0.75, and lateral offset 0.22 as fractions of the normalized object size). ECE uses 15 equal-width confidence bins on the final fused prediction. Success@K means correct, sufficiently confident recognition within K observed views under the shared threshold.

Random, Heuristic, BC, and later PPO share the object set, starting viewpoints, action space, view budget, classifier, uncertainty estimator, and movement-cost definition. Repeat across instances, starts, and seeds; report mean ± standard deviation where appropriate. Detailed evaluation definitions are in [experiment_plan.md](experiment_plan.md).

## Fixture boundary

The CPU demo adapts the earlier three-view binary fixture to named actions. Its two class probabilities, two-element embedding, BGR images, toy view encoding, and explicit entropy threshold exercise the interfaces. Main YAML files specify the research plan; legacy settings are nested under `legacy_test_fixture`. These YAML files are planning defaults, not a runtime launcher for Isaac Sim or training.

The [v2 dataset](collection_v2.md) provides real Isaac Sim RGB renders from 60 independent models, frozen six/two/two per class, with 1200 direct offline six-view groups and 7200 images. Training and validation use normal lighting; unseen test models have matched normal, low-light, and partial-occlusion scenes. The offline six-view API is independent of the four-observation recognition budget. The earlier 18-model pilot and CPU fixture remain separate. Classifier training and recognition-policy evaluation are subsequent steps.
