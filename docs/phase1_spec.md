# Phase 1 specification

## Task and actions

Closed-set active object recognition in Isaac Sim using one movable RGB camera. The ordered discrete action list is `LEFT`, `RIGHT`, `TOP`, `BACK`, `CLOSER`, `STOP`. Policies predict an action, and the simulator maps movement actions to camera poses. Action displacement, current-view encoding, and history encoding are TBD.

The proposed default is `max_views: 4`, including the initial observation. A movement produces one new observation; `STOP` produces none. Legal-action masks use the shared action ordering.

## Interfaces

| Component | Intended contract |
| --- | --- |
| Environment | `reset()` and `step(action)` return an RGB observation; expose current view, visited-view/history mask, and legal-action mask |
| Recognizer | `predict(image)` returns class probabilities, visual embedding, and uncertainty |
| Policy | `select(state)` returns one named action |
| BC model | `forward(embedding, uncertainty, current_view, history_mask, legal_action_mask)` returns masked action logits |
| Controller | Record observations, actions, recognition output, termination reason, and unresolved status |

ResNet18 is pretrained and fine-tuned for closed-set multiclass classification. It returns class probabilities and the 512-dimensional penultimate-layer embedding. OpenCV 5 supplies preprocessing and quality cues. Primary uncertainty is predictive entropy in nats: `U(p) = -sum_i p_i log(p_i)`, with zero-probability terms contributing zero. `1 - max(p)` may be logged as a secondary diagnostic. Calibration, multi-view fusion, and the entropy stop threshold are TBD; all policies share the chosen estimator and fusion rule.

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

The one-step lookahead oracle inspects legal candidate next views in simulation and scores them conceptually as `score(a) = uncertainty_reduction(a) - lambda * movement_cost(a)`. The movement-cost definition, lambda, and expert STOP rule are TBD. It supplies BC demonstrations and expert/upper-bound diagnostics. This privileged one-step reference is not a deployable policy or a globally optimal planner.

The heuristic uses current and past information. It cannot inspect future candidate images and remains distinct from the oracle. Its exact rule is TBD. Random selection samples legal actions under the same stopping protocol; its STOP sampling convention is TBD.

## Data and evaluation

Split by 3D object instance into train, validation, and unseen test partitions. Each instance belongs to one partition; train and unseen-test partitions are disjoint. Templates live in `data/manifests/`.

Conditions are IID/normal, low light, partial occlusion, and unseen object instance. Core metrics are final recognition accuracy, average views, Success@K, total movement cost, uncertainty reduction/information gain per view, OOD performance drop, Expected Calibration Error, and expert-action agreement and/or one-step oracle regret where applicable. Proposed K values are 1, 2, and 4. Seed list, shift severities, and ECE binning are TBD. Success@K means correct, sufficiently confident recognition within K observed views under the shared threshold.

Random, Heuristic, BC, and later PPO share the object set, starting viewpoints, action space, view budget, classifier, uncertainty estimator, and movement-cost definition. Repeat across instances, starts, and seeds; report mean ± standard deviation where appropriate. Detailed evaluation definitions are in [experiment_plan.md](experiment_plan.md).

## Fixture boundary

The CPU demo adapts the earlier three-view binary fixture to named actions. Its two class probabilities, two-element embedding, BGR images, toy view encoding, and explicit entropy threshold exercise the interfaces. Main YAML files specify the research plan; legacy settings are nested under `legacy_test_fixture`. These YAML files are planning defaults, not a runtime launcher for Isaac Sim or training.
