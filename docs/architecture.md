# Planned architecture

## Perception and control loop

Isaac Sim → one movable RGB camera → multi-view RGB observation → OpenCV 5 preprocessing and visual quality cues → pretrained ResNet18 fine-tuned for closed-set object classification → class probabilities and visual embedding → uncertainty estimator → next-best-view policy → camera action → new observation. The controller emits `STOP` when calibrated confidence meets a chosen threshold or the view budget is exhausted. At the budget limit it records whether the decision remained uncertain; it must not silently turn a low-confidence guess into a success.

The camera is **one movable sensor**, not several simultaneous cameras. The initial discrete actions are `LEFT`, `RIGHT`, `TOP`, `BACK`, `CLOSER`, and `STOP`. The simulator adapter maps legal actions from the current pose to the next camera pose and RGB observation, and supplies movement cost. Invalid or unreachable actions are masked. Isaac Sim is the planned source of research observations; keep it behind an adapter so the policy and evaluation interfaces do not depend on simulator APIs.

## Component boundaries

| Component | Inputs and outputs | Phase |
| --- | --- | --- |
| Simulation & Data | Object instance and camera pose/action → RGB view, legal actions, camera cost; labels available to training/evaluation only | 1 |
| Recognizer | Preprocessed RGB view → closed-set class probabilities and visual embedding using fine-tuned ResNet18 | 1 |
| Uncertainty estimator | Class probabilities (and optional calibrated outputs) → uncertainty score; fit calibration on validation data only | 1 |
| Oracle / one-step lookahead expert | Simulation-only access to all legal candidate next views → expert action maximizing expected uncertainty reduction minus a specified movement-cost weight | 1 training/reference |
| BC policy | Visual embedding, uncertainty, view history/action mask → next discrete action or `STOP`; trained from oracle demonstrations | 1 |
| PPO policy | Same observation, action, backbone, uncertainty, and legal-action interface as BC → action or `STOP` | 2 stretch |
| Task-conditioned policy | Same interface with `IDENTIFY` or `INSPECT_FEATURE` task input → action or `STOP` | 3 future |
| Evaluation framework | Matched scene instances, starts, seeds, budgets, classifier, uncertainty, action space, and costs → policy/shift metrics and ablations | 1–3 |

The oracle's candidate-view observations and labels must not leak into the deployed policy's current observation. Its privileged simulation access is used to generate expert demonstrations and an upper-bound reference only. Define information gain as uncertainty before minus uncertainty after the candidate observation, and fix the movement-cost weight before comparing policies. If the estimator updates a belief over multiple views, specify and share that fusion rule across methods.

## Existing scaffold and migration

The current `env.get_view(view_id)`, `vision.predict(image)`, `vision.encode(image)`, and `policy.select(visual_embedding, uncertainty, view_history)` interfaces use synthetic BGR images, a binary defect label, numeric view IDs, and a deterministic placeholder expert. They validate control flow but do **not** implement the planned multiclass ResNet18, Isaac Sim action transitions, camera cost, one-step oracle, trained BC, or PPO. During Phase 1, introduce a discrete-action adapter and richer probability/embedding output without deleting the fixture until replacement tests run. OpenCV processing may use BGR internally, but explicitly convert to the recognizer's expected RGB tensor format at the boundary.
