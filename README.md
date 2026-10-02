# Learning Next-Best-View Policies under Visual Distribution Shift

**A comparison of heuristic, imitation-learning, and reinforcement-learning approaches for uncertainty-aware active object recognition**

ECE 780T Robot Learning project and a shared research core for a possible OpenCV AI Competition 2026 submission. The question is: **How do non-learning, imitation-learning, and reinforcement-learning viewpoint-selection policies perform under visual distribution shift?** We compare policies in one controlled active object recognition setting. Active perception, next-best-view selection, Behavioral Cloning (BC), PPO, and uncertainty-aware perception are established ideas; the intended contribution is the unified protocol, systematic comparison, robustness analysis, uncertainty-aware decision making, and any clearly tested method improvements.

## Research questions

1. Under the same recognition backbone and observation budget, how do random, heuristic, and BC next-best-view policies compare on IID recognition accuracy, views, information gain, and movement cost?
2. How do those policies perform under low light, partial occlusion, and unseen object instances, and how do uncertainty calibration and decisions change?
3. **Phase 2 extension:** When PPO uses the same observations, actions, backbone, uncertainty, and evaluation protocol, how does it compare with BC in performance, robustness, sample efficiency, and training cost?
4. **Phase 3 extension:** Does simple task conditioning improve viewpoint selection for `IDENTIFY` and `INSPECT_FEATURE` compared with a task-agnostic policy?

See [research questions](docs/research_questions.md), [proposal](docs/proposal.md), [architecture](docs/architecture.md), and [experiment plan](docs/experiment_plan.md).

## Three research phases

| Phase | Scope | Status |
| --- | --- | --- |
| 1 — Core active perception | Isaac Sim single movable RGB camera; random and heuristic baselines; one-step lookahead training oracle; BC; IID and three visual shifts | Primary research and integration target |
| 2 — Reinforcement learning | PPO under exactly the same observation/action interfaces and evaluation protocol as Phase 1; compare BC and PPO | Stretch milestone after Phase 1 is stable |
| 3 — Task-aware perception | `IDENTIFY` and `INSPECT_FEATURE`; task-agnostic versus task-conditioned viewpoint policy | Future milestone after Phases 1 and 2 are stable |

The oracle may inspect candidate next views in simulation to generate BC demonstrations and act as an expert or upper-bound reference. It is **not** a deployable test-time policy. Phase 3 changes which visual evidence is useful; it does not include manipulation or grasp execution.

## Planned perception loop

Isaac Sim → multi-view RGB observations from **one movable camera** → OpenCV 5 preprocessing and visual quality cues → pretrained ResNet18 fine-tuned for closed-set object classification → class probabilities and visual embedding → uncertainty estimation → next-best-view policy → camera motion → new observation → `STOP` when sufficiently confident or the view budget is exhausted.

The initial discrete action set is `LEFT`, `RIGHT`, `TOP`, `BACK`, `CLOSER`, `STOP`. A task may end at the budget limit without a confident recognition decision; record this outcome explicitly. Keep the simulator behind the existing environment adapter even though Isaac Sim is the planned research platform.

## Evaluation

Split by **3D object instance**, never by randomly splitting rendered images. Train and validation instances and unseen test instances must be disjoint. Compare policies using the same object set, starting viewpoints, action space, view budget, classifier, uncertainty estimator, and movement-cost definition; repeat across instances, starts, and seeds and report mean ± standard deviation where appropriate.

Report final recognition accuracy, average views, Success@K, total camera movement cost, information gain or uncertainty reduction per view, OOD performance drop, uncertainty calibration (for example Expected Calibration Error), and oracle regret or expert-action agreement where applicable. Evaluate IID, low light, partial occlusion, and unseen instances. Use three **analyses**, not three validation levels repeated mechanically for every phase: policy comparison; robustness evaluation; and ablations only for proposed or modified components. The planned BC ablation is vanilla BC, BC + uncertainty, BC + view history, and BC + both.

## Current repository state

The existing synthetic demo is an **earlier binary defect-inspection interface fixture** with numeric viewpoint IDs, illustrative confidence, and a deterministic expert placeholder. It is neither the planned multiclass recognizer nor the Isaac Sim, discrete-action, one-step-lookahead oracle, trained BC, or PPO system. Keep it as a runnable control-flow scaffold while replacing adapters in Phase 1. Its output is not research evidence. OpenCV 5 and PyTorch are listed in `requirements.txt`; the planned ResNet18 and PPO components are not implemented yet.

```bash
python -m pip install -r requirements.txt
python -m integration.demo
python -m pytest -q
```

## Repository and team workflow

| Directory | Responsibility |
| --- | --- |
| `simulation/` | Simulation & Data; object-instance splits and camera observations |
| `vision/` | Vision & Uncertainty; recognition backbone, probabilities, embeddings, calibration |
| `policy/` | Active Perception / Imitation Learning; expert demonstrations and BC; future PPO |
| `evaluation/` | Evaluation & Integration; baselines, matched comparisons, metrics, shifts |
| `integration/` | Controller, stopping rules, and demo |
| `docs/`, `configs/`, `scripts/`, `tests/` | Research plan, settings, entry points, and checks |

`main` is for stable, demo-ready milestones; `develop` is the team integration branch. Each contributor starts a `feature/*` branch from `develop` and opens a pull request back to `develop`. Teammate approval is optional. Stable milestones may later move from `develop` to `main`. All repository content, code comments, issues, and commit messages are in English.

The hackathon framing uses the same research core as an agentic active-vision system that chooses where to look next when a fixed view is ambiguous. The later submission should add substantive OpenCV 5 and meaningful AWS integration, a polished interactive or visual demo, a real-world application, quantitative comparisons, and failure-case visualization. AWS and UI work do not block the research core; see [hackathon positioning](docs/hackathon.md).
