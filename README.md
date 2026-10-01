# Uncertainty-Aware Active Perception for Autonomous Visual Inspection

ECE 780T Robot Learning final project. We study whether a learned policy can use visual uncertainty to choose informative viewpoints for autonomous visual inspection.

## First-week milestone

The synthetic demo runs one complete loop: simulation image → vision prediction → uncertainty estimate → viewpoint selection → new observation. It uses a deterministic expert as an explicit placeholder while Behavioral Cloning data and training are developed. The synthetic confidence scores are illustrative, not calibrated.

```bash
python -m pip install -r requirements.txt
python -m integration.demo
python -m pytest -q
```

OpenCV 5 is specified in `requirements.txt` as requested. The first-week scaffold assumes a compatible package is available in the team's environment.

## Layout

| Directory | Responsibility |
| --- | --- |
| `docs/` | Proposal, research questions, experiment plan, architecture |
| `simulation/` | Simulator-agnostic image interface and synthetic fixture |
| `vision/` | Visual representation, prediction, uncertainty |
| `policy/` | Expert placeholder and Behavioral Cloning model scaffold |
| `evaluation/` | Metrics, runner, and fixed, random, heuristic baselines |
| `integration/` | Controller and runnable demonstration |
| `configs/` | Example simulation, vision, policy settings |
| `scripts/` | Convenience entry points |
| `tests/` | Interface and control-flow checks |

## Branch workflow

`main` holds stable, demo-ready milestones. `develop` integrates work from `feature/*` branches. Open pull requests from feature branches into `develop`; teammate approval is optional. Merge stable milestones from `develop` into `main` later.

Four workstreams: Simulation & Data; Vision & Uncertainty; Active Perception / Robot Learning; Evaluation & Integration. The simulator choice is open. PPO, VLA, LLMs, SLAM, and multi-agent methods are outside this phase.
