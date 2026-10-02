# Project proposal

**Title:** Learning Next-Best-View Policies under Visual Distribution Shift

**Subtitle:** A comparison of heuristic, imitation-learning, and reinforcement-learning approaches for uncertainty-aware active object recognition

## Research framing

The ECE 780T question is: **How do non-learning, imitation-learning, and reinforcement-learning viewpoint-selection policies perform under visual distribution shift?** A single movable RGB camera observes a 3D object, a closed-set recognizer estimates class probabilities and uncertainty, and a policy chooses a new camera viewpoint or stops. We will compare policies with matched observations, actions, classifier, uncertainty estimator, starts, budgets, and movement costs.

We do not claim novelty for active perception, next-best-view selection, BC, PPO, or uncertainty-aware perception. The contribution is a unified experimental setting, a systematic learning-paradigm comparison, distribution-shift robustness, uncertainty-aware decisions, and optional method improvements supported by ablations.

## Phases

1. **Core active perception (primary):** Build the Isaac Sim multi-view observation adapter, OpenCV 5 preprocessing and quality cues, pretrained ResNet18 fine-tuned for closed-set recognition, uncertainty estimator, random and heuristic policies, and BC. Generate BC demonstrations with a one-step lookahead oracle that can inspect candidate next views in simulation and optimize expected uncertainty reduction minus movement cost. The oracle is an expert and upper-bound reference during training/evaluation, not a deployable test-time policy. Compare IID, low light, partial occlusion, and unseen instances.
2. **RL extension (stretch):** Add PPO using Phase 1's observation space, action space, visual backbone, uncertainty representation, and evaluation protocol. Compare BC and PPO on performance, robustness, sample efficiency, and training cost. Begin only after Phase 1 is stable.
3. **Task-aware extension (future):** Add `IDENTIFY` and `INSPECT_FEATURE` and compare task-agnostic with task-conditioned selection. The task changes what evidence is useful; no manipulation or grasp execution. Begin only after Phases 1 and 2 are stable.

## Project boundaries and deliverables

The first integration deliverable is an observation → recognition → uncertainty → next view → new observation loop with stopping and a view budget. The current binary synthetic fixture only checks interfaces; it is not evidence for the research questions. The final course report should include matched policy comparisons, instance-disjoint splits, shift evaluations, calibration, and appropriate ablations.

The hackathon version preserves this core while presenting an agentic active-vision application. Later hackathon work should add substantive OpenCV 5 and meaningful AWS integration, an interactive or visual demo, a concrete real-world scenario, quantitative comparisons, and failure-case visualization. AWS and UI do not gate the core research milestones. See [hackathon positioning](hackathon.md).
