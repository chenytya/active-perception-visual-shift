# Project proposal

**Title:** Uncertainty-Aware Active Perception for Autonomous Visual Inspection

We will study whether a learned active-perception policy can use visual uncertainty to choose informative viewpoints for autonomous robotic inspection. The system observes an object, estimates defect presence and uncertainty, and either decides, moves to another viewpoint, or requests a human decision after its observation budget is exhausted.

The first learned policy will use Behavioral Cloning from expert viewpoint choices, conditioned on a visual representation, current uncertainty, and viewpoint history. Fixed-view, random-view, and heuristic uncertainty-based policies provide comparisons. The first-week deliverable is a complete loop with placeholder components; it is not evidence of learned performance.

The four workstreams are Simulation & Data, Vision & Uncertainty, Active Perception / Robot Learning, and Evaluation & Integration. Simulator and robot choices remain open. The project does not include PPO, VLA, LLMs, SLAM, or multi-agent methods in this phase.
