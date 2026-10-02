# Active Perception / Imitation Learning

Phase 1 compares random, heuristic, and Behavioral Cloning (BC) next-best-view policies over the same legal discrete actions: `LEFT`, `RIGHT`, `TOP`, `BACK`, `CLOSER`, `STOP`. The BC input is a visual embedding, uncertainty, and viewpoint history, with a mask for legal actions. Generate demonstrations using a one-step lookahead oracle that can inspect every candidate next viewpoint in simulation and maximize expected uncertainty reduction minus movement cost. This privileged oracle is an expert or upper-bound reference, not a deployable policy. Record the objective, cost weight, available actions, and expert choice for each demonstration.

Ablate vanilla BC, BC + uncertainty, BC + view history, and BC + both under matched training conditions and distribution shifts. Phase 2 adds PPO **after Phase 1 is stable**, using the same observation/action spaces and visual/uncertainty inputs; compare BC and PPO rather than claiming PPO is novel. Phase 3 may add task conditioning for `IDENTIFY` and `INSPECT_FEATURE`, without manipulation or grasp execution.

The current `ExpertPolicy` simply selects an unvisited numeric view and `ActiveViewPolicy` delegates to it. `BehavioralCloningModel` is untrained. These are interface placeholders; they are not the one-step lookahead oracle or a trained BC policy.
