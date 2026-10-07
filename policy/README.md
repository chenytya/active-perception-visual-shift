# Active Perception / Imitation Learning

The shared ordered action list is defined in `actions.py`. `PolicyState` includes embedding, uncertainty, current view, history, and a legal-action mask. `BehavioralCloningModel` returns action logits and supports the four BC input variants with common action masking. Training and the one-step oracle are upcoming implementation work. The exact heuristic rule is TBD; see [the Phase 1 specification](../docs/phase1_spec.md).

`ActiveViewPolicy` is a deterministic CPU integration fixture. `ExpertPolicy` is retained as a legacy numeric-view coverage helper used by the old baseline functions. The simulation lookahead oracle will be a separate implementation from these fixtures.
