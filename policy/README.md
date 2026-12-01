# Active Perception / Imitation Learning

The shared ordered action list is defined in `actions.py`. `PolicyState` includes embedding, uncertainty, current view, history, and a legal-action mask. `BehavioralCloningModel` returns action logits and supports four BC input variants with common action masking. The real offline workflow is implemented in `feature_bank.py`, `offline.py`, `train_bc.py`, and `pipeline.py`; see [training instructions](../docs/nbv_bc_training.md) and [first results](../docs/nbv_bc_result.md).

`ActiveViewPolicy` is a deterministic CPU integration fixture. `ExpertPolicy` is retained as a legacy numeric-view helper. The real `OraclePolicy` in `offline.py` uses side-effect-free candidate lookahead; random and coverage policies use observed state. PPO remains Phase 2.

`oof.py` supplies instance-disjoint training probabilities with three outer folds
and nested calibration. It proves the shared backbone is unchanged ImageNet,
preserves all evaluation features/probabilities, and records every fitted,
calibration and held-out instance. `scripts/run_issue3_oof.py` reuses the original
pipeline and adds checked v1/v2 comparisons. See [v2 instructions](../docs/issue3_oof_training.md)
and [actual results](../docs/issue3_oof_result_zh.md).
