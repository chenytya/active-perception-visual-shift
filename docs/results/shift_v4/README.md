# Shift-robust v4 (2026-10-13) — compact evidence

Narrative: [shift_v4_result.md](../../shift_v4_result.md); plan:
[shift_v4_plan.md](../../shift_v4_plan.md). Full artifacts, episodes, models and
plots stay at `D:\robot_rl\YCB_Camera_Demo\outputs\shift_v4_real_20261013`; the
real shifted renders at `outputs\shifted_trainval_20261013`.

- `condition_summary.csv`, `paired_shift_drops.csv`, `tables.md`, `evidence.json`:
  Phase 1 methods on validation (normal, low light, occlusion, all real) and the
  three real test conditions, extracted by `scripts/report_phase1.py`.
- `condition_aggregated_all_methods.csv`: every method including PPO.
- `protocol_selection.json`: threshold grid and the four fusion / minimum-view
  candidates with per-baseline validation utility.
- `recognizer_training_summary.json`, `bc_summary.json`, `ppo_selection.json`:
  upstream stage summaries (checksums included).
- `shifted_collection_summary.json`: the Isaac Sim render summary, including the
  1,680-group pairing check.

Protocol in this run: mean fusion, 0.7 nat threshold, two views before the
confidence stop, four-view budget. The test set has been evaluated before and
results are a repeated benchmark. Seed spread is sample SD over three seeds.
