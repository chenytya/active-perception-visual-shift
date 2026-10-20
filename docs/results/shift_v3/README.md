# Shift-robust v3 (2026-10-13) — compact evidence

Narrative: [shift_v3_result.md](../../shift_v3_result.md); plan:
[shift_v3_plan.md](../../shift_v3_plan.md). Full artifacts, episodes, models,
synthetic PNGs and plots stay at
`D:\robot_rl\YCB_Camera_Demo\outputs\shift_v3_20261013`.

- `condition_summary.csv`, `paired_shift_drops.csv`, `tables.md`,
  `evidence.json`: Phase 1 methods (including the fixed sequence) on validation
  normal light and the three real test conditions, extracted by
  `scripts/report_phase1.py`.
- `condition_aggregated_all_methods.csv`: every method including PPO and the
  two synthetic validation conditions, copied from the run.
- `protocol_selection.json`: threshold grid, the four fusion / minimum-view
  candidates with per-baseline validation utility, and the frozen choice.
- `recognizer_training_summary.json`, `bc_summary.json`, `ppo_selection.json`:
  the upstream stage summaries (checksums included).

Protocol in this run: mean fusion, 0.6 nat threshold, two views before the
confidence stop, four-view budget. This test set has been evaluated before;
results are a repeated benchmark. Seed spread is sample SD over three seeds.
