# Methodology v3 (2026-10-20): compact evidence

- **Narrative:** [methodology_v3_result.md](../../methodology_v3_result.md).
- **Design:** [methodology_v3.md](../../methodology_v3.md).
- **Full artifacts** (recognizers, banks, demonstrations, models, episodes, logs):
  `D:\robot_rl\YCB_Camera_Demo\outputs\methodology_v3_formal_20261020`.
- **Code that ran:** commit `1a62ac7`.
- **Final test:** not evaluated in this run.

Regenerate everything in this folder except `recognizer_smoke/` with
`python scripts/report_methodology_v3.py --run-root <run> --output-dir docs/results/methodology_v3`.
The ceiling must already be in `<run>/analysis/clairvoyant_ceiling`; run
`python scripts/clairvoyant_ceiling.py --run-root <run>` after the benchmark.
`recognizer_smoke/` comes from
`python -m evaluation.recognizer_report --root <smoke run> --output-dir docs/results/methodology_v3/recognizer_smoke`.

| File | Content |
| --- | --- |
| `recognizer_summary.json`, `recognizer_models.csv` | Production and fold recognizers: best epoch and stage, temperature, `recognizer_val` and `calibration` metrics before and after calibration, held-out strict and shared-embedding statistics, structural gate checks |
| `recognizer_epochs.csv`, `recognizer_per_class.csv` | Epoch curves of all four recognizers; class-wise precision, recall and F1 on `recognizer_val` and `calibration` |
| `recognizer_smoke/` | The same recognizer tables for the smoke run after the split correction (identical to the formal run) |
| `fold_records.json`, `strict_oof_report.json` | Per outer fold: instance IDs, checkpoint and calibration hashes, disjointness checks; held-out statistics (reporting only) |
| `bc_summary.json` | Teacher protocol, decision-state and action counts, per-seed best epoch, `policy_val` loss, agreement and regret |
| `ppo_selections.csv/.json` | Per variant and seed: selected update, its `policy_val` metrics, and termination shares from the benchmark's `policy_val` replay |
| `ppo_validation_curves.csv` | `policy_val` metrics every 10 updates for all twelve PPO trainings |
| `selection_frozen.json` | The freeze written before any `dev_test` replay |
| `validation_conditions.csv` | All methods on `policy_val` (selection data) |
| `development_*.csv` | 12-object `dev_test`: per-condition metrics, per class, per object, object ceilings, distribution, single-object influence, PPO-vs-BC per variant, paired shift drops, object-level bootstrap comparisons |
| `termination.csv` | Termination reasons and mean views per method, seed, split and condition |
| `ceiling_*.{json,csv}` | Clairvoyant ceiling (evaluation only, uses labels): ceiling per split/condition and each method's gap |
| `report.json` | All `diversity_report` tables in one file |
| `evidence.json` | Bank fingerprints and group counts, stage receipts, benchmark freeze/summary/episode hashes, ceiling hashes, and a hash of every file here |
