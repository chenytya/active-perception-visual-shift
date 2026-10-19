# Methodology v2 (2026-10-19): compact evidence

- **Narrative:** [methodology_v2_result.md](../../methodology_v2_result.md).
- **Design:** [methodology_v2.md](../../methodology_v2.md).
- **Full artifacts** (fold recognizers, banks, episodes, models, logs):
  `D:\robot_rl\YCB_Camera_Demo\outputs\methodology_v2_20261019`.
- **Final test:** evaluated once, after the freeze. This was the test set's third use.
- **BC ablation:** `diagnostics/bc_teacher_ablation` under the run; validation and the
  development benchmark only.

Regenerate the tables with
`python -m evaluation.diversity_report --root <run> --output-dir docs/results/methodology_v2 --include-final-test`.
Rerun the ablation with `python scripts/ablate_bc_teacher.py --run-root <run> --output-dir <new dir>`.

| File | Content |
| --- | --- |
| `evidence.json` | Bank fingerprints and counts (production and strict); stage receipts (including each PPO variant); benchmark freeze, summary and episode hashes; final-test and ablation hashes |
| `fold_records.json` | Per outer fold: held-out, recognizer-training and calibration instance IDs; checkpoint and calibration SHA-256; temperature; seed; config; recomputed disjointness checks |
| `strict_oof_report.json` | Held-out training scenes per fold, strict fold recognizer against the shared-embedding OOF heads (reporting only) |
| `recognizers_summary.json` | Production recognizer (same weights as diversity v3) and the three fold recognizers: images, epochs, temperature, validation metrics |
| `protocol_selection.json`, `selection_frozen.json` | The frozen rule with `teacher_matches_oracle`, and the freeze with the methodology block (OOF mode, policy bank fingerprint, unified oracle, PPO variants) |
| `bc_summary.json` | Teacher protocol, decision-state counts, action counts, per-seed validation agreement and regret |
| `ppo_selections.json`, `ppo_validation_curves.csv` | Per variant: selected updates and validation metrics at every 10 updates |
| `validation_conditions.csv` | All methods on validation (selection data) |
| `development_*.csv` | 12-object repeated benchmark: per-condition metrics, per class, per object, ceilings, distribution, single-object influence, PPO-vs-BC per variant, paired shift drops, object-bootstrap comparisons including the 2×2 pairs |
| `final_test_*.csv` | The same tables for the 30 final-test objects |
| `final_test_v2_minus_diversity_v3.csv` | Object-level bootstrap of each methodology-v2 policy minus diversity-v3 Full BC on the same final-test objects |
| `bc_teacher_ablation.json`, `bc_teacher_ablation_conditions.csv` | Full BC on {shared, strict} features × {cost 0, cost 0.05} teacher: decision states, STOP share, agreement, and validation and development metrics |
| `report.json` | All report tables in one file |
