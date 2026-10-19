# Diversity v3 (2026-10-19): compact evidence

- **Narrative:** [diversity_v3_result.md](../../diversity_v3_result.md).
- **Plan:** [diversity_v3_plan.md](../../diversity_v3_plan.md).
- **Full artifacts** (episodes, models, banks, logs):
  `D:\robot_rl\YCB_Camera_Demo\outputs\diversity_v3_run_20261019`.
- **New renders:** `outputs\diversity_v3_trainval_20261019` and
  `outputs\diversity_v3_final_test_20261019`.

Regenerate the tables with
`python -m evaluation.diversity_report --root <run> --output-dir docs/results/diversity_v3 --include-final-test`.
Run it only after the guarded final stage has completed.

| File | Content |
| --- | --- |
| `evidence.json` | SHA-256 of the manifest, quality reports, stage receipts, benchmark freeze, final-test summary and episodes, and the v4 reference summary; bank fingerprints and counts |
| `quality_trainval.json`, `quality_final_test.json` | Render QA: labels, scale, split leakage, condition pairing, six-view visibility (6 flagged low-contrast training views) |
| `recognizer_summary.json` | ResNet18 training and validation metrics, temperature, excluded final-test count, checkpoint hashes |
| `protocol_selection.json`, `selection_frozen.json` | The frozen v4 rule (not re-selected) and the freeze written before the final test |
| `ppo_selection.json`, `ppo_validation_curve.csv` | PPO validation utility at every 10 updates; update 0 is selected for every seed |
| `validation_conditions.csv` | All methods on validation (selection data) |
| `development_*.csv` | 12-object repeated benchmark: per-condition metrics, per class, per object, ceilings, per-object distribution, single-object influence, PPO vs BC, paired shift drops, object-bootstrap method comparisons |
| `final_test_*.csv` | The same tables for the 30 untouched objects |
| `final_test_reference_*.csv` | The frozen v4 run on the same final test: its metrics, its ceilings, its own method comparisons, and the per-method diversity − v4 differences |
| `report.json` | Everything above in one file |

## Conventions

- **Bootstrap intervals.** Object-level paired percentile intervals: seed-averaged per-object
  values, 10,000 resamples, seed 0. Nothing is corrected for multiple comparisons.
- **Multi-seed dispersion.** Sample SD over three seeds.
- **Utility.** Accuracy − 0.02 × normalized movement cost.
- **Ceilings.** "Six-view ceiling" is the share of scenes in which at least one of the six views
  is classified correctly. "Wrong from all views" means no view of any scene of that object is
  correct.
