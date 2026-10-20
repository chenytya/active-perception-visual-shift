# Issue #3 BC v2 — compact evidence

Generated from the actual 2026-10-08 experiment. See the
[Chinese result and acceptance report](../../issue3_oof_result_zh.md).
Full artifacts stay at
`D:\robot_rl\YCB_Camera_Demo\outputs\issue3_bc_oof_v2_20261008`.

- `acceptance_summary.json`: twelve machine checks, independent review scope,
  exact baseline comparisons, experiment hashes, local tests and verified reuse.
- `decision_coverage.csv`: every class and split, including zero-decision classes.
- `seed_summary.csv`: all variants/baselines, v1/v2, each condition; rates are
  fractions and cost is in meters or camera-radius units as labeled. `_std` is
  sample SD across policy seeds, not a confidence interval.
- `paired_seed_summary.csv`: v2 minus v1, on matched method/seed/scene groups.
  Expert-decision metrics can use different visited states and denominators.
- `fold_diagnostics.json`: outer-held diagnostics after heads were frozen; they
  were not used for fitting, calibration or model selection. Confident means
  predictive entropy <= 0.7 nats, matching the experiment's stopping definition.

These are compact copies/extracts of checked runtime reports. Full per-state
metadata, episode pairing, models, plots and logs are in the runtime directory.
No raw images or binary model checkpoints are added to Git. This test set has
already been evaluated; results are explicitly a repeated benchmark.
