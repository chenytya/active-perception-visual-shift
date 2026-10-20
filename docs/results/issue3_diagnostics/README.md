# Compact diagnosis evidence

See [the Chinese diagnosis](../../issue3_diagnosis_zh.md).

- `validation_stop_errors.csv`: full BC error counts by actual termination,
  pooled across three seeds on the same 120 validation scenes (360 repeats).
- `learning_curve.csv`: the nine predefined nested subset runs; six new fits
  and three reused references. Ratios are fractions. Subset size concerns BC
  demonstration objects only; the recognizer is fixed from the 36-object pool.
- `evidence.json`: archived expert diagnostics, fixed-state BC/STOP comparisons,
  subset aggregates and source receipt hashes. Fixed-state action agreement is
  distinct from final episode recognition accuracy.

Full outputs are at
`D:\robot_rl\YCB_Camera_Demo\outputs\issue3_diagnostics_20261008`.
No test rollouts, deployment model changes, or PPO training were performed.
The subset comparison changes optimizer update exposure through dataset size
and validation-selected epoch; it is not an isolated causal estimate of object
quantity. Lack of monotonic improvement does not establish that newly collected
independent objects would be useless.
