# Stage 3A: reproducibility

## Command

```
C:\Users\PC\miniconda3\python.exe scripts\r2_phase3_stage3a_diagnosis.py
C:\Users\PC\miniconda3\python.exe -m pytest -q tests\test_r2_phase3_stage3a.py
```

CPU only, about 20 seconds. Needs numpy and matplotlib. No model is loaded. The script exits with an error if a
source check fails and with status 1 if a published stage-2 value is not reproduced.

## Inputs (read only)

| Input | Location | In git |
| --- | --- | --- |
| 720 episode logs | `outputs/r2_phase3_stage2/<condition>/episodes/` | no (local); checksums in `docs/results/r2_phase3_stage2/episode_log_checksums.json` |
| Single-view probabilities | `docs/results/r2_phase3_stage2/extended/observations.csv` | yes |
| Published cell table | `docs/results/r2_phase3_stage2/extended/summary.csv` | yes |
| Provenance, verification | `docs/results/r2_phase3_stage2/provenance.json`, `verification.json` | yes |

The saved images are not read. R1 and R3 parameters used for the transfer checks are constants in the script, copied from
`docs/results/r1/selection_frozen.json` (`origin/feature/r1-evidence-fusion` at `90b22e3`) and
`docs/results/r3_stopping/selection_frozen.json` (`origin/feature/r3-stop-diagnostics` at `6b76bfb`).

## Fingerprints

Recorded in `../source_audit.json` at run time:

- stage-2 provenance fingerprint `b2cb8b7f3e30...`, stage-2 run commit `6a9eeea`
- model hashes: recognizer `a5c10115...`, calibration `e1fc0d1b...`, `bc_full` `0bc9fd5c...`, `ppo_bc_nostop` `7a410f99...`
- SHA-256 of `episodes.csv`, `observations.csv`, `summary.csv`, `requested_moves.csv`

## Checks made by the script

| Check | Result |
| --- | --- |
| Episode logs present | 720 of 720 |
| Episode logs equal to the published checksums | 720 of 720 |
| Observations in logs equal to rows of single-view probabilities | 1,600 and 1,600 |
| Mean of single-view probabilities equals the logged fused vector | largest difference 0 |
| Published stage-2 cell values recomputed from the logs | 210 quantities, 0 mismatches (`../reproduction_check.csv`) |
| Unit tests | 6 passed |

## Determinism

The bootstrap uses a fixed seed (20261124) and 2,000 samples over the 12 objects. Running the script twice gives identical files.

## What was not touched

Checked with `git status` and `git diff` against `feature/r2-phase3-stage2-visual-shift` after the run: no existing file
is modified. The stage-2 results, the demo videos, the configurations and the frozen Methodology v3 directory are
unchanged. The final test was not accessed.

## Limits on reuse of the data

- The 12 objects are the reused dev_test objects. Nothing here may be presented as independently tested.
- No threshold, model or decision rule was selected on these episodes. The R1 and R3 values were selected elsewhere and
  are applied as fixed transfer checks.
- Rendering is not bit-reproducible, so a new robot run of the same episodes gives slightly different probabilities.
  This analysis is of the stored stage-2 run only.
