# Shift-robust v4 — real shifted renders for training and validation (2026-10-13)

The v3 result ([shift_v3_result.md](shift_v3_result.md)) showed two limits:
selection was done on synthetic proxies of the two shifts, and the learned
policies overfit the twelve validation instances. The user asked to use Isaac
Sim at `D:\IsaacSim` for more data. This plan covers the part that needs no
new assets: real low-light and partial-occlusion renders of the existing
training and validation instances. Adding genuinely new instances needs a
download from Objaverse and is tracked separately.

## Data

`scripts/collect_shifted_trainval.py` renders, with the unchanged v2 renderer
(byte-identical `simulation/` files), both shifts for the 36 training and 12
validation models at the same 20 and 10 starts as their normal-light groups:

| Split | Groups | Images |
| --- | --- | --- |
| Train | 36 × 20 starts × 2 conditions = 1,440 | 8,640 |
| Validation | 12 × 10 starts × 2 conditions = 240 | 1,440 |
| Total | 1,680 | 10,080 |

Each shifted group copies its normal group's camera path (same instance,
seed and start index), so `verify_shifted_pairs` can check poses, orientations,
intrinsics, object matrices and radius against the v2 index, and that low light
only dimmed the lights and occlusion only added the blocker. The test split and
its 360 groups are untouched. Output: `outputs/shifted_trainval_20261013`
(own recipe, resumable, verified groups).

## Code

- `vision.dataset.prepare_dataset(..., supplement=True)` prepares a train/val-only
  cache that may carry real shifted conditions; the primary path keeps rejecting
  anything but normal light outside the test split. `CombinedPreparedDataset`
  joins the primary and supplement caches.
- `vision.train.run_training(..., supplement_dir=...)` trains and validates the
  recognizer on normal plus real shifted images (checkpoint and temperature are
  chosen on the mixed validation set).
- `policy.shift_bank.build_shift_bank(..., supplement_dir, synthetic)` adds the
  real shifted groups to the bank; `synthetic=False` leaves the image-space
  copies out. `FeatureBank` accepts real shifted conditions for train and
  validation, never synthetic ones in test.
- `policy.shift_pipeline` gains a `prepare` stage; `configs/shift_v4.yaml` sets
  `supplement_source` and `synthetic_shifts: false`.

## Experiment

Run `scripts/run_shift_pipeline.py --config configs/shift_v4.yaml
--output-root outputs/shift_v4_real_20261013`: the same stages as v3 (recognizer
with the same augmentation, OOF bank, validation-only protocol selection, BC,
PPO at 200 updates, benchmark), differing from v3 only in the shifted data.
The test renders are replayed once, after the selection freeze.

## Questions it answers

1. Does real shifted training and validation data beat synthetic proxies on the
   real test shifts? (v4 against v3, same test instances.)
2. Do validation numbers now track test numbers better, i.e. does the validation
   to test gap that made PPO regress shrink?
3. Which protocol (fusion, minimum views, threshold) does validation select when
   its shifted conditions are real?

## Limitations declared in advance

Same 36 training and 12 validation objects as before, so object diversity is
unchanged; the test set is a repeated benchmark; validation is still reused for
every selection; seeds give sample SD. Real shifted validation removes the
proxy gap but not the small number of validation objects.
