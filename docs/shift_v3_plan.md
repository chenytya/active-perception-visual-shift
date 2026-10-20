# Shift-robust v3 pipeline — plan (2026-10-13)

The user approved the ranked next steps in
[bc_ppo_investigation.md](bc_ppo_investigation.md): an augmentation-trained
recognizer, synthetic shifted training and validation conditions, validation-
selected stopping and fusion rules, then BC and PPO retrained on that basis and
a re-run of the matched benchmark. This is a new output tree; nothing frozen in
`issue3_bc_oof_v2_20261008`, `robustness_20261012` or `robustness_v2_20261013`
is modified.

## Frozen inputs

- Prepared 224-pixel caches `prepared/resnet18_rgb224_v1` (train 4,320, val 720,
  test 2,160 images), the 60-instance 6/2/2 split, the six named views, camera
  poses and radii from the v2 bank's group metadata.
- Action order, four-observation budget, FRONT first, STOP adds no image,
  utility = accuracy − 0.02 × normalized travel, oracle cost weight 0.05 for the
  privileged baseline, cost weight 0 for the BC teacher (the retained config).
- The real test renders (normal, low light, occlusion) are evaluated once, at the
  end, after every selection is frozen. They remain a repeated benchmark.

## Stages (each resumable, receipted, in `outputs/shift_v3_<date>/`)

1. **Recognizer** (`vision/train.py`, new `augmentation` config block):
   per-image brightness scale log-uniform in [0.08, 1] (p 0.7), gamma in
   [0.8, 1.25] (p 0.5), 8-bit requantization, random erasing with a flat random
   colour (p 0.5, area 5–35%), horizontal flip (p 0.5). Same two-stage recipe,
   seed 42, validation-NLL checkpoint selection, validation temperature.
2. **Synthetic conditions** (`policy/shift_bank.py`): for every train and
   validation group, two synthetic groups from the same six cached images:
   `synthetic_low_light` multiplies pixel values by 0.35 (0.1 radiance scale under
   a 2.2 display gamma; the paired real test renders give a median ratio that is
   reported next to it, not fitted) and requantizes; `synthetic_occlusion` pastes
   a flat grey slab approximating the real occluder per view (front/closer:
   tall slab left of centre, closer twice as large; left/right: narrow edge
   slab; top: thin bar; back: none). Synthetic PNGs are written beside the bank.
3. **Bank**: recognizer v3 probabilities and embeddings for 1,200 real and 1,680
   synthetic groups. Training probabilities are replaced by instance-disjoint
   out-of-fold heads (the v2 three-fold nested scheme, reusing
   `policy.oof.make_instance_folds` and head fitting) trained on the clean and
   synthetic training embeddings of the fitting instances.
4. **Protocol selection on validation only** (clean + synthetic validation):
   stop threshold by the registered rule (grid 0–0.8 nats, ≥30 views, ≥95%
   single-view accuracy, else 0); fusion ∈ {mean, geometric} and minimum views
   before the confidence stop ∈ {1, 2} by the mean validation utility of the
   three non-learned baselines (random, coverage, fixed sequence). The choice
   is frozen before any learned policy is trained.
5. **Demonstrations and BC**: entropy teacher with cost weight 0 under the
   selected protocol; four input variants, seeds 11/23/37, standard training
   (60 epochs, patience 10, validation cross-entropy selection).
6. **PPO**: from each seed's full BC, `configs/ppo_long.yaml` with 200 updates
   (every seed in the 500-update run peaked before update 80), validation
   utility selection every 10 updates.
7. **Benchmark**: FRONT only, coverage, fixed sequence, random ×3, oracle,
   four BC ×3, PPO ×3 on all validation groups (clean and synthetic) and the
   real test conditions; `evaluation.robustness._metrics` reports; selection
   receipt written before the first test replay.
8. **Report**: `docs/shift_v3_result.md` with the matched tables, the synthetic
   versus real shift gap, and limitations; compact evidence under
   `docs/results/shift_v3/`.

## Protocol changes in code

A `ShiftProtocol` subclass of `EpisodeProtocol` adds `fusion` (`mean` | `geo`)
and `min_views` (default 1); `OfflineEpisode`, `run_episode`,
`generate_demonstrations` and `PPOEpisode` honour them. `EpisodeProtocol` keeps
its three fields so every frozen recipe on disk still verifies, and the subclass
defaults reproduce the frozen behaviour exactly. The feature-bank
schema accepts `synthetic_*` conditions for train and validation groups only.

## Limitations declared in advance

Synthetic shifts approximate the real ones; the real low-light and occlusion
renders exist only for the test instances, so the synthetic-to-real gap is
itself a reported result. Validation is reused for every selection. Seeds give
sample SD, not confidence intervals. The test set is a repeated benchmark.
