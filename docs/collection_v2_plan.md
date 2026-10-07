# Fixed six-view collection v2

The user explicitly specified the design, scale, paths, and direct local execution.
Implement in the existing feature worktree and runtime bundle; retain all older
outputs. Recognition episodes continue to have a four-observation budget.

## Frozen requirements

- Order: mug, bottle, can, bowl, camera, laptop.
- Ten accepted independent models per class: 6 train, 2 validation, 2 test.
- Training: 36 models, 20 starts, normal only, 720 groups / 4320 images.
- Validation: 12 models, 10 starts, normal only, 120 groups / 720 images.
- Test: 12 models, 10 starts, three matched conditions, 360 groups / 2160 images.
- Exactly six RGB 512x512 PNGs per offline group, one each of FRONT, LEFT,
  RIGHT, TOP, BACK, CLOSER, with one complete metadata file. No episode_a/b.
- Freeze model splits before dataset capture. Retain source/author/license,
  source and output checksums, and geometry-copy screening. Accept actual normal
  preview renders before a model enters the frozen dataset catalog.
- Test triples share all camera poses, intrinsics, object pose, and start choices.
  Only light intensity changes for low light; only the fixed world-space blocker
  is added for partial occlusion. Automatic exposure is disabled.
- Stratified starts vary actual bearing and distance deterministically; TOP also
  has a bearing-dependent camera roll. Record seed, start index and actual poses.
- Resume only verified groups with the same source/config fingerprint. Verify
  image bytes, pixel data, shape, view coverage, and pose/parameter metadata.
- Duplicate checks include source identity, geometry, repeated camera starts,
  exact image content, and near-image similarity diagnostics. Do not add a model
  or count a repeated capture just by renaming it. Physically paired views that
  remain unchanged after the blocker is out of sight are recorded as such.

## Execution steps

1. Add protocol/count/start tests; implement the fixed per-split job plan.
2. Add an independent offline environment capture_view interface and atomic
   six-image group writer; test six-view coverage and corrupted/config-mismatched
   resume rejection. Keep recognition planner and four-view tests intact.
3. Add candidate preview and freeze workflow. Discover additional public models,
   download and convert only selected candidates, inspect all six normal views,
   repair poses or replace bad candidates, and freeze 60 accepted identities.
4. Update the CLI, launchers, and complete-run verifier. Match test triples,
   record live progress, resume valid groups, and enforce 1200/7200 exact counts.
5. Run locally into a new v2 output. Verify all files, duplicate diagnostics,
   paired physical settings and actual light/blocker changes; generate category
   and condition previews and a factual quality/completion report.

## Progress

- Existing code/manifest/runtime checked: 18 current models, old output COMPLETE,
  no headless collection running; desktop Isaac GUI remains open.
- Additional metadata discovery started. New candidate and final catalogs will
  use separate filenames, preserving the old 18-model catalog and outputs.

- Protocol, atomic six-view groups, independent environment API, and fixed-count
  tests implemented. 64 CPU tests pass, including corrupted/config-mismatched
  resume, texture dependency checks, full capture-code fingerprints, and pairing.
- 80 candidates downloaded/converted and previewed in six normal views; malformed
  scenes/poor targets excluded, four poses corrected and rechecked. 60 accepted
  identities frozen before dataset rendering with exact 36/12/12 partitions.
- Native capture completed all 1200 groups / 7200 images, followed by the complete
  inventory, pairing, pixel-condition, duplication and index verifier. Actual
  split counts are 4320/720/2160; test conditions have 720 each. Exact pixel
  duplicates and repeated physical starts/whole groups are zero. Near similarity
  diagnostics retain 6667 pairs of deliberately adjacent controlled observations.
- Resume rerun reused all 1200 verified groups / 7200 images with no renderer
  initialization or new acquisition. Old outputs and v1 program copies retained.
- Reviewed fixes: converted dependency receipts are checked/fingerprinted, full
  capture entrypoint/view-offset code is fingerprinted, and COMPLETE is gated on
  the full post-shutdown verifier. Metadata still targets the installed 6.1.0.
