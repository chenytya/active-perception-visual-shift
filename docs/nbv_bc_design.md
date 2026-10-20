# Next-best-view BC design — 2026-10-08

## Objective and approved scope

The user selected the original Phase 1 sequence: finish a reproducible BC loop
before PPO. Use the frozen six-class ResNet18 and the existing instance-disjoint
six-view dataset. Implement and run random, coverage heuristic, one-step oracle,
and four BC input variants. PPO remains Phase 2, using the same environment and
inputs; this work does not claim to train RL.

## Architecture

RGB bank -> frozen ResNet18 -> calibrated per-view probabilities and 512-vector
-> four-observation replay -> shared arithmetic-mean probability fusion
-> entropy + current embedding + camera state -> policy -> next unseen view/STOP.

Initial FRONT is observation one. Actions, in order, are LEFT, RIGHT, TOP, BACK,
CLOSER, STOP. Movement names select absolute candidate poses relative to the
group's original camera frame, not incremental turns. STOP adds no image.
The bank has six candidates; an episode observes at most four. Only the oracle
can inspect unobserved outputs, through an explicit side-effect-free peek.

Frozen recognizer: `resnet18_baseline_seed42_final/best.pt` and its hash-bound
`calibration.json`. Cache float32 probabilities [G,6,6], embeddings [G,6,512],
positions [G,6,3], and radius [G]; retain ordered scene metadata. Test inference
caching is allowed, but test labels/results cannot select any setting.

## Shared protocol

- Fuse observed calibrated probabilities by arithmetic mean. This conservative
  baseline does not assume independent views. Report final ECE: the single-view
  temperature does not establish calibration of a fused prediction.
- Policy features use the latest observed embedding, fused entropy in nats,
  six-dimensional current-view one-hot and six-dimensional visited mask.
  Full input is 525 numbers; legal action mask is applied to outputs, not learned.
- Four variants: vanilla (518), uncertainty (519), history (524), full (525).
  Use the same hidden layers, optimizer, demonstration rows, and seeds.
- Travel is Euclidean distance between the actual recorded camera positions.
  Log meters; normalize by the group's camera radius for the oracle objective.
- Oracle score: entropy_before - entropy_after - 0.05 * normalized_travel.
  STOP score is zero. Choose STOP if no legal movement has a positive score;
  ties between movements follow action order. Labels never enter this objective.
- Select the shared entropy threshold from validation single-view outputs only:
  grid 0.0,0.1,...,0.8 nats; choose highest coverage with at least 30 selected
  observations and >=95% empirical accuracy. Fall back to 0 if none qualifies.
  This is a development heuristic, not a statistical confidence guarantee.
- Budget termination precedes confidence stopping as in the current controller.
  Keep termination reason separate from unresolved status. Confidence-stopped
  states are not queried for a policy decision.
- Random samples uniformly over legal movements and uses shared stopping.
  The coverage heuristic uses only current/visited view geometry; no lookahead.

## Demonstrations, training, evaluation

Enumerate reachable states through all legal movement prefixes before the fourth
observation, stopping expansion at the shared confidence rule. Deduplicate by
visited set and current view, because fusion is order-independent. Train and
validation scenes stay separate. Save expert actions and scores, but only the
declared observation fields are inputs to BC. Report actual decision-state counts
and action imbalance; extra states are not extra independent object instances.

MLP uses the existing BC class with configurable hidden width 128, ReLU and six
masked outputs. Standardize embeddings with training-state statistics only.
AdamW, lr 0.001, weight decay 0.0001, batch 256, at most 60 epochs, patience 10;
select minimum validation cross entropy, seeds 11/23/37. Save best and resumable
last checkpoints, config, hashes, logs and curves; reject changed resume recipes.

Freeze protocol and all selected checkpoints before final test evaluation.
Compare matched groups for FRONT-only, random (10 seeds), heuristic, oracle
(privileged reference), and all four BC variants (3 training seeds). Report
normal/low-light/partial-occlusion separately; all test instances are unseen.
Metrics: final accuracy, views, Success@1/2/4, meters and normalized cost,
uncertainty reduction, final ECE, termination/unresolved rates, held-out expert
agreement/regret, per-instance results and paired normal-to-shift drops.

## Files and interfaces

- `policy/feature_bank.py`: FeatureBank with groups, probabilities, embeddings,
  positions, radii, manifest, fingerprint; `for_split(split)`; checked build/load.
- `policy/offline.py`: EpisodeProtocol, OfflineEpisode, run_episode,
  RandomPolicy, CoveragePolicy, OraclePolicy, generate_demonstrations.
- `policy/train_bc.py`: train_bc and LearnedBCPolicy, reproducible checkpointing.
- `policy/behavioral_cloning.py`: optional hidden_dim, retain old default/API.
- `scripts/run_bc_pipeline.py`: cache, val protocol selection, train, freeze,
  paired evaluation. `evaluation/bc_report.py`: summaries and inspection plots.
- `configs/bc.yaml`, `runtime_bundle/RUN_BC_PIPELINE.bat` and PowerShell launcher.
- Focused CPU tests for each module; existing controller/Isaac behavior preserved.

Artifacts live under `D:\robot_rl\YCB_Camera_Demo\outputs\nbv_bc_seedset_v1`.
Prepared source images and trained ResNet files are reused without modification.

## Risks and checks

Entropy can fall while a prediction becomes confidently wrong. The oracle is a
one-step uncertainty reference, not a guaranteed accuracy upper bound. Inspect
wrong confident stops and class/instance failures. Mean fusion can dilute a good
view; do not tune on test to hide that. Only 36 training instances limit generality.
These are offline discrete viewpoint experiments; continuous camera travel,
collision avoidance and online Isaac latency require subsequent validation.

Reject incomplete six-view groups, cross-split identities, nonfinite arrays,
checkpoint/cache hash mismatch, illegal actions and corrupt resume artifacts.
Verify reset clears history, peek does not mutate state, STOP adds no observation,
budget <=4, cost uses actual pose, policies cannot receive future features/labels,
and evaluation covers every expected group under identical shared settings.
