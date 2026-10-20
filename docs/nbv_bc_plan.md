# Next-best-view BC implementation plan

**Goal:** Run the agreed Phase 1 BC experiment on the real captured images.
**Spec:** [nbv_bc_design.md](nbv_bc_design.md).
**Architecture:** Frozen feature bank, shared four-view replay and fusion, explicit
privileged oracle, supervised BC, paired evaluation. Python/PyTorch/NumPy.

## Execution ledger and verification

- [x] Inspect repository, issues #1-4 and trained recognizer. User chose BC before PPO.
- [x] Reuse existing linked worktree; create feature/nbv-behavioral-cloning from
  the verified ResNet branch (105 local tests and green Linux CI).
- [x] Feature bank: write corruption/group-isolation tests, observe failure,
  implement checked frozen inference cache, test roundtrip and rebuild rejection.
- [x] Replay: test hand-computed fusion, side-effect-free lookahead, actual-pose
  costs, masking, shared stops and budget; implement matching interfaces.
- [x] Demonstrations: hand-constructed six-view scenes verify oracle score/action,
  no hidden-label dependency, reachable-state deduplication and split separation.
- [x] BC: use synthetic decisions to test learning, mask, checkpoint reload and
  interrupted/resumed equality; implement four variants and train-only normalization.
- [x] Runner/report: freeze validation-selected protocol before test; save scene
  traces and compute metrics from traces, checked on simple known episodes.
- [x] Run real cache, demonstrations and all 4 x 3 training jobs; inspect class
  distribution, curves, validation agreement/regret and test failures.
- [x] Independent branch review, full pytest, runtime rerun/resume verification,
  report actual findings, limitations and script/output locations.

Completed 2026-10-08: 150 local tests passed; 12 training runs and 12000 evaluation
episodes completed; checked relaunch reused all results. Independent review led
to missing-checkpoint guards, full paired metadata checks and post-action oracle
diagnostics. Measured limitations are in nbv_bc_result.md.

## Contracts for parallel implementation

`FeatureBank(groups, probabilities, embeddings, positions, radii, manifest)`
uses NumPy arrays in the fixed FRONT,LEFT,RIGHT,TOP,BACK,CLOSER order.
`fingerprint` identifies the full cache; `for_split(split)` retains this identity.
Each group carries group_id, class_index/name, instance_id, split, condition,
start_index, seed and ordered source image paths.

`EpisodeProtocol(stop_threshold, cost_weight=0.05, max_views=4)`.
`OfflineEpisode(bank, index, protocol)` exposes reset(), step(Action), state(),
output (RecognitionOutput), visited (indices), legal_action_mask,
action_cost(Action, normalized=True), and side-effect-free peek(Action).
`run_episode(env, policy)` returns a serializable result and observation/action
trace with enough evidence to recompute every metric. OraclePolicy(env) is the
only policy with an environment reference. Other select(state) methods receive
only PolicyState. `generate_demonstrations(bank, protocol)` returns arrays:
embedding [M,512], uncertainty [M,1], current_view/history_mask [M,6],
legal_action_mask [M,6] bool, actions/group_indices [M] int64, action_scores [M,6].

`train_bc(train, val, output_dir, *, variant, seed, config, identity, resume=True)`
returns a summary and writes best.pt/last.pt. Variants are vanilla, uncertainty,
history, full. `LearnedBCPolicy(checkpoint_path)` implements select(state).
The identity binds bank fingerprint and protocol. Seed/config/code changes
must reject incompatible resume. Evaluation receives only selected checkpoints.

## Review focus

Incomplete/duplicate views; hash-valid but invalid arrays; no-decision episodes
and STOP-heavy data; corrupt/mismatched resume; matched test triples and policy
leakage. These require tests in the module owning the relevant boundary.
