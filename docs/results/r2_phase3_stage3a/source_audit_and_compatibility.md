# Stage 3A: source audit and module compatibility

Read-only audit. R1, R3 and R4 were read with `git show`; no branch was checked out or merged, and nothing named
`final_test` was opened. Numbers for R2 come from `source_audit.json` and `reproduction_check.csv` in this directory.

## 1. Sources

| Module | Ref | Commit |
| --- | --- | --- |
| R2 (robot, stage 2) | `origin/feature/r2-phase3-stage2-visual-shift` | `c0db568` |
| R1 (evidence fusion) | `origin/feature/r1-evidence-fusion` | `90b22e3` |
| R3 (stopping) | `origin/feature/r3-stop-diagnostics` | `6b76bfb` |
| R4 (view selection) | `origin/feature/r4-ambiguity-aware` | `010723c` |

All four branch from `6be1af3` independently. No R1, R3 or R4 module file exists on the R2 branch, so any integration
needs a merge, not configuration. R1 changes `policy/offline.py`; R4 changes `policy/behavioral_cloning.py` and `policy/train_bc.py`.

## 2. R2 data: what exists and what does not

| Item | Status |
| --- | --- |
| Episode logs | 720 of 720 present; all match the published SHA-256 checksums |
| Stage-2 run | one commit (`6a9eeea`), fingerprint `b2cb8b7f3e30...`, stage-2 verification passed |
| Model hashes | recognizer `a5c10115...`, calibration `e1fc0d1b...`, `bc_full` `0bc9fd5c...`, `ppo_bc_nostop` `7a410f99...` |
| Fused class probabilities per observation | in every episode log (1,600 observations) |
| Single-view class probabilities per observation | not in the episode logs; in the published `observations.csv` (recomputed from the saved images by the stage-2 verifier). The mean of these rows equals the logged fused vector for all 1,600 observations (largest difference 0) |
| Logits, embeddings | not stored. Recomputable from the saved 512 x 512 images with the frozen recognizer; not done here |
| Policy logits or action probabilities, rejected candidates | not stored. Only the chosen action is known |
| Per-move summary | all 910 attempted moves: source, target, plan method, planned and simulated time, joint and camera path length, clearances, contacts, failure reason |
| Continuous joint trajectories | not stored (replayed for six episodes for the demo videos only) |
| Failure timing | step and requested view of all 30 failed episodes; a rejected move executed nothing |
| Views that were not visited | no image. An episode holds at most 4 of 6 views |

Reproduction of the published stage-2 table (`summary.csv`): 210 quantities (15 cells x 14 quantities) recomputed from the
logs, 0 mismatches. Totals: 720 scheduled, 690 completed, 30 failed, 661 task successes, 1,600 observations,
910 attempted moves, 880 executed, 880 passed every check, 0 PhysX contacts.

## 3. What each module assumes

| | R2 robot loop | R1 fusion | R3 stopping | R4 view selection |
| --- | --- | --- | --- | --- |
| Input at decision time | image, fused belief, view state | per-view probabilities and view ids; `quality_*` also needs logits or embedding and image statistics; `evidential` needs embeddings | fused posterior history only | policy state only (deployed policies); labels and all six views for the Teacher |
| Belief | mean of calibrated single-view probabilities | replaces the mean | assumes mean (recovers per-view rows by inverting it) | assumes mean |
| Policy state | 512-d latest embedding, entropy, current view, history, fused probabilities (531-d) | unchanged layout, new fused values | unchanged | 531-d; one variant drops the embedding |
| Temperature | 1.3303 (frozen) | same | same | same |
| Stop rules | budget (4), then entropy <= 0.70 after >= 2 views, then learned STOP; plus motion failure | none (main comparison has no early stop) | rule-owned stop from view 2 with the automatic stop off, or a gate on the learned STOP | none; exactly 4 views, STOP masked |
| Policies used | frozen `bc_full:11`, `ppo_bc_nostop:11` | fixed sequence | `ppo_bc`, `ppo_scratch` (3 seeds), fixed sequence | its own BC students |
| View order | FRONT, LEFT, RIGHT, TOP, BACK, CLOSER | same | same | same |
| Budget | 4 | 4 | 4 | 4 |
| Movement cost | simulated seconds, joint radians, camera metres | 0.02 x normalized Euclidean camera travel | same as R1, also inside `risk_cost` | same as R1, inside both Teachers |
| Reachability, failed moves | measured; a failed move ends the episode | not modelled | not modelled | not modelled |
| Fit | nothing | strict OOF train, Normal | strict OOF train, three conditions | strict OOF train, Normal |
| Select | nothing | Normal policy_val | policy_val in three conditions (declared protocol change) | Normal val |
| Report | dev_test on the robot | dev_test planned, not evaluated | dev_test | val and dev_test |
| Artifacts in git | none needed | reliability and EDL models | thresholds only; risk model weights are not in git | reports only; checkpoints and lookup table are not in git |

No R1, R3 or R4 code path used the final test. Nothing in the three modules was selected on dev_test.

## 4. Published results of the modules, and what they do not show

**R1.** Only Normal validation numbers exist (`selection_frozen.json`, `test_evaluated: false`): mean fusion NLL 0.406 and
accuracy 0.907; `conf_lin` (beta 8) 0.292 and 0.913; `conf_log` (beta 4) 0.285 and 0.913; `quality_all` 0.299 and 0.913.
There is no dev_test or shift result. No single fuser was selected. The image-only reliability model is near chance
(cross-validated AUROC 0.54). R1 validation results are not robot evidence.

**R3.** The STOP gate was selected for and evaluated on PPO policies with a learned STOP (`ppo_bc`, `ppo_scratch`). Full BC
was never gated. A gate does nothing for PPO-BC-NoSTOP, which has no learned STOP. Frozen values: margin gate 0.25 and risk
gate 0.36 for `ppo_bc`; rule-owned stops entropy <= 1.0, margin >= 0.25, entropy <= 1.2 with agreement. On dev_test the
rule-owned stops raise utility through fewer views, not fewer errors. The result document says the risk model has 14
features; the code lists 9; the weights are not in git, so this could not be resolved.

**R4.** The 2-point gain (92.20 % against 90.15 % next-step correct on 4,680 validation states) belongs to the ground-truth
Teacher, which uses labels and views the robot has not seen. It is a privileged diagnostic. Among deployable policies no
learned R4 policy beats the validation-selected fixed sequence. R4 has no PPO result and no stopping.

## 5. Mismatches to resolve before integration

1. **Code location.** Three separate branches, none on R2.
2. **Cost units.** R1, R3 and R4 use normalized camera travel. The robot's measured cost is not proportional to it:
   FRONT to CLOSER takes 0.97 s, FRONT to LEFT 4.57 s (`transition_cost_matrix.csv`). `risk_cost` and both R4 Teachers
   have the Euclidean cost built in.
3. **Stopping protocol.** R2, R3 family A, R3 family B, R4 and R1's threshold study each use a different one.
4. **R3 gate and Full BC.** No gate threshold was selected for BC. The frozen PPO value can only be checked for transfer.
5. **Fusion and R3.** R3 recovers per-view rows by inverting the mean. If R1 replaces the mean, that step is invalid;
   the planned hand-off of per-view probabilities is not implemented in `stop_rules.py`.
6. **Fusion and the policies.** A different fused vector changes the policy state of the frozen BC and PPO checkpoints,
   which were trained with mean fusion. A fusion change is not a fixed-trajectory change once it is in the loop.
7. **R1 inputs.** `quality_prob`, `quality_all` and `evidential` need logits or embeddings that the robot logs do not hold.
   The image-quality features assume a plain background taken from a 4-pixel border; robot images contain the table and the arm.
8. **R4 policies.** They are different checkpoints, trained for exactly four views without STOP, and are not in git.
9. **Selection protocols.** R3 selected on shifted validation data; R1 and R4 on Normal only; R2 claims the unchanged v3 freeze.
10. **Feasibility.** The modules assume every unvisited view is legal. On T2-Table CLOSER is unreachable for one bowl,
    and a reachable view can still have no path from the current state.
11. **Feature distribution.** All fitted pieces were fitted on simulator strict-OOF features. The robot images are a
    further shift (different camera distance, object scale, table and arm in view).

## 6. What can be scored from the robot logs

| Analysis | Possible | Why |
| --- | --- | --- |
| Fusion of the visited views with `mean`, `geo`, `conf_lin`, `conf_log` | yes | needs only per-view probabilities |
| R1 `quality_*`, `evidential` | no | logits or embeddings missing |
| R3 entropy, margin, agreement signals at each decision | yes | computed from fused and single-view probabilities |
| R3 risk rules | no | weights not in git |
| A rule that stops earlier than the robot did | yes | truncate the log |
| A gate that refuses a STOP and continues | no | the next view was never captured |
| R4 Teacher, counterfactual view scores | no | need all six views from the same state |
| Second view from FRONT using images of other episodes of the same scene | partly | see `counterfactual_coverage.md` |

Source of the R1, R3 and R4 facts: the files named in section 3, read at the commits in section 1.
