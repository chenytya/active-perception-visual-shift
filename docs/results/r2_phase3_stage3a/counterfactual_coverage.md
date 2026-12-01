# Stage 3A: counterfactual views, coverage and a collection plan

Question: from the robot data that exist, what can be said about a view the policy did not choose?
Data: `counterfactual_scene_coverage.csv`, `counterfactual_second_view.csv`, `counterfactual_second_view_summary.csv`.

## What matched evidence would require

Same object, pose, lighting and blocker; same visual history and belief; same robot configuration; and the candidate view
reached by a move that is planned and executed under the same constraints. The stage-2 episodes were not collected for
this. Each scene (condition, object, start) was run five times, once per method, and each run visited at most four views.

## What exists

| | Normal | Low Light | Partial Occlusion |
| --- | --- | --- | --- |
| Scenes | 48 | 48 | 48 |
| Scenes with an image of all six views (from any method) | 17 | 17 | 30 |
| Candidate second views with an image, per scene (of 5) | 3.4 | 3.3 | 4.0 |
| Candidate second views with an image | 163 | 160 | 194 |
| ... and a measured FRONT-to-view move in that scene | 119 | 110 | 117 |

- **The first decision is the best-matched state.** Every episode starts at FRONT with one image, so object, pose, lighting,
  blocker, history and robot configuration agree across the five runs of a scene.
- **Later decisions are not matched.** A view seen by another method was reached from a different view with a different
  history. Its image is valid for that view of the scene, but the move cost from the current state was not measured.
- **Mean fusion makes any visited set computable.** The fused belief is the mean of single-view probabilities, so the
  belief for FRONT plus view v can be computed when an image of v exists. This holds for the frozen mean rule only.
- **Policy inputs are missing.** The frozen BC and PPO policies also read the embedding of the latest image. The embedding
  is not stored, so what a policy would have done after a different view cannot be computed from the tables.

## Render noise limits the matching

The five FRONT images of one scene are five separate renders. RTX rendering is not bit-reproducible:

- In 11 of 144 scenes the FRONT prediction differs between the five renders (Normal 2, Low Light 1, Partial Occlusion 8).
- The largest spread of the true-class probability across the five FRONT renders of one scene is 0.28.
- A closed-loop re-run of 25 episodes reproduced 22 (see `docs/results/r2_phase3_stage2_demo/README.md`).

A counterfactual built from another episode's image therefore carries this noise. It was not removed here.

## Privileged retrospective result for the second view

Uses ground truth and images acquired by other episodes of the same scene. FRONT is the mean of the five renders.
This is not a deployable score and not achievable performance.

| | Normal | Low Light | Partial Occlusion |
| --- | --- | --- | --- |
| Scenes with FRONT wrong | 3 | 0 | 15 |
| ... where at least one imaged second view gives a correct fused belief | 3 | 0 | 15 |
| Median simulated time of the cheapest such move from FRONT | 2.29 s | undefined | 1.10 s |
| Correcting second views, by view (correct / imaged) | LEFT 2/3, RIGHT 2/3, TOP 3/3, BACK 1/3, CLOSER 0/3 | none | LEFT 12/12, RIGHT 9/12, TOP 11/13, BACK 10/15, CLOSER 8/11 |

What this supports: in every scene with a wrong FRONT belief, a second view existed among the imaged ones that would have
made the fused belief correct. What it does not support: that a policy could know which view that is, that the listed
cheapest move is the cheapest overall (views without an image are not counted), or any rate for the views never imaged.
In 18 scenes the denominator is small and concentrated in a few objects.

## What cannot be evaluated

- The outcome after a refused STOP (Full BC stopped after FRONT in 82 episodes; the next view was not captured).
- Any decision after the first, with a matched move cost.
- R4 Teacher scores and R4 counterfactual diagnostics, which need all six views from the same state.
- What the frozen policies would choose from a different belief (embeddings and policy logits not stored).
- Views that no method visited in a scene: 47 of 144 scenes have at most three of six views imaged.

## Proposed bounded collection (not run in Stage 3A)

Purpose: a matched six-view table on the robot, so that second-view value and its cost are measured, not inferred.

1. **Scenes.** The same 144 stage-2 scenes (12 dev_test objects x 4 starts x 3 conditions) for diagnosis only. For anything
   that will be selected or trained, use objects from the training and validation splits on T2-Table instead; dev_test stays exploratory.
2. **Views.** From FRONT, move to each of the five other views and back to FRONT, one view per out-and-back trip: 5 images
   and 10 moves per scene. Unreachable views and planner failures are recorded as such, never replaced.
3. **Repeats.** Render FRONT and each view 3 times without moving, to measure render noise per view.
4. **Stored per image.** Single-view probabilities, logits and the 512-d embedding, so that R1 and the policies can be evaluated offline.
5. **Stored per move.** The stage-2 move summary plus the measured joint trajectory.
6. **Size.** 144 scenes x 5 views = 720 view visits and 1,440 moves, about 18 images per scene with repeats.
   At the stage-2 rate this is roughly the cost of the stage-2 evaluation itself.
7. **Second-order states.** Only if step 1 to 6 show value: for the 18 FRONT-wrong scenes, also collect every third view
   from the two cheapest second views.

Gate: do not train a view-benefit predictor on dev_test scenes, and do not report a counterfactual gain from this table
as policy performance. It measures headroom.
