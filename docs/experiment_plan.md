# Experiment plan

1. Define inspection scenes, viewpoint IDs, defect labels, and scene-level train, validation, and test splits. Keep scenes from the same object out of multiple splits.
2. Collect expert decisions over the same observation budget available to the learned policy. Train a Behavioral Cloning model from visual embeddings, uncertainty, and viewpoint history. Keep the expert as a transparent placeholder until training is implemented.
3. Evaluate fixed-view inspection, random viewpoint selection, heuristic uncertainty-based viewpoint selection, and the learned policy on matched scenes and seeds.
4. Measure inspection accuracy, defect recall, average number of observations, inspection cost, final uncertainty, and human intervention rate. Define costs and thresholds before comparing methods.
5. Repeat evaluation under lighting changes, occlusion, image degradation, and unseen defect locations. Report each shift separately and include uncertainty calibration checks.

The initial synthetic example only checks interfaces and control flow. Real comparisons require a documented dataset, repeated trials, uncertainty calibration, and held-out evaluation.
