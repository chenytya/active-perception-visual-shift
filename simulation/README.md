# Simulation & Data

The planned research platform is Isaac Sim with **one movable RGB camera** and several reachable views of each 3D object instance. The adapter should map `LEFT`, `RIGHT`, `TOP`, `BACK`, `CLOSER`, and `STOP` to legal camera transitions and report movement cost. Keep simulator-specific calls inside this directory. Build instance-disjoint training, validation, and unseen test partitions; images from the same 3D instance must not cross into an unseen-instance test split. Generate repeatable IID, low-light, and partial-occlusion conditions, multiple starts, and random seeds.

The present `InspectionEnvironment.get_view(view_id)` returns a deterministic synthetic BGR image for the old binary control-flow demo. Numeric view IDs and synthetic defect labels are temporary fixtures, not the planned action semantics or active object recognition dataset. Labels must be exposed to training and evaluation, not to the deployed policy.
