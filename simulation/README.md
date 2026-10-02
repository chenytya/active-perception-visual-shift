# Simulation & Data

The planned research platform is Isaac Sim with **one movable RGB camera** and several reachable views of each 3D object instance. The adapter should map `LEFT`, `RIGHT`, `TOP`, `BACK`, `CLOSER`, and `STOP` to legal camera transitions and report movement cost. The adapter contains simulator-specific calls in this directory. Build instance-disjoint training, validation, and unseen test partitions; each 3D instance belongs to one partition. Generate repeatable IID, low-light, and partial-occlusion conditions, multiple starts, and random seeds.

The present `InspectionEnvironment.get_view(view_id)` returns a deterministic synthetic BGR image for the old binary control-flow demo. Numeric view IDs and synthetic defect labels belong to the control-flow fixture. Training and evaluation access object labels; the viewpoint policy uses its observation history.
