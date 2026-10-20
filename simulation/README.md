# Simulation & Data

`isaac_ycb_environment.py` is the Isaac Sim adapter for one movable RGB camera; `camera_views.py` defines the six named absolute poses, the one-hot current view, the visited mask, the legal-action mask and the Euclidean movement cost that every policy shares. `dataset_collection.py`, `dataset_protocol.py`, `dataset_validation.py` and `asset_integrity.py` implement the frozen v2 collection; `offline_ppo_environment.py` wraps the offline six-view replay for PPO. Frozen instance manifests are in `data/manifests/`. Contracts and executed decisions are in [the Phase 1 specification](../docs/phase1_spec.md).

`InspectionEnvironment.get_view(view_id)` retains the old numeric-view binary BGR fixture. `ActionFixtureEnvironment` adapts it to named actions for CPU integration tests; its toy action transitions and one-hot views belong to that fixture.
