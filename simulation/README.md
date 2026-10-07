# Simulation & Data

The planned Isaac Sim adapter provides observations from one movable RGB camera, named camera actions, current-view representation, history, and legal-action masks. Object-instance manifest templates are in `data/manifests/`. Contracts and open decisions are in [the Phase 1 specification](../docs/phase1_spec.md).

`InspectionEnvironment.get_view(view_id)` retains the old numeric-view binary BGR fixture. `ActionFixtureEnvironment` adapts it to named actions for CPU integration tests; its toy action transitions and one-hot views belong to that fixture.
