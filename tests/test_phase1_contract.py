"""Cross-file checks for the executed Phase 1 configuration and manifest contracts."""

import json
from pathlib import Path

import yaml

from policy.actions import ACTION_NAMES
from policy.offline import EpisodeProtocol
from simulation.camera_views import VIEW_IDS

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ("experiment", "policy", "simulation", "vision", "bc")


def _load(name):
    return yaml.safe_load((ROOT / f"configs/{name}.yaml").read_text(encoding="utf-8"))


def test_configs_share_action_order_and_view_budget():
    experiment, policy, simulation, vision = (_load(n) for n in CONFIGS[:4])
    assert tuple(policy["actions"]) == tuple(simulation["actions"]) == ACTION_NAMES
    assert tuple(simulation["view_ids"]) == VIEW_IDS
    assert policy["max_views"] == experiment["max_views"] == 4
    assert max(experiment["success_at_k"]) <= experiment["max_views"]
    assert policy["uncertainty_method"] == vision["uncertainty_method"] == "predictive_entropy"


def test_phase1_placeholders_are_resolved_to_executed_values():
    for name in CONFIGS:
        assert "TBD" not in (ROOT / f"configs/{name}.yaml").read_text(encoding="utf-8"), name
    policy, experiment, vision, bc = (_load(n) for n in ("policy", "experiment", "vision", "bc"))
    cost = experiment["movement_cost"]["parameters"]
    assert policy["stop_threshold"] == 0.7
    assert policy["oracle_cost_weight"] == bc["cost_weight"] == cost["oracle_cost_weight"]
    assert EpisodeProtocol(stop_threshold=policy["stop_threshold"]).cost_weight == policy["oracle_cost_weight"]
    assert cost["utility_cost_weight"] == 0.02
    assert cost["normalization"] == "scene_camera_radius"
    assert vision["ece_bins"] == experiment["ece_bins"] == 15
    assert vision["view_fusion"] == "arithmetic_mean_of_calibrated_probabilities"


def test_manifest_partitions_are_instance_disjoint():
    experiment = _load("experiment")
    seen = set()
    for split, path in experiment["manifests"].items():
        manifest = json.loads((ROOT / path).read_text())
        assert manifest["split"] == split
        ids = [entry["instance_id"] for entry in manifest["instances"]]
        assert len(ids) == len(set(ids))
        assert seen.isdisjoint(ids)
        seen.update(ids)
