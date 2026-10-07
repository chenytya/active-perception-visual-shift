"""Cross-file checks for planned configuration and manifest contracts."""

import json
from pathlib import Path

import yaml

from policy.actions import ACTION_NAMES

ROOT = Path(__file__).resolve().parents[1]


def test_configs_share_action_order_and_view_budget():
    policy = yaml.safe_load((ROOT / "configs/policy.yaml").read_text())
    simulation = yaml.safe_load((ROOT / "configs/simulation.yaml").read_text())
    experiment = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
    vision = yaml.safe_load((ROOT / "configs/vision.yaml").read_text())
    assert tuple(policy["actions"]) == tuple(simulation["actions"]) == ACTION_NAMES
    assert policy["max_views"] == experiment["max_views"] == 4
    assert max(experiment["success_at_k"]) <= experiment["max_views"]
    assert policy["uncertainty_method"] == vision["uncertainty_method"] == "predictive_entropy"
    assert policy["stop_threshold"] == policy["oracle_cost_weight"] == "TBD"


def test_manifest_partitions_are_instance_disjoint():
    experiment = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
    seen = set()
    for split, path in experiment["manifests"].items():
        manifest = json.loads((ROOT / path).read_text())
        assert manifest["split"] == split
        ids = [entry["instance_id"] for entry in manifest["instances"]]
        assert len(ids) == len(set(ids))
        assert seen.isdisjoint(ids)
        seen.update(ids)
