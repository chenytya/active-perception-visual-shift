"""Completion receipts reject tampered checkpoints and unmatched evaluation."""
import hashlib
import json

import pytest

from scripts.r4_receipt import create_receipt


def fixture(root):
    def write(name, value):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    write("recipe.json", dict(methods={"bc": "fixture"}, seeds=[11]))
    write("prepared.json", {})
    directory = root / "bc/seed_11"
    directory.mkdir(parents=True)
    path = directory / "best.pt"
    path.write_bytes(b"checkpoint fixture")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    write("bc/seed_11/summary.json", dict(state="COMPLETE", artifacts_sha256={"best.pt": digest},
                                         best_checkpoint_sha256=digest))
    episodes = [dict(method=m, policy_seed=s, split=split, group_id=split, num_views=4)
                for m, s in (("bc", 11), ("random", 11), ("fixed_sequence", 0), ("pair_lookup", 0))
                for split in ("val", "test")]
    write("episodes.json", episodes)
    for name in ("provenance.json", "summary.json", "observed_pair_actions.json", "pair_summary.json", "baselines.json"):
        write(name, {})


def test_receipt_verifies_checkpoint_and_preserves_prior_receipt(tmp_path):
    fixture(tmp_path)
    result = create_receipt(tmp_path)
    assert result["trained_models"] == 1 and result["evaluation_episodes"] == 8
    with pytest.raises(FileExistsError):
        create_receipt(tmp_path)


def test_receipt_rejects_changed_checkpoint(tmp_path):
    fixture(tmp_path)
    (tmp_path / "bc/seed_11/best.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="mismatch"):
        create_receipt(tmp_path)


def test_receipt_rejects_missing_method_episodes(tmp_path):
    fixture(tmp_path)
    path = tmp_path / "episodes.json"
    path.write_text(json.dumps(json.loads(path.read_text())[:-1]))
    with pytest.raises(ValueError, match="Missing evaluation"):
        create_receipt(tmp_path)
