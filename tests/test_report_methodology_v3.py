"""scripts/report_methodology_v3.py helpers on synthetic episodes (no run root needed)."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from report_methodology_v3 import termination_rows  # noqa: E402


def _episode(reason, views, method="ppo_bc", seed=11, split="val"):
    return dict(method=method, policy_seed=seed, split=split, condition="iid_normal", termination_reason=reason,
                num_views=views)


def test_termination_shares_and_mean_views_per_method_seed_split_and_condition():
    rows = termination_rows([_episode("policy_stop", 1), _episode("confidence_threshold", 2),
                             _episode("budget_exhausted", 4), _episode("policy_stop", 1),
                             _episode("budget_exhausted", 4, method="ppo_bc_nostop")])
    first = next(r for r in rows if r["method"] == "ppo_bc")
    assert first["episodes"] == 4 and first["policy_stop_share"] == .5 and first["mean_views"] == 2
    assert first["confidence_threshold_share"] == first["budget_exhausted_share"] == .25
    assert next(r for r in rows if r["method"] == "ppo_bc_nostop")["budget_exhausted_share"] == 1


def test_unknown_termination_reasons_are_refused():
    with pytest.raises(ValueError, match="Unknown termination"):
        termination_rows([_episode("budget", 4)])
