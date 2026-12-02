"""Small constructed cases: target alignment, matched states, STOP and pair evidence."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from policy.actions import ACTIONS, Action
from policy.behavioral_cloning import BehavioralCloningModel
from policy.offline import OfflineEpisode, ShiftProtocol, FixedSequencePolicy, run_episode
from policy.r4 import (candidate_scores, matched_demonstrations, MovementOnlyPolicy,
                       PairLookupPolicy, reconstruct, best_fixed_order)
from test_oracle_diagnostics import bank_with_probabilities


def fixture(split="train"):
    # Entropy prefers LEFT (confidently wrong); label-aware objective prefers RIGHT.
    before = [.40, .45, .15, 0, 0, 0]
    return bank_with_probabilities([before, [0, 1, 0, 0, 0, 0], [.9, .05, .05, 0, 0, 0],
                                    before, before, before], split=split)


PROTOCOL = ShiftProtocol(0, cost_weight=.02, max_views=4, min_views=4)


def test_gt_teacher_repairs_wrong_confident_entropy_choice_without_mutating_episode():
    env = OfflineEpisode(fixture(), 0, PROTOCOL)
    env.reset()
    entropy = candidate_scores(env, "entropy")
    task = candidate_scores(env, "gt_logprob")
    assert ACTIONS[int(entropy.argmax())] == Action.LEFT
    assert ACTIONS[int(task.argmax())] == Action.RIGHT
    assert env.visited == (0,)
    assert np.isneginf(task[-1])  # STOP cannot influence viewpoint comparison.


def test_teachers_share_every_observed_state_and_mask_but_labels_differ():
    bank = fixture()
    data, diagnostic = matched_demonstrations(bank, PROTOCOL)
    a, b = data["entropy"], data["gt_logprob"]
    for field in ("embedding", "class_probabilities", "current_view", "history_mask", "legal_action_mask"):
        np.testing.assert_array_equal(a[field], b[field])
    assert (a["actions"] != b["actions"]).any()
    assert not a["legal_action_mask"][:, -1].any()
    assert len(diagnostic) == 2 * len(a["actions"])
    for row in range(len(a["actions"])):
        env = reconstruct(bank, a, row, PROTOCOL)
        np.testing.assert_allclose(env.state().class_probabilities, a["class_probabilities"][row])
        np.testing.assert_array_equal(env.state().visual_embedding, a["embedding"][row])
    with pytest.raises(ValueError, match="train/val"):
        matched_demonstrations(fixture("test"), PROTOCOL)


def test_lookup_never_uses_label_at_inference_and_masks_unavailable_actions():
    data, _ = matched_demonstrations(fixture(), PROTOCOL)
    lookup = PairLookupPolicy.fit(data["gt_logprob"])
    env = OfflineEpisode(fixture(), 0, PROTOCOL)
    env.reset()
    state = env.state()
    legal = np.zeros(6, dtype=bool)
    legal[ACTIONS.index(Action.TOP)] = True
    assert lookup.select(replace(state, legal_action_mask=legal)) == Action.TOP


def test_movement_only_baseline_uses_exactly_four_views():
    result = run_episode(OfflineEpisode(fixture(), 0, PROTOCOL), MovementOnlyPolicy(FixedSequencePolicy()))
    assert result["num_views"] == 4
    assert result["termination_reason"] == "budget_exhausted"
    with pytest.raises(ValueError, match="validation"):
        best_fixed_order(fixture(), PROTOCOL)


def test_pair_branch_is_observed_only_and_has_same_capacity_as_control():
    pair = BehavioralCloningModel(512, 6, 6, hidden_dim=8, use_probabilities=True, ambiguity_mode="pair")
    control = BehavioralCloningModel(512, 6, 6, hidden_dim=8, use_probabilities=True, ambiguity_mode="constant")
    assert sum(p.numel() for p in pair.parameters()) == sum(p.numel() for p in control.parameters())
    # Zero the common path; construct a pair branch sensitive to class 0/1 ambiguity.
    with torch.no_grad():
        for parameter in pair.parameters():
            parameter.zero_()
        pair.pair_branch[0].weight[0, 0] = 1
        pair.pair_branch[2].weight[0, 0] = 1
    args = [torch.zeros(2, 512), torch.zeros(2, 1), torch.zeros(2, 6), torch.zeros(2, 6),
            torch.tensor([[True, True, False, True, True, False]] * 2)]
    probabilities = torch.tensor([[.5, .5, 0, 0, 0, 0], [.5, 0, .5, 0, 0, 0]])
    output = pair(*args, class_probabilities=probabilities)
    assert output[0, 0] > output[1, 0]
    assert torch.isneginf(output[:, 2]).all() and torch.isneginf(output[:, -1]).all()
    control.load_state_dict(pair.state_dict())
    constant = control(*args, class_probabilities=probabilities)
    torch.testing.assert_close(constant[0], constant[1])


def test_pair_checkpoint_loads_without_training(tmp_path):
    from policy.actions import ACTION_NAMES
    from policy.train_bc import LearnedBCPolicy
    model = BehavioralCloningModel(512, 6, 6, hidden_dim=8, use_probabilities=True, ambiguity_mode="pair")
    path = tmp_path / "pair.pt"
    torch.save(dict(architecture="bc_mlp", action_names=list(ACTION_NAMES), variant="full", identity={},
                    belief_state=True, hidden_dim=8, config=dict(ambiguity_mode="pair"),
                    embedding_mean=torch.zeros(512), embedding_std=torch.ones(512),
                    model_state=model.state_dict()), path)
    env = OfflineEpisode(fixture(), 0, PROTOCOL)
    env.reset()
    policy = MovementOnlyPolicy(LearnedBCPolicy(path))
    assert policy.select(env.state()) != Action.STOP


def test_staged_cli_prepares_and_evaluates_without_training(tmp_path, monkeypatch):
    """End-to-end wiring on three fake scenes and random-weight checkpoints, no fitting."""
    import copy
    import json
    import sys
    from policy.feature_bank import ARRAY_SHAPES
    from policy.shift_bank import save_feature_bank
    from policy.actions import ACTION_NAMES
    from scripts.run_r4 import main, METHODS
    banks = [fixture(s) for s in ("train", "val", "test")]
    groups = [copy.deepcopy(b.groups[0]) for b in banks]
    arrays = {k: np.concatenate([getattr(b, k) for b in banks]) for k in ARRAY_SHAPES}
    production = save_feature_bank(groups, arrays, dict(recipe=dict(kind="r4_test")), tmp_path / "bank")
    strict_groups = copy.deepcopy(groups)
    strict_groups[0]["oof"] = dict(kind="strict_outer_fold_v1")
    save_feature_bank(strict_groups, arrays, dict(recipe=dict(kind="strict_oof_bank_v1",
                       production_bank_fingerprint=production.fingerprint)), tmp_path / "strict_bank")
    output = tmp_path / "r4"
    arguments = ["run_r4.py", "--train-bank", str(tmp_path / "strict_bank"),
                 "--eval-bank", str(tmp_path / "bank"), "--output", str(output),
                 "--seeds", "11", "--epochs", "1"]
    monkeypatch.setattr(sys, "argv", arguments)
    main()  # Default stage must never train.
    assert (output / "prepared.json").exists()
    import policy.train_bc as training_module
    calls = []

    def fake_train(train, val, path, **kwargs):
        assert train["embedding"].shape[1] == 512
        assert not train["legal_action_mask"][:, -1].any()
        assert kwargs["normalization"][0].shape == (512,)
        assert kwargs["identity"]["experiment"] == "r4"
        calls.append(kwargs["config"])

    monkeypatch.setattr(training_module, "train_bc", fake_train)
    monkeypatch.setattr(sys, "argv", arguments + ["--stage", "train"])
    main()
    assert len(calls) == len(METHODS)
    assert sum(c["ambiguity_mode"] == "pair" for c in calls) == 1
    assert sum(not c["belief_state"] for c in calls) == 1
    for method, (teacher, mode) in METHODS.items():
        belief = method != "bc_gt_no_probs"
        model = BehavioralCloningModel(512, 6, 6, hidden_dim=8, use_probabilities=belief, ambiguity_mode=mode)
        checkpoint = output / method / "seed_11" / "best.pt"
        checkpoint.parent.mkdir(parents=True)
        torch.save(dict(architecture="bc_mlp", action_names=list(ACTION_NAMES), variant="full", identity={},
                        belief_state=belief, hidden_dim=8, config=dict(ambiguity_mode=mode),
                        embedding_mean=torch.zeros(512), embedding_std=torch.ones(512),
                        model_state=model.state_dict()), checkpoint)
    monkeypatch.setattr(sys, "argv", arguments + ["--stage", "evaluate"])
    main()
    records = json.loads((output / "episodes.json").read_text())
    assert len(records) == 2 * (len(METHODS) + 3)
    assert all(r["num_views"] == 4 and r["split"] != "final_test" for r in records)
    assert (output / "pair_summary.json").exists()
    # A changed artifact fails before deployment evaluation.
    (output / "baselines.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed prepared"):
        main()
