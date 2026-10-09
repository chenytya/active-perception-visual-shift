"""Relabeling preserves observations, balanced sampling and deployed gates."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from policy.actions import Action
from policy.offline import EpisodeProtocol, OfflineEpisode, generate_demonstrations, run_episode


def bank(split="train", label=0, distance=0.):
    probabilities = np.tile([.4, .6, 0., 0., 0., 0.], (1, 6, 1)).astype(np.float32)
    probabilities[0, 1] = [.1, .9, 0., 0., 0., 0.]
    probabilities[0, 2] = [.9, .1, 0., 0., 0., 0.]
    positions = np.zeros((1, 6, 3), np.float32)
    positions[0, 1:, 0] = distance
    return SimpleNamespace(groups=[dict(group_id="g", instance_id="i", class_index=label,
                           class_name="mug" if label == 0 else "bottle", split=split,
                           condition="iid_normal", start_index=0, seed=1)],
                           probabilities=probabilities, embeddings=np.arange(6 * 512, dtype=np.float32).reshape(1, 6, 512),
                           positions=positions, radii=np.ones(1, np.float32))


def test_relabeling_changes_teacher_targets_without_changing_observations():
    from policy.rsi_experiments import relabel_archive
    source, protocol = bank(), EpisodeProtocol(0., .05, 4)
    data = generate_demonstrations(source, protocol)
    original = copy.deepcopy(data)
    entropy, audit = relabel_archive(source, data, protocol, "entropy", .05)
    truth, _ = relabel_archive(source, data, protocol, "true_probability", .05)
    assert data["actions"][0] == entropy["actions"][0] == 0  # LEFT reduces entropy while remaining wrong.
    assert truth["actions"][0] == 1  # RIGHT improves true-class probability.
    np.testing.assert_array_equal(entropy["actions"], data["actions"])
    np.testing.assert_allclose(entropy["action_scores"], data["action_scores"], atol=1e-12)
    assert audit["changed_actions"] == 0
    for key in data:
        np.testing.assert_array_equal(data[key], original[key])
        if key not in ("actions", "action_scores"):
            np.testing.assert_array_equal(truth[key], original[key])
    source.groups[0].update(class_index=1, class_name="bottle")
    other_truth, _ = relabel_archive(source, data, protocol, "true_probability", .05)
    assert other_truth["actions"][0] == 0
    for key in ("embedding", "uncertainty", "history_mask", "current_view", "legal_action_mask"):
        np.testing.assert_array_equal(other_truth[key], truth[key])


def test_removing_cost_changes_stop_target_and_zero_gain_still_stops():
    from policy.rsi_experiments import relabel_archive
    source, protocol = bank(distance=10.), EpisodeProtocol(0., .05, 4)
    data = generate_demonstrations(source, protocol)
    free, _ = relabel_archive(source, data, protocol, "entropy", 0.)
    assert data["actions"][0] == 5 and free["actions"][0] == 0
    source.probabilities[:] = [.5, .5, 0., 0., 0., 0.]
    data = generate_demonstrations(source, protocol)
    tied, _ = relabel_archive(source, data, protocol, "true_probability", 0.)
    assert np.all(tied["actions"] == 5)


def test_relabeling_rejects_changed_features_or_test_population():
    from policy.rsi_experiments import relabel_archive
    source, protocol = bank(), EpisodeProtocol(0., .05, 4)
    data = generate_demonstrations(source, protocol)
    data["embedding"][0, 0] += 1
    with pytest.raises(ValueError, match="observation|reconstruct"):
        relabel_archive(source, data, protocol, "entropy", .05)
    source.groups[0]["split"] = "test"
    with pytest.raises(ValueError, match="train|validation"):
        relabel_archive(source, data, protocol, "entropy", .05)


def test_instance_balanced_sampling_is_uniform_over_active_instances():
    from policy.rsi_experiments import sampling_rows
    data = dict(group_indices=np.array([0] * 1999 + [1]))
    groups = [dict(instance_id=name, split="train") for name in ("common", "rare", "inactive")]
    rows, summary = sampling_rows(data, groups, "instance_balanced", 11)
    assert len(rows) == 2000 and np.all((rows >= 0) & (rows < 2000))
    assert 800 < np.count_nonzero(rows == 1999) < 1200
    assert set(summary["sampled_states_by_instance"]) == {"common", "rare"}
    np.testing.assert_array_equal(rows, sampling_rows(data, groups, "instance_balanced", 11)[0])
    np.testing.assert_array_equal(sampling_rows(data, groups, "archive", 11)[0], np.arange(2000))


def test_minimum_stop_views_changes_only_policy_choice_and_preserves_mask():
    from policy.rsi_experiments import MinimumStopViewsPolicy
    class Logits:
        def logits(self, state):
            # LEFT remains the highest movement, but becomes illegal once seen.
            return np.array([9., 8., 7., 6., 5., 10.])
    env = OfflineEpisode(bank(), 0, EpisodeProtocol(0., .05, 4))
    env.reset()
    state = env.state()
    original_mask = state.legal_action_mask.copy()
    assert MinimumStopViewsPolicy(Logits(), 1).select(state) == Action.STOP
    policy = MinimumStopViewsPolicy(Logits(), 2)
    assert policy.select(state) == Action.LEFT
    assert policy.forced_stop_overrides == 1
    np.testing.assert_array_equal(state.legal_action_mask, original_mask)
    env.step(Action.LEFT)
    assert policy.select(env.state()) == Action.STOP
    assert policy.forced_stop_overrides == 1


def test_minimum_stop_views_cannot_bypass_initial_confidence_gate():
    from policy.rsi_experiments import MinimumStopViewsPolicy
    class NoDecision:
        def logits(self, state):
            raise AssertionError("The automatic gate must run before the policy")
    source = bank(split="val")
    source.probabilities[:] = [.01, .99, 0., 0., 0., 0.]
    record = run_episode(OfflineEpisode(source, 0, EpisodeProtocol(.7)), MinimumStopViewsPolicy(NoDecision(), 2))
    assert record["num_views"] == 1 and record["termination_reason"] == "confidence_threshold"


@pytest.mark.parametrize("config", [None, {}, {"objective": "entropy", "cost_weight": .05, "sampling": "archive", "min_stop_views": True},
    {"objective": "entropy", "cost_weight": .1, "sampling": "archive", "min_stop_views": 1},
    {"objective": "entropy", "cost_weight": .05, "sampling": "archive", "min_stop_views": 1, "epochs": 5}])
def test_experiment_rejects_incomplete_or_unregistered_configuration(tmp_path, config):
    from policy.rsi_experiments import run_experiment
    with pytest.raises(ValueError, match="configuration|config"):
        run_experiment(tmp_path / "missing", tmp_path / "output", config)
    assert not (tmp_path / "output").exists()


def test_complete_reuse_checks_recipe_and_artifacts_without_overwrite(tmp_path):
    from policy.rsi_experiments import _prepare_output, _finish_output
    output = tmp_path / "run"
    recipe = {"config": "fixture"}
    assert _prepare_output(output, recipe) is None
    (output / "evidence.txt").write_text("evidence")
    summary = {"state": "COMPLETE", "test_evaluated": False}
    _finish_output(output, recipe, summary)
    assert _prepare_output(output, recipe) == summary
    with pytest.raises(ValueError, match="recipe"):
        _prepare_output(output, {"config": "changed"})
    (output / "evidence.txt").unlink()
    with pytest.raises(ValueError, match="artifact|checksum"):
        _prepare_output(output, recipe)
    assert not (output / "evidence.txt").exists()
