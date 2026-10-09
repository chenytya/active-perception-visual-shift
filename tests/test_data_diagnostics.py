"""Decision audits and data-size probes preserve instance boundaries."""
import numpy as np
import pytest


def groups():
    return [dict(instance_id=f"{split}_{label}_{i}", class_index=label,
                 class_name=str(label), split=split, condition="iid_normal", group_id=f"{split}_{label}_{i}_{j}")
            for split, count in (("train", 6), ("val", 1), ("test", 1))
            for label in range(6) for i in range(count) for j in range(2)]


def test_nested_subsets_are_stratified_deterministic_and_train_only():
    from evaluation.data_diagnostics import nested_instance_subsets
    population = groups()
    subsets = nested_instance_subsets(population, 101)
    assert subsets == nested_instance_subsets(list(reversed(population)), 101)
    lookup = {g["instance_id"]: g for g in population}
    assert set(subsets[12]) < set(subsets[24]) < set(subsets[36])
    for size, ids in subsets.items():
        assert len(ids) == size
        assert all(lookup[i]["split"] == "train" for i in ids)
        assert np.bincount([lookup[i]["class_index"] for i in ids], minlength=6).tolist() == [size // 6] * 6
    assert subsets[12] != nested_instance_subsets(population, 202)[12]


def test_subset_includes_every_state_of_every_selected_instance():
    from evaluation.data_diagnostics import subset_demonstrations
    population = [g for g in groups() if g["split"] == "train"]
    indices = np.array([0, 1, 1, 2, 2, 3, 4])
    data = dict(group_indices=indices, actions=np.arange(7) % 6,
                embedding=np.arange(7 * 512).reshape(7, 512))
    selected = subset_demonstrations(data, population, ["train_0_0", "train_0_2"])
    assert selected["group_indices"].tolist() == [0, 1, 1, 4]
    assert selected["actions"].tolist() == [0, 1, 2, 0]
    np.testing.assert_array_equal(selected["embedding"], data["embedding"][[0, 1, 2, 6]])
    with pytest.raises(ValueError, match="training|instance"):
        subset_demonstrations(data, population, ["val_0_0"])


def test_always_stop_uses_same_fixed_states_and_legal_score_regret():
    from evaluation.data_diagnostics import always_stop_metrics
    population = [dict(instance_id=f"i{k}", class_index=k, class_name=str(k), split="val") for k in range(3)]
    legal = np.ones((3, 6), bool)
    legal[1, 2] = False
    scores = np.array([[-.5, -.5, -.5, -.5, -.5, 0.],
                       [0., 0., 100., 0., .2, 0.], [.4, 0., 0., 0., 0., 0.]])
    data = dict(group_indices=np.array([0, 1, 2]), actions=np.array([5, 4, 0]),
                legal_action_mask=legal, action_scores=scores)
    result = always_stop_metrics(data, population)
    assert result["states"] == 3
    assert result["agreement"] == pytest.approx(1 / 3)
    assert result["oracle_regret"] == pytest.approx(.2)
    assert result["predicted_action_counts"] == {"LEFT": 0, "RIGHT": 0, "TOP": 0, "BACK": 0, "CLOSER": 0, "STOP": 3}
    assert result["confusion_matrix"][0][5] == result["confusion_matrix"][4][5] == result["confusion_matrix"][5][5] == 1
    assert result["by_class"][0]["errors"] == 0
    assert sum(row["errors"] for row in result["by_instance"]) == 2
    legal[0, 5] = False
    with pytest.raises(ValueError, match="STOP|legal"):
        always_stop_metrics(data, population)


def test_fixed_state_metrics_reject_illegal_policy_predictions():
    from evaluation.data_diagnostics import fixed_state_metrics
    data = dict(group_indices=np.array([0]), actions=np.array([5]),
                legal_action_mask=np.array([[False, True, True, True, True, True]]),
                action_scores=np.zeros((1, 6)))
    with pytest.raises(ValueError, match="illegal"):
        fixed_state_metrics(data, [dict(instance_id="a", class_index=0, class_name="mug")], np.array([0]))


def test_episode_probe_rejects_test_split_before_evaluation():
    from evaluation.data_diagnostics import evaluate_validation_episodes
    class Bank:
        groups = [dict(split="test", condition="iid_normal")]
    with pytest.raises(ValueError, match="validation"):
        evaluate_validation_episodes(Bank(), None, None, 11)
