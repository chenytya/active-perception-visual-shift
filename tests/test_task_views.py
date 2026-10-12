"""Task initialization, observation boundaries and task-specific terminal rewards."""
import json
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from policy.actions import ACTIONS, ACTION_NAMES, Action
from policy.offline import EpisodeProtocol
from policy.ppo import ActorCritic, state_tensors
from policy.task_views import (TASKS, TaskActorCritic, TaskEpisode,
                               FEATURE_TARGETS, load_feature_labels, task_state_tensors)
from vision.dataset import VIEW_IDS


def label_payload(records):
    return dict(schema_version=1, bank_fingerprint="fixture", view_ids=list(VIEW_IDS),
                targets=FEATURE_TARGETS.copy(), records=records)


def label_record():
    return dict(group_id="g", instance_id="i", start_index=0, target="handle",
                visible=[0]*6, class_name="mug", split="test", condition="iid_normal",
                source_image_sha256=["a"*64]*6,
                images=[dict(view_id=v, path=v+".png", sha256="a"*64) for v in VIEW_IDS])


def bank(split="test", confident=True):
    p = np.full((1, 6, 6), .01, dtype=np.float32) if confident else np.full((1, 6, 6), 1/6, np.float32)
    if confident:
        p[:, :, 0] = .95
    return SimpleNamespace(groups=[dict(group_id="g", instance_id="i", class_index=0,
        class_name="mug", split=split, condition="iid_normal", start_index=0, seed=11)],
        probabilities=p, embeddings=np.zeros((1, 6, 512), np.float32),
        positions=np.arange(18, dtype=np.float32).reshape(1, 6, 3), radii=np.ones(1), fingerprint="fixture")


def test_initial_variants_preserve_selected_ppo_actor_and_zero_critic(tmp_path):
    old = ActorCritic(embedding_mean=torch.linspace(-1, 1, 512), embedding_std=torch.linspace(.2, 2, 512))
    with torch.no_grad():
        old.value_head.bias.fill_(9)
    path = tmp_path / "ppo.pt"
    torch.save(dict(architecture="bc_initialized_actor_critic", hidden_dim=128,
                    action_names=list(ACTION_NAMES), model_state_dict=old.state_dict()), path)
    state, _ = TaskEpisode(bank(confident=False), 0, EpisodeProtocol(.7), {"g": [0]*6}, TASKS[0]).reset()
    reference, _ = old(*state_tensors([state]))
    for conditioned in (False, True):
        model = TaskActorCritic.from_ppo(path, conditioned)
        assert torch.equal(model.actor[0].weight[:, :525], old.actor[0].weight)
        assert torch.count_nonzero(model.actor[0].weight[:, 525:]) == 0
        assert torch.equal(model.embedding_mean, old.embedding_mean)
        assert torch.equal(model.embedding_std, old.embedding_std)
        for task in TASKS:
            tensors = task_state_tensors([state], [task], conditioned)
            assert tensors[-1].dtype == torch.bool
            logits, values = model(*tensors)
            # Copied weights stay bit-exact (above). The 525-column slice has
            # row stride 527, so CPU BLAS implementations can round its GEMM
            # differently from the original contiguous stride-525 matrix.
            torch.testing.assert_close(logits, reference, rtol=1e-6, atol=1e-6)
            assert values.tolist() == [0.]
            assert model.select(state, task) == old.select(state)


def test_identify_gate_and_inspection_no_confidence_or_label_gate():
    protocol = EpisodeProtocol(.7)
    state, info = TaskEpisode(bank(), 0, protocol, {"g": [1]*6}, "IDENTIFY").reset()
    assert state is None and info["done"] and info["reward"] == 1
    env = TaskEpisode(bank(), 0, protocol, {"g": [1]*6}, "INSPECT_FEATURE")
    state, info = env.reset()
    assert state is not None and not info["done"] and info["reward"] == 0
    for action in ACTIONS[:3]:
        _, reward, done, info = env.step(action)
    assert done and info["record"]["num_views"] == 4
    assert info["record"]["termination_reason"] == "budget_exhausted"
    assert info["record"]["feature_success"]
    assert reward < 1


def test_all_invisible_retained_stop_reward_and_observation_independent_of_labels():
    a = TaskEpisode(bank(), 0, EpisodeProtocol(.7), {"g": [0]*6}, "INSPECT_FEATURE")
    b = TaskEpisode(bank(), 0, EpisodeProtocol(.7), {"g": [1]*6}, "INSPECT_FEATURE")
    x, _ = a.reset()
    y, _ = b.reset()
    assert all(torch.equal(i, j) for i, j in zip(task_state_tensors([x], [TASKS[1]], True), task_state_tensors([y], [TASKS[1]], True)))
    _, reward, done, info = a.step(Action.STOP)
    assert done and reward == 0 and info["record"]["unreachable"]
    assert info["record"]["class_correct"] and not info["record"]["success"]
    assert info["record"]["trace"][0]["movement_cost_m"] == 0
    with pytest.raises(RuntimeError):
        a.step(Action.STOP)


def test_labels_strict_count_binary_and_metadata(tmp_path):
    record = label_record()
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(label_payload([record])))
    with pytest.raises(ValueError):
        load_feature_labels(path)
    assert load_feature_labels(path, bank(), expected_groups=1) == {"g": (False,)*6}
    record["visible"][0] = .5
    path.write_text(json.dumps(label_payload([record])))
    with pytest.raises(ValueError):
        load_feature_labels(path, expected_groups=1)


@pytest.mark.parametrize("field,value", [("schema_version", 2), ("bank_fingerprint", "changed"),
    ("view_ids", list(reversed(VIEW_IDS))), ("targets", dict(mug="class confidence"))])
def test_changed_frozen_contract_rejected(tmp_path, field, value):
    payload = label_payload([label_record()])
    payload[field] = value
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_feature_labels(path, bank(), expected_groups=1)


@pytest.mark.parametrize("field,value", [("instance_id", "different"), ("start_index", 1),
                                        ("target", "confidence")])
def test_changed_scene_target_rejected(tmp_path, field, value):
    record = label_record()
    record[field] = value
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(label_payload([record])))
    with pytest.raises(ValueError):
        load_feature_labels(path, bank(), expected_groups=1)


def test_source_verification_requires_bank_paths_and_matching_hashes(tmp_path):
    record = label_record()
    fixture = bank()
    fixture.groups[0].update(source_root=str(tmp_path), images=[v+".png" for v in VIEW_IDS])
    digest = hashlib.sha256(b"frozen RGB").hexdigest()
    for image in record["images"]:
        source = tmp_path / (image["view_id"]+".png")
        source.write_bytes(b"frozen RGB")
        image.update(path=str(source), sha256=digest)
    record["source_image_sha256"] = [digest]*6
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(label_payload([record])))
    assert load_feature_labels(path, fixture, expected_groups=1, verify_sources=True)["g"] == (False,)*6
    record["images"][0]["path"] = str(tmp_path / "elsewhere.png")
    path.write_text(json.dumps(label_payload([record])))
    with pytest.raises(ValueError, match="path mismatch"):
        load_feature_labels(path, fixture, expected_groups=1, verify_sources=True)


def test_task_boundary_rejects_unknown_and_agnostic_leak():
    state, _ = TaskEpisode(bank(), 0, EpisodeProtocol(.7), {"g": [0]*6}, TASKS[1]).reset()
    with pytest.raises(ValueError):
        task_state_tensors([state], ["unknown"], True)
    inputs = list(task_state_tensors([state], [TASKS[1]], False))
    inputs[-2][0, 0] = 1
    with pytest.raises(ValueError):
        TaskActorCritic(False)(*inputs)
