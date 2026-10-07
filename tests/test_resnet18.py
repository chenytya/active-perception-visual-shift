"""ResNet feature, optimization boundaries, and checkpoint inference contracts."""

import json
import math
import hashlib

import numpy as np
import pytest
import torch
from torch import nn

from vision import inference, model


CLASSES = ["mug", "bottle", "can", "bowl", "camera", "laptop"]


@pytest.fixture(autouse=True)
def small_cpu_thread_pool():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def make_model():
    assert hasattr(model, "ResNet18Classifier"), "The six-class model is not implemented"
    return model.ResNet18Classifier(pretrained=False)


def test_forward_exposes_six_logits_and_the_pooled_512_feature():
    network = make_model().eval()
    images = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        logits, embedding = network.forward_with_embedding(images)
        direct_logits = network(images)
    assert logits.shape == (2, 6)
    assert embedding.shape == (2, 512)
    torch.testing.assert_close(logits, direct_logits)
    torch.testing.assert_close(logits, network.backbone.fc(embedding))


@pytest.mark.parametrize("stage", ["head", "finetune"])
def test_training_stages_update_only_the_approved_layers_and_keep_bn_fixed(stage):
    torch.manual_seed(81)
    network = make_model()
    network.set_training_stage(stage)
    network.train()
    bn_before = {
        name: (module.running_mean.clone(), module.running_var.clone(),
               module.num_batches_tracked.clone())
        for name, module in network.named_modules() if isinstance(module, nn.BatchNorm2d)
    }
    before = {name: param.detach().clone() for name, param in network.named_parameters()}
    optimizer = torch.optim.SGD([p for p in network.parameters() if p.requires_grad], lr=0.05)
    loss = nn.functional.cross_entropy(network(torch.rand(2, 3, 64, 64)), torch.tensor([0, 4]))
    loss.backward()
    optimizer.step()

    parameters = dict(network.named_parameters())
    assert not torch.equal(before["backbone.fc.weight"], parameters["backbone.fc.weight"])
    assert torch.equal(before["backbone.layer2.0.conv1.weight"], parameters["backbone.layer2.0.conv1.weight"])
    assert torch.equal(before["backbone.conv1.weight"], parameters["backbone.conv1.weight"])
    for layer in (3, 4):
        key = f"backbone.layer{layer}.0.conv1.weight"
        assert (not torch.equal(before[key], parameters[key])) == (stage == "finetune")
    for name, module in network.named_modules():
        if isinstance(module, nn.BatchNorm2d):
            assert not module.training
            assert not module.weight.requires_grad
            assert not module.bias.requires_grad
            assert module.weight.grad is None
            assert module.bias.grad is None
            torch.testing.assert_close(module.running_mean, bn_before[name][0], rtol=0, atol=0)
            torch.testing.assert_close(module.running_var, bn_before[name][1], rtol=0, atol=0)
            assert torch.equal(module.num_batches_tracked, bn_before[name][2])


def test_unknown_training_stage_is_rejected_without_unfreezing_parameters():
    network = make_model()
    network.set_training_stage("head")
    previous = [p.requires_grad for p in network.parameters()]
    with pytest.raises(ValueError, match="stage"):
        network.set_training_stage("all")
    assert [p.requires_grad for p in network.parameters()] == previous


def test_recognizer_roundtrip_preserves_rgb_features_and_applies_temperature(tmp_path):
    from vision.preprocessing import preprocess_rgb

    torch.manual_seed(9)
    network = make_model().eval()
    with torch.no_grad():
        network.backbone.fc.weight.zero_()
        network.backbone.fc.bias.copy_(torch.tensor([2.0, 0.0, -2.0, 0.0, 0.0, 0.0]))
    checkpoint = tmp_path / "best.pt"
    torch.save({"architecture": "resnet18", "model_state": network.state_dict(),
                "class_names": CLASSES, "image_size": 64, "temperature": 1.0}, checkpoint)
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({
        "temperature": 2.0,
        "best_checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }), encoding="utf-8")
    assert hasattr(inference, "ResNet18Recognizer"), "The checkpoint recognizer is not implemented"
    recognizer = inference.ResNet18Recognizer(checkpoint, calibration_path=calibration)
    rgb = np.zeros((90, 120, 3), dtype=np.uint8)
    rgb[:, :, 0] = 255
    result = recognizer.predict(rgb)
    expected_p = np.exp(np.array([1.0, 0.0, -1.0, 0.0, 0.0, 0.0]))
    expected_p /= expected_p.sum()
    np.testing.assert_allclose(result.class_probabilities, expected_p, rtol=1e-6)
    with torch.inference_mode():
        _, embedding = network.forward_with_embedding(preprocess_rgb(rgb, image_size=64).unsqueeze(0))
    np.testing.assert_allclose(result.visual_embedding, embedding[0].numpy(), rtol=1e-5, atol=1e-6)
    assert result.visual_embedding.shape == (512,)
    assert result.uncertainty == pytest.approx(-np.sum(expected_p * np.log(expected_p)), rel=1e-6)
    assert not recognizer.model.training


@pytest.mark.parametrize("key,value", [
    ("architecture", "resnet50"),
    ("class_names", ["bottle", "mug", "can", "bowl", "camera", "laptop"]),
    ("image_size", 0),
    ("image_size", 224.5),
    ("temperature", 0),
    ("temperature", -1),
    ("temperature", math.nan),
    ("temperature", math.inf),
])
def test_recognizer_rejects_incompatible_or_nonfinite_checkpoint_metadata(tmp_path, key, value):
    assert hasattr(inference, "ResNet18Recognizer"), "The checkpoint recognizer is not implemented"
    payload = {"architecture": "resnet18", "model_state": {}, "class_names": CLASSES,
               "image_size": 64, "temperature": 1.0}
    payload[key] = value
    checkpoint = tmp_path / "invalid.pt"
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match=key):
        inference.ResNet18Recognizer(checkpoint)


@pytest.mark.parametrize("recorded_hash", [None, "0" * 64])
def test_calibration_requires_identity_of_the_actual_checkpoint(tmp_path, recorded_hash):
    checkpoint = tmp_path / "best.pt"
    torch.save({"architecture": "resnet18", "model_state": make_model().state_dict(),
                "class_names": CLASSES, "image_size": 64}, checkpoint)
    payload = {"temperature": 2.0, "class_names": CLASSES}
    if recorded_hash is not None:
        payload["best_checkpoint_sha256"] = recorded_hash
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint"):
        inference.ResNet18Recognizer(checkpoint, calibration_path=calibration)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for precision regression")
def test_cuda_single_image_probabilities_agree_with_batch_validation(tmp_path):
    from vision.preprocessing import preprocess_rgb

    torch.manual_seed(9)
    checkpoint = tmp_path / "gpu.pt"
    torch.save({"architecture": "resnet18", "model_state": make_model().state_dict(),
                "class_names": CLASSES, "image_size": 224}, checkpoint)
    rgb = np.random.default_rng(9).integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
    old_cudnn = torch.backends.cudnn.allow_tf32
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    try:
        # Reproduce a caller whose process enables accelerated TF32 kernels.
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        recognizer = inference.ResNet18Recognizer(checkpoint, device="cuda")
        individual = recognizer.predict(rgb).class_probabilities
        batch = preprocess_rgb(rgb).unsqueeze(0).repeat(64, 1, 1, 1).cuda()
        with torch.inference_mode():
            batched = recognizer.model(batch).softmax(dim=1)[0].cpu().numpy()
        np.testing.assert_allclose(individual, batched, rtol=1e-5, atol=1e-5)
    finally:
        torch.backends.cudnn.allow_tf32 = old_cudnn
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
