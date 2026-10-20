"""Deterministic pixel-space training augmentation for the recognizer."""
import pytest
import torch

from vision.preprocessing import IMAGENET_MEAN, IMAGENET_STD
from vision.train import AUGMENTATION_DEFAULTS, augment_batch, validate_augmentation

MEAN = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
STD = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)


def _normalized(pixels):
    return (pixels - MEAN) / STD


def _pixels(normalized):
    return normalized * STD + MEAN


def _gradient_batch(count=4, size=16):
    ramp = torch.linspace(0.2, 0.9, size).view(1, 1, 1, size).expand(count, 3, size, size).clone()
    return _normalized(ramp)


def test_validation_merges_defaults_and_rejects_bad_values():
    assert validate_augmentation(None) is None
    merged = validate_augmentation({})
    assert merged == {**AUGMENTATION_DEFAULTS, 'brightness_range': [.08, 1.], 'gamma_range': [.8, 1.25],
                      'erase_area': [.05, .35], 'erase_aspect': [.3, 3.3]}
    for bad in ({'unknown': 1}, {'flip_probability': 1.5}, {'brightness_range': [0., 1.]},
                {'brightness_range': [.5, .1]}, {'erase_area': [.1, 2.]}, {'requantize': 'yes'}, 'none'):
        with pytest.raises(ValueError):
            validate_augmentation(bad)


def test_brightness_scale_is_exact_without_other_transforms():
    cfg = validate_augmentation(dict(brightness_probability=1., brightness_range=[.25, .25], gamma_probability=0.,
                                     erase_probability=0., flip_probability=0., requantize=False))
    batch = _gradient_batch()
    out = augment_batch(batch, cfg, torch.Generator().manual_seed(1))
    assert torch.allclose(_pixels(out), _pixels(batch) * .25, atol=1e-6)
    quantized = augment_batch(batch, validate_augmentation(dict(brightness_probability=0., gamma_probability=0.,
                              erase_probability=0., flip_probability=0.)), torch.Generator().manual_seed(1))
    levels = _pixels(quantized) * 255.
    assert torch.allclose(levels, levels.round(), atol=1e-4)


def test_flip_and_erase_are_applied_and_replay_with_the_same_seed():
    cfg = validate_augmentation(dict(brightness_probability=0., gamma_probability=0., erase_probability=0.,
                                     flip_probability=1., requantize=False))
    batch = _gradient_batch()
    assert torch.allclose(_pixels(augment_batch(batch, cfg, torch.Generator().manual_seed(3))),
                          _pixels(batch).flip(-1), atol=1e-6)
    cfg = validate_augmentation(dict(brightness_probability=0., gamma_probability=0., erase_probability=1.,
                                     erase_area=[.2, .2], erase_aspect=[1., 1.], flip_probability=0., requantize=False))
    first = augment_batch(batch, cfg, torch.Generator().manual_seed(5))
    second = augment_batch(batch, cfg, torch.Generator().manual_seed(5))
    third = augment_batch(batch, cfg, torch.Generator().manual_seed(6))
    assert torch.equal(first, second) and not torch.equal(first, third)
    changed = (_pixels(first) - _pixels(batch)).abs().sum(dim=1) > 1e-6
    # A 20% area square on a 16x16 image is a 7x7 box.
    assert changed.sum(dim=(1, 2)).tolist() == [49] * 4
    for index in range(4):
        rows, cols = torch.nonzero(changed[index], as_tuple=True)
        region = _pixels(first)[index][:, rows.min():rows.max() + 1, cols.min():cols.max() + 1]
        assert region.std(dim=(1, 2)).max() < 1e-6
    assert _pixels(first).min() >= 0 and _pixels(first).max() <= 1
    with pytest.raises(ValueError):
        augment_batch(batch[0], cfg, torch.Generator())
