"""Multiclass accuracy and retained binary-fixture metrics."""

import pytest

from evaluation.metrics import recognition_accuracy, inspection_accuracy, defect_recall


def test_multiclass_accuracy():
    assert recognition_accuracy([0, 1, 2], [0, 2, 2]) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        recognition_accuracy([], [])


def test_legacy_binary_metrics():
    assert inspection_accuracy([True, False], [True, True]) == 0.5
    assert defect_recall([True, False], [True, True]) == 0.5
