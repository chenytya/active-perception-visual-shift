"""Geometry copy screening and conversion provenance receipts."""

import numpy as np


def test_rotating_scaling_or_reordering_geometry_does_not_make_a_new_instance():
    from simulation.asset_integrity import geometry_fingerprint

    points = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 3], [1, 2, 4]], dtype=float)
    angle = np.deg2rad(37)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    transformed = points[::-1] @ rotation * 5.0 + [30, -10, 2]
    assert geometry_fingerprint(points) == geometry_fingerprint(transformed)
    assert geometry_fingerprint(points) == geometry_fingerprint(np.concatenate([points, points]))


def test_different_box_proportions_do_not_collapse_to_the_same_signature():
    from simulation.asset_integrity import geometry_fingerprint

    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
    assert geometry_fingerprint(corners * [1, 1, 2]) != geometry_fingerprint(corners * [1, 1, 3])


def test_conversion_receipt_links_source_settings_and_actual_output(tmp_path):
    from simulation.asset_integrity import conversion_is_current, write_conversion_receipt

    output = tmp_path / "model.usd"
    output.write_bytes(b"original USD")
    settings = {"preview_surface": True}
    assert not conversion_is_current(output, "source_a", settings)
    write_conversion_receipt(output, "source_a", settings)
    assert conversion_is_current(output, "source_a", settings)
    assert not conversion_is_current(output, "source_b", settings)
    assert not conversion_is_current(output, "source_a", {"preview_surface": False})
    output.write_bytes(b"modified USD")
    assert not conversion_is_current(output, "source_a", settings)
