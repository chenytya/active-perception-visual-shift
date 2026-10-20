"""Dataset partitions and paired shifts, independent of Isaac Sim."""

import pytest


def _instances():
    return [
        {
            "instance_id": f"{class_name}_{split}",
            "uid": f"{class_name}_{split}",
            "class_name": class_name,
            "split": split,
            "source_sha256": f"source_{class_name}_{split}",
            "geometry_sha256": f"geometry_{class_name}_{split}",
            "asset_path": f"{class_name}_{split}.usd",
        }
        for class_name in ("mug", "bottle")
        for split in ("train", "val", "test")
    ]


def test_same_model_cannot_leak_into_an_unseen_partition():
    from simulation.dataset_protocol import validate_instances

    instances = _instances()
    instances[2]["uid"] = instances[0]["uid"]
    with pytest.raises(ValueError, match="duplicate"):
        validate_instances(instances, ("mug", "bottle"))


def test_different_ids_with_copied_geometry_are_rejected():
    from simulation.dataset_protocol import validate_instances

    instances = _instances()
    instances[2]["geometry_sha256"] = instances[0]["geometry_sha256"]
    with pytest.raises(ValueError, match="geometry"):
        validate_instances(instances, ("mug", "bottle"))


def test_each_class_needs_an_instance_in_each_partition():
    from simulation.dataset_protocol import validate_instances

    with pytest.raises(ValueError, match="test"):
        validate_instances(_instances()[:-1], ("mug", "bottle"))


def test_conditions_preserve_the_paired_camera_start():
    from simulation.dataset_protocol import make_capture_setup

    normal = make_capture_setup("model_a", 11, "iid_normal")
    dark = make_capture_setup("model_a", 11, "low_light")
    occluded = make_capture_setup("model_a", 11, "partial_occlusion")
    assert normal.start_yaw_degrees == dark.start_yaw_degrees == occluded.start_yaw_degrees
    assert normal.radius_scale == dark.radius_scale == occluded.radius_scale
    assert normal.light_scale == occluded.light_scale == 1.0
    assert dark.light_scale == 0.1
    assert not normal.occlusion_enabled and not dark.occlusion_enabled
    assert occluded.occlusion_enabled
    assert make_capture_setup("model_a", 11, "iid_normal") == normal
    assert make_capture_setup("model_a", 23, "iid_normal").start_yaw_degrees != normal.start_yaw_degrees


def test_condition_typos_cannot_silently_generate_normal_images():
    from simulation.dataset_protocol import make_capture_setup

    with pytest.raises(ValueError, match="condition"):
        make_capture_setup("model_a", 11, "low_ligth")
