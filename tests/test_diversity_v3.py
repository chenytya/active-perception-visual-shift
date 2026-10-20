"""Diversity v3: manifest rules (splits, families, balance), render jobs, pairing, visibility,
and final-test protection across the dataset, bank, training and pipeline layers."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from simulation.diversity_v3 import (CLASS_NAMES, NEW_PER_CLASS, SPLITS_V3, STARTS_PER_SPLIT, TARGET_PER_CLASS,
                                     assign_families, assign_new_splits, final_test_instance_ids, group_id,
                                     new_object_jobs, v2_author_overlaps, validate_manifest,
                                     verify_condition_pairs, view_visibility)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifests/diversity_v3/frozen_assets_diversity_v3.json"


def _manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


# --- the real frozen manifest -------------------------------------------------------------

def test_real_manifest_counts_and_class_balance():
    manifest = _manifest()
    summary = validate_manifest(manifest)
    assert summary["total"] == 132 and not summary["shortfall"]
    for cls in CLASS_NAMES:
        for split in SPLITS_V3:
            assert summary["counts"][f"{cls}/{split}"] == TARGET_PER_CLASS[split]
    per_split = {s: sum(i["split"] == s for i in manifest["instances"]) for s in SPLITS_V3}
    assert per_split == {"train": 72, "val": 18, "dev_test": 12, "final_test": 30}


def test_real_manifest_splits_and_families_are_disjoint():
    instances = _manifest()["instances"]
    for field in ("instance_id", "uid", "source_sha256", "geometry_sha256", "family_id"):
        owner = {}
        for item in instances:
            assert owner.setdefault(item[field], item["split"]) == item["split"], (field, item[field])
    for field in ("instance_id", "uid", "source_sha256", "geometry_sha256"):
        assert len({i[field] for i in instances}) == 132


def test_real_manifest_keeps_v2_roles_and_protects_the_final_test():
    manifest = _manifest()
    instances = manifest["instances"]
    v2 = [i for i in instances if i["origin"] == "v2"]
    assert len(v2) == 60
    assert all({"train": "train", "val": "val", "test": "dev_test"}[i["v2_split"]] == i["split"] for i in v2)
    final = [i for i in instances if i["split"] == "final_test"]
    assert all(i["origin"] == "diversity_v3" for i in final) and len(final_test_instance_ids(manifest)) == 30
    new = [i for i in instances if i["origin"] != "v2"]
    sizes = {}
    for item in new:
        sizes[item["family_id"]] = sizes.get(item["family_id"], 0) + 1
    assert all(sizes[i["family_id"]] == 1 for i in new if i["split"] in ("val", "final_test"))
    assert all(i["license"]["slug"] in ("by", "cc0") for i in instances)
    assert [e["author"] for e in manifest["v2_author_exceptions"]] == ["rla-archaeology"]


# --- manifest rules on synthetic inputs -----------------------------------------------------

def _item(uid, cls, split, origin="diversity_v3", author=None, **extra):
    item = dict(instance_id=f"objaverse_{uid}", uid=uid, class_name=cls, split=split, origin=origin,
                family_id=f"family_{uid}", asset_path=f"usd/{uid}.usd", source_asset=f"glb/{uid}.glb",
                source_sha256=hashlib.sha256(uid.encode()).hexdigest(),
                geometry_sha256=hashlib.sha256((uid + "g").encode()).hexdigest(), usd_sha256="u" + uid,
                license={"slug": "by"}, pose_euler_xyz_deg=[90, 0, 0], normalization_max_dimension_m=0.25,
                author_username=author or "author_" + uid)
    if origin == "v2":
        item["v2_split"] = {"train": "train", "val": "val", "dev_test": "test"}[split]
    item.update(extra)
    return item


def _complete():
    instances = []
    for cls in CLASS_NAMES:
        for split, count in TARGET_PER_CLASS.items():
            for k in range(count):
                origin = "v2" if split == "dev_test" or (split == "train" and k < 6) or (split == "val" and k < 2) else "diversity_v3"
                instances.append(_item(f"{cls}_{split}_{k}", cls, split, origin))
    return {"instances": instances}


def test_validator_accepts_a_complete_manifest_and_reports_shortfalls():
    manifest = _complete()
    assert validate_manifest(manifest)["total"] == 132
    short = copy.deepcopy(manifest)
    short["instances"] = [i for i in short["instances"] if i["uid"] != "mug_final_test_0"]
    with pytest.raises(ValueError, match="Class balance"):
        validate_manifest(short)
    assert validate_manifest(short, require_complete=False)["shortfall"] == {"mug/final_test": 1}


@pytest.mark.parametrize("mutate, message", [
    (lambda m: m["instances"][-1].update(family_id=m["instances"][0]["family_id"]), "leakage via family_id"),
    (lambda m: m["instances"][-1].update(geometry_sha256=m["instances"][0]["geometry_sha256"]), "Duplicate geometry_sha256"),
    (lambda m: m["instances"][-1].update(author_username=m["instances"][0]["author_username"]), "Author shared across splits"),
    (lambda m: m["instances"][0].update(split="val"), "changed its split role"),
    (lambda m: next(i for i in m["instances"] if i["origin"] != "v2").update(split="dev_test"), "development benchmark"),
    (lambda m: m["instances"][0].update(license={"slug": "by-nc"}), "license"),
    (lambda m: m["instances"][0].update(split="holdout"), "unknown class or split"),
])
def test_validator_rejects_leakage_and_rule_breaks(mutate, message):
    manifest = _complete()
    mutate(manifest)
    with pytest.raises(ValueError, match=message):
        validate_manifest(manifest)


def test_families_link_geometry_authors_and_explicit_pairs_but_not_v2_pairs():
    shared_geometry = hashlib.sha256(b"same").hexdigest()
    items = [_item("a", "mug", "train", geometry_sha256=shared_geometry), _item("b", "mug", "train", geometry_sha256=shared_geometry),
             _item("c", "mug", "train", author="same"), _item("d", "mug", "train", author="same"),
             _item("e", "mug", "train", "v2", author="lab"), _item("f", "mug", "dev_test", "v2", author="lab"),
             _item("g", "mug", "train", author="lab"), _item("h", "mug", "train"), _item("i", "mug", "train")]
    families = assign_families(items, links=[["h", "i"]])
    assert families["a"] == families["b"] and families["c"] == families["d"] and families["h"] == families["i"]
    assert families["g"] in (families["e"], families["f"])          # new object joins the v2 author family
    assert len({families[x] for x in "abcdhi"}) == 3
    assert v2_author_overlaps(items) == [{"author": "lab", "objects": [("objaverse_e", "train"), ("objaverse_f", "dev_test")]}]


def test_new_splits_keep_families_whole_and_send_multi_member_families_to_train():
    items, families = [], {}
    for cls in CLASS_NAMES:
        for k in range(12):
            uid = f"{cls}{k}"
            items.append(_item(uid, cls, None))
            families[uid] = f"fam_{cls}_pair" if k < 2 else f"fam_{uid}"
    splits = assign_new_splits(items, families, seed=7)
    for cls in CLASS_NAMES:
        got = [splits[i["uid"]] for i in items if i["class_name"] == cls]
        assert {s: got.count(s) for s in NEW_PER_CLASS} == NEW_PER_CLASS
        assert splits[f"{cls}0"] == splits[f"{cls}1"] == "train"
    assert assign_new_splits(items, families, seed=7) == splits
    too_big = dict(families, **{f"mug{k}": "fam_big" for k in range(8)})
    with pytest.raises(ValueError, match="Cannot place family"):
        assign_new_splits(items, too_big, seed=7)


# --- render jobs, six-view completeness, pairing, visibility -------------------------------

def test_jobs_cover_every_start_and_condition_for_new_objects_only():
    items = [_item("t", "mug", "train"), _item("v", "mug", "val"), _item("f", "mug", "final_test"),
             _item("old", "mug", "train", "v2")]
    jobs = list(new_object_jobs(items, ("train", "val", "final_test")))
    per = {}
    for job in jobs:
        per.setdefault(job["instance_id"], set()).add((job["start_index"], job["condition"]))
    assert "objaverse_old" not in per
    for uid, split in (("t", "train"), ("v", "val"), ("f", "final_test")):
        starts = STARTS_PER_SPLIT[split]
        assert per[f"objaverse_{uid}"] == {(s, c) for s in range(starts) for c in ("iid_normal", "low_light", "partial_occlusion")}
    assert len({group_id(j) for j in jobs}) == len(jobs)
    assert not list(new_object_jobs(items, ("train", "val"))) == jobs   # final test is rendered separately


def _rows(condition, dome=1000.0, blocker=False, views=6, **override):
    scene = {"object_world_matrix": [[1.0]], "camera_radius_m": 1.0, "normalization_scale": 0.02, "resolution_hw": [512, 512],
             "lighting": {"dome_intensity": dome, "key_intensity": 1500.0}, "occluder": {"enabled": blocker}}
    base = {"group_id": f"objaverse_x_start_000_{condition}", "condition": condition, "instance_id": "objaverse_x",
            "start_index": 0, "scene_parameters": scene}
    rows = [dict(base, index=i, view_id=f"V{i}", camera_position=[i, 0, 0], camera_orientation_wxyz=[1, 0, 0, 0],
                 camera_intrinsics={"f": 20}) for i in range(views)]
    for row in rows:
        row.update(override)
    return rows


def test_condition_pairs_require_six_views_matched_poses_and_the_right_change():
    normal = _rows("iid_normal")
    assert verify_condition_pairs(normal + _rows("low_light", dome=100.0) + _rows("partial_occlusion", blocker=True)) == {
        "low_light": 1, "partial_occlusion": 1}
    with pytest.raises(ValueError, match="Incomplete six-view"):
        verify_condition_pairs(normal + _rows("low_light", dome=100.0, views=5))
    moved = _rows("low_light", dome=100.0)
    moved[2]["camera_position"] = [9, 9, 9]
    with pytest.raises(ValueError, match="camera_position"):
        verify_condition_pairs(normal + moved)
    with pytest.raises(ValueError, match="not darker"):
        verify_condition_pairs(normal + _rows("low_light"))
    with pytest.raises(ValueError, match="lacks a blocker"):
        verify_condition_pairs(normal + _rows("partial_occlusion"))
    with pytest.raises(ValueError, match="No normal group"):
        verify_condition_pairs(_rows("low_light", dome=100.0))


def _horizon(height=128, width=128):
    image = np.full((height, width, 3), 228, dtype=np.uint8)
    image[height // 2:] = np.linspace(200, 180, height - height // 2, dtype=np.uint8)[:, None, None]
    return image


def test_visibility_handles_the_horizon_background():
    empty = _horizon()
    assert view_visibility(empty) == {"foreground_fraction": 0.0, "border_fraction": 0.0, "visible": False, "inside_frame": True}
    centred = _horizon()
    centred[50:70, 55:75] = (30, 90, 30)
    check = view_visibility(centred)
    assert check["visible"] and check["inside_frame"]
    clipped = _horizon()
    clipped[40:90, 6:60] = (30, 90, 30)
    assert not view_visibility(clipped)["inside_frame"]


# --- final-test protection -----------------------------------------------------------------

def _final_source(root: Path):
    from PIL import Image
    rows = []
    for k, cls in enumerate(CLASS_NAMES[:2]):
        rel = f"final_test/{cls}/inst_{k}/start_000/iid_normal/FRONT.png"
        path = root / rel
        path.parent.mkdir(parents=True)
        rgb = np.full((512, 512, 3), 60 + 40 * k, dtype=np.uint8)
        Image.fromarray(rgb).save(path)
        rows.append({"split": "final_test", "class_name": cls, "class_index": k, "instance_id": f"inst_{k}",
                     "source_uid": f"inst_{k}", "source_sha256": hashlib.sha256(f"s{k}".encode()).hexdigest(),
                     "geometry_sha256": hashlib.sha256(f"g{k}".encode()).hexdigest(), "condition": "iid_normal",
                     "view_id": "FRONT", "image": rel, "rgb_shape": [512, 512, 3],
                     "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "pixel_sha256": hashlib.sha256(rgb.tobytes()).hexdigest()})
    (root / "dataset_index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_final_test_cache_and_dataset_need_the_explicit_flag(tmp_path):
    from vision.dataset import FinalTestAccessError, PreparedImageDataset, prepare_dataset
    source = tmp_path / "final"
    source.mkdir()
    _final_source(source)
    with pytest.raises(FinalTestAccessError):
        prepare_dataset(source, tmp_path / "cache", final_test=True)
    with pytest.raises(ValueError):
        prepare_dataset(source, tmp_path / "cache_wrong")          # never as a primary dataset
    with pytest.raises(ValueError):
        prepare_dataset(source, tmp_path / "cache_wrong2", supplement=True)   # never as training data
    manifest = prepare_dataset(source, tmp_path / "cache", final_test=True, allow_final_test=True)
    assert set(manifest["splits"]) == {"final_test"}
    with pytest.raises(FinalTestAccessError):
        PreparedImageDataset(tmp_path / "cache", "final_test")
    assert len(PreparedImageDataset(tmp_path / "cache", "final_test", allow_final_test=True)) == 2


def test_feature_bank_final_split_needs_the_flag():
    from policy.feature_bank import FeatureBank
    from vision.dataset import FinalTestAccessError
    from test_feature_bank import arrays, group_record
    final = group_record(1) | {"split": "final_test", "group_id": "final_group", "source_root": "final_root"}
    bank = FeatureBank([group_record(0), final], **arrays(2), manifest={"fingerprint": "f"})
    with pytest.raises(FinalTestAccessError):
        bank.for_split("final_test")
    assert len(bank.for_split("final_test", allow_final_test=True).groups) == 1
    with pytest.raises(ValueError):
        FeatureBank([final | {"condition": "synthetic_low_light"}], **arrays(1), manifest={"fingerprint": "f"})


def test_recognizer_training_refuses_final_test_objects(tmp_path):
    from test_vision_dataset import source_fixture, supplement_fixture
    from vision.dataset import prepare_dataset
    from vision.train import run_training
    primary, extra = tmp_path / "primary", tmp_path / "extra"
    primary.mkdir(), extra.mkdir()
    source_fixture(primary)
    supplement_fixture(extra)
    prepare_dataset(primary, tmp_path / "cache_primary")
    prepare_dataset(extra, tmp_path / "cache_extra", supplement=True)
    with pytest.raises(ValueError, match="Final-test objects"):
        run_training(tmp_path / "cache_primary", tmp_path / "run", {"pretrained": False}, device="cpu",
                     supplement_dir=[tmp_path / "cache_extra"], exclude_instance_ids=["instance_val"])
    with pytest.raises(ValueError, match="repeats an image"):
        run_training(tmp_path / "cache_primary", tmp_path / "run2", {"pretrained": False}, device="cpu",
                     supplement_dir=[tmp_path / "cache_extra", tmp_path / "cache_extra"])


def test_pipeline_final_stage_needs_flag_and_freeze(tmp_path):
    from policy.shift_pipeline import STAGES, _assert_no_final_test, run_stages, verify_freeze
    from vision.dataset import FinalTestAccessError
    assert "final" not in STAGES
    cfg = {"final_test_source": str(tmp_path), "utility_cost_weight": .02, "device": "cpu"}
    with pytest.raises(FinalTestAccessError, match="--allow-final-test"):
        run_stages(tmp_path / "root", cfg, ("final",))
    with pytest.raises(FinalTestAccessError, match="must complete"):
        run_stages(tmp_path / "root", cfg, ("final",), allow_final_test=True)
    with pytest.raises(FinalTestAccessError):
        verify_freeze(tmp_path / "root")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"instances": [{"instance_id": "objaverse_f", "split": "final_test"}]}), encoding="utf-8")
    with pytest.raises(FinalTestAccessError):
        _assert_no_final_test([{"instance_id": "objaverse_f", "split": "train"}], {"manifest": str(manifest_path)}, "bc")
    with pytest.raises(FinalTestAccessError):
        _assert_no_final_test([{"instance_id": "x", "split": "final_test"}], {}, "ppo")
    _assert_no_final_test([{"instance_id": "x", "split": "train"}], {"manifest": str(manifest_path)}, "bc")


def test_command_line_refuses_final_without_the_confirmation(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_shift_pipeline
    config = tmp_path / "c.yaml"
    config.write_text("device: cpu\n", encoding="utf-8")
    for argv, message in ((["--stage", "final"], "Refusing"), (["--stage", "benchmark", "--allow-final-test"], "only accepted")):
        monkeypatch.setattr(sys, "argv", ["run_shift_pipeline.py", "--config", str(config), "--output-root", str(tmp_path / "o")] + argv)
        with pytest.raises(SystemExit, match=message):
            run_shift_pipeline.main()


def test_reference_evaluation_refuses_without_the_confirmation_or_a_finished_final_stage(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import eval_reference_on_final_test
    monkeypatch.setattr(sys, "argv", ["eval_reference_on_final_test.py", "--diversity-root", str(tmp_path)])
    with pytest.raises(SystemExit, match="Refusing"):
        eval_reference_on_final_test.main()
    monkeypatch.setattr(sys, "argv", ["eval_reference_on_final_test.py", "--diversity-root", str(tmp_path), "--allow-final-test"])
    from vision.dataset import FinalTestAccessError
    with pytest.raises(FinalTestAccessError, match="must complete"):     # no frozen benchmark under tmp_path
        eval_reference_on_final_test.main()


def test_paired_drops_pair_the_requested_split():
    from evaluation.bc_report import paired_shift_drops
    records = []
    for condition, correct in (("iid_normal", 1), ("low_light", 0), ("partial_occlusion", 1)):
        records.append(dict(split="final_test", method="m", policy_seed=0, instance_id="i", start_index=0, seed=1,
                            condition=condition, prediction=correct, class_index=1, num_views=2))
    assert paired_shift_drops(records) == []
    rows = {r["condition"]: r for r in paired_shift_drops(records, ("final_test",))}
    assert rows["low_light"]["accuracy_drop"] == 1.0 and rows["partial_occlusion"]["accuracy_drop"] == 0.0


# --- report helpers --------------------------------------------------------------------------

def test_report_influence_distribution_and_ppo_vs_bc_are_hand_checkable():
    from evaluation.diversity_report import instance_distribution, ppo_vs_bc, single_object_influence
    per_instance = [dict(split="test", method="bc_full", condition="iid_normal", instance_id=f"o{k}", accuracy=a)
                    for k, a in enumerate((1.0, 1.0, 1.0, 0.0))]
    influence = single_object_influence(per_instance, "test")[0]
    assert influence["accuracy"] == 0.75 and influence["max_single_object_shift"] == pytest.approx(0.25)
    dist = instance_distribution(per_instance, "test")[0]
    assert (dist["objects"], dist["min"], dist["max"], dist["objects_below_50"], dist["objects_at_zero"]) == (4, 0.0, 1.0, 1, 1)
    per_seed = [dict(split="test", condition="iid_normal", method=m, policy_seed=s, utility=u, accuracy=u)
                for m, s, u in (("ppo", 11, .9), ("bc_full", 11, .8), ("ppo", 23, .7), ("bc_full", 23, .8))]
    row = ppo_vs_bc(per_seed, "test")[0]
    assert row["utility_difference_mean"] == pytest.approx(0.0) and row["seeds_ppo_better"] == 1


def test_object_bootstrap_pairs_by_object_and_averages_seeds_first():
    from evaluation.diversity_report import object_values, paired_object_bootstrap
    rows = []
    for k in range(5):                         # A is 0.2 better on every object; B's seeds disagree
        rows.append(dict(split="final_test", method="a", condition="iid_normal", instance_id=f"o{k}", policy_seed=0,
                         accuracy=.9, mean_cost_normalized=1.0))
        for seed, acc in ((0, .6), (1, .8)):
            rows.append(dict(split="final_test", method="b", condition="iid_normal", instance_id=f"o{k}", policy_seed=seed,
                             accuracy=acc, mean_cost_normalized=0.0))
    assert object_values(rows, "final_test", "b", "iid_normal") == {f"o{k}": pytest.approx(.7) for k in range(5)}
    assert object_values(rows, "final_test", "a", "iid_normal", "utility")["o0"] == pytest.approx(.88)
    out = {r["field"]: r for r in paired_object_bootstrap(rows, rows, "final_test", [("a", "b")], resamples=200)}
    assert out["accuracy"]["difference"] == pytest.approx(.2) and out["accuracy"]["ci95_low"] == pytest.approx(.2)
    assert out["accuracy"]["excludes_zero"] and out["accuracy"]["objects_a_better"] == 5
    assert out["utility"]["difference"] == pytest.approx(.18)
    # objects missing from one side are dropped, not imputed
    other = [r for r in rows if not (r["method"] == "b" and r["instance_id"] == "o4")]
    assert paired_object_bootstrap(other, other, "final_test", [("a", "b")])[0]["objects"] == 4


def test_object_ceilings_find_objects_wrong_from_every_view():
    from types import SimpleNamespace
    from evaluation.diversity_report import ceiling_summary, object_ceilings
    probabilities = np.zeros((2, 6, 6), dtype=np.float32)
    probabilities[:, :, 1] = 1.0              # every view says class 1
    groups = [dict(instance_id="right", class_name="bottle", class_index=1, condition="iid_normal"),
              dict(instance_id="wrong", class_name="mug", class_index=0, condition="iid_normal")]
    bank = SimpleNamespace(for_split=lambda split, **kw: SimpleNamespace(groups=groups, probabilities=probabilities))
    objects = object_ceilings(bank, "test")
    summary = ceiling_summary(objects)[0]
    assert summary["objects_wrong_from_all_views"] == 1 and summary["objects_correct_from_some_view"] == 1
    assert summary["six_view_ceiling"] == 0.5 and summary["wrong_objects"] == ["mug:wrong"]


def test_seed_mapping_keeps_order_in_parallel_and_sequential_modes():
    from policy.shift_pipeline import _map_seeds
    jobs = [(2, 3), (3, 2), (5, 1)]
    sequential = _map_seeds(pow_job, jobs, parallel=False)
    assert sequential == [8, 9, 5]
    assert _map_seeds(pow_job, jobs, parallel=True) == sequential


def pow_job(job):
    return pow(*job)
