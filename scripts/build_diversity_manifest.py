"""Build the frozen 132-object diversity-v3 manifest (v2 objects keep their roles).

Inputs: the v2 frozen manifest, the diversity-v3 candidate catalog (converted), the v2
candidate catalog (for reused surplus candidates) and the committed QA review record.
Outputs: <bundle>/assets/frozen_assets_diversity_v3.json and a copy plus per-split lists
under data/manifests/diversity_v3/. Refuses to overwrite an existing frozen manifest.
"""
import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from simulation.diversity_v3 import (CLASS_NAMES, SPLITS_V3, V2_SPLIT_ROLE, assign_families,  # noqa: E402
                                     assign_new_splits, v2_author_overlaps, validate_manifest)

BUNDLE = Path("D:/robot_rl/YCB_Camera_Demo")
SPLIT_SEED = 20261019


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args()
    assets = args.bundle / "assets"
    target = assets / "frozen_assets_diversity_v3.json"
    if target.exists():
        raise SystemExit(f"Refusing to overwrite the frozen manifest {target}")
    v2 = json.loads((assets / "frozen_assets_v2.json").read_text(encoding="utf-8"))["instances"]
    candidates = {i["uid"]: i for i in json.loads((assets / "candidates_diversity_v3.json").read_text(encoding="utf-8"))["instances"]}
    v2_pool = {i["uid"]: i for i in json.loads((assets / "candidates_v2.json").read_text(encoding="utf-8"))["instances"]}
    review = json.loads((ROOT / "data/manifests/diversity_v3/qa_review.json").read_text(encoding="utf-8"))
    instances = []
    for item in v2:
        entry = copy.deepcopy(item)
        entry.update(origin="v2", v2_split=item["split"], split=V2_SPLIT_ROLE[item["split"]])
        instances.append(entry)
    new_items = []
    for record in review["records"]:
        if record["decision"] != "accept":
            continue
        source = candidates.get(record["uid"]) or v2_pool[record["uid"]]
        if not source.get("converted"):
            raise SystemExit(f"Accepted candidate is not converted: {record['uid']}")
        entry = copy.deepcopy(source)
        entry.update(origin="diversity_v3", acquisition=record["origin"], split=None,
                     quality_accepted=True, quality_acceptance=dict(checks=record["checks"], note=record["reason"],
                                                                    review_method=review["review_method"]))
        new_items.append(entry)
    everything = instances + new_items
    links = [[uid for uid in (i["uid"] for i in everything) if any(uid.startswith(p) for p in group)]
             for group in review["family_links"]]
    families = assign_families(everything, links)
    for entry in everything:
        entry["family_id"] = families[entry["uid"]]
    fixed = {}
    for entry in instances:
        fixed.setdefault(entry["family_id"], entry["split"])
    tied = {entry["family_id"]: fixed[entry["family_id"]] for entry in new_items if entry["family_id"] in fixed}
    splits = assign_new_splits(new_items, families, seed=args.seed, fixed=tied)
    for entry in new_items:
        entry["split"] = splits[entry["uid"]]
    manifest = {
        "schema_version": 3, "dataset_version": "diversity_v3", "class_names": list(CLASS_NAMES),
        "splits": list(SPLITS_V3), "split_seed": args.seed,
        "split_rules": "v2 train/val/test keep their roles as train/val/dev_test; new objects are placed by whole "
                       "family into final_test (5/class), val (1/class) and train (6/class) with a fixed seed. "
                       "family_id unites identical geometry signatures, the same author (for any pair involving a new "
                       "object) and explicit links in qa_review.json. Multi-member families of new objects go to "
                       "train, so every validation and final-test object is an independent singleton.",
        "dev_test_note": "dev_test is the v2 test set: evaluated repeatedly before, a development benchmark only.",
        "final_test_note": "final_test objects may not be used for training, calibration, threshold, fusion or "
                           "checkpoint selection; evaluation requires --allow-final-test after the selection freeze.",
        "v2_author_exceptions": v2_author_overlaps(everything),
        "instances": sorted(everything, key=lambda e: (SPLITS_V3.index(e["split"]), CLASS_NAMES.index(e["class_name"]), e["uid"])),
    }
    summary = validate_manifest(manifest)
    manifest["counts"] = summary["counts"]
    text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    target.write_text(text, encoding="utf-8")
    copy_dir = ROOT / "data/manifests/diversity_v3"
    (copy_dir / "frozen_assets_diversity_v3.json").write_text(text, encoding="utf-8")
    for split in SPLITS_V3:
        members = [dict(instance_id=e["instance_id"], uid=e["uid"], class_name=e["class_name"], family_id=e["family_id"],
                        origin=e["origin"], name=e["name"]) for e in manifest["instances"] if e["split"] == split]
        (copy_dir / f"{split}_instances.json").write_text(json.dumps(dict(split=split, instances=members), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"total": summary["total"], "per_split": {s: sum(1 for e in everything if e["split"] == s) for s in SPLITS_V3},
                      "families_new": len({e['family_id'] for e in new_items}), "v2_author_exceptions": manifest["v2_author_exceptions"]}, indent=1))


if __name__ == "__main__":
    main()
