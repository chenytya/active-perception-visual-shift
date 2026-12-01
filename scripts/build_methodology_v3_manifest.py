"""Freeze the methodology-v3 object manifest: diversity-v3 objects in their new roles + 24 development objects.

Reads the diversity-v3 manifest, the converted methodology-v3 candidate catalogs (approved
downloads and top-up, plus the unused converted v2 candidates) and the visual review
(data/manifests/methodology_v3/qa_review.json). The 24 accepted objects must be independent of
all 132 existing objects and of each other: no shared geometry signature, author, uid or source
checksum. Each accepted object's development role (recognizer_val or calibration) and subtype are
recorded in the review; classes with two subtype pairs give each role one object of each subtype.
The builder honors that recorded assignment and checks 2+2 per class and the subtype balance.

Writes <bundle>/assets/frozen_assets_methodology_v3.json and the same file plus per-role instance
lists under data/manifests/methodology_v3/. The diversity-v3 manifest is not modified.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from simulation.methodology_v3 import (CLASS_NAMES, DATA_SPLIT, DEVELOPMENT_SPLITS, ORIGIN,  # noqa: E402
                                       ROLE_FROM_DIVERSITY, SELECTION_ROLES, SPLITS, validate_manifest)

BUNDLE = Path("D:/robot_rl/YCB_Camera_Demo")
SPLIT_SEED = 20261020        # seed of the original 2+2 draw, kept for mug, camera and laptop
CHECKS = dict(category_correct=True, single_object=True, upright_pose=True, material_valid=True,
              complete_target_visible=True, view_dependent_features=True)


def author(item):
    return (item.get("author_username") or item.get("author") or "").strip().lower()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    args = parser.parse_args()
    assets = args.bundle / "assets"
    diversity = json.loads((assets / "frozen_assets_diversity_v3.json").read_text(encoding="utf-8"))
    review = json.loads((ROOT / "data/manifests/methodology_v3/qa_review.json").read_text(encoding="utf-8"))
    catalog = {}
    for name in ("candidates_methodology_v3.json", "candidates_methodology_v3_topup.json", "candidates_v2.json"):
        for item in json.loads((assets / name).read_text(encoding="utf-8"))["instances"]:
            catalog.setdefault(item["uid"], item)
    accepted = [r for r in review["records"] if r["decision"] == "accept"]
    existing = diversity["instances"]
    taken = {field: {i[field] for i in existing} for field in ("uid", "source_sha256", "geometry_sha256")}
    authors = {author(i) for i in existing if author(i)}
    new = []
    for record in accepted:
        item = catalog[record["uid"]]
        if not item.get("converted") or not item.get("geometry_sha256") or not item.get("usd_sha256"):
            raise SystemExit(f"{record['uid']}: not converted")
        for field, values in taken.items():
            if item[field] in values:
                raise SystemExit(f"{record['uid']}: {field} collides with an existing or another new object")
            values.add(item[field])
        if author(item) in authors:
            raise SystemExit(f"{record['uid']}: author {author(item)!r} already has an object in the manifest")
        authors.add(author(item))
        entry = {key: item[key] for key in item if key not in ("split", "previous_split", "pose_review_note")}
        if record.get("development_role") not in DEVELOPMENT_SPLITS or not record.get("subtype"):
            raise SystemExit(f"{record['uid']}: the review must record a development role and a subtype")
        entry.update(split=record["development_role"], subtype=record["subtype"], origin=ORIGIN,
                     family_id=f"family_{item['uid'][:12]}", quality_accepted=True,
                     quality_acceptance=dict(checks=dict(CHECKS, fixed_laptop_lid=True if item["class_name"] == "laptop" else None),
                                             note=record["reason"], review_method=review["review_method"]))
        new.append(entry)
    for cls in CLASS_NAMES:
        members = [e for e in new if e["class_name"] == cls]
        roles = Counter(e["split"] for e in members)
        if len(members) != 4 or roles != {role: 2 for role in DEVELOPMENT_SPLITS}:
            raise SystemExit(f"{cls}: need 2 recognizer_val + 2 calibration development objects, got {dict(roles)}")
        for subtype, count in Counter(e["subtype"] for e in members).items():
            in_roles = Counter(e["split"] for e in members if e["subtype"] == subtype)
            if count == 2 and len(in_roles) != 2:
                raise SystemExit(f"{cls}: both {subtype!r} objects are in one development role")
    instances = []
    for item in existing:
        role = ROLE_FROM_DIVERSITY[item["split"]]
        instances.append(dict(item, split=role, diversity_v3_split=item["split"], data_split=DATA_SPLIT[role]))
    for item in new:
        instances.append(dict(item, data_split=DATA_SPLIT[item["split"]]))
    instances.sort(key=lambda i: (SPLITS.index(i["split"]), CLASS_NAMES.index(i["class_name"]), i["instance_id"]))
    manifest = dict(schema_version=1, dataset_version="methodology_v3", class_names=list(CLASS_NAMES), splits=list(SPLITS),
                    split_seed=SPLIT_SEED, development_assignment=review["development_assignment"],
                    roles=SELECTION_ROLES | dict(train="policy-training pool and recognizer training",
                                                                       dev_test="evaluation (repeated development benchmark)",
                                                                       final_test="evaluation (used three times; no selection)"),
                    data_split_labels=DATA_SPLIT,
                    conditions=dict(train="iid_normal", recognizer_val="iid_normal", calibration="iid_normal",
                                    policy_val="iid_normal", dev_test="iid_normal, low_light, partial_occlusion",
                                    final_test="iid_normal, low_light, partial_occlusion"),
                    split_rules=("The 72 train, 18 policy_val (diversity-v3 val), 12 dev_test and 30 final_test objects keep "
                                 "their diversity-v3 identity. 24 new independent objects (4 per class, no shared geometry "
                                 "signature, author, uid or source checksum with any other object) are split per class into "
                                 "recognizer_val (2) and calibration (2) by the assignment recorded in qa_review.json "
                                 "(subtype-balanced for can, bottle and bowl)."),
                    instances=instances)
    manifest["counts"] = validate_manifest(manifest, diversity)["counts"]
    text = json.dumps(manifest, indent=1, ensure_ascii=False) + "\n"
    (assets / "frozen_assets_methodology_v3.json").write_text(text, encoding="utf-8")
    out = ROOT / "data/manifests/methodology_v3"
    (out / "frozen_assets_methodology_v3.json").write_text(text, encoding="utf-8")
    for role in SPLITS:
        rows = [dict(instance_id=i["instance_id"], class_name=i["class_name"], uid=i["uid"], name=i.get("name", ""),
                     family_id=i["family_id"], origin=i["origin"]) for i in instances if i["split"] == role]
        (out / f"{role}_instances.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({role: sum(i["split"] == role for i in instances) for role in SPLITS}))


if __name__ == "__main__":
    main()
