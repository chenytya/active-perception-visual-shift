"""Write the diversity-v3 candidate catalog in the v2 candidate schema (no conversion, no rendering).

Reads the download receipt and the local Sketchfab/Objaverse annotations, keeps only
CC BY / CC0 static models, and writes <bundle>/assets/candidates_diversity_v3.json so
that scripts/prepare_collection_assets.py and the --preview-only collection can run on it
unchanged. The v2 catalogs are not touched.
"""
import argparse
import hashlib
import json
from pathlib import Path

BUNDLE = Path("D:/robot_rl/YCB_Camera_Demo")
CLASS_NAMES = ("mug", "bottle", "can", "bowl", "camera", "laptop")
ALLOWED_LICENSES = ("by", "cc0")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    args = parser.parse_args()
    assets = args.bundle / "assets"
    receipt = json.loads((assets / "objaverse_diversity_v3/download_receipt.json").read_text(encoding="utf-8"))
    annotations = {a["uid"]: a for a in json.loads((assets / "objaverse_catalog/candidate_annotations.json").read_text(encoding="utf-8"))}
    existing = json.loads((assets / "candidates_v2.json").read_text(encoding="utf-8"))["instances"]
    used = {i["uid"] for i in existing}
    instances = []
    for row in receipt:
        uid = row["uid"]
        if uid in used:
            raise SystemExit(f"Candidate already in the v2 pool: {uid}")
        note = annotations[uid]["annotation"]
        license_record = note["license"]
        if license_record.get("slug") not in ALLOWED_LICENSES or note.get("isAgeRestricted") or (note.get("animationCount") or 0) > 0:
            raise SystemExit(f"Candidate fails the license/static filter: {uid}")
        source = assets / "objaverse_diversity_v3" / f"{uid}.glb"
        if sha256(source) != row["source_sha256"]:
            raise SystemExit(f"Download checksum changed: {uid}")
        user = note.get("user") or {}
        instances.append({
            "instance_id": f"objaverse_{uid}", "class_name": row["class_name"], "split": "candidate",
            "source": "Objaverse-LVIS", "uid": uid, "name": note.get("name", ""),
            "author": user.get("displayName") or user.get("username", ""), "author_username": user.get("username", ""),
            "author_url": user.get("profileUrl", ""), "source_url": note.get("viewerUrl", ""),
            "license": license_record, "object_path": row["object_path"],
            "source_asset": f"assets/objaverse_diversity_v3/{uid}.glb",
            "asset_path": f"assets/usd_diversity_v3/{uid}/model.usd",
            "pose_euler_xyz_deg": [90, 0, 0], "normalization_max_dimension_m": 0.25,
            "source_sha256": row["source_sha256"], "source_bytes": row["source_bytes"],
            "lvis_class": row["class_name"], "sketchfab_face_count": note.get("faceCount"),
            "sketchfab_texture_count": note.get("textureCount"), "converted": False,
        })
    instances.sort(key=lambda i: (CLASS_NAMES.index(i["class_name"]), i["uid"]))
    catalog = {"schema_version": 2, "dataset_version": "diversity_v3", "class_names": list(CLASS_NAMES),
               "instances": instances}
    path = assets / "candidates_diversity_v3.json"
    if path.exists():
        raise SystemExit(f"Refusing to overwrite {path}; conversion writes results into it")
    path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(instances)} candidates to {path}")


if __name__ == "__main__":
    main()
