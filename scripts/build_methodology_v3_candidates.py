"""Write the methodology-v3 development-object candidate catalogs (no conversion, no rendering).

Two sources, both outside every frozen manifest:
- the 31 approved Objaverse downloads in assets/objaverse_methodology_v3 (converted next with
  scripts/prepare_collection_assets.py, unchanged v2 converter settings);
- the 20 v2 candidates that were downloaded, converted and previewed in 2026-10 but never
  entered the v2 split (already converted in assets/usd).

Writes <bundle>/assets/candidates_methodology_v3.json (new downloads, for conversion) and, after
conversion, per-class preview catalogs candidates_methodology_v3_preview_<class>.json covering
all candidates, in the v2 candidate schema that collect_six_class_dataset.py --preview-only reads.

``--source topup`` does the same for the approved top-up (assets/objaverse_methodology_v3_topup:
extra mugs described by Objaverse metadata shards, extra bowls from the local pool), writing
candidates_methodology_v3_topup.json and candidates_methodology_v3_topup_preview_<class>.json.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

BUNDLE = Path("D:/robot_rl/YCB_Camera_Demo")
CLASS_NAMES = ("mug", "bottle", "can", "bowl", "camera", "laptop")
ALLOWED_LICENSES = ("by", "cc0")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_uids(assets):
    uids = set()
    for name in ("frozen_assets_v2.json", "frozen_assets_diversity_v3.json"):
        data = json.loads((assets / name).read_text(encoding="utf-8"))
        uids |= {i["uid"] for i in (data["instances"] if isinstance(data, dict) else data)}
    return uids


def _annotations(assets):
    """Sketchfab metadata by uid: the local candidate pool plus any fetched Objaverse shards."""
    notes = {a["uid"]: a["annotation"] for a in json.loads((assets / "objaverse_catalog/candidate_annotations.json").read_text(encoding="utf-8"))
             if "annotation" in a}
    for shard in sorted((assets / "objaverse_catalog/metadata_methodology_v3").glob("*.json.gz")):
        for uid, note in json.loads(gzip.open(shard).read()).items():
            notes.setdefault(uid, note)
    return notes


def download_entries(assets, used, folder="objaverse_methodology_v3", earlier_folders=("objaverse_diversity_v3",)):
    receipt = json.loads((assets / folder / "download_receipt.json").read_text(encoding="utf-8"))
    annotations = _annotations(assets)
    earlier = {i["uid"] for i in json.loads((assets / "candidates_v2.json").read_text(encoding="utf-8"))["instances"]}
    for name in earlier_folders:
        earlier |= {r["uid"] for r in json.loads((assets / name / "download_receipt.json").read_text(encoding="utf-8"))}
    entries = []
    for row in receipt:
        uid = row["uid"]
        if uid in used or uid in earlier:
            raise SystemExit(f"Candidate was already considered in an earlier pool: {uid}")
        note = annotations[uid]
        license_record = note["license"] if isinstance(note["license"], dict) else {"slug": note["license"]}
        if license_record.get("slug") not in ALLOWED_LICENSES or note.get("isAgeRestricted") or (note.get("animationCount") or 0) > 0:
            raise SystemExit(f"Candidate fails the license/static filter: {uid}")
        source = assets / folder / f"{uid}.glb"
        if sha256(source) != row["source_sha256"]:
            raise SystemExit(f"Download checksum changed: {uid}")
        user = note.get("user") or {}
        entries.append({
            "instance_id": f"objaverse_{uid}", "class_name": row["class_name"], "split": "candidate",
            "source": "Objaverse-LVIS", "uid": uid, "name": note.get("name", ""),
            "author": user.get("displayName") or user.get("username", ""), "author_username": user.get("username", ""),
            "author_url": user.get("profileUrl", ""), "source_url": note.get("viewerUrl", ""),
            "license": license_record, "object_path": row["object_path"],
            "source_asset": f"assets/{folder}/{uid}.glb",
            "asset_path": f"assets/usd_methodology_v3/{uid}/model.usd",
            "pose_euler_xyz_deg": [90, 0, 0], "normalization_max_dimension_m": 0.25,
            "source_sha256": row["source_sha256"], "source_bytes": row["source_bytes"],
            "lvis_class": row["class_name"], "sketchfab_face_count": note.get("faceCount"),
            "sketchfab_texture_count": note.get("textureCount"), "converted": False,
            "acquisition": f"{folder}_20261020".replace("objaverse_", ""),
        })
    return entries


def v2_spare_entries(assets, used):
    spares = []
    for c in json.loads((assets / "candidates_v2.json").read_text(encoding="utf-8"))["instances"]:
        if c["uid"] in used:
            continue
        if not c.get("converted") or not (assets.parent / c["asset_path"]).is_file():
            raise SystemExit(f"v2 spare is not converted: {c['uid']}")
        spares.append(dict(c, split="candidate", acquisition="v2_candidate_unused_20261007"))
    return spares


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--previews", action="store_true", help="write the per-class preview catalogs (after conversion)")
    parser.add_argument("--source", choices=("main", "topup"), default="main")
    args = parser.parse_args()
    assets = args.bundle / "assets"
    used = frozen_uids(assets)
    topup = args.source == "topup"
    path = assets / ("candidates_methodology_v3_topup.json" if topup else "candidates_methodology_v3.json")
    if not args.previews:
        if path.exists():
            raise SystemExit(f"Refusing to overwrite {path}; conversion writes results into it")
        found = (download_entries(assets, used, "objaverse_methodology_v3_topup", ("objaverse_diversity_v3", "objaverse_methodology_v3"))
                 if topup else download_entries(assets, used))
        entries = sorted(found, key=lambda i: (CLASS_NAMES.index(i["class_name"]), i["uid"]))
        catalog = {"schema_version": 2, "dataset_version": "methodology_v3", "class_names": list(CLASS_NAMES), "instances": entries}
        path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {len(entries)} download candidates to {path}")
        return
    converted = json.loads(path.read_text(encoding="utf-8"))["instances"]
    if not all(i.get("converted") for i in converted):
        raise SystemExit("Convert the downloads first (prepare_collection_assets.py)")
    everything = converted if topup else converted + v2_spare_entries(assets, used)
    prefix = "candidates_methodology_v3_topup_preview" if topup else "candidates_methodology_v3_preview"
    for cls in CLASS_NAMES:
        rows = [i for i in everything if i["class_name"] == cls]
        if not rows:
            continue
        catalog = {"schema_version": 2, "dataset_version": "methodology_v3_preview", "class_names": list(CLASS_NAMES), "instances": rows}
        (assets / f"{prefix}_{cls}.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{cls}: {len(rows)} preview candidates")


if __name__ == "__main__":
    main()
