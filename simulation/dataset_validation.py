"""Verify fixed v2 inventory, paired physical settings, and image diagnostics."""

from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from simulation.dataset_protocol import CLASS_NAMES, MODELS_PER_CLASS, OFFLINE_VIEWS, group_jobs, validate_instances
from simulation.dataset_collection import canonical_sha256, verified_group, metadata_rows


def _equal(a,b):
    return canonical_sha256({"value":a})==canonical_sha256({"value":b})


def check_test_pair(normal:dict, shift:dict, condition:str) -> None:
    baseline=normal["capture_context"]["scene_parameters"]
    changed=shift["capture_context"]["scene_parameters"]
    if not _equal(baseline["camera_intrinsics"],changed["camera_intrinsics"]):
        raise ValueError("Matched test intrinsics differ")
    if not _equal(baseline["object_world_matrix"],changed["object_world_matrix"]):
        raise ValueError("Matched test object pose differs")
    for a,b in zip(normal["frames"],shift["frames"]):
        if a["view_id"]!=b["view_id"] or not np.allclose(a["camera_position"],b["camera_position"],atol=1e-7,rtol=0):
            raise ValueError("Matched test camera pose differs")
        qa=np.asarray(a["camera_orientation_wxyz"]);qb=np.asarray(b["camera_orientation_wxyz"])
        if not (np.allclose(qa,qb,atol=1e-7,rtol=0) or np.allclose(qa,-qb,atol=1e-7,rtol=0)):
            raise ValueError("Matched test camera pose orientation differs")
        if not _equal(a["camera_intrinsics"],b["camera_intrinsics"]):raise ValueError("Matched per-frame intrinsics differ")
    if baseline["lighting"]["auto_exposure_enabled"] or changed["lighting"]["auto_exposure_enabled"]:
        raise ValueError("Automatic exposure must be disabled")
    normal_light=baseline["lighting"];shift_light=changed["lighting"]
    scale=0.1 if condition=="low_light" else 1.0
    for key in ("dome_intensity","key_intensity"):
        if not np.isclose(shift_light[key],normal_light[key]*scale):raise ValueError("Incorrect paired lighting")
    if bool(changed["occluder"]["enabled"])!=(condition=="partial_occlusion"):
        raise ValueError("Incorrect paired occluder state")


def _phash(image):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    dct=cv2.dct(cv2.resize(gray,(32,32)).astype(np.float32))[:8,:8]
    return int.from_bytes(np.packbits((dct>np.median(dct[1:,:])).reshape(-1)).tobytes(),"big")


def verify_dataset(directory:Path) -> dict:
    recipe=json.loads((directory/"run_recipe.json").read_text(encoding="utf-8"))
    catalog=recipe["source_catalog"];instances=catalog["instances"]
    validate_instances(instances,CLASS_NAMES,expected_per_class=MODELS_PER_CLASS)
    jobs=list(group_jobs(instances));instance_lookup={r["instance_id"]:r for r in instances}
    metadata_by_job={};rows=[];pixel_files=defaultdict(list);starts=defaultdict(set)
    group_content=defaultdict(set);hashes_by_view=defaultdict(list);near_similar_pairs=0
    valid_paths=set();actual_inventory=set()
    for split in ("train","val","test"):
        actual_inventory.update(p.relative_to(directory).as_posix() for p in (directory/split).rglob("*.png"))
    for job in jobs:
        instance=instance_lookup[job["instance_id"]]
        asset_identity={key:instance[key] for key in ("instance_id","uid","class_name","source_sha256","usd_sha256","geometry_sha256","pose_euler_xyz_deg","normalization_max_dimension_m")}
        fingerprint=canonical_sha256({"run":recipe["configuration_sha256"],"instance":asset_identity,"job":job})
        group_dir=directory/job["split"]/job["class_name"]/job["instance_id"]/f"start_{job['start_index']:03d}"/job["condition"]
        metadata=verified_group(group_dir,fingerprint)
        if metadata is None:raise ValueError("Invalid/missing six-view group: "+str(group_dir))
        context=metadata["capture_context"]
        if any(context.get(key)!=value for key,value in job.items()):raise ValueError("Wrong group identity/context")
        scene=context["scene_parameters"]
        if scene["lighting"]["auto_exposure_enabled"]:raise ValueError("Auto exposure enabled")
        if scene["occluder"]["enabled"]!=(job["condition"]=="partial_occlusion"):raise ValueError("Wrong group occluder")
        if scene["occluder"]["enabled"] and not scene["occluder"]["fixed_in_world_during_episode"]:raise ValueError("Moving blocker")
        new_rows=metadata_rows(metadata,group_dir,directory);rows.extend(new_rows)
        signature=tuple(frame["pixel_sha256"] for frame in metadata["frames"])
        if len(set(signature))<2:raise ValueError("All six frames are identical: camera/render may be stale")
        key=(job["instance_id"],job["condition"])
        if signature in group_content[key]:raise ValueError("Repeated six-image capture at a different claimed start")
        group_content[key].add(signature)
        front=metadata["frames"][0]
        pose=tuple(np.round(front["camera_position"],6))
        if pose in starts[key]:raise ValueError("Repeated physical camera start")
        starts[key].add(pose)
        for row in new_rows:
            if row["rgb_shape"]!=[512,512,3]:raise ValueError("Non-512x512 RGB image")
            valid_paths.add(row["image"]);pixel_files[row["pixel_sha256"]].append(row)
            image=cv2.imread(str(directory/row["image"]))
            phash=_phash(image);hash_key=(row["instance_id"],row["condition"],row["view_id"])
            near_similar_pairs+=sum((phash^previous).bit_count()<=2 for previous in hashes_by_view[hash_key])
            hashes_by_view[hash_key].append(phash)
        metadata_by_job[job["instance_id"],job["start_index"],job["condition"]]=metadata
    if actual_inventory!=valid_paths or len(valid_paths)!=7200:raise ValueError("Actual PNG inventory differs from 7200 valid indexed images")
    index=[json.loads(line) for line in (directory/"dataset_index.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(index)!=7200 or {r["image"] for r in index}!=valid_paths:raise ValueError("Image index incomplete or duplicated")
    indexed={r["image"]:r for r in index}
    if any(not _equal(row,indexed[row["image"]]) for row in rows):raise ValueError("Index labels/poses differ from group metadata")
    checks=[]
    for instance in instances:
        if instance["split"]!="test":continue
        for start in range(10):
            normal=metadata_by_job[instance["instance_id"],start,"iid_normal"]
            dark=metadata_by_job[instance["instance_id"],start,"low_light"]
            occluded=metadata_by_job[instance["instance_id"],start,"partial_occlusion"]
            check_test_pair(normal,dark,"low_light");check_test_pair(normal,occluded,"partial_occlusion")
            def load(metadata,view):
                frame=next(f for f in metadata["frames"] if f["view_id"]==view)
                base=directory/instance["split"]/instance["class_name"]/instance["instance_id"]/f"start_{start:03d}"/metadata["capture_context"]["condition"]
                return cv2.imread(str(base/frame["image"]))
            normal_image=load(normal,"CLOSER");dark_image=load(dark,"CLOSER")
            bg=np.median(normal_image.reshape(-1,3),axis=0);mask=np.max(abs(normal_image.astype(float)-bg),axis=2)>10
            mask[:3]=False;mask[-3:]=False;mask[:,:3]=False;mask[:,-3:]=False
            if not mask.any():raise ValueError("Invisible target in normal light")
            bright=cv2.cvtColor(normal_image,cv2.COLOR_BGR2GRAY)[mask].mean()
            dim=cv2.cvtColor(dark_image,cv2.COLOR_BGR2GRAY)[mask].mean()
            ratio=float(dim/max(bright,1))
            if ratio>=0.85:raise ValueError("Low light did not darken actual target pixels")
            front=load(normal,"FRONT");blocked=load(occluded,"FRONT")
            changed=float(np.mean(np.max(abs(front.astype(float)-blocked.astype(float)),axis=2)>20))
            if changed<0.0001:raise ValueError("Blocker did not change the initial rendered image")
            checks.append({"instance_id":instance["instance_id"],"start_index":start,"low_light_foreground_ratio":ratio,"occlusion_changed_image_fraction":changed})
    duplicates=[]
    for sha,entries in pixel_files.items():
        if len(entries)>1:
            keys={(r["instance_id"],r["start_index"],r["view_id"]) for r in entries}
            reason="paired_condition_view_unchanged" if len(keys)==1 else "distinct_pose_or_instance_same_pixels"
            duplicates.append({"pixel_sha256":sha,"reason":reason,"images":[r["image"] for r in entries]})
    report={"state":"PASS","valid_groups":len(jobs),"valid_images":len(valid_paths),
        "images_per_split":dict(Counter(r["split"] for r in rows)),
        "test_images_per_condition":dict(Counter(r["condition"] for r in rows if r["split"]=="test")),
        "instance_leakage":False,"repeated_physical_starts":0,"repeated_six_image_groups":0,
        "exact_pixel_duplicate_sets":duplicates,"near_similarity_pairs_same_instance_condition_view":near_similar_pairs,
        "duplicate_interpretation":"Genuine distinct camera poses and unchanged paired occlusion views are retained and explicitly reported; renamed/repeated groups are rejected.",
        "condition_pixel_checks":checks,"configuration_sha256":recipe["configuration_sha256"]}
    (directory/"quality_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return report
