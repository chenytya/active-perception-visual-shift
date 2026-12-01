import hashlib
import json

import pytest


def test_texture_changes_invalidate_an_asset_even_if_usd_is_unchanged(tmp_path):
    from simulation.asset_integrity import write_conversion_receipt, verify_asset_bundle
    source=tmp_path/'source.glb';source.write_bytes(b'original source')
    output=tmp_path/'usd/model.usd';output.parent.mkdir();output.write_bytes(b'USD')
    texture=output.parent/'texture.png';texture.write_bytes(b'texture')
    source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    write_conversion_receipt(output,source_hash,{'preview_surface':True})
    instance={'source_asset':'source.glb','asset_path':'usd/model.usd','source_sha256':source_hash,
              'usd_sha256':hashlib.sha256(output.read_bytes()).hexdigest()}
    verify_asset_bundle(instance,tmp_path)
    texture.write_bytes(b'new texture')
    with pytest.raises(ValueError,match='dependenc'):
        verify_asset_bundle(instance,tmp_path)


def test_view_offsets_and_entrypoint_are_in_the_capture_fingerprint(tmp_path):
    from simulation.asset_integrity import capture_software_fingerprint, CAPTURE_DEPENDENCIES
    for name in CAPTURE_DEPENDENCIES:
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('original')
    original=capture_software_fingerprint(tmp_path)
    for name in ('simulation/camera_views.py','scripts/collect_six_class_dataset.py'):
        (tmp_path/name).write_text('changed')
        assert capture_software_fingerprint(tmp_path)!=original
        (tmp_path/name).write_text('original')


def test_test_condition_pair_rejects_pose_or_object_changes():
    from simulation.dataset_validation import check_test_pair
    from copy import deepcopy
    normal={'capture_context':{'scene_parameters':{
        'camera_intrinsics':{'focal_length_mm':20},'object_world_matrix':[[1,0],[0,1]],
        'lighting':{'dome_intensity':1000,'key_intensity':1500,'auto_exposure_enabled':False},
        'occluder':{'enabled':False}}},
        'frames':[{'view_id':'FRONT','camera_position':[0,-1,0], 'camera_orientation_wxyz':[1,0,0,0],
                   'camera_intrinsics':{'focal_length_mm':20}}]}
    dark=deepcopy(normal);dark['capture_context']['scene_parameters']['lighting']['dome_intensity']=100
    dark['capture_context']['scene_parameters']['lighting']['key_intensity']=150
    check_test_pair(normal,dark,'low_light')
    dark['frames'][0]['camera_position'][0]=0.2
    with pytest.raises(ValueError,match='pose'):check_test_pair(normal,dark,'low_light')
