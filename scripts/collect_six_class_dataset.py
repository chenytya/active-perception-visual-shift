"""Fixed v2 offline six-view groups; preview candidates, collect, or resume."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import traceback
import numpy as np
import yaml
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from simulation.dataset_protocol import (CLASS_NAMES, MODELS_PER_CLASS, OFFLINE_VIEWS, STARTS_PER_SPLIT,
    CaptureSetup, expected_counts, group_jobs, make_capture_setup, validate_instances)
from simulation.dataset_collection import capture_group, verified_group, metadata_rows, canonical_sha256
from simulation.collection_status import record_failure
from simulation.asset_integrity import verify_asset_bundle, capture_software_fingerprint


def write_json(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temporary.replace(path)


def render_identity(instance):
    return {key:instance[key] for key in ('instance_id','uid','class_name','source_sha256','usd_sha256',
        'geometry_sha256','pose_euler_xyz_deg','normalization_max_dimension_m')}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=ROOT/'assets/frozen_assets_v2.json')
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/collection_v2.yaml')
    parser.add_argument('--preview-only',action='store_true')
    parser.add_argument('--instance-ids',nargs='+')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    manifest_path=args.manifest.resolve();bundle_root=manifest_path.parent.parent
    catalog=json.loads(manifest_path.read_text(encoding='utf-8'))
    config=yaml.safe_load(args.config.read_text(encoding='utf-8'))
    if tuple(catalog['class_names'])!=CLASS_NAMES or tuple(config['class_names'])!=CLASS_NAMES:
        raise ValueError('Class order must be mug,bottle,can,bowl,camera,laptop')
    if config['models_per_class']!=MODELS_PER_CLASS or config['starts_per_split']!=STARTS_PER_SPLIT or config['resolution_hw']!=[512,512]:
        raise ValueError('This launcher requires the fixed 60-model / 7200-image specification')
    instances=catalog['instances']
    if not args.preview_only:
        validate_instances(instances,CLASS_NAMES,expected_per_class=MODELS_PER_CLASS)
        if any(not r.get('quality_accepted') for r in instances):raise ValueError('Every model must pass preview acceptance')
    if args.instance_ids:
        if not args.preview_only:raise ValueError('Instance filtering is for preview only')
        instances=[r for r in instances if r['instance_id'] in args.instance_ids or r['uid'] in args.instance_ids]
        if not instances:raise ValueError('No matching preview models')
    bundle_dependencies={}
    for instance in instances:
        usd=bundle_root/instance['asset_path'];source=bundle_root/instance['source_asset']
        if not instance.get('converted') or not usd.exists():raise ValueError('Asset not converted: '+instance['instance_id'])
        if hashlib.sha256(usd.read_bytes()).hexdigest()!=instance['usd_sha256']:raise ValueError('USD checksum changed: '+str(usd))
        if hashlib.sha256(source.read_bytes()).hexdigest()!=instance['source_sha256']:raise ValueError('Source checksum changed: '+str(source))
        bundle_dependencies[instance['instance_id']]=verify_asset_bundle(instance,bundle_root)
    destination=args.output_dir.resolve();destination.mkdir(parents=True,exist_ok=True)
    software=capture_software_fingerprint(ROOT)
    recipe={'config':config,'source_catalog':catalog,'asset_dependencies':bundle_dependencies,'software_sha256':software,'mode':'preview' if args.preview_only else 'dataset'}
    run_sha=canonical_sha256(recipe)
    recipe_path=destination/'run_recipe.json'
    if recipe_path.exists():
        if not args.resume:raise FileExistsError('Existing run: use --resume with the same configuration')
        if json.loads(recipe_path.read_text(encoding='utf-8'))['configuration_sha256']!=run_sha:
            raise ValueError('Configuration/source changed. Use a new output directory.')
    else:write_json(recipe_path,{'configuration_sha256':run_sha,**recipe})
    counts={'groups':len(instances),'images':len(instances)*6} if args.preview_only else expected_counts(instances)
    status={'schema_version':2,'state':'RUNNING','configuration_sha256':run_sha,'expected_groups':counts['groups'],
        'completed_groups':0,'resumed_groups':0,'indexed_images':0,'expected_images':counts['images'],
        'mode':'asset_preview' if args.preview_only else 'dataset_collection'}
    write_json(destination/'status.json',status);write_json(destination/'source_assets.json',catalog)
    sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace')
    app=None;env=None;exit_code=0;rows=[]
    try:
        def completed(metadata,directory,reused):
            new_rows=metadata_rows(metadata,directory,destination);rows.extend(new_rows)
            status['completed_groups']+=1;status['indexed_images']+=6;status['resumed_groups']+=int(reused)
            write_json(destination/'status.json',status)
            c=metadata['capture_context']
            print(f"[group {status['completed_groups']}/{counts['groups']}] {c['class_name']} {c['instance_id'][-8:]} {c.get('split')} start={c.get('start_index')} {c.get('condition')} {'REUSED' if reused else 'SAVED'}",flush=True)
        for asset_number,instance in enumerate(instances,1):
            jobs=[{'instance_id':instance['instance_id'],'class_name':instance['class_name'],'split':'candidate',
                'start_index':0,'start_count':1,'seed':0,'condition':'iid_normal'}] if args.preview_only else list(group_jobs([instance]))
            env=None
            for job in jobs:
                directory=destination/instance['class_name']/instance['instance_id'] if args.preview_only else destination/instance['split']/instance['class_name']/instance['instance_id']/f"start_{job['start_index']:03d}"/job['condition']
                fingerprint=canonical_sha256({'run':run_sha,'instance':render_identity(instance),'job':job})
                cached=verified_group(directory,fingerprint) if args.resume else None
                if cached is not None:
                    completed(cached,directory,True);continue
                if app is None:
                    from isaacsim import SimulationApp
                    app=SimulationApp({'headless':True,'anti_aliasing':0})
                    import carb.settings
                    carb.settings.get_settings().set('/rtx/post/histogram/enabled',False)
                if env is None:
                    from simulation.isaac_ycb_environment import IsaacYcbEnvironment
                    print(f"[asset {asset_number}/{len(instances)}] {instance['class_name']}: {instance['name']}",flush=True)
                    env=IsaacYcbEnvironment(app,(bundle_root/instance['asset_path']).as_posix(),resolution=(512,512),
                        normalization_max_dimension_m=instance['normalization_max_dimension_m'],
                        pose_euler_xyz_deg=tuple(instance['pose_euler_xyz_deg']),tight_mesh_bounds=True)
                setup=CaptureSetup('iid_normal',0,0.0,4.0,1.0,False) if args.preview_only else make_capture_setup(instance['instance_id'],job['seed'],job['condition'],start_index=job['start_index'],start_count=job['start_count'])
                env.configure_capture(setup)
                context={**job,'class_index':list(CLASS_NAMES).index(instance['class_name']),'source_uid':instance['uid'],
                    'source_sha256':instance['source_sha256'],'geometry_sha256':instance['geometry_sha256'],
                    'usd_sha256':instance['usd_sha256'],'simulator':'Isaac Sim 6.1.0','scene_parameters':env.scene_parameters,
                    'group_id':f"{instance['instance_id']}_start_{job['start_index']:03d}_{job['condition']}"}
                capture_group(env,directory,context=context,configuration_sha256=fingerprint)
                metadata=verified_group(directory,fingerprint)
                if metadata is None:raise RuntimeError('New group failed verification: '+str(directory))
                if any(frame['rgb_shape']!=[512,512,3] for frame in metadata['frames']):raise RuntimeError('Wrong RGB shape')
                completed(metadata,directory,False)
            if env is not None:env.close();env=None;app.update()
        if len(rows)!=counts['images'] or status['completed_groups']!=counts['groups']:raise RuntimeError('Incomplete group/image counts')
        index_tmp=destination/'dataset_index.jsonl.tmp'
        with index_tmp.open('w',encoding='utf-8') as stream:
            for row in rows:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        index_tmp.replace(destination/'dataset_index.jsonl')
        if not args.preview_only:
            actual=dict(Counter(r['split'] for r in rows))
            if actual!={'train':4320,'val':720,'test':2160}:raise RuntimeError('Split counts differ from 4320/720/2160')
            split_dir=destination/'manifests';split_dir.mkdir(exist_ok=True)
            for split in ('train','val','test'):
                write_json(split_dir/(split+'_instances.json'),{'split':split+'_instances','status':'frozen_v2',
                    'class_names':list(CLASS_NAMES),'asset_root':bundle_root.as_posix(),
                    'instances':[r for r in instances if r['split']==split]})
            write_json(destination/'dataset_summary.json',{'schema_version':2,'state':'CAPTURED','class_names':list(CLASS_NAMES),
                'num_instances':len(instances),'num_groups':counts['groups'],'indexed_images':len(rows),'raw_images':len(rows),
                'images_per_split':actual,'groups_per_split':counts['groups_per_split'],'resolution_hw':[512,512],
                'images_per_class_split':{name:{split:sum(r['class_name']==name and r['split']==split for r in rows) for split in ('train','val','test')} for name in CLASS_NAMES},
                'test_images_per_condition':dict(Counter(r['condition'] for r in rows if r['split']=='test')),
                'recognition_max_views':4,'configuration_sha256':run_sha})
        status['state']='CAPTURED';write_json(destination/'status.json',status)
        print(f"CAPTURED: {destination}; {len(rows)} images / {counts['groups']} groups",flush=True)
    except BaseException as error:
        traceback.print_exc();record_failure(destination,str(error));exit_code=1
    finally:
        try:
            if env is not None:env.close()
        except BaseException as error:
            traceback.print_exc();record_failure(destination,'Camera cleanup failed: '+str(error));exit_code=1
        if app is not None:
            try:app.close(exit_code=exit_code)
            except BaseException as error:
                traceback.print_exc();record_failure(destination,'Renderer shutdown failed: '+str(error));exit_code=1
    if exit_code:raise SystemExit(exit_code)

if __name__=='__main__':main()
