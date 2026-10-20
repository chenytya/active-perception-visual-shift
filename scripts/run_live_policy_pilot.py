"""Actual Isaac RGB smoke pilot; run with Isaac Python, CPU worker uses .venv."""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import sys
import traceback
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUTPUTS = Path('D:/robot_rl/YCB_Camera_Demo/outputs')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def validate_output_path(output, protected):
    output = Path(output).resolve()
    for source in protected:
        source = Path(source).resolve()
        if output == source or source in output.parents or output in source.parents:
            raise ValueError(f'Output overlaps protected source: {source}')


def cleanup_owned(bridge, env, app):
    """Stop our CPU child before SimulationApp.close can terminate the host."""
    errors = []
    for resource in (bridge, env, app):
        if resource is not None:
            try:
                resource.close()
            except Exception:
                errors.append(traceback.format_exc())
    return errors


def worker(args):
    # Reserve stdout for the line protocol, including during model imports.
    protocol = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        torch.set_num_threads(4)
        from integration.live_policy import ObservedPolicyWorker
        from vision.inference import ResNet18Recognizer
        from policy.train_ppo import LearnedPPOPolicy
        engine = ObservedPolicyWorker(ResNet18Recognizer(args.recognizer, device='cpu',
                                      calibration_path=args.calibration), LearnedPPOPolicy(args.ppo))
    print(json.dumps({'ready': True, 'device': 'cpu', 'policy': 'frozen_seed_11_PPO',
                      'temperature': engine.recognizer.recognizer.temperature,
                      'entropy_threshold': engine.threshold, 'max_views': engine.max_views}), file=protocol, flush=True)
    for line in sys.stdin:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                response = engine.handle(json.loads(line))
        except Exception:
            traceback.print_exc(file=sys.stderr)
            response = {'error': traceback.format_exc()}
        print(json.dumps(response, allow_nan=False), file=protocol, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--output', type=Path, default=OUTPUTS / 'live_policy_pilot_20261012')
    parser.add_argument('--manifest', type=Path, default=Path('D:/robot_rl/YCB_Camera_Demo/assets/frozen_assets_v2.json'))
    parser.add_argument('--recognizer', type=Path, default=OUTPUTS / 'resnet18_baseline_seed42_final/best.pt')
    parser.add_argument('--calibration', type=Path, default=OUTPUTS / 'resnet18_baseline_seed42_final/calibration.json')
    parser.add_argument('--ppo', type=Path, default=OUTPUTS / 'ppo_bc_pilot_20261011/models/seed_11/best.pt')
    parser.add_argument('--worker-python', type=Path, default=ROOT / '.venv/Scripts/python.exe')
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    validate_output_path(args.output, [ROOT, args.manifest.parent,
                         args.manifest.parent.parent / 'assets',
                         args.recognizer.parent, args.calibration.parent, args.ppo.parent,
                         OUTPUTS / 'issue3_bc_oof_v2_20261008'])
    args.output.mkdir(parents=True, exist_ok=False)
    app = bridge = env = None
    try:
        manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
        classes = ('mug','bottle','can','bowl','camera','laptop')
        if manifest['class_names'] != list(classes):
            raise ValueError('Frozen six class order differs')
        selected = [sorted((i for i in manifest['instances'] if i['split'] == 'val' and i['class_name'] == name),
                           key=lambda i: i['instance_id'])[0] for name in classes]
        bank_manifest = OUTPUTS / 'issue3_bc_oof_v2_20261008/oof_bank/feature_bank_manifest.json'
        recipe = dict(kind='online_IDENTIFY_smoke_only', formal_ood_metrics=False,
                      feature_visibility_annotations=False, phase3_task_pilot='offline', seed=20261007,
                      policy_seed=11, start_index=0, start_count=10, max_views=4,
                      entropy_threshold=0.7000000000000001, resolution_hw=[512,512],
                      conditions=['iid_normal','low_light','partial_occlusion'], selected_instances=selected,
                      model_files={str(p.resolve()):sha(p) for p in (args.recognizer,args.calibration,args.ppo,args.manifest,bank_manifest)},
                      source_files={str(p.relative_to(ROOT)):sha(p) for folder in ('integration','scripts','policy','vision','simulation','evaluation')
                                    for p in (ROOT / folder).rglob('*.py')}, worker_python=str(args.worker_python.resolve()))
        snapshot = args.output / 'source_snapshot'
        import shutil
        for relative, digest in recipe['source_files'].items():
            target = snapshot / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, target)
            if sha(target) != digest: raise RuntimeError('Source retention failed')
        write(args.output / 'run_recipe.json', recipe)
        retained = args.output / 'retained_inputs'
        retained.mkdir()
        for label, path in (('asset_manifest',args.manifest),('calibration',args.calibration),('training_bank_manifest',bank_manifest)):
            shutil.copyfile(path,retained / (label + '.json'))
        from integration.live_policy import JsonWorkerBridge, MatchedLiveEnvironment, run_live_episode
        with (args.output / 'worker.log').open('w', encoding='utf-8') as log:
            bridge = JsonWorkerBridge([str(args.worker_python),str(Path(__file__).resolve()),'--worker',
                                       '--recognizer',str(args.recognizer),'--calibration',str(args.calibration),
                                       '--ppo',str(args.ppo)], log)
            from isaacsim import SimulationApp
            app = SimulationApp({'headless':True,'anti_aliasing':0})
            import carb.settings
            carb.settings.get_settings().set('/rtx/post/histogram/enabled',False)
            from simulation.isaac_ycb_environment import IsaacYcbEnvironment
            from simulation.dataset_protocol import make_capture_setup
            records = []
            for instance in selected:
                asset = args.manifest.parent.parent / instance['asset_path']
                if sha(asset) != instance['usd_sha256']:
                    raise RuntimeError('Frozen USD checksum mismatch')
                env = IsaacYcbEnvironment(app, asset.as_posix(), resolution=(512,512),
                        normalization_max_dimension_m=instance['normalization_max_dimension_m'],
                        pose_euler_xyz_deg=tuple(instance['pose_euler_xyz_deg']),tight_mesh_bounds=True)
                for condition in recipe['conditions']:
                    env.configure_capture(make_capture_setup(instance['instance_id'],20261007,condition,start_index=0,start_count=10))
                    record = run_live_episode(MatchedLiveEnvironment(env), bridge,
                               args.output / 'episodes' / f"{instance['instance_id']}_{condition}")
                    record.update(instance_id=instance['instance_id'],class_name=instance['class_name'],condition=condition,
                                  correct=record['prediction'] == classes.index(instance['class_name']))
                    records.append(record)
                    write(args.output / 'episodes.json', records)
                    print(f"[live smoke {len(records)}/18] {instance['class_name']} {condition}: {record['num_views']} views", flush=True)
                env.close(); env = None
                app.update()
            expected = {(i['instance_id'],c) for i in selected for c in recipe['conditions']}
            actual = [(r['instance_id'],r['condition']) for r in records]
            if len(records) != 18 or set(actual) != expected or len(set(actual)) != 18:
                raise RuntimeError('Incomplete or duplicate live episodes')
            if any(not 1 <= r['num_views'] <= 4 for r in records):
                raise RuntimeError('Live observation budget violated')
            for path, digest in recipe['model_files'].items():
                if sha(path) != digest: raise RuntimeError('Model/input identity changed during pilot')
            for relative, digest in recipe['source_files'].items():
                if sha(ROOT / relative) != digest: raise RuntimeError('Source changed during pilot')
            for instance in selected:
                if sha(args.manifest.parent.parent / instance['asset_path']) != instance['usd_sha256']:
                    raise RuntimeError('Asset changed during pilot')
            write(args.output / 'summary.json',dict(episodes=len(records), actual_rgb_frames=sum(r['num_views'] for r in records),
                  correct=sum(r['correct'] for r in records), interpretation='Integration smoke only; not formal OOD or task feature metrics'))
            write(args.output / 'complete.json',dict(state='COMPLETE',episodes=18,
                  actual_rgb_frames=sum(r['num_views'] for r in records),source_model_asset_identity_verified=True))
            write(args.output / 'checksums.json',{str(p.relative_to(args.output)):sha(p) for p in args.output.rglob('*')
                                                 if p.is_file() and p.name != 'worker.log'})
    except Exception:
        write(args.output / 'failure.json',{'state':'FAILED','error':traceback.format_exc()})
        raise
    finally:
        cleanup_errors = cleanup_owned(bridge, env, app)
        if cleanup_errors:
            write(args.output / 'cleanup_failure.json',{'state':'CLEANUP_FAILED','errors':cleanup_errors})


if __name__ == '__main__':
    main()
