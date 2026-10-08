"""Complete Issue 3 with nested instance-OOF demonstrations and matched BC evaluation."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def validate_matched_baseline(baseline, config):
    """Reject experimental drift before training or reading any test outcomes."""
    from policy.pipeline import CODE_FILES, DEFAULTS, TRAIN_DEFAULTS, VARIANTS, file_sha
    supplied = config
    if set(supplied) - set(DEFAULTS):
        raise ValueError('Unknown BC pipeline configuration key')
    effective = DEFAULTS | supplied
    effective['training'] = TRAIN_DEFAULTS | supplied.get('training', {})
    previous = json.loads((baseline/'pipeline_recipe.json').read_text(encoding='utf-8'))
    expected = dict(config=effective, variants=list(VARIANTS), fusion='arithmetic_mean',
                    previews=True, code_sha256={name: file_sha(ROOT/name) for name in CODE_FILES})
    if {k: v for k, v in previous.items() if k != 'bank_fingerprint'} != expected:
        raise ValueError('BC configuration or protected code differs from the matched baseline')
    receipt = json.loads((baseline/'complete.json').read_text(encoding='utf-8'))
    for relative, checksum in receipt['artifacts_sha256'].items():
        path = (baseline/relative).resolve()
        if not path.is_relative_to(baseline) or not path.is_file() or file_sha(path) != checksum:
            raise ValueError(f'Baseline artifact checksum mismatch: {relative}')


def claim_output(output, recipe):
    from policy.pipeline import write_json
    output.mkdir(parents=True, exist_ok=True)
    path = output/'issue3_recipe.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != recipe:
            raise ValueError('Issue3 recipe changed; use an independent output directory')
    else:
        if any(p.name not in {'console.log', 'console.stderr.log'} for p in output.iterdir()):
            raise ValueError('Output files exist without an Issue3 recipe')
        write_json(path, recipe)


def require_acceptance(review):
    acceptance = review.get('acceptance', {})
    checks = acceptance.get('checks', {})
    if (acceptance.get('all_machine_checks_passed') is not True or not checks
            or any(item.get('passed') is not True for item in checks.values())):
        raise ValueError('Issue3 machine acceptance failed; inspect review/acceptance.json')


def verify_delivery(output, recipe):
    """Validate a finished review before reuse; never silently repair evidence."""
    from policy.pipeline import file_sha, json_sha
    receipt_path = output/'delivery_complete.json'
    if not receipt_path.exists():
        if (output/'delivery.json').exists():
            raise ValueError('Delivery exists without its completion receipt')
        return False
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    actual = {'delivery.json'} | {p.relative_to(output).as_posix() for p in (output/'review').rglob('*') if p.is_file()}
    hashes = receipt.get('artifacts_sha256', {})
    if receipt.get('recipe_sha256') != json_sha(recipe) or set(hashes) != actual:
        raise ValueError('Delivery receipt recipe or inventory mismatch')
    for name, checksum in hashes.items():
        path = (output/name).resolve()
        if not path.is_relative_to(output) or not path.is_file() or file_sha(path) != checksum:
            raise ValueError(f'Delivery artifact checksum mismatch: {name}')
    require_acceptance(json.loads((output/'delivery.json').read_text(encoding='utf-8'))['review'])
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-dir', required=True, help='Completed v1 BC experiment')
    parser.add_argument('--checkpoint', required=True, help='Original full-training ResNet checkpoint')
    parser.add_argument('--imagenet-weights', required=True, help='Official ResNet18 ImageNet V1 weights')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs' / 'issue3_oof.yaml'))
    args = parser.parse_args()
    import yaml
    from policy.oof import build_oof_bank
    from policy.pipeline import file_sha, json_sha, run_pipeline, write_json
    from evaluation.issue3_report import build_issue3_report

    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    if not isinstance(config, dict) or set(config) != {'oof', 'bc'}:
        raise ValueError('Expected oof and bc configuration sections')
    baseline, output = Path(args.baseline_dir).resolve(), Path(args.output_dir).resolve()
    if output == baseline or output.is_relative_to(baseline) or baseline.is_relative_to(output):
        raise ValueError('OOF output must be separate from the baseline directory')
    if not (baseline / 'complete.json').is_file():
        raise ValueError('A completed v1 baseline is required for matched comparison')
    validate_matched_baseline(baseline, config['bc'])
    recipe = dict(config=config, baseline_complete_sha256=file_sha(baseline/'complete.json'),
                  checkpoint_sha256=file_sha(args.checkpoint), imagenet_sha256=file_sha(args.imagenet_weights),
                  code_sha256={name:file_sha(ROOT/name) for name in
                               ('scripts/run_issue3_oof.py', 'policy/oof.py', 'evaluation/issue3_report.py')})
    claim_output(output, recipe)
    completed = verify_delivery(output, recipe)
    started = time.monotonic()

    def status(stage, **extra):
        write_json(output/'status.json', dict(stage=stage, elapsed_seconds=time.monotonic()-started, **extra))
        print(stage, json.dumps(extra), flush=True)

    try:
        status('BUILDING_INSTANCE_OOF_BANK')
        bank = build_oof_bank(baseline/'feature_bank', args.checkpoint, args.imagenet_weights,
                              output/'oof_bank', config=config['oof'])
        status('TRAINING_AND_EVALUATING_BC_V2', bank_fingerprint=bank.fingerprint)
        experiment = run_pipeline(bank, output/'experiment', config['bc'])
        if completed:
            status('COMPLETE', reused=True, training_runs=len(experiment['training_runs']),
                   evaluated_episodes=experiment['evaluated_episodes'])
            print(f'Verified Issue 3 artifacts: {output}', flush=True)
            return
        status('BUILDING_ISSUE3_ACCEPTANCE_REPORT')
        review = build_issue3_report(baseline, output/'experiment', output/'review', bank_dir=output/'oof_bank')
        require_acceptance(review)
        write_json(output/'delivery.json', dict(recipe_sha256=json_sha(recipe),
                   experiment_summary_sha256=file_sha(output/'experiment'/'summary.json'),
                   review=review, test_status='Previously evaluated benchmark; not an untouched final test',
                   elapsed_seconds=time.monotonic()-started))
        artifacts = [output/'delivery.json', *(p for p in (output/'review').rglob('*') if p.is_file())]
        write_json(output/'delivery_complete.json', dict(recipe_sha256=json_sha(recipe),
                   artifacts_sha256={p.relative_to(output).as_posix(): file_sha(p) for p in sorted(artifacts)}))
        status('COMPLETE', training_runs=len(experiment['training_runs']),
               evaluated_episodes=experiment['evaluated_episodes'])
        print(f'Issue 3 artifacts: {output}', flush=True)
    except BaseException as error:
        status('FAILED', error=f'{type(error).__name__}: {error}')
        raise


if __name__ == '__main__':
    main()
