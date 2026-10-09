"""Diagnose BC stopping, expert quality and data size on train/validation only."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def verify_receipt(root, name):
    from policy.pipeline import file_sha
    receipt = json.loads((root/name).read_text(encoding='utf-8'))
    if not receipt.get('artifacts_sha256'):
        raise ValueError(f'Missing artifact checksums: {root/name}')
    for relative, checksum in receipt['artifacts_sha256'].items():
        path = (root/relative).resolve()
        if not path.is_relative_to(root) or not path.is_file() or file_sha(path) != checksum:
            raise ValueError(f'Archived artifact changed: {path}')


def validate_output_location(output, sources):
    for source in sources:
        if output == source or output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError('Diagnostic output must be separate from both archived experiments')


def validation_previews(bank_dir, output):
    """Show actual hard validation objects, with all six views clearly privileged."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from policy.feature_bank import load_feature_bank
    from policy.pipeline import file_sha, write_json
    from vision.dataset import CLASS_NAMES, VIEW_IDS
    bank = load_feature_bank(bank_dir).for_split('val')
    instances = defaultdict(list)
    for index, group in enumerate(bank.groups):
        instances[group['instance_id']].append(index)
    ranked = sorted(instances, key=lambda iid: (
        np.mean([bank.probabilities[i, 0].argmax() == bank.groups[i]['class_index'] for i in instances[iid]]), iid))[:4]
    tile_w, tile_h, row_h = 190, 190, 245
    canvas = Image.new('RGB', (6*tile_w+20, len(ranked)*row_h+70), '#f6f6f4')
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('arial.ttf', 14)
    except OSError:
        font = ImageFont.load_default()
    draw.text((12, 10), 'Hard validation objects: six candidate views (diagnostic access only)', fill='black', font=font)
    draw.text((12, 32), 'Rows ranked by FRONT accuracy over ten starts. Labels: predicted class and entropy in nats.', fill='black', font=font)
    rows = []
    for row, iid in enumerate(ranked):
        candidates = instances[iid]
        index = next((i for i in candidates if bank.probabilities[i, 0].argmax() != bank.groups[i]['class_index']), candidates[0])
        group = bank.groups[index]
        top = 65+row*row_h
        correct = sum(bank.probabilities[i, 0].argmax() == group['class_index'] for i in candidates)
        draw.text((12, top), f"True: {group['class_name']} | object ...{iid[-8:]} | FRONT {correct}/{len(candidates)} correct | shown start {group['start_index']}", fill='black', font=font)
        for column, view in enumerate(VIEW_IDS):
            path = Path(group['source_root'])/group['images'][column]
            if file_sha(path) != group['image_sha256'][column]:
                raise ValueError(f'Preview source image checksum differs: {path}')
            with Image.open(path) as original:
                picture = original.convert('RGB').resize((tile_w-6, tile_h-6))
            canvas.paste(picture, (10+column*tile_w, top+23))
            p = np.asarray(bank.probabilities[index, column], dtype=float)
            entropy = float(-(p*np.log(np.maximum(p, 1e-30))).sum())
            draw.text((12+column*tile_w, top+212), f'{view}: {CLASS_NAMES[int(p.argmax())]}', fill='black', font=font)
            draw.text((12+column*tile_w, top+229), f'H={entropy:.2f}', fill='black', font=font)
        rows.append(dict(group_id=group['group_id'], instance_id=iid, class_name=group['class_name'],
                         front_correct_count=int(correct), starts=len(candidates), metadata=group))
    output.mkdir(exist_ok=True)
    canvas.save(output/'hard_validation_objects.png')
    write_json(output/'hard_validation_objects.json', rows)


def diagnostic_plots(results, output):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    colors = {'v1': '#657d90', 'v2': '#c7793e'}
    buckets = ['initial_automatic_confidence', 'later_automatic_confidence', 'policy_stop', 'budget_exhausted']
    ax = axes[0, 0]
    for offset, version in ((-.19, 'v1'), (.19, 'v2')):
        rows = [r for r in results['stop']['buckets'] if r['version'] == version and r['split'] == 'val' and r['method'] == 'full']
        values = [sum(r['errors'] for r in rows if r['termination_bucket'] == key) for key in buckets]
        bars = ax.bar(np.arange(4)+offset, values, .38, label=version, color=colors[version])
        ax.bar_label(bars)
    ax.set_xticks(range(4), ['Initial auto', 'Later auto', 'BC STOP', 'Budget'], rotation=15)
    ax.set_title('Full BC: where validation mistakes terminate')
    ax.set_xlabel('Termination reason')
    ax.set_ylabel('Wrong episodes / 360 repeated-seed episodes (count)')
    ax.set_ylim(0, max(30, ax.get_ylim()[1]*1.2))
    ax.legend()
    ax = axes[0, 1]
    data = results['data']
    for seed, color in zip((101, 202, 303), ('#657d90', '#c7793e', '#303943')):
        rows = sorted((r for r in data['learning_curve_results'] if r['sampling_seed'] == seed), key=lambda r: r['instances'])
        ax.plot([r['instances'] for r in rows], [100*r['validation_episodes']['accuracy'] for r in rows],
                'o-', label=f"sample {seed} / BC {rows[0]['training_seed']}", color=color)
    ax.set_xticks([12, 24, 36])
    ax.set_ylim(75, 100)
    ax.set_title('BC sample-size probe: paired validation accuracy')
    ax.set_xlabel('Selected training objects (count; fixed recognizer)')
    ax.set_ylabel('Recognition accuracy on 120 validation scenes (%)')
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    fixed = [r for r in data['fixed_state_results'] if r['split'] == 'val']
    values = [100*np.mean([r['metrics']['agreement'] for r in fixed if r['version'] == v and r['method'] == 'full']) for v in ('v1', 'v2')]
    values.append(100*next(r['metrics']['agreement'] for r in fixed if r['method'] == 'always_stop'))
    bars = ax.bar(['Full BC v1', 'Full BC v2', 'Always STOP'], values, color=[colors['v1'], colors['v2'], '#a3a6a8'])
    ax.bar_label(bars, fmt='%.2f')
    ax.set_ylim(0, 60)
    ax.set_title('Imitation agreement on the same 787 states')
    ax.set_xlabel('Policy (BC: mean over three seeds)')
    ax.set_ylabel('Agreement with expert action (%)')
    ax = axes[1, 1]
    row = next(r for r in results['oracle']['by_version_split'] if r['version'] == 'v2' and r['split'] == 'val')
    values = [100*row[k] for k in ('before_accuracy', 'teacher_after_accuracy', 'no_cost_after_accuracy', 'label_best_after_accuracy')]
    bars = ax.bar(['Before', 'Teacher', 'No cost*', 'Label-aware*'], values, color=['#a3a6a8', colors['v1'], colors['v2'], '#a3a6a8'])
    ax.bar_label(bars, fmt='%.2f')
    ax.set_ylim(0, 100)
    ax.set_title('One-step outcomes on fixed validation states')
    ax.set_xlabel('Frozen-state choice (*privileged diagnostic, not deployed)')
    ax.set_ylabel('Recognition accuracy over 787 decision states (%)')
    for ax in axes.flat:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('BC diagnosis: stopping, supervision and effective data size\n'
                 'Train/validation only | same 12 validation objects | source: archived v1/v2 + 6 subset fits, 2026-10-08', fontsize=13)
    fig.savefig(output/'diagnostic_overview.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v1-dir', default='D:/robot_rl/YCB_Camera_Demo/outputs/nbv_bc_seedset_v1')
    parser.add_argument('--v2-root', default='D:/robot_rl/YCB_Camera_Demo/outputs/issue3_bc_oof_v2_20261008')
    parser.add_argument('--output-dir', default='D:/robot_rl/YCB_Camera_Demo/outputs/issue3_diagnostics_20261008')
    args = parser.parse_args()
    from policy.pipeline import file_sha, json_sha, write_json
    from evaluation.stop_diagnostics import run_stop_diagnostics
    from evaluation.oracle_diagnostics import run_oracle_diagnostics
    from evaluation.data_diagnostics import run_data_diagnostics

    v1, v2, output = [Path(p).resolve() for p in (args.v1_dir, args.v2_root, args.output_dir)]
    validate_output_location(output, (v1, v2))
    for archive, receipt in ((v1, 'complete.json'), (v2, 'delivery_complete.json'), (v2/'experiment', 'complete.json')):
        verify_receipt(archive, receipt)
    recipe = dict(scope='train_and_validation_only', deployment_change=False,
                  v1=str(v1), v2=str(v2), source_receipts={str(p): file_sha(p) for p in
                  (v1/'complete.json', v2/'delivery_complete.json', v2/'experiment/complete.json')},
                  code_sha256={name: file_sha(ROOT/name) for name in
                  ('scripts/run_issue3_diagnostics.py', 'evaluation/stop_diagnostics.py',
                   'evaluation/oracle_diagnostics.py', 'evaluation/data_diagnostics.py')})
    output.mkdir(parents=True, exist_ok=True)
    recipe_path = output/'diagnostic_recipe.json'
    if recipe_path.exists():
        if json.loads(recipe_path.read_text(encoding='utf-8')) != recipe:
            raise ValueError('Diagnostic recipe changed; choose a new output directory')
    else:
        # Submodules may have completed independently before this combined entry.
        allowed = {'stop', 'oracle', 'data', 'console.log'}
        if any(p.name not in allowed for p in output.iterdir()):
            raise ValueError('Unclaimed output files exist without a diagnostic recipe')
        write_json(recipe_path, recipe)
    if (output/'complete.json').exists():
        if json.loads((output/'complete.json').read_text(encoding='utf-8'))['recipe_sha256'] != json_sha(recipe):
            raise ValueError('Diagnostic completion recipe mismatch')
        verify_receipt(output, 'complete.json')
        print(f'REUSED checked train/validation diagnostics: {output}', flush=True)
        return
    started = time.monotonic()
    def status(stage, **extra):
        write_json(output/'status.json', dict(stage=stage, seconds=time.monotonic()-started, **extra))
        print(stage, flush=True)
    try:
        results = {}
        for name, runner in (('stop', run_stop_diagnostics), ('oracle', run_oracle_diagnostics), ('data', run_data_diagnostics)):
            status('DIAGNOSING_'+name.upper())
            results[name] = runner(v1, v2, output/name)
        status('RENDERING_VALIDATION_FAILURE_PREVIEWS')
        validation_previews(v2/'oof_bank', output/'overview')
        diagnostic_plots(results, output/'overview')
        write_json(output/'summary.json', dict(recipe=recipe, diagnostic_summaries=results,
                  interpretation='Descriptive probes on the existing instance pool; not proof that more data alone fixes performance.',
                  deployment_model_changed=False, test_evaluated=False))
        files = sorted(p for p in output.rglob('*') if p.is_file() and p.name not in ('console.log', 'status.json')
                       and p != output/'complete.json')
        write_json(output/'complete.json', dict(recipe_sha256=json_sha(recipe),
                   artifacts_sha256={p.relative_to(output).as_posix(): file_sha(p) for p in files}))
        status('COMPLETE')
        print(f'Diagnostic artifacts: {output}', flush=True)
    except BaseException as error:
        status('FAILED', error=str(error))
        raise


if __name__ == '__main__':
    main()
