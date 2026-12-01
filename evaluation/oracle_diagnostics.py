"""Train/validation diagnosis of entropy teachers, with no policy or test tuning.

Counterfactuals compare one fused next observation at archived decision states.
True labels are privileged diagnostic information and never choose a training
target here. The entropy teacher is not an accuracy upper bound.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path

import numpy as np

from policy.actions import ACTIONS, ACTION_NAMES, Action
from policy.feature_bank import MANIFEST_NAME, _canonical_hash, load_feature_bank
from policy.offline import EpisodeProtocol, OfflineEpisode, OraclePolicy
from vision.dataset import VIEW_IDS, file_sha256

ROOT = Path(__file__).resolve().parents[1]
POLICY_CODE_FILES = ('policy/offline.py', 'policy/actions.py', 'policy/inference.py', 'vision/uncertainty.py')
SPLITS = ('train', 'val')
TRANSITIONS = ('wrong_to_right', 'right_to_wrong', 'wrong_to_wrong', 'right_to_right')
STOP_REASONS = ('all_moves_nonpositive_entropy_gain', 'positive_entropy_gain_blocked_by_cost')


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def _transition(before, after):
    return ('right' if before else 'wrong') + '_to_' + ('right' if after else 'wrong')


def diagnose_state(env):
    """Evaluate a teacher and two declared one-step diagnostic counterfactuals."""
    if env.group['split'] not in SPLITS:
        raise ValueError('Oracle diagnostics permit train and validation states only')
    before = env.output
    label = int(env.group['class_index'])
    before_prediction = int(np.argmax(before.class_probabilities))
    before_correct = before_prediction == label
    before_true = float(before.class_probabilities[label])
    teacher = OraclePolicy(env)
    teacher_action = teacher.select(env.state())
    scores = teacher.action_scores()

    def candidate(action):
        output = before if action == Action.STOP else env.peek(action)
        predicted = int(np.argmax(output.class_probabilities))
        cost = env.action_cost(action)
        entropy_gain = float(before.uncertainty - output.uncertainty)
        return dict(action=action.value, after_prediction=predicted,
                    after_correct=predicted == label,
                    after_true_probability=float(output.class_probabilities[label]),
                    after_entropy=float(output.uncertainty), entropy_gain=entropy_gain,
                    true_probability_gain=float(output.class_probabilities[label]) - before_true,
                    accuracy_gain=int(predicted == label) - int(before_correct),
                    cost_m=env.action_cost(action, normalized=False), cost_normalized=cost,
                    cost_penalty=env.protocol.cost_weight * cost,
                    net_score=entropy_gain - env.protocol.cost_weight * cost,
                    transition=_transition(before_correct, predicted == label))

    movements = [candidate(action) for i, action in enumerate(ACTIONS[:-1]) if env.legal_action_mask[i]]
    stop = candidate(Action.STOP)
    selected = stop if teacher_action == Action.STOP else next(c for c in movements if c['action'] == teacher_action.value)
    if not np.isclose(selected['net_score'], scores[ACTIONS.index(teacher_action)], atol=1e-12, rtol=1e-10):
        raise ValueError('Teacher score differs from the archived objective')
    best_entropy = max(movements, key=lambda c: c['entropy_gain']) if movements else stop
    no_cost_choice = best_entropy if best_entropy['entropy_gain'] > 0 else stop
    no_cost = dict(no_cost_choice, cost_penalty=0., net_score=no_cost_choice['entropy_gain'])
    # STOP wins exact label-aware ties; remaining ties follow the fixed action order.
    label_best = max([stop, *movements], key=lambda c: (c['after_correct'], c['after_true_probability']))
    true_probability_best = max([stop, *movements], key=lambda c: c['after_true_probability'])
    repair_actions = [c['action'] for c in movements if not before_correct and c['after_correct']]
    stop_reason = None
    if teacher_action == Action.STOP:
        stop_reason = (STOP_REASONS[1] if best_entropy['entropy_gain'] > 0 else STOP_REASONS[0])
    row = dict(before_prediction=before_prediction, before_correct=before_correct,
               before_true_probability=before_true, before_entropy=float(before.uncertainty),
               teacher_action=teacher_action.value, stop_reason=stop_reason,
               stop_wrong_repairable=teacher_action == Action.STOP and bool(repair_actions),
               repair_actions=repair_actions, remaining_one_step_repair_possible=bool(repair_actions),
               max_movement_entropy_gain=float(best_entropy['entropy_gain']),
               max_movement_net_score=max((c['net_score'] for c in movements), default=None),
               no_cost_matches_teacher=no_cost['action'] == teacher_action.value,
               no_cost_original_objective_net_score=no_cost_choice['net_score'],
               label_best_true_probability_action=true_probability_best['action'],
               max_one_step_true_probability_gain=true_probability_best['true_probability_gain'],
               candidates=movements)
    for prefix, result in (('teacher', selected), ('no_cost', no_cost), ('label_best', label_best)):
        row.update({prefix + '_' + key: value for key, value in result.items()})
    return row


def diagnose_archive(bank, data, protocol, *, version, split):
    """Reconstruct split-local unique states and verify every saved teacher target."""
    if split not in SPLITS or any(g['split'] != split for g in bank.groups):
        raise ValueError('Diagnosis requires one train or validation bank')
    expected = dict(embedding=(512,), uncertainty=(1,), current_view=(6,), history_mask=(6,),
                    legal_action_mask=(6,), actions=(), group_indices=(), action_scores=(6,))
    if set(data) != set(expected):
        raise ValueError('Unexpected demonstration fields')
    count = len(data['actions'])
    for name, shape in expected.items():
        if data[name].shape != (count, *shape):
            raise ValueError(f'Invalid demonstration shape: {name}')
        if name != 'action_scores' and not np.isfinite(data[name]).all():
            raise ValueError(f'Nonfinite demonstration feature: {name}')
    if data['group_indices'].dtype.kind not in 'iu' or data['actions'].dtype.kind not in 'iu':
        raise ValueError('Demonstration indices must be integers')
    if data['legal_action_mask'].dtype != np.bool_:
        raise ValueError('Demonstration legal masks must be boolean')
    rows, seen = [], set()
    for index in range(count):
        group_index = int(data['group_indices'][index])
        if not 0 <= group_index < len(bank.groups):
            raise ValueError('Invalid split-local group index')
        current, history = data['current_view'][index], data['history_mask'][index]
        if (not np.isin(current, [0, 1]).all() or current.sum() != 1 or
                not np.isin(history, [0, 1]).all() or history[0] != 1):
            raise ValueError('Invalid one-hot current view or binary history')
        current_index = int(np.argmax(current))
        visited = np.flatnonzero(history).tolist()
        if (current_index not in visited or len(visited) >= protocol.max_views or
                (current_index == 0 and len(visited) != 1)):
            raise ValueError('Decision history cannot be reconstructed legally')
        key = group_index, tuple(visited), current_index
        if key in seen:
            raise ValueError('Duplicate archived decision state')
        seen.add(key)
        order = [0] + [v for v in visited if v not in (0, current_index)]
        if current_index:
            order.append(current_index)
        env = OfflineEpisode(bank, group_index, protocol)
        env.reset()
        for view_index in order[1:]:
            env.step(Action(VIEW_IDS[view_index]))
        state = env.state()
        if env.output.uncertainty <= protocol.stop_threshold:
            raise ValueError('Archive includes an automatically stopped state')
        if (not np.array_equal(state.visual_embedding, data['embedding'][index]) or
                not np.array_equal(state.history_mask, history) or
                not np.array_equal(state.current_view, current) or
                not np.array_equal(state.legal_action_mask, data['legal_action_mask'][index]) or
                not np.isclose(state.uncertainty, data['uncertainty'][index, 0], atol=2e-7, rtol=1e-7)):
            raise ValueError('Archived observation differs from reconstructed state')
        teacher = OraclePolicy(env)
        action = teacher.select(state)
        if int(data['actions'][index]) != ACTIONS.index(action):
            raise ValueError('Archived teacher action differs from reconstruction')
        if not np.allclose(teacher.action_scores(), data['action_scores'][index], atol=1e-10, rtol=1e-9):
            raise ValueError('Archived teacher scores differ from reconstruction')
        group = env.group
        row = dict(version=version, split=split, archive_row=index, group_index=group_index,
                   **{key: group[key] for key in ('group_id', 'instance_id', 'class_index', 'class_name',
                                                'condition', 'start_index', 'seed')},
                   current_view=VIEW_IDS[current_index], history_views=[VIEW_IDS[v] for v in visited],
                   reconstruction_views=[VIEW_IDS[v] for v in order], observations=len(visited),
                   history_mask=history.astype(int).tolist(), legal_actions=[a.value for i, a in enumerate(ACTIONS)
                                                                           if state.legal_action_mask[i]])
        row.update(diagnose_state(env))
        rows.append(row)
    return rows


def _aggregate(rows, fields):
    buckets = defaultdict(list)
    total_by_split = Counter((r['version'], r['split']) for r in rows)
    for row in rows:
        buckets[tuple(row[field] for field in fields)].append(row)
    result = []
    for key, values in sorted(buckets.items()):
        count = len(values)
        stopped = [r for r in values if r['teacher_action'] == 'STOP']
        moving = [r for r in values if r['teacher_action'] != 'STOP']
        wrong_stops = [r for r in stopped if not r['before_correct']]
        record = dict(zip(fields, key))
        record.update(states=count, split_state_share=count / total_by_split[values[0]['version'], values[0]['split']],
                      instances=len({r['instance_id'] for r in values}), groups=len({r['group_id'] for r in values}),
                      movement_states=len(moving), stop_states=len(stopped), wrong_stop_states=len(wrong_stops),
                      repairable_wrong_stop_states=sum(r['stop_wrong_repairable'] for r in values),
                      repairable_wrong_stop_rate=(sum(r['stop_wrong_repairable'] for r in values) / len(wrong_stops)
                                                 if wrong_stops else None),
                      stop_reasons={reason: sum(r['stop_reason'] == reason for r in stopped) for reason in STOP_REASONS},
                      no_cost_action_changes=sum(not r['no_cost_matches_teacher'] for r in values),
                      before_accuracy=float(np.mean([r['before_correct'] for r in values])),
                      before_true_probability_mean=float(np.mean([r['before_true_probability'] for r in values])),
                      before_entropy_mean=float(np.mean([r['before_entropy'] for r in values])))
        record['teacher_movement_transitions'] = {t: sum(r['teacher_transition'] == t for r in moving) for t in TRANSITIONS}
        for prefix in ('teacher', 'no_cost', 'label_best'):
            record[prefix + '_transitions'] = {t: sum(r[prefix + '_transition'] == t for r in values) for t in TRANSITIONS}
            record[prefix + '_after_accuracy'] = float(np.mean([r[prefix + '_after_correct'] for r in values]))
            for field in ('entropy_gain', 'true_probability_gain', 'cost_normalized', 'net_score'):
                record[prefix + '_' + field + '_mean'] = float(np.mean([r[prefix + '_' + field] for r in values]))
        result.append(record)
    return result


def _write_table(path, rows):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, separators=(',', ':'), allow_nan=False)
                             if isinstance(value, (list, dict)) else value for key, value in row.items()})
    os.replace(temporary, path)


def _load_source(root, bank_dir):
    required = ('protocol.json', 'pipeline_recipe.json', 'train_demonstrations.npz', 'val_demonstrations.npz')
    receipt = _json(root / 'complete.json')
    for name in required:
        if receipt.get('artifacts_sha256', {}).get(name) != file_sha256(root / name):
            raise ValueError(f'Archived source checksum mismatch: {name}')
    pipeline = _json(root / 'pipeline_recipe.json')
    if any(pipeline.get('code_sha256', {}).get(name) != file_sha256(ROOT / name) for name in POLICY_CODE_FILES):
        raise ValueError('Archived policy source differs from the reconstruction implementation')
    bank = load_feature_bank(bank_dir)
    raw_protocol = _json(root / 'protocol.json')
    if (raw_protocol.get('bank_fingerprint') != bank.fingerprint or raw_protocol.get('fusion') != 'arithmetic_mean' or
            raw_protocol.get('cost_weight') != .05 or raw_protocol.get('max_views') != 4):
        raise ValueError('Unexpected or unbound archived protocol')
    protocol = EpisodeProtocol(*(raw_protocol[key] for key in ('stop_threshold', 'cost_weight', 'max_views')))
    evidence = dict(experiment=str(root), bank=str(bank_dir), bank_fingerprint=bank.fingerprint,
                    source_hashes={name: file_sha256(root / name) for name in (*required, 'complete.json')},
                    bank_manifest_sha256=file_sha256(bank_dir / MANIFEST_NAME),
                    bank_files_sha256={name: record['sha256'] for name, record in bank.manifest['files'].items()},
                    protocol={key: raw_protocol[key] for key in ('stop_threshold', 'cost_weight', 'max_views', 'fusion')})
    return bank, protocol, evidence


def run_oracle_diagnostics(v1_dir, v2_root, output_dir):
    """Produce immutable-source train/val teacher diagnostics and checked reports."""
    v1, v2, output = (Path(value).resolve() for value in (v1_dir, v2_root, output_dir))
    for source in (v1, v2):
        if output == source or output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError('Diagnostic output must be separate from archived inputs')
    sources = dict(v1=(v1, v1 / 'feature_bank'), v2=(v2 / 'experiment', v2 / 'oof_bank'))
    loaded = {version: _load_source(*paths) for version, paths in sources.items()}
    if loaded['v1'][1] != loaded['v2'][1]:
        raise ValueError('Version protocols differ')
    recipe = dict(schema_version=1, splits=list(SPLITS), source={v: value[2] for v, value in loaded.items()},
                  config=dict(counterfactual_no_cost='max positive entropy gain, otherwise STOP; fixed action-order ties',
                              label_best='one-step maximum correctness, then true-class probability; STOP wins exact ties',
                              weighting='each unique archived decision state once; not trajectory-weighted',
                              labels='diagnosis only; never policy training or parameter selection',
                              test_access='no test decision reconstruction, evaluation, or tuning'),
                  numpy_version=np.__version__, code_sha256={name: file_sha256(ROOT / name) for name in
                      (*POLICY_CODE_FILES, 'policy/feature_bank.py', 'evaluation/oracle_diagnostics.py')})
    recipe_hash = _canonical_hash(recipe)
    output.mkdir(parents=True, exist_ok=True)
    recipe_path = output / 'recipe.json'
    if recipe_path.exists():
        if _json(recipe_path) != recipe:
            raise ValueError('Diagnostic recipe changed; use a new output directory')
    elif any(output.iterdir()):
        raise ValueError('Diagnostic output is nonempty without a recipe')
    else:
        _write_json(recipe_path, recipe)
    complete = output / 'complete.json'
    artifact_names = {'recipe.json', 'summary.json', 'states.jsonl', 'states.csv',
                      'by_version_split.csv', 'by_action.csv', 'by_instance.csv', 'by_class.csv'}
    if complete.exists():
        receipt = _json(complete)
        if receipt.get('recipe_sha256') != recipe_hash or set(receipt.get('artifacts_sha256', {})) != artifact_names:
            raise ValueError('Diagnostic completion recipe or inventory mismatch')
        for name, checksum in receipt['artifacts_sha256'].items():
            if not (output / name).is_file() or file_sha256(output / name) != checksum:
                raise ValueError(f'Diagnostic artifact checksum mismatch: {name}')
        return _json(output / 'summary.json')
    rows, populations = [], []
    for version, (bank, protocol, _) in loaded.items():
        for split in SPLITS:
            split_bank = bank.for_split(split)
            with np.load(sources[version][0] / f'{split}_demonstrations.npz', allow_pickle=False) as archive:
                data = {key: archive[key] for key in archive.files}
            states = diagnose_archive(split_bank, data, protocol, version=version, split=split)
            rows.extend(states)
            populations.append(dict(version=version, split=split, archived_states=len(states),
                                    bank_groups=len(split_bank.groups), bank_instances=len({g['instance_id'] for g in split_bank.groups}),
                                    active_groups=len({r['group_id'] for r in states}), active_instances=len({r['instance_id'] for r in states})))
    summary = dict(state='COMPLETE', recipe_sha256=recipe_hash, splits=list(SPLITS), states=len(rows), populations=populations,
                   by_version_split=_aggregate(rows, ('version', 'split')),
                   by_action=_aggregate(rows, ('version', 'split', 'teacher_action')),
                   by_instance=_aggregate(rows, ('version', 'split', 'instance_id', 'class_name')),
                   by_class=_aggregate(rows, ('version', 'split', 'class_name')),
                   limitations=[
                       'Entropy reduction can strengthen a wrong prediction; this teacher is not an accuracy upper bound.',
                       'No-cost and class-aware choices are frozen-state one-step diagnostics, not retrained or deployed policies.',
                       'Class-aware best choice uses privileged true labels and does not bound multi-step or all-future accuracy.',
                       'All unique archived decisions are equally weighted; more states do not create independent objects.',
                       'Training state populations differ between v1 and v2; aggregate differences alone are not causal effects.',
                       'Validation is reused development data; this analysis reads no test decisions or test outcomes.'],
                   outputs={name: str(output / name) for name in sorted(artifact_names)})
    temporary = output / 'states.jsonl.tmp'
    with temporary.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
    os.replace(temporary, output / 'states.jsonl')
    _write_table(output / 'states.csv', rows)
    for name in ('by_version_split', 'by_action', 'by_instance', 'by_class'):
        _write_table(output / f'{name}.csv', summary[name])
    _write_json(output / 'summary.json', summary)
    _write_json(complete, dict(recipe_sha256=recipe_hash, artifacts_sha256={name: file_sha256(output / name)
                                                                        for name in sorted(artifact_names)}))
    return summary
