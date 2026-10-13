"""Phase 1 evidence extraction from a completed benchmark summary."""
import csv
import hashlib
import json

import pytest

from evaluation.phase1_report import (CONDITION_ORDER, OPTIONAL_METHODS, SHIFT_CONDITIONS,
                                      evidence, format_cell, load_summary, markdown_tables,
                                      paired_rows, phase1_rows, write_phase1_evidence)
from evaluation.phase1_report import PHASE1_METHODS as ALL_METHODS

# The committed 2026-10-12 evidence predates the optional fixed-sequence baseline.
PHASE1_METHODS = tuple(m for m in ALL_METHODS if m not in OPTIONAL_METHODS)

METRICS = ('accuracy', 'macro_f1', 'ece', 'nll', 'mean_views', 'mean_cost_m', 'mean_cost_normalized',
           'mean_entropy_reduction', 'unresolved_rate', 'success_at_1', 'success_at_2', 'success_at_4',
           'resolved_accuracy', 'decision_count', 'expert_agreement', 'mean_oracle_regret', 'utility')
SEEDS = {m: (1 if m in ('front_only', 'coverage', 'oracle') else 3) for m in PHASE1_METHODS}
SEEDS['ppo'] = 3


def _aggregated(method, split, condition, value):
    row = dict(method=method, split=split, condition=condition, seeds=SEEDS[method],
               episodes_per_seed=120, dispersion='sample SD; not confidence interval')
    for metric in METRICS:
        row[f'{metric}_mean'] = value
        row[f'{metric}_std'] = 0.0 if SEEDS[method] == 1 else 0.01
    return row


def _summary(**overrides):
    methods = [[m, s] for m in (*PHASE1_METHODS, 'ppo') for s in ([0] if SEEDS[m] == 1 else [11, 23, 37])]
    aggregated, paired = [], []
    for method in (*PHASE1_METHODS, 'ppo'):
        for split, condition in CONDITION_ORDER:
            aggregated.append(_aggregated(method, split, condition, 0.5))
        for seed in ([0] if SEEDS[method] == 1 else [11, 23, 37]):
            for condition in SHIFT_CONDITIONS:
                paired.append(dict(method=method, policy_seed=seed, condition=condition, paired_groups=120,
                                   accuracy_drop=0.1 + 0.01 * (seed % 10), change_in_mean_views=0.5))
    summary = dict(state='COMPLETE', recipe_sha256='abc', benchmark='repeated benchmark',
                   unseen_definition='train-disjoint object instances', episodes=10080,
                   validation_episodes=2520, test_episodes=7560,
                   protocol=dict(stop_threshold=0.7, cost_weight=0.05, max_views=4),
                   utility_cost_weight=0.02, methods=methods, oracle_privileged_future_views=True,
                   condition_aggregated=aggregated, paired_shift_drops=paired,
                   limitations=['Test bank was previously evaluated; this is a repeated benchmark.'])
    summary.update(overrides)
    return summary


def _write(tmp_path, summary):
    path = tmp_path / 'summary.json'
    path.write_text(json.dumps(summary), encoding='utf-8')
    return path


def test_load_rejects_incomplete_or_foreign_summaries(tmp_path):
    with pytest.raises(ValueError, match='not COMPLETE'):
        load_summary(_write(tmp_path, _summary(state='RUNNING')))
    partial = _summary()
    del partial['paired_shift_drops']
    with pytest.raises(ValueError, match='missing keys'):
        load_summary(_write(tmp_path, partial))
    missing = _summary()
    missing['condition_aggregated'] = [r for r in missing['condition_aggregated'] if r['method'] != 'oracle']
    with pytest.raises(ValueError, match='lacks Phase 1 methods'):
        load_summary(_write(tmp_path, missing))


def test_phase1_rows_exclude_ppo_and_keep_fixed_order():
    rows = phase1_rows(_summary())
    assert [r['method'] for r in rows[::len(CONDITION_ORDER)]] == list(PHASE1_METHODS)
    assert all(r['method'] != 'ppo' for r in rows)
    extended = _summary()
    extended['condition_aggregated'] += [_aggregated('coverage', s, c, 0.25) | dict(method='fixed_sequence')
                                         for s, c in CONDITION_ORDER]
    extended['methods'].append(['fixed_sequence', 0])
    ordered = [r['method'] for r in phase1_rows(extended)[::len(CONDITION_ORDER)]]
    assert ordered == list(ALL_METHODS)
    assert 'Fixed sequence' in markdown_tables(extended | dict(paired_shift_drops=extended['paired_shift_drops'] + [
        dict(method='fixed_sequence', policy_seed=0, condition=c, paired_groups=120, accuracy_drop=0.1,
             change_in_mean_views=0.5) for c in SHIFT_CONDITIONS]))
    assert [(r['split'], r['condition']) for r in rows[:len(CONDITION_ORDER)]] == list(CONDITION_ORDER)
    broken = _summary()
    broken['condition_aggregated'] = [r for r in broken['condition_aggregated']
                                      if (r['method'], r['condition']) != ('bc_full', 'low_light')]
    with pytest.raises(ValueError, match='missing aggregated row'):
        phase1_rows(broken)


def test_paired_rows_average_seeds_with_sample_sd():
    rows = {(r['method'], r['condition']): r for r in paired_rows(_summary())}
    full = rows['bc_full', 'low_light']
    assert full['seeds'] == 3 and full['paired_groups'] == 120
    assert full['accuracy_drop_mean'] == pytest.approx((0.11 + 0.13 + 0.17) / 3)
    assert full['accuracy_drop_std'] == pytest.approx(0.030550504633038935)
    single = rows['oracle', 'partial_occlusion']
    assert single['seeds'] == 1 and single['accuracy_drop_std'] == 0.0
    assert ('ppo', 'low_light') not in rows
    mismatch = _summary()
    multi_seed = next(r for r in mismatch['paired_shift_drops'] if r['method'] == 'bc_full')
    multi_seed['paired_groups'] = 119
    with pytest.raises(ValueError, match='paired group count differs'):
        paired_rows(mismatch)


def test_format_cell_shows_spread_only_for_multiple_seeds():
    assert format_cell(0.91388, 0.00481, 'pct', 3) == '91.39 ± 0.48'
    assert format_cell(0.91667, 0.0, 'pct', 1) == '91.67'
    assert format_cell(1.2527, 0.0591, 'num3', 3) == '1.253 ± 0.059'
    assert format_cell(0.05537, 0.01743, 'num4', 3) == '0.0554 ± 0.0174'
    assert format_cell(None, None, 'pct', 3) == 'n/a'
    with pytest.raises(ValueError):
        format_cell(1.0, 0.0, 'money', 1)


def test_markdown_tables_cover_every_condition_and_method():
    text = markdown_tables(_summary())
    assert text.count('### ') == len(CONDITION_ORDER) + 1
    assert text.count('| Full BC |') == len(CONDITION_ORDER) + len(SHIFT_CONDITIONS)
    assert 'ppo' not in text.lower()
    assert '50.00 ± 1.00' in text and '| FRONT only (one view) | 1 | 50.00 |' in text


def test_write_phase1_evidence_records_source_hash(tmp_path):
    source = _write(tmp_path, _summary())
    paths = write_phase1_evidence(source, tmp_path / 'out')
    assert {p.name for p in paths.values()} == {'condition_summary.csv', 'paired_shift_drops.csv',
                                                 'tables.md', 'evidence.json'}
    with paths['condition_summary'].open(encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(PHASE1_METHODS) * len(CONDITION_ORDER)
    assert 'dispersion' not in rows[0] and rows[0]['method'] == 'front_only'
    with paths['paired_shift_drops'].open(encoding='utf-8') as stream:
        assert len(list(csv.DictReader(stream))) == len(PHASE1_METHODS) * len(SHIFT_CONDITIONS)
    record = json.loads(paths['evidence'].read_text(encoding='utf-8'))
    assert record['source_summary_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert record['excluded_methods'] == ['ppo']
    assert record['phase1_episodes'] == dict(validation=120 * 18, test=360 * 18)
    assert record['limitations'] == _summary()['limitations']
    assert evidence(_summary(), source)['recipe_sha256'] == 'abc'
