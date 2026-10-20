"""Compact Phase 1 evidence extracted from the frozen robustness benchmark summary.

Phase 1 compares FRONT-only, random, the coverage heuristic, the privileged
one-step oracle and the four BC input variants. PPO rows in the same summary
belong to Phase 2 and are excluded here. Nothing in the completed runtime
directory is modified; this module only reads ``summary.json``.
"""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

PHASE1_METHODS = ('front_only', 'random', 'coverage', 'fixed_sequence', 'oracle',
                  'bc_vanilla', 'bc_uncertainty', 'bc_history', 'bc_full')
# The fixed-sequence baseline was registered after the 2026-10-12 run; it is optional.
OPTIONAL_METHODS = ('fixed_sequence',)
METHOD_LABELS = {
    'front_only': 'FRONT only (one view)',
    'random': 'Random',
    'coverage': 'Coverage heuristic',
    'fixed_sequence': 'Fixed sequence (CLOSER, TOP, BACK)',
    'oracle': 'One-step oracle (privileged)',
    'bc_vanilla': 'Vanilla BC',
    'bc_uncertainty': 'BC + uncertainty',
    'bc_history': 'BC + view history',
    'bc_full': 'Full BC',
}
CONDITION_ORDER = (('val', 'iid_normal'), ('test', 'iid_normal'),
                   ('test', 'low_light'), ('test', 'partial_occlusion'))
CONDITION_LABELS = {
    ('val', 'iid_normal'): 'Validation instances, normal light',
    ('test', 'iid_normal'): 'Unseen test instances, normal light',
    ('test', 'low_light'): 'Unseen test instances, low light',
    ('test', 'partial_occlusion'): 'Unseen test instances, partial occlusion',
}
SHIFT_CONDITIONS = ('low_light', 'partial_occlusion')
# (metric key in condition_aggregated, column header, formatting kind)
COLUMNS = (
    ('accuracy', 'Accuracy %', 'pct'),
    ('mean_views', 'Views', 'num3'),
    ('success_at_1', 'S@1 %', 'pct'),
    ('success_at_2', 'S@2 %', 'pct'),
    ('success_at_4', 'S@4 %', 'pct'),
    ('mean_cost_normalized', 'Cost (radii)', 'num3'),
    ('mean_entropy_reduction', 'Entropy drop (nats)', 'num3'),
    ('ece', 'ECE', 'num4'),
    ('unresolved_rate', 'Unresolved %', 'pct'),
    ('expert_agreement', 'Expert agree %', 'pct'),
    ('mean_oracle_regret', 'Oracle regret', 'num4'),
    ('utility', 'Utility', 'num4'),
)
REQUIRED_KEYS = ('state', 'recipe_sha256', 'benchmark', 'episodes', 'validation_episodes',
                 'test_episodes', 'protocol', 'utility_cost_weight', 'methods',
                 'condition_aggregated', 'paired_shift_drops', 'limitations')


def load_summary(path):
    """Read a completed benchmark summary and reject partial or foreign files."""
    path = Path(path)
    summary = json.loads(path.read_text(encoding='utf-8'))
    missing = [key for key in REQUIRED_KEYS if key not in summary]
    if missing:
        raise ValueError(f'summary is missing keys: {missing}')
    if summary['state'] != 'COMPLETE':
        raise ValueError(f"summary state is {summary['state']!r}, not COMPLETE")
    present = {row['method'] for row in summary['condition_aggregated']}
    absent = [m for m in PHASE1_METHODS if m not in present and m not in OPTIONAL_METHODS]
    if absent:
        raise ValueError(f'summary lacks Phase 1 methods: {absent}')
    return summary


def present_methods(summary):
    """Phase 1 methods in fixed order, skipping optional ones absent from this summary."""
    present = {row['method'] for row in summary['condition_aggregated']}
    return tuple(m for m in PHASE1_METHODS if m in present)


def phase1_rows(summary):
    """Phase 1 aggregated rows in fixed method-then-condition order."""
    by_key = {(r['method'], r['split'], r['condition']): r for r in summary['condition_aggregated']}
    rows = []
    for method in present_methods(summary):
        for split, condition in CONDITION_ORDER:
            row = by_key.get((method, split, condition))
            if row is None:
                raise ValueError(f'missing aggregated row: {method}/{split}/{condition}')
            rows.append(row)
    return rows


def paired_rows(summary):
    """Mean and sample SD across policy seeds of paired normal-to-shift changes."""
    grouped = defaultdict(list)
    for row in summary['paired_shift_drops']:
        if row['method'] in PHASE1_METHODS:
            grouped[row['method'], row['condition']].append(row)
    rows = []
    for method in present_methods(summary):
        for condition in SHIFT_CONDITIONS:
            items = grouped.get((method, condition))
            if not items:
                raise ValueError(f'missing paired rows: {method}/{condition}')
            drops = np.asarray([r['accuracy_drop'] for r in items], dtype=np.float64)
            views = np.asarray([r['change_in_mean_views'] for r in items], dtype=np.float64)
            groups = {r['paired_groups'] for r in items}
            if len(groups) != 1:
                raise ValueError(f'paired group count differs across seeds: {method}/{condition}')
            rows.append(dict(method=method, condition=condition, seeds=len(items),
                             paired_groups=groups.pop(),
                             accuracy_drop_mean=float(drops.mean()),
                             accuracy_drop_std=float(drops.std(ddof=1)) if len(items) > 1 else 0.0,
                             change_in_mean_views_mean=float(views.mean()),
                             change_in_mean_views_std=float(views.std(ddof=1)) if len(items) > 1 else 0.0))
    return rows


def format_cell(mean, std, kind, seeds):
    """Percentages or decimals; the sample SD is shown only for multi-seed methods."""
    if mean is None:
        return 'n/a'
    if kind == 'pct':
        text, spread = f'{100 * mean:.2f}', f'{100 * std:.2f}'
    elif kind == 'num3':
        text, spread = f'{mean:.3f}', f'{std:.3f}'
    elif kind == 'num4':
        text, spread = f'{mean:.4f}', f'{std:.4f}'
    else:
        raise ValueError(f'unknown format kind: {kind}')
    return f'{text} ± {spread}' if seeds > 1 else text


def markdown_tables(summary):
    """One table per condition with Phase 1 methods as rows, then paired shift changes."""
    rows = phase1_rows(summary)
    lines = []
    header = '| Method | Seeds | ' + ' | '.join(h for _, h, _ in COLUMNS) + ' |'
    rule = '|' + ' --- |' * (len(COLUMNS) + 2)
    for split, condition in CONDITION_ORDER:
        lines += [f'### {CONDITION_LABELS[split, condition]}', '', header, rule]
        for row in rows:
            if (row['split'], row['condition']) != (split, condition):
                continue
            cells = [format_cell(row[f'{k}_mean'], row[f'{k}_std'], kind, row['seeds'])
                     for k, _, kind in COLUMNS]
            lines.append(f"| {METHOD_LABELS[row['method']]} | {row['seeds']} | " + ' | '.join(cells) + ' |')
        lines.append('')
    lines += ['### Paired normal-to-shift change on the same unseen test scenes', '',
              '| Method | Shift | Seeds | Paired scenes | Accuracy drop (pp) | Change in views |',
              '| --- | --- | --- | --- | --- | --- |']
    for row in paired_rows(summary):
        drop = format_cell(row['accuracy_drop_mean'], row['accuracy_drop_std'], 'pct', row['seeds'])
        views = format_cell(row['change_in_mean_views_mean'], row['change_in_mean_views_std'],
                            'num3', row['seeds'])
        lines.append(f"| {METHOD_LABELS[row['method']]} | {row['condition']} | {row['seeds']} | "
                     f"{row['paired_groups']} | {drop} | {views} |")
    lines.append('')
    return '\n'.join(lines)


def evidence(summary, summary_path):
    """Provenance that ties the compact copies to the frozen runtime summary."""
    summary_path = Path(summary_path)
    phase1 = [list(m) for m in summary['methods'] if m[0] in present_methods(summary)]
    return dict(
        source_summary=str(summary_path),
        source_summary_sha256=hashlib.sha256(summary_path.read_bytes()).hexdigest(),
        recipe_sha256=summary['recipe_sha256'],
        benchmark=summary['benchmark'],
        unseen_definition=summary.get('unseen_definition'),
        protocol=summary['protocol'],
        utility_cost_weight=summary['utility_cost_weight'],
        oracle_privileged_future_views=summary.get('oracle_privileged_future_views'),
        episodes_in_source=dict(total=summary['episodes'], validation=summary['validation_episodes'],
                                test=summary['test_episodes']),
        phase1_methods=phase1,
        phase1_episodes=dict(validation=120 * len(phase1), test=360 * len(phase1)),
        excluded_methods=sorted({m[0] for m in summary['methods']} - set(PHASE1_METHODS)),
        limitations=list(summary['limitations']),
    )


def _write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_phase1_evidence(summary_path, output_dir):
    """Write the compact Phase 1 evidence files; returns the written paths."""
    summary = load_summary(summary_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    condition_rows = [{k: v for k, v in row.items() if k != 'dispersion'} for row in phase1_rows(summary)]
    paths = dict(
        condition_summary=output_dir / 'condition_summary.csv',
        paired_shift_drops=output_dir / 'paired_shift_drops.csv',
        tables=output_dir / 'tables.md',
        evidence=output_dir / 'evidence.json',
    )
    _write_csv(paths['condition_summary'], condition_rows)
    _write_csv(paths['paired_shift_drops'], paired_rows(summary))
    paths['tables'].write_text(markdown_tables(summary), encoding='utf-8')
    paths['evidence'].write_text(json.dumps(evidence(summary, summary_path), indent=2) + '\n',
                                 encoding='utf-8')
    return paths
