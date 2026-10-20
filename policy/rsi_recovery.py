"""Copy verified completed rounds to a new loop without changing failed evidence."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import shutil

from policy import rsi_loop as loop


def _snapshot(root):
    return {p.relative_to(root).as_posix(): dict(sha256=loop._file_sha(p), mtime_ns=p.stat().st_mtime_ns)
            # Windows denies reading a locked byte through a different handle.
            for p in root.rglob('*') if p.is_file() and p.name != 'loop.lock'}


def _replay(root, recipe, completed):
    source = Path(recipe['source_root'])
    groups = loop._groups(source)
    threshold = loop._read(source / 'experiment/protocol.json')['stop_threshold']
    summaries = {}

    def obtain(name, config, *, allow_run=False):
        # Recovery never calls a training worker, including for incomplete artifacts.
        summaries[name] = loop._load_candidate(root / 'candidates' / name, config, recipe, groups, threshold)
        return summaries[name]

    obtain('baseline', loop.BASE_CONFIG)
    incumbent = loop._reference('baseline', loop.BASE_CONFIG.copy(), root)
    no_improvement, ledgers = 0, []
    for number in completed:
        ledger, chosen = loop.evaluate_round(number, incumbent, obtain, summaries, root, allow_run=False)
        no_improvement = 0 if chosen['candidate_id'] != incumbent['candidate_id'] else no_improvement + 1
        incumbent = chosen
        ledgers.append(ledger)
    return incumbent, no_improvement, ledgers, summaries


def recover_loop(failed_dir, output_dir):
    """Recover the known metadata placement failure after user-authorized repair.

    Original receipts/state remain untouched. Model bytes, configurations and
    recognition results remain identical in the copied candidates; only their
    absolute output references and the derived summary checksum change.
    """
    old, new = Path(failed_dir).resolve(), Path(output_dir).resolve()
    if old == new or old.is_relative_to(new) or new.is_relative_to(old):
        raise ValueError('Recovery requires separate, non-overlapping directories')
    if new.exists():
        raise FileExistsError('Recovery target already exists; preserve it and choose a new directory')
    if not (old / 'loop_recipe.json').is_file():
        raise ValueError('Missing original loop recipe')
    if (old / 'PAUSE').exists():
        raise ValueError('Original loop has a user PAUSE marker')
    lock = loop.LoopLock(old)
    if not lock.acquire():
        raise ValueError('Original loop is still owned by a running process')
    try:
        state, recipe = loop._read(old / 'loop_state.json'), loop._read(old / 'loop_recipe.json')
        if (state.get('stage') != 'FAILED' or state.get('error', {}).get('message') !=
                'Unknown artifacts in frozen loop output'):
            raise ValueError('Recovery is limited to the diagnosed metadata placement failure')
        completed = state.get('completed_rounds')
        if completed not in ([1], [1, 2]):
            raise ValueError('Recovery requires verified completed rounds before the failure')
        source = Path(recipe['source_root']).resolve()
        if source == new or source.is_relative_to(new) or new.is_relative_to(source):
            raise ValueError('Recovery output must be separate from the original input')
        if (recipe.get('output_root') != str(old) or recipe.get('rules') != loop.RULES or
                recipe.get('code_sha256') != loop._source_hashes() or
                recipe.get('runtime') != loop._runtime_versions() or
                recipe.get('input_sha256') != loop._input_hashes(source)):
            raise ValueError('Original frozen code, inputs, rules or runtime changed')
        if any(not p.resolve().is_relative_to(old) for p in old.rglob('*')):
            raise ValueError('Original output contains an escaping path')
        incumbent, stalls, ledgers, summaries = _replay(old, recipe, completed)
        if incumbent != state.get('incumbent') or stalls != state.get('no_improvement_rounds'):
            raise ValueError('Original state disagrees with verified completed rounds')
        for ledger in ledgers:
            if ledger != loop._read(old / 'rounds' / f"round_{ledger['round']}.json"):
                raise ValueError('Original round decisions disagree with verified evidence')
        if stalls >= 2:
            raise ValueError('Recovery cannot extend a finished experiment')
        before = _snapshot(old)
        new.mkdir(parents=True)
        copied = {}
        for name, original_summary in summaries.items():
            original, target = old / 'candidates' / name, new / 'candidates' / name
            shutil.copytree(original, target, copy_function=shutil.copy2)
            summary = loop._read(target / 'summary.json')
            for field in ('checkpoint_paths', 'episode_paths'):
                summary[field] = {seed: str(target / Path(path).resolve().relative_to(original))
                                  for seed, path in summary[field].items()}
            loop._write(target / 'summary.json', summary)
            receipt = loop._read(target / 'complete.json')
            receipt['artifacts_sha256']['summary.json'] = loop._file_sha(target / 'summary.json')
            loop._write(target / 'complete.json', receipt)
            for seed in loop.SEEDS:
                old_checkpoint = Path(original_summary['checkpoint_paths'][str(seed)])
                if loop._file_sha(old_checkpoint) != loop._file_sha(Path(summary['checkpoint_paths'][str(seed)])):
                    raise ValueError('Copied checkpoint differs from the original model')
            copied[name] = dict(original_receipt_sha256=loop._file_sha(original / 'complete.json'),
                                copied_receipt_sha256=loop._file_sha(target / 'complete.json'),
                                changed_artifact='summary.json absolute output references only')
        new_recipe = recipe | dict(output_root=str(new))
        loop._write(new / 'loop_recipe.json', new_recipe)
        next_incumbent, next_stalls, next_ledgers, _ = _replay(new, new_recipe, completed)
        for ledger in next_ledgers:
            loop._write(new / 'rounds' / f"round_{ledger['round']}.json", ledger)
        ready = dict(schema_version=1, stage='READY', next_round=len(completed) + 1,
                     completed_rounds=completed, incumbent=next_incumbent,
                     no_improvement_rounds=next_stalls, stop_reason=None, experimental_only=True)
        loop._write(new / 'loop_state.json', ready)
        if _snapshot(old) != before:
            raise ValueError('Original failed evidence changed during recovery')
        loop._write(new / 'automation.json', dict(last_notified_round=max(completed),
            last_notified_incumbent=next_incumbent['candidate_id'], completion_notified=False,
            recovery=dict(source_root=str(old), created_at=datetime.now(timezone.utc).isoformat(),
                          original_files=before, candidates=copied, trained_models=0,
                          recovery_code_sha256=loop._file_sha(Path(__file__)))))
        loop._report(new, ready)
        return ready
    finally:
        lock.release()
