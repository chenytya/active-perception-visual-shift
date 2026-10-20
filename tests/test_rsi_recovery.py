"""Recovery preserves failed evidence and reuses only verified completed rounds."""
import json

import pytest

from test_rsi_loop import setup_loop


def failed_first_round(setup_loop):
    module, source, output, calls, scores = setup_loop
    state = module.run_next_round(source, output)
    state.update(stage='FAILED', stop_reason='execution_or_integrity_failure',
                 error={'message': 'Unknown artifacts in frozen loop output'})
    module._write(output / 'loop_state.json', state)
    (output / 'verification').mkdir()
    (output / 'verification' / 'report.json').write_text('{}')
    (output / 'automation_state.json').write_text('{}')
    return module, source, output, calls


def test_recovery_preserves_original_and_continues_without_refitting_round_one(setup_loop):
    from policy.rsi_recovery import recover_loop
    module, source, old, calls = failed_first_round(setup_loop)
    before = {p.relative_to(old).as_posix(): (p.stat().st_mtime_ns, module._file_sha(p))
              for p in old.rglob('*') if p.is_file()}
    new = old.with_name('recovered')
    state = recover_loop(old, new)
    assert state['stage'] == 'READY' and state['completed_rounds'] == [1]
    assert len(calls) == 3
    after = {p.relative_to(old).as_posix(): (p.stat().st_mtime_ns, module._file_sha(p))
             for p in old.rglob('*') if p.is_file()}
    assert before == after
    assert not (new / 'verification').exists()
    assert not (new / 'automation_state.json').exists()
    assert (new / 'automation.json').is_file()
    result = module.run_next_round(source, new)
    assert result['completed_rounds'] == [1, 2] and len(calls) == 4
    assert result['stage'] != 'FAILED'


@pytest.mark.parametrize('changed', ['artifact', 'input', 'runtime', 'source', 'reason'])
def test_recovery_rejects_invalid_or_unrelated_failure_before_copy(setup_loop, monkeypatch, changed):
    from policy.rsi_recovery import recover_loop
    module, source, old, calls = failed_first_round(setup_loop)
    if changed == 'artifact':
        (old / 'candidates/baseline/model_11.pt').write_bytes(b'corrupt')
    elif changed == 'input':
        (source / 'experiment/train_demonstrations.npz').write_bytes(b'changed')
    elif changed == 'runtime':
        monkeypatch.setattr(module, '_runtime_versions', lambda: {'torch_version': 'changed'})
    elif changed == 'source':
        monkeypatch.setattr(module, '_source_hashes', lambda: {'frozen_source': 'changed'})
    else:
        state = module._read(old / 'loop_state.json')
        state['error']['message'] = 'training failed'
        module._write(old / 'loop_state.json', state)
    new = old.with_name('recovered')
    with pytest.raises(ValueError):
        recover_loop(old, new)
    assert not new.exists() and len(calls) == 3


def test_recovery_rejects_existing_target_pause_and_overlap(setup_loop):
    from policy.rsi_recovery import recover_loop
    module, source, old, calls = failed_first_round(setup_loop)
    with pytest.raises(ValueError, match='separate'):
        recover_loop(old, old / 'recovered')
    new = old.with_name('recovered')
    new.mkdir()
    (new / 'user.txt').write_text('keep')
    with pytest.raises(FileExistsError):
        recover_loop(old, new)
    assert (new / 'user.txt').read_text() == 'keep'
    (old / 'PAUSE').touch()
    with pytest.raises(ValueError, match='PAUSE'):
        recover_loop(old, old.with_name('another'))


def test_correct_metadata_location_does_not_block_next_round(setup_loop):
    module, source, output, calls, scores = setup_loop
    module.run_next_round(source, output)
    (output / 'automation.json').write_text(json.dumps({'last_notified_round': 1}))
    outside = output.with_name('verification')
    outside.mkdir()
    (outside / 'checks.json').write_text('{}')
    assert module.run_next_round(source, output)['stage'] != 'FAILED'
