"""Archive/output isolation for the diagnosis launcher."""
from pathlib import Path

import pytest

from policy.pipeline import file_sha, write_json
from scripts.run_issue3_diagnostics import validate_output_location, verify_receipt


def test_diagnosis_cannot_write_into_or_above_archived_inputs(tmp_path):
    source = tmp_path/'archive'
    for target in (source, source/'new', tmp_path):
        with pytest.raises(ValueError, match='separate'):
            validate_output_location(target, [source])
    validate_output_location(tmp_path/'new_diagnosis', [source])


def test_archive_corruption_is_rejected_without_repair(tmp_path):
    artifact = tmp_path/'model.bin'
    artifact.write_bytes(b'original')
    write_json(tmp_path/'complete.json', {'artifacts_sha256': {'model.bin': file_sha(artifact)}})
    verify_receipt(tmp_path, 'complete.json')
    artifact.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='changed'):
        verify_receipt(tmp_path, 'complete.json')
    assert artifact.read_bytes() == b'corrupt'


def test_receipt_cannot_point_outside_its_archive(tmp_path):
    outside = tmp_path/'outside.bin'
    outside.write_bytes(b'not part of archive')
    root = tmp_path/'archive'
    root.mkdir()
    write_json(root/'complete.json', {'artifacts_sha256': {'../outside.bin': file_sha(outside)}})
    with pytest.raises(ValueError, match='changed'):
        verify_receipt(root, 'complete.json')


def test_empty_receipt_does_not_count_as_verified(tmp_path):
    write_json(tmp_path/'complete.json', {'artifacts_sha256': {}})
    with pytest.raises(ValueError, match='Missing'):
        verify_receipt(tmp_path, 'complete.json')
