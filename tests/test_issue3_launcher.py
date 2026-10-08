"""The delivery command must reject drift and corruption before new evaluation."""
import json

import pytest

from scripts.run_issue3_oof import (claim_output, require_acceptance,
                                  validate_matched_baseline, verify_delivery)
from policy.pipeline import (CODE_FILES, DEFAULTS, ROOT, VARIANTS,
                             file_sha, json_sha, write_json)


@pytest.fixture
def baseline(tmp_path):
    root = tmp_path/'baseline'
    root.mkdir()
    recipe = dict(config=DEFAULTS, variants=list(VARIANTS), fusion='arithmetic_mean',
                  previews=True, bank_fingerprint='fixture',
                  code_sha256={name: file_sha(ROOT/name) for name in CODE_FILES})
    write_json(root/'pipeline_recipe.json', recipe)
    write_json(root/'complete.json', dict(artifacts_sha256={
        'pipeline_recipe.json': file_sha(root/'pipeline_recipe.json')}))
    return root


def test_preflight_rejects_changed_protocol_and_code_before_output(baseline):
    validate_matched_baseline(baseline, {})
    with pytest.raises(ValueError, match='differs'):
        validate_matched_baseline(baseline, {'cost_weight': .1})
    recipe = json.loads((baseline/'pipeline_recipe.json').read_text())
    recipe['code_sha256']['policy/offline.py'] = 'different'
    write_json(baseline/'pipeline_recipe.json', recipe)
    with pytest.raises(ValueError, match='differs'):
        validate_matched_baseline(baseline, {})


def test_preflight_validates_baseline_evidence(baseline):
    receipt = json.loads((baseline/'complete.json').read_text())
    receipt['artifacts_sha256']['missing.pt'] = 'invalid'
    write_json(baseline/'complete.json', receipt)
    with pytest.raises(ValueError, match='checksum'):
        validate_matched_baseline(baseline, {})


def test_claim_rejects_unowned_nonempty_directory(tmp_path):
    (tmp_path/'unrelated.txt').write_text('preserve')
    with pytest.raises(ValueError, match='without'):
        claim_output(tmp_path, {'version': 1})
    assert not (tmp_path/'issue3_recipe.json').exists()
    assert (tmp_path/'unrelated.txt').read_text() == 'preserve'


def test_claim_permits_launcher_log_but_rejects_changed_recipe(tmp_path):
    (tmp_path/'console.log').write_text('log')
    claim_output(tmp_path, {'version': 1})
    original = (tmp_path/'issue3_recipe.json').read_bytes()
    claim_output(tmp_path, {'version': 1})
    with pytest.raises(ValueError, match='changed'):
        claim_output(tmp_path, {'version': 2})
    assert (tmp_path/'issue3_recipe.json').read_bytes() == original


@pytest.mark.parametrize('acceptance', [{}, {'all_machine_checks_passed': True, 'checks': {}},
    {'all_machine_checks_passed': True, 'checks': {'fairness': {'passed': False}}}])
def test_incomplete_acceptance_cannot_complete_delivery(acceptance):
    with pytest.raises(ValueError, match='acceptance failed'):
        require_acceptance({'acceptance': acceptance})


def test_completed_review_reuse_fails_closed_on_corruption(tmp_path):
    recipe = {'version': 1}
    assert verify_delivery(tmp_path, recipe) is False
    review = {'acceptance': {'all_machine_checks_passed': True,
                            'checks': {'fairness': {'passed': True}}}}
    (tmp_path/'review').mkdir()
    write_json(tmp_path/'review'/'acceptance.json', review['acceptance'])
    write_json(tmp_path/'delivery.json', {'review': review})
    with pytest.raises(ValueError, match='without'):
        verify_delivery(tmp_path, recipe)
    files = ['delivery.json', 'review/acceptance.json']
    write_json(tmp_path/'delivery_complete.json', dict(recipe_sha256=json_sha(recipe),
               artifacts_sha256={name: file_sha(tmp_path/name) for name in files}))
    assert verify_delivery(tmp_path, recipe) is True
    (tmp_path/'review'/'acceptance.json').write_text('corruption')
    with pytest.raises(ValueError, match='checksum'):
        verify_delivery(tmp_path, recipe)


def test_completed_review_inventory_cannot_silently_lose_file(tmp_path):
    write_json(tmp_path/'delivery_complete.json', dict(recipe_sha256=json_sha({}),
               artifacts_sha256={'delivery.json': 'hash', 'review/missing.json': 'hash'}))
    with pytest.raises(ValueError, match='inventory'):
        verify_delivery(tmp_path, {})
