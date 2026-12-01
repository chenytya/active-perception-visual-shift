import json
import math
import numpy as np
import pytest
import torch
from PIL import Image


def test_metrics_uniform_logits_include_absent_classes_and_exact_ece():
    from vision.calibration import classification_metrics
    result = classification_metrics(torch.zeros(6, 6), torch.arange(6))
    assert result['accuracy'] == pytest.approx(1 / 6)
    assert result['macro_f1'] == pytest.approx((2 / 7) / 6)
    assert result['nll'] == pytest.approx(math.log(6))
    assert result['ece'] == pytest.approx(0, abs=1e-7)
    assert result['confusion_matrix'] == [[1,0,0,0,0,0]] * 6
    assert result['per_class'][0]['support'] == 1
    assert result['per_class'][0]['predicted_count'] == 6
    assert result['per_class'][1]['precision'] == 0


def test_temperature_fitting_improves_overconfident_validation_nll():
    from vision.calibration import classification_metrics, fit_temperature
    logits = torch.zeros(12,6)
    logits[:,0] = 15
    labels = torch.arange(6).repeat(2)
    temperature = fit_temperature(logits, labels)
    assert math.isfinite(temperature) and temperature > 1
    assert classification_metrics(logits, labels, temperature)['nll'] < classification_metrics(logits, labels)['nll']
    assert fit_temperature(torch.full((2,6), float('nan')), torch.tensor([0,1])) == 1.0


def test_metrics_reject_invalid_inputs():
    from vision.calibration import classification_metrics
    with pytest.raises(ValueError):
        classification_metrics(torch.zeros(2,6), torch.tensor([0,6]))
    with pytest.raises(ValueError):
        classification_metrics(torch.zeros(2,6), torch.tensor([0,1]), 0)


def test_report_retains_provenance_and_writes_plots(tmp_path):
    from vision.reporting import save_validation_report, plot_training_history
    image = tmp_path / 'rgb.png'
    Image.new('RGB', (12,12), 'red').save(image)
    rows = [dict(view_id='FRONT',instance_id='a',image='rgb.png',split='val'),
            dict(view_id='TOP',instance_id='b',image='rgb.png',split='val')]
    result = save_validation_report(tmp_path,torch.zeros(2,6),torch.tensor([0,1]),rows,
                                    ['mug','bottle','can','bowl','camera','laptop'], source_root=tmp_path)
    assert result['per_view']['FRONT']['accuracy'] == 1
    assert result['per_instance']['b']['accuracy'] == 0
    records = [json.loads(line) for line in (tmp_path/'val_predictions.jsonl').read_text().splitlines()]
    assert records[1]['instance_id'] == 'b'
    assert records[1]['predicted_class_index'] == 0
    for name in ['confusion_matrix.png','confidence_reliability.png','wrong_examples.png']:
        assert Image.open(tmp_path/name).width > 0
    plot_training_history(tmp_path, [dict(epoch=1,train_loss=2,val_loss=3,train_accuracy=.2,val_accuracy=.1)])
    assert (tmp_path/'training_curves.png').is_file()


def test_validation_report_rejects_test_rows_before_writing(tmp_path):
    from vision.reporting import save_validation_report
    with pytest.raises(ValueError, match='validation rows'):
        save_validation_report(tmp_path, torch.zeros(1,6), torch.tensor([0]),
                               [dict(split='test', image='held_out.png')],
                               ['mug','bottle','can','bowl','camera','laptop'])
    assert not list(tmp_path.iterdir())


def test_temperature_never_worsens_already_confident_correct_predictions():
    from vision.calibration import classification_metrics, fit_temperature
    logits = torch.eye(6) * 20
    labels = torch.arange(6)
    temperature = fit_temperature(logits, labels)
    assert .01 <= temperature <= 100
    assert classification_metrics(logits, labels, temperature)['nll'] <= classification_metrics(logits, labels)['nll']
