"""Training lifecycle checks use real optimizers, tensors and checkpoints."""
import importlib

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def trainer():
    assert importlib.util.find_spec('vision.train') is not None, 'Training implementation missing'
    return importlib.import_module('vision.train')


def test_training_updates_parameters_and_eval_preserves_them():
    module = trainer()
    torch.manual_seed(4)
    model = nn.Sequential(nn.Flatten(), nn.Linear(12, 6))
    data = TensorDataset(torch.ones(12, 3, 2, 2), torch.zeros(12, dtype=torch.long), torch.arange(12))
    loader = DataLoader(data, batch_size=4)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
    initial = module.run_epoch(model, loader, torch.device('cpu'))['loss']
    module.run_epoch(model, loader, torch.device('cpu'), optimizer=optimizer)
    params = {k:v.clone() for k,v in model.state_dict().items()}
    result = module.run_epoch(model, loader, torch.device('cpu'), return_predictions=True)
    assert result['loss'] < initial
    assert result['accuracy'] == 1.0
    assert result['logits'].shape == (12, 6)
    assert result['indices'].tolist() == list(range(12))
    assert all(torch.equal(params[k], v) for k,v in model.state_dict().items())


def test_rng_checkpoint_roundtrip_is_weights_only_safe(tmp_path):
    module = trainer()
    module.seed_everything(42)
    state = module.capture_rng_state()
    expected = torch.rand(5)
    target = tmp_path / 'last.pt'
    module.atomic_torch_save({'rng_state':state}, target)
    module.restore_rng_state(torch.load(target, weights_only=True)['rng_state'])
    assert torch.equal(torch.rand(5), expected)


def test_recipe_rejects_changed_dataset_and_configuration(tmp_path):
    module = trainer()
    first = {'dataset':'abc', 'config':{'seed':42}}
    module.ensure_recipe(tmp_path, first, resume=False)
    module.ensure_recipe(tmp_path, first, resume=True)
    with pytest.raises(ValueError, match='recipe'):
        module.ensure_recipe(tmp_path, {'dataset':'def','config':{'seed':42}}, resume=True)
    with pytest.raises(ValueError, match='recipe'):
        module.ensure_recipe(tmp_path, {'dataset':'abc','config':{'seed':43}}, resume=True)
    with pytest.raises(FileExistsError):
        module.ensure_recipe(tmp_path, first, resume=False)


def test_optimizer_stage_has_head_and_backbone_rates():
    module = trainer()
    from vision.model import ResNet18Classifier
    model = ResNet18Classifier(pretrained=False)
    cfg = module.DEFAULT_CONFIG.copy()
    optimizer = module.make_optimizer(model, 'finetune', cfg)
    assert sorted(group['lr'] for group in optimizer.param_groups) == [1e-5, 1e-4]
    assert all(p.requires_grad for g in optimizer.param_groups for p in g['params'])
    assert not model.backbone.layer1[0].conv1.weight.requires_grad
    assert model.backbone.layer4[0].conv1.weight.requires_grad


def test_real_training_resume_matches_uninterrupted_weights(tmp_path):
    # A missing optimizer/RNG/stage restore would change the second epoch.
    from test_vision_dataset import source_fixture
    from vision.dataset import prepare_dataset
    module = trainer()
    source_fixture(tmp_path / 'source')
    prepare_dataset(tmp_path / 'source', tmp_path / 'prepared', image_size=32)
    cfg = dict(pretrained=False, head_epochs=1, finetune_epochs=2,
               batch_size=1, amp=False, cpu_threads=1)
    paused = module.run_training(tmp_path / 'prepared', tmp_path / 'resumed', cfg,
                                 device='cpu', stop_after_epoch=2)
    assert paused['state'] == 'PAUSED_AT_EPOCH_BOUNDARY'
    result = module.run_training(tmp_path / 'prepared', tmp_path / 'resumed', cfg,
                                 device='cpu', resume=True)
    whole = module.run_training(tmp_path / 'prepared', tmp_path / 'whole', cfg, device='cpu')
    assert result['state'] == whole['state'] == 'COMPLETE'
    assert result['completed_epochs'] == 3
    assert result['test_images_evaluated'] == 0
    a = torch.load(tmp_path / 'resumed' / 'last.pt', weights_only=True)
    b = torch.load(tmp_path / 'whole' / 'last.pt', weights_only=True)
    assert all(torch.equal(value, b['model_state'][key]) for key,value in a['model_state'].items())
    # COMPLETE must cover the actual report files, not only model weights.
    report = tmp_path / 'resumed' / 'reports' / 'validation_metrics.json'
    report.unlink()
    module.run_training(tmp_path / 'prepared', tmp_path / 'resumed', cfg, device='cpu', resume=True)
    assert report.is_file()
    original_best = module.file_sha(tmp_path / 'resumed' / 'best.pt')
    (tmp_path / 'resumed' / 'last.pt').unlink()
    with pytest.raises(FileNotFoundError, match='last.pt'):
        module.run_training(tmp_path / 'prepared', tmp_path / 'resumed', cfg, device='cpu', resume=True)
    assert module.file_sha(tmp_path / 'resumed' / 'best.pt') == original_best
