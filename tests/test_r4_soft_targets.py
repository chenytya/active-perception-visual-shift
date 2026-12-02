"""Soft Teacher targets: near ties, invalid actions, numerical safety and fitting."""
import numpy as np
import pytest
import torch

from policy.train_bc import soft_action_targets, soft_action_loss, train_bc
from test_bc_training import decisions


def test_near_equal_actions_receive_weight_and_illegal_actions_receive_none():
    scores=torch.tensor([[1.,.99,-float("inf"),100.]])
    legal=torch.tensor([[True,True,False,False]])
    targets=soft_action_targets(scores,legal,.1)
    torch.testing.assert_close(targets.sum(1),torch.ones(1))
    assert .47 < targets[0,1] < .5
    assert targets[0,2]==0 and targets[0,3]==0
    logits=torch.tensor([[.5,.4,-float("inf"),-float("inf")]],requires_grad=True)
    loss=soft_action_loss(logits,targets,legal)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_small_temperature_approaches_hard_target():
    scores=torch.tensor([[0.,1.]])
    q=soft_action_targets(scores,torch.ones_like(scores,dtype=torch.bool),.001)
    assert q[0,1] > .99999
    with pytest.raises(ValueError,match="positive"):
        soft_action_targets(scores,torch.ones_like(scores,dtype=torch.bool),0)


def test_soft_fit_still_selects_with_hard_validation_ce(tmp_path):
    data=decisions(32)
    result=train_bc(data,data,tmp_path,variant="full",seed=11,
        config=dict(epochs=3,patience=3,cpu_threads=1,soft_target_temperature=.1),identity={"test":"soft"})
    checkpoint=torch.load(tmp_path/"best.pt",weights_only=True)
    # Validation metrics remain hard-label CE for a matched selection criterion.
    from policy.train_bc import _model,_tensors,_epoch
    model=_model("full",checkpoint["hidden_dim"])
    model.load_state_dict(checkpoint["model_state"])
    tensors=_tensors(data,checkpoint["embedding_mean"],checkpoint["embedding_std"])
    expected=_epoch(model,tensors,256,scores=data["action_scores"])
    assert result["val_loss"]==pytest.approx(expected["loss"])
