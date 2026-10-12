"""Tiny actual task updates, boundaries, durable reuse and pre-test selection."""
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from policy.actions import ACTION_NAMES
from policy.ppo import ActorCritic
from policy.offline import EpisodeProtocol
from policy.task_views import TASKS, TaskActorCritic, load_feature_labels, FEATURE_TARGETS, VIEW_IDS
from policy import train_task_views as trainer
from test_ppo_training import bank, bc_checkpoint

CFG=dict(updates=2,episodes_per_update=12,ppo_epochs=1,minibatch_size=16,cpu_threads=1,eval_interval=1,target_kl=.5)


def checkpoint(path):
    torch.manual_seed(7)
    model=ActorCritic()
    with torch.no_grad():
        model.actor[2].weight.zero_();model.actor[2].bias.zero_()
    torch.save(dict(architecture="bc_initialized_actor_critic",hidden_dim=128,
                    action_names=list(ACTION_NAMES),identity={},model_state_dict=model.state_dict()),path)
    return path


def labels_file(path,banks):
    records=[dict(group_id=g["group_id"],split=g["split"],class_name=g["class_name"],condition=g["condition"],
                  instance_id=g["instance_id"],start_index=0,target=FEATURE_TARGETS[g["class_name"]],
                  images=[dict(view_id=v,path=str(Path(g["source_root"])/i),sha256="a"*64) for v,i in zip(VIEW_IDS,g["images"])],
                  visible=[0]*6,source_image_sha256=["a"*64]*6) for b in banks for g in b.groups]
    path.write_text(json.dumps(dict(schema_version=1,view_ids=list(VIEW_IDS),targets=FEATURE_TARGETS,bank_fingerprint="toy",records=records)))
    return load_feature_labels(path,expected_groups=None)


def arguments(tmp_path,conditioned=True):
    train,val=bank("train",4),bank("val",2)
    path=tmp_path/"labels.json";labels=labels_file(path,[train,val])
    return (train,val,checkpoint(tmp_path/"ppo.pt"),tmp_path/"run"),dict(seed=11,protocol=EpisodeProtocol(.7),
        config=CFG,identity={"source":"toy"},labels=labels,label_path=path,conditioned=conditioned)


def test_actual_updates_same_capacity_observed_inputs_and_complete_reuse(tmp_path,monkeypatch):
    args,kwargs=arguments(tmp_path)
    result=trainer.train_task_views(*args,**kwargs)
    assert result["state"]=="COMPLETE" and result["updates_completed"]==2
    last=torch.load(args[3]/"last.pt",weights_only=True)
    assert last["model_state_dict"]["actor.0.weight"].shape==(128,527)
    assert len(last["rollout_records"])==24
    assert len(last["validation_records"])==12
    assert {r["task"] for r in last["rollout_records"]}==set(TASKS)
    assert all(r["split"]=="train" for r in last["rollout_records"])
    assert all(not r["feature_success"] for r in last["rollout_records"])
    assert any(r["optimizer_steps"]>0 for r in last["history"][1:])
    monkeypatch.setattr(trainer,"collect_rollouts",lambda *a,**k:pytest.fail("completed run was retrained"))
    assert trainer.train_task_views(*args,**kwargs)==result
    (args[3]/"best.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="checksum"):
        trainer.train_task_views(*args,**kwargs)


def test_uniform_tasks_zero_action_and_no_reward_or_gt_inputs(tmp_path):
    source=checkpoint(tmp_path/"ppo.pt")
    model=TaskActorCritic.from_ppo(source,False)
    train=bank("train",4,confident=True)
    labels={g["group_id"]:(False,)*6 for g in train.groups}
    cfg=trainer.validate_config(CFG|dict(episodes_per_update=120))
    rollout=trainer.collect_rollouts(model,train,EpisodeProtocol(.7),cfg,np.random.default_rng(11),labels)
    assert 35<rollout["zero_action_episodes"]<85
    assert len(rollout["inputs"])==6 and rollout["inputs"][-1].dtype==torch.bool
    assert rollout["inputs"][4].shape[1]==2 and not torch.count_nonzero(rollout["inputs"][4])
    assert all(r["task"]=="IDENTIFY" or r["num_views"]>=1 for r in rollout["records"])
    with pytest.raises(ValueError,match="training split"):
        trainer.collect_rollouts(model,bank("test",1),EpisodeProtocol(.7),cfg,np.random.default_rng(11),labels)


def test_init_eligible_and_task_utility_selection(tmp_path,monkeypatch):
    args,kwargs=arguments(tmp_path)
    original=trainer._evaluate
    def fixed(*a,**k):
        measured,records=original(*a,**k);measured["utility"]=.5
        return measured,records
    monkeypatch.setattr(trainer,"_evaluate",fixed)
    result=trainer.train_task_views(*args,**kwargs)
    assert result["best_update"]==0
    assert (args[3]/"initial.pt").read_bytes()==(args[3]/"best.pt").read_bytes()


def test_interrupted_resume_exact_and_label_identity(tmp_path,monkeypatch):
    args,kwargs=arguments(tmp_path)
    original=trainer.collect_rollouts;calls=0
    def interrupt(*a,**k):
        nonlocal calls
        calls+=1
        if calls==2: raise RuntimeError("simulated interruption")
        return original(*a,**k)
    monkeypatch.setattr(trainer,"collect_rollouts",interrupt)
    with pytest.raises(RuntimeError,match="interruption"):trainer.train_task_views(*args,**kwargs)
    monkeypatch.setattr(trainer,"collect_rollouts",original)
    resumed=trainer.train_task_views(*args,**kwargs)
    fresh_args=(*args[:3],tmp_path/"fresh")
    fresh=trainer.train_task_views(*fresh_args,**kwargs)
    assert resumed["best_checkpoint_sha256"]==fresh["best_checkpoint_sha256"]
    for name in ("metrics.csv","train_rollouts.jsonl","validation_episodes.jsonl"):
        assert (args[3]/name).read_bytes()==(fresh_args[3]/name).read_bytes()
    kwargs["label_path"].write_text(kwargs["label_path"].read_text()+" ")
    with pytest.raises(ValueError,match="recipe mismatch"):trainer.train_task_views(*args,**kwargs)


def test_recipe_rejects_rewards_changed_and_test_selection(tmp_path):
    args,kwargs=arguments(tmp_path)
    kwargs["labels"][args[0].groups[0]["group_id"]]=(True,)*6
    with pytest.raises(ValueError,match="Reward labels"):trainer.train_task_views(*args,**kwargs)
    args,kwargs=arguments(tmp_path)
    with pytest.raises(ValueError,match="single val split"):
        trainer.train_task_views(args[0],bank("test",2),*args[2:],**kwargs)


def test_parent_freezes_six_before_any_test_and_reuses_complete(tmp_path,monkeypatch):
    from scripts import run_task_view_pilot as pipeline
    from policy.feature_bank import FeatureBank, ARRAY_SHAPES
    from policy import feature_bank, task_views
    from scripts import run_ppo_pipeline
    from policy.pipeline import file_sha,json_sha
    train,val,test=bank("train",2),bank("val",2),bank("test",2)
    combined=FeatureBank(train.groups+val.groups+test.groups,
                        **{n:np.concatenate([getattr(b,n) for b in (train,val,test)]) for n in ARRAY_SHAPES},manifest={"fingerprint":"toy"})
    v2,ppo,bc,out=[tmp_path/n for n in ("v2","ppo","bc","output")]
    (v2/"oof_bank").mkdir(parents=True);(v2/"oof_bank/feature_bank_manifest.json").write_text("{}")
    (v2/"experiment").mkdir();(v2/"experiment/protocol.json").write_text(json.dumps(dict(stop_threshold=0.7000000000000001,cost_weight=.05,max_views=4)))
    selected={}
    for seed in pipeline.SEEDS:
        pp=ppo/f"models/seed_{seed}/best.pt";pp.parent.mkdir(parents=True);checkpoint(pp)
        selected[str(seed)]=dict(path=str(pp.resolve()),sha256=file_sha(pp))
        bp=bc/f"seeds/seed_{seed}/model/best.pt";bp.parent.mkdir(parents=True);bc_checkpoint(bp)
    bc_recipe=dict(source_root=str(v2.resolve()),bank_fingerprint="toy",protocol=dict(stop_threshold=0.7000000000000001,cost_weight=.05,max_views=4),
                   seeds=list(pipeline.SEEDS),config=dict(objective="entropy",cost_weight=0.,sampling="archive",min_stop_views=1),
                   source_sha256={n:file_sha(v2/n) for n in ("oof_bank/feature_bank_manifest.json","experiment/protocol.json")})
    (bc/"run_recipe.json").write_text(json.dumps(bc_recipe))
    (bc/"complete.json").write_text(json.dumps(dict(recipe_sha256=json_sha(bc_recipe),artifacts_sha256={str(p.relative_to(bc)):file_sha(p) for p in bc.rglob("*") if p.is_file()})))
    (ppo/"selection.json").write_text(json.dumps(dict(selection_split="val",checkpoints=selected)))
    source_paths=[v2/"oof_bank/feature_bank_manifest.json",v2/"experiment/protocol.json",bc/"complete.json",*[bc/f"seeds/seed_{seed}/model/best.pt" for seed in pipeline.SEEDS]]
    ppo_recipe=dict(bank_fingerprint="toy",protocol=bc_recipe["protocol"],seeds=list(pipeline.SEEDS),source_hashes={str(p.resolve()):file_sha(p) for p in source_paths})
    (ppo/"pipeline_recipe.json").write_text(json.dumps(ppo_recipe))
    (ppo/"complete.json").write_text(json.dumps(dict(recipe_sha256=json_sha(ppo_recipe),artifacts_sha256={str(p.relative_to(ppo)):file_sha(p) for p in ppo.rglob("*") if p.is_file()})))
    lp=tmp_path/"labels.json";labels_file(lp,[train,val,test])
    monkeypatch.setattr(feature_bank,"load_feature_bank",lambda *a:combined)
    monkeypatch.setattr(pipeline,"pilot_bank",lambda b:b)
    original_labels=task_views.load_feature_labels
    monkeypatch.setattr(task_views,"load_feature_labels",lambda p,*a,**k:original_labels(p,expected_groups=None))
    original_evaluate=pipeline.evaluate
    def guarded(bank,*a):
        if bank.groups[0]["split"]=="test":
            frozen=json.loads((out/"selection_receipt.json").read_text())
            assert len(frozen["checkpoints"])==6 and not frozen["test_used_for_selection"]
        return original_evaluate(bank,*a)
    monkeypatch.setattr(pipeline,"evaluate",guarded)
    result=pipeline.run_pipeline(v2,ppo,bc,lp,out,CFG|dict(updates=1,episodes_per_update=4))
    assert result["replay_counts"]==dict(val=68,test=68)
    monkeypatch.setattr(pipeline,"evaluate",lambda *a,**k:pytest.fail("complete pipeline replayed"))
    assert pipeline.run_pipeline(v2,ppo,bc,lp,out,CFG|dict(updates=1,episodes_per_update=4))==result

    # Imported helper code must participate in identity, even on COMPLETE reuse.
    from policy import pipeline as identities
    monkeypatch.setattr(identities,"file_sha",lambda p:"f"*64 if Path(p).name=="run_ppo_pipeline.py" else file_sha(p))
    with pytest.raises(ValueError,match="identity changed"):
        pipeline.run_pipeline(v2,ppo,bc,lp,out,CFG|dict(updates=1,episodes_per_update=4))
    monkeypatch.setattr(identities,"file_sha",file_sha)
    # An intact, internally valid source receipt still cannot point to another bank.
    ppo_recipe["bank_fingerprint"]="different-valid-bank"
    (ppo/"pipeline_recipe.json").write_text(json.dumps(ppo_recipe))
    receipt=json.loads((ppo/"complete.json").read_text())
    receipt["recipe_sha256"]=json_sha(ppo_recipe)
    receipt["artifacts_sha256"]["pipeline_recipe.json"]=file_sha(ppo/"pipeline_recipe.json")
    (ppo/"complete.json").write_text(json.dumps(receipt))
    run_ppo_pipeline.verify_receipt(ppo)
    with pytest.raises(ValueError,match="source fingerprint or protocol"):
        pipeline.run_pipeline(v2,ppo,bc,lp,out,CFG|dict(updates=1,episodes_per_update=4))


def test_status_cli_reads_without_creating_output_or_lock(tmp_path):
    import subprocess,sys
    from scripts import run_task_view_pilot as pipeline
    output=tmp_path/"not-started"
    result=subprocess.run([sys.executable,str(Path(pipeline.__file__)),"--output-dir",str(output),"--status"],capture_output=True,text=True,check=True)
    assert json.loads(result.stdout)["state"]=="NOT_STARTED"
    assert not output.exists()


def test_parent_failure_preserves_complete_receipt_and_process_lock(tmp_path,monkeypatch):
    from scripts import run_task_view_pilot as pipeline
    output=tmp_path/"run";output.mkdir()
    receipt=b'{"state":"COMPLETE"}'
    (output/"complete.json").write_bytes(receipt)
    def fail(*a):raise ValueError("source changed")
    monkeypatch.setattr(pipeline,"_run_pipeline",fail)
    with pytest.raises(ValueError,match="source changed"):pipeline.run_pipeline(output=output)
    assert (output/"complete.json").read_bytes()==receipt
    assert json.loads((output/"failure.json").read_text())["state"]=="FAILED"
    assert not (output/".pipeline.lock").exists()
    (output/".pipeline.lock").write_text("active")
    with pytest.raises(RuntimeError,match="already active"):pipeline.run_pipeline(output=output)
    assert (output/".pipeline.lock").read_text()=="active"


@pytest.mark.parametrize("nested",[False,True])
def test_protected_source_rejection_is_readonly_including_failure_evidence(tmp_path,nested):
    from scripts import run_task_view_pilot as pipeline
    sources=[tmp_path/n for n in ("v2","ppo","bc")]
    for source in sources:
        source.mkdir();(source/"status.json").write_bytes(b"frozen source status")
        (source/"complete.json").write_bytes(b"frozen completion receipt")
    before={p:(p.read_bytes(),p.stat().st_mtime_ns) for source in sources for p in source.iterdir()}
    output=sources[0]/"child" if nested else sources[0]
    with pytest.raises(ValueError,match="separate from all source"):
        pipeline.run_pipeline(*sources,output=output)
    assert {p:(p.read_bytes(),p.stat().st_mtime_ns) for source in sources for p in source.iterdir()}==before
    assert not (output/".pipeline.lock").exists() and not (output/"failure.json").exists()
