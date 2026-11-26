import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from omni_align.data import media_kwargs, read_rows
from omni_align.lora import LoRALinear
from omni_align.objectives import advantages, completion_logps


def test_grpo_preserves_left_padding():
    captured = {}
    class Model:
        def __call__(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(logits=torch.zeros(1, kwargs["logits_to_keep"], 8))
    prompt = {"input_ids": torch.tensor([[0, 2, 3]]), "attention_mask": torch.tensor([[0, 1, 1]])}
    values = completion_logps(Model(), prompt, torch.tensor([[4, 5]]), [6])
    assert captured["attention_mask"].tolist() == [[0, 1, 1, 1, 1]]
    assert values.shape == (2,) and torch.isfinite(values).all()


def test_grpo_rejects_silent_batch_truncation():
    with pytest.raises(ValueError):
        completion_logps(None, {"input_ids": torch.zeros(2, 3)}, torch.zeros(2, 2), [])


def test_advantage_matches_group_sample_standard_deviation():
    rewards = torch.tensor([0., 1.])
    expected = (rewards - rewards.mean()) / (rewards.std(correction=1) + 1e-4)
    assert torch.equal(advantages(rewards), expected)


def test_lora_equation_and_frozen_base():
    base = torch.nn.Linear(4, 3)
    layer = LoRALinear(base, 2, 6)
    with torch.no_grad():
        layer.lora_b.normal_()
    x = torch.randn(2, 4)
    expected = base(x) + x @ layer.lora_a.T @ layer.lora_b.T * 3
    assert torch.allclose(layer(x), expected, atol=1e-6)
    layer(x).sum().backward()
    assert all(p.grad is None and not p.requires_grad for p in base.parameters())
    assert layer.lora_b.grad is not None


@pytest.mark.parametrize("row", [
    [], {"messages":[1]}, {"messages":[{"role":[],"content":"x"}]},
    {"messages":[{"role":"user","content":None}]},
    {"messages":[{"role":"user","content":[{"type":[]}]}]},
    {"messages":[{"role":"user","content":[{"type":"image","path":0}]}]},
    {"messages":[{"role":"user","content":"x"}],"soundtrack":"false"},
])
def test_malformed_dataset_is_reported(tmp_path, row):
    path = tmp_path / "invalid.jsonl"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Line 1"):
        read_rows(path)


@pytest.mark.parametrize("shape,dtype,fps", [
    ((0,8,8,3),np.uint8,2), ((4,8,8,3),np.float32,2),
    ((4,8,8,3),np.uint8,float("nan")), ((4,8,8,3),np.uint8,True),
])
def test_invalid_video_inputs(tmp_path, shape, dtype, fps):
    np.save(tmp_path / "clip.npy", np.zeros(shape,dtype=dtype))
    messages=[{"role":"user","content":[{"type":"video","path":"clip.npy","fps":fps}]}]
    with pytest.raises(ValueError, match="Video requires"):
        media_kwargs(messages,tmp_path)


def test_empty_audio_is_rejected(tmp_path):
    sf.write(tmp_path / "empty.wav", np.array([], dtype=np.float32),16000)
    with pytest.raises(ValueError, match="Audio must"):
        media_kwargs([{"content":[{"type":"audio","path":"empty.wav"}]}],tmp_path)


def test_debug_launches_use_relocated_source():
    root=Path(__file__).resolve().parents[1]
    configurations=json.loads((root/".vscode/launch.json").read_text())["configurations"]
    for config in configurations:
        assert config["cwd"]=="${workspaceFolder}"
        assert config["env"]["PYTHONPATH"]=="${workspaceFolder}/src"
        assert config["justMyCode"] is False
        assert config["python"].endswith("/envs/omni-align/bin/python")
    assert any(config["program"].endswith("debug_train.py") for config in configurations)


def test_grpo_gradient_matches_finite_difference():
    from omni_align.objectives import grpo_loss
    current=torch.tensor([-.25,-.45],dtype=torch.float64,requires_grad=True)
    old=torch.tensor([-.3,-.4],dtype=torch.float64)
    reference=torch.tensor([-.35,-.5],dtype=torch.float64)
    value=grpo_loss(current,old,reference,torch.tensor(.7),.04,.2)
    value.backward()
    numerical=[]
    for index in range(2):
        left=current.detach().clone()
        right=current.detach().clone()
        left[index]-=1e-6
        right[index]+=1e-6
        numerical.append((grpo_loss(right,old,reference,.7,.04,.2)-
                          grpo_loss(left,old,reference,.7,.04,.2))/(2e-6))
    assert torch.allclose(current.grad,torch.stack(numerical),atol=1e-7)


def test_sft_causal_shift_and_ignore_mask_match_transformers():
    from transformers.loss.loss_utils import ForCausalLMLoss
    torch.manual_seed(7)
    logits=torch.randn(1,5,8)
    labels=torch.tensor([[-100,-100,3,4,5]])
    actual=ForCausalLMLoss(logits,labels,vocab_size=8)
    expected=torch.nn.functional.cross_entropy(
        logits[:,:-1].reshape(-1,8),labels[:,1:].reshape(-1),ignore_index=-100)
    assert torch.allclose(actual,expected)
    changed=logits.clone()
    changed[:,0]*=100
    assert torch.allclose(actual,ForCausalLMLoss(changed,labels,vocab_size=8))


def test_completion_logps_use_preceding_positions():
    class PositionModel:
        def __call__(self, **kwargs):
            length=kwargs["input_ids"].shape[1]
            full=torch.arange(length*8,dtype=torch.float32).reshape(1,length,8)/10
            return SimpleNamespace(logits=full[:,-kwargs["logits_to_keep"]:])
    tokens=torch.tensor([[5,6]])
    prompt={"input_ids":torch.tensor([[1,2,3]]),"attention_mask":torch.ones(1,3,dtype=torch.long)}
    actual=completion_logps(PositionModel(),prompt,tokens,[])
    full=torch.arange(5*8,dtype=torch.float32).reshape(1,5,8)/10
    expected=full[:,2:4].log_softmax(-1).gather(-1,tokens.unsqueeze(-1)).squeeze()
    assert torch.allclose(actual,expected)
