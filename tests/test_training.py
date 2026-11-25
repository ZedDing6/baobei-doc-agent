import pytest
import torch
from torch import nn

from omni_align.lora import (
    LoRALinear, adapters, freeze_reference, load_adapters, reference_policy)
from omni_align.objectives import advantages, grpo_loss, reward
from omni_align.runtime import save_checkpoint


def test_zero_initialized_lora_matches_base():
    base = nn.Linear(4, 3)
    layer = LoRALinear(base, rank=2, alpha=4)
    x = torch.randn(2, 4)
    assert torch.equal(layer(x), base(x))


def test_reference_stays_fixed_and_restores_after_error():
    layer = LoRALinear(nn.Linear(4, 3), rank=2, alpha=4)
    freeze_reference(layer)
    x = torch.randn(2, 4)
    baseline = layer(x).detach()
    with torch.no_grad():
        layer.lora_b.fill_(1)
    assert not torch.allclose(layer(x), baseline)
    with pytest.raises(RuntimeError):
        with reference_policy(layer):
            assert torch.allclose(layer(x), baseline)
            raise RuntimeError("test")
    assert not layer.reference


def test_adapter_roundtrip_and_shape_validation():
    layer = LoRALinear(nn.Linear(4, 3), rank=2, alpha=4)
    saved = adapters(layer)
    with torch.no_grad():
        layer.lora_b.fill_(1)
    load_adapters(layer, saved)
    assert torch.count_nonzero(layer.lora_b) == 0
    saved["lora_a"] = torch.zeros(1, 4)
    with pytest.raises(ValueError, match="shape"):
        load_adapters(layer, saved)


def test_group_advantages_and_zero_reward_group():
    assert torch.equal(advantages([1, 1]), torch.zeros(2))
    values = advantages([0, 1])
    assert values[0] < 0 < values[1]
    assert abs(values.mean()) < 1e-6


def test_grpo_zero_initial_scalar_still_has_gradient():
    positive = torch.tensor([-1.0], requires_grad=True)
    negative = torch.tensor([-1.0], requires_grad=True)
    loss = grpo_loss(positive, positive.detach(), positive.detach(), 1.0, .04, .2)
    loss += grpo_loss(negative, negative.detach(), negative.detach(), -1.0, .04, .2)
    assert loss.item() == 0
    loss.backward()
    assert positive.grad.item() < 0 < negative.grad.item()


def test_clipped_ratio_limits_positive_advantage():
    logp = torch.tensor([1.0], requires_grad=True)
    loss = grpo_loss(logp, torch.tensor([0.0]), torch.tensor([1.0]), 1.0, 0, .2)
    loss.backward()
    assert abs(loss.item() + 1.2) < 1e-6
    assert logp.grad.item() == 0


def test_reward_schema():
    assert reward("4\n", {"answer": "4"}, "exact") == 1
    assert reward("5", {"answer": "4"}, "exact") == 0
    with pytest.raises(ValueError):
        reward("4", {}, "exact")


def test_checkpoint_write_is_atomic(tmp_path, monkeypatch):
    path = tmp_path / "latest.pt"
    save_checkpoint(path, {"step": 1})
    def fail(*args):
        raise OSError("disk failure")
    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError):
        save_checkpoint(path, {"step": 2})
    assert torch.load(path, weights_only=True)["step"] == 1


def test_projector_linear_interface_is_preserved():
    layer = LoRALinear(nn.Linear(8, 4), rank=2, alpha=4)
    x = torch.randn(2, 2, 4).reshape(-1, layer.in_features)
    assert layer.out_features == 4 and layer.bias is layer.base.bias
    assert layer(x).shape == (2, 4)
