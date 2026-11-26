from contextlib import contextmanager
import math
import re

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        base.requires_grad_(False)
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.scale = alpha / rank
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.register_buffer("reference_a", self.lora_a.detach().clone())
        self.register_buffer("reference_b", self.lora_b.detach().clone())
        self.reference = False

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        a, b = (self.reference_a, self.reference_b) if self.reference else (self.lora_a, self.lora_b)
        delta = torch.nn.functional.linear(torch.nn.functional.linear(x.to(a.dtype), a), b)
        return self.base(x) + (delta * self.scale).to(x.dtype)


def inject(model, rank=8, alpha=16, adapt_projectors=False):
    if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("LoRA rank and alpha must be positive")
    model.requires_grad_(False)
    pattern = r"model.language_model.layers\.\d+\.self_attn\.(q_proj|v_proj)"
    if adapt_projectors:
        pattern += r"|model\.(multi_modal_projector|audio_projector)\.linear_[12]"
    names = []
    for name, module in list(model.named_modules()):
        if re.fullmatch(pattern, name) and isinstance(module, nn.Linear):
            parent_name, key = name.rsplit(".", 1)
            setattr(model.get_submodule(parent_name), key, LoRALinear(module, rank, alpha))
            names.append(name)
    if not names:
        raise ValueError("No LFM3 language attention q_proj/v_proj modules matched")
    return names


def adapters(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            if name.rsplit(".", 1)[-1] in {"lora_a", "lora_b", "reference_a", "reference_b"}}


def load_adapters(model, state):
    expected = adapters(model)
    if expected.keys() != state.keys():
        raise ValueError("Checkpoint adapter names do not match this model")
    for key in expected:
        if state[key].shape != expected[key].shape:
            raise ValueError(f"Checkpoint shape mismatch: {key}")
    model.load_state_dict(state, strict=False)


def freeze_reference(model):
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.reference_a.copy_(module.lora_a.detach())
            module.reference_b.copy_(module.lora_b.detach())


@contextmanager
def reference_policy(model):
    modules = [module for module in model.modules() if isinstance(module, LoRALinear)]
    previous = [module.reference for module in modules]
    try:
        for module in modules:
            module.reference = True
        yield
    finally:
        for module, value in zip(modules, previous):
            module.reference = value
