import hashlib
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForMultimodalLM, AutoProcessor

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def load_model(path, device, tiny=False, checkpointing=True):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this process. Use a host terminal, or --device cpu.")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    if tiny:
        config = AutoConfig.from_pretrained(path, trust_remote_code=True, local_files_only=True)
        for part in (config.text_config, config.depth_config, config.vision_config,
                     config.audio_encoder_config.text_config):
            part.hidden_size = 64
            part.intermediate_size = 128
            part.num_hidden_layers = 2
            part.num_attention_heads = 4
            part.num_key_value_heads = 2
            part.layer_types = ["conv", "full_attention"]
            if hasattr(part, "head_dim"):
                part.head_dim = 16
        config.depth_config.layer_types = ["full_attention", "full_attention"]
        config.audio_encoder_config.hidden_size = 64
        config.audio_encoder_config.conv_channels = 16
        config.projector_hidden_size = 128
        model = AutoModelForMultimodalLM.from_config(
            config, trust_remote_code=True, attn_implementation="eager").to(device=device, dtype=dtype)
    else:
        model = AutoModelForMultimodalLM.from_pretrained(
            path, trust_remote_code=True, local_files_only=True, dtype=dtype,
            device_map=device, attn_implementation="eager")
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    processor = AutoProcessor.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    return model, processor


def save_checkpoint(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)
