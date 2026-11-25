import copy
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from PIL import Image


def read_rows(path):
    rows = []
    for line, text in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not text.strip():
            continue
        row = json.loads(text)
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"Line {line}: messages must be a nonempty list")
        if any(message.get("role") not in {"system", "user", "assistant"} for message in messages):
            raise ValueError(f"Line {line}: invalid role")
        rows.append(row)
    if not rows:
        raise ValueError("Training dataset is empty")
    return rows


def media_kwargs(messages, folder):
    media = {}
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            continue
        for item in content:
            kind = item["type"]
            if kind == "text":
                continue
            path = (folder / item["path"]).resolve()
            if kind == "image":
                with Image.open(path) as image:
                    media.setdefault("images", []).append(image.convert("RGB"))
            elif kind in {"audio", "audio_out"}:
                waveform, rate = sf.read(path, dtype="float32", always_2d=True)
                waveform = waveform.mean(axis=1)
                target_rate = 24000 if kind == "audio_out" else 16000
                if rate != target_rate:
                    import librosa
                    waveform = librosa.resample(waveform, orig_sr=rate, target_sr=target_rate)
                media.setdefault(kind, []).append(waveform)
                if kind == "audio":
                    media["sampling_rate"] = 16000
            elif kind == "video":
                # Predecoded frames avoid depending on a particular container codec.
                frames = np.load(path, allow_pickle=False)
                if frames.ndim != 4 or frames.shape[-1] != 3 or item.get("fps", 0) <= 0:
                    raise ValueError("Video requires an NPY [frames,height,width,3] array and fps > 0")
                media.setdefault("videos", []).append(frames)
                media.setdefault("video_metadata", []).append(
                    {"fps": item["fps"], "total_num_frames": len(frames)})
            else:
                raise ValueError(f"Unsupported content type: {kind}")
    return media


def encode(processor, messages, folder, prompt=False, soundtrack=False):
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=prompt)
    media = media_kwargs(messages, folder)
    if soundtrack:
        media["use_audio_in_video"] = True
    return processor(text=text, return_tensors="pt", **media)


def prepare(processor, row, folder, stage, max_length):
    messages = copy.deepcopy(row["messages"])
    if stage == "sft":
        if messages[-1]["role"] != "assistant" or len(messages) < 2:
            raise ValueError("SFT needs a final assistant answer after the prompt")
        prefix = encode(processor, messages[:-1], folder, prompt=True,
                        soundtrack=row.get("soundtrack", False))
        inputs = encode(processor, messages, folder, soundtrack=row.get("soundtrack", False))
        length = prefix["input_ids"].shape[1]
        if not torch.equal(prefix["input_ids"], inputs["input_ids"][:, :length]):
            raise ValueError("Assistant prefix differs from full template, inspect this row")
        labels = inputs["input_ids"].clone()
        labels[:, :length] = -100
        if "audio_out_codes" in inputs:
            token = processor.tokenizer.convert_tokens_to_ids(processor.audio_out_token)
            positions = inputs["input_ids"] == token
            inputs["audio_labels"] = inputs["audio_out_codes"].clone()
            inputs["audio_labels"][positions.nonzero()[:, 1] < length] = -100
            labels[positions] = -100
        if not (labels[:, 1:] != -100).any():
            raise ValueError("No assistant text labels remain")
        inputs["labels"] = labels
    else:
        if messages[-1]["role"] != "user":
            raise ValueError("GRPO messages must end with user")
        if any(item.get("type") == "audio_out" for message in messages
               if isinstance(message["content"], list) for item in message["content"]):
            raise ValueError("GRPO currently supports text completions")
        inputs = encode(processor, messages, folder, prompt=True,
                        soundtrack=row.get("soundtrack", False))
    if inputs["input_ids"].shape[1] > max_length:
        raise ValueError("Example exceeds max_length, split the example instead of truncating labels")
    return inputs
