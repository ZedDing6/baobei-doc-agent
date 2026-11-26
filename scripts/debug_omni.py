"""Trace synthetic multimodal examples and check one supervised backward pass."""
import argparse
from collections.abc import Mapping
import inspect
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from PIL import Image
from transformers import AutoModelForMultimodalLM, AutoProcessor


def describe(value):
    if isinstance(value, torch.Tensor):
        return {"shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device)}
    if isinstance(value, Mapping):
        return {key: describe(item) for key, item in value.items() if item is not None}
    if isinstance(value, (list, tuple)):
        return [describe(item) for item in value[:4]]
    return type(value).__name__


def main():
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--model", default=str(root / "models/LFM3-Omni-2B"))
    parser.add_argument("--case", choices=["all", "text", "image", "audio", "image_audio", "video", "video_audio", "speech", "interleaved"], default="all")
    parser.add_argument("--skip-backward", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("reports/omni-debug"))
    parser.add_argument("--pdb", action="store_true", help="Pause before every case for stepping into upstream code")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True, device_map=device,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        attn_implementation="eager").eval()
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    report = {"model_class": type(model).__name__, "source": inspect.getfile(type(model)),
              "parameters": sum(p.numel() for p in model.parameters()), "cases": {}}
    events = {}
    handles = []
    for name, module in model.named_modules():
        if name in {"model.vision_tower", "model.multi_modal_projector", "model.audio_encoder",
                    "model.audio_projector", "model.language_model", "model.depth_decoder", "lm_head"}:
            def hook(module, inputs, kwargs, output, name=name):
                if name not in events:
                    events[name] = {"inputs": describe(inputs), "kwargs": describe(kwargs),
                                    "output": describe(output)}
            handles.append(module.register_forward_hook(hook, with_kwargs=True))

    image = Image.new("RGB", (128, 128), "red")
    tone = (0.1 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)).astype(np.float32)
    frames = np.stack([np.full((128, 128, 3), (i * 60, 0, 0), dtype=np.uint8) for i in range(4)])
    cases = [
        ("text", [{"type": "text", "text": "What is 2 + 2?"}], {}, "text"),
        ("image", [{"type": "image"}, {"type": "text", "text": "What color is this?"}],
         {"images": [image]}, "text"),
        ("audio", [{"type": "audio"}, {"type": "text", "text": "Describe the sound."}],
         {"audio": [tone], "sampling_rate": 16000}, "text"),
        ("image_audio", [{"type": "image"}, {"type": "audio"},
                         {"type": "text", "text": "Describe the picture and sound."}],
         {"images": [image], "audio": [tone], "sampling_rate": 16000}, "text"),
        ("video", [{"type": "video"}, {"type": "text", "text": "Describe the video."}],
         {"videos": [frames], "video_metadata": [{"fps": 2, "total_num_frames": 4}]}, "text"),
        ("video_audio", [{"type": "video"}, {"type": "audio"},
                         {"type": "text", "text": "Describe the video and its sound."}],
         {"videos": [frames], "video_metadata": [{"fps": 2, "total_num_frames": 4}],
          "audio": [tone], "sampling_rate": 16000, "use_audio_in_video": True}, "text"),
        ("speech", "Hello.", {}, "audio"),
        ("interleaved", "Say hello.", {}, "interleaved"),
    ]
    for name, content, media, mode in cases:
        if args.case != "all" and name != args.case:
            continue
        events.clear()
        try:
            if args.pdb:
                breakpoint()
            system = "Respond with text."
            if mode == "audio":
                system = "Perform TTS in American English using a female voice."
            elif mode == "interleaved":
                system = "Respond with interleaved text and audio."
            prompt = processor.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": content}],
                add_generation_prompt=True, tokenize=False)
            inputs = processor(text=prompt, return_tensors="pt", **media).to(device)
            with torch.inference_mode():
                result = model.generate(**inputs, max_new_tokens=64, generation_mode=mode, do_sample=False)
            record = {"inputs": describe(inputs), "trace": dict(events), "outputs": describe(result),
                      "text": processor.decode(result.sequences[0, inputs["input_ids"].shape[1]:
                                               result.sequence_lengths[0]], skip_special_tokens=True)}
            if mode != "text":
                assert int(result.audio_lengths[0]) > 0, "No speech frames were generated"
                codec = processor.audio_tokenizer.to(device=device).eval()
                with torch.inference_mode():
                    waveform = codec.decode(result.audio_codes[:1, :, :result.audio_lengths[0]]).audio_values[0]
                assert waveform.numel() and torch.isfinite(waveform).all()
                sf.write(args.output / f"{name}.wav", waveform.squeeze(0).float().cpu().numpy(), 24000)
                record["waveform"] = describe(waveform)
            report["cases"][name] = record
            print(name, "OK", flush=True)
        except Exception as error:
            import traceback
            traceback.print_exc()
            report["cases"][name] = {"error": str(error), "trace": dict(events)}
            print(name, "FAILED", flush=True)
        (args.output / "trace.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))

    if not args.skip_backward:
        # A small gradient probe, with no optimizer step or saved weight changes.
        events.clear()
        model.requires_grad_(False)
        weight = model.model.language_model.embedding_norm.weight
        weight.requires_grad_(True)
        model.train()
        conversation = [{"role": "user", "content": "What is 2 + 2?"}]
        prefix = processor.apply_chat_template(conversation, tokenize=True, add_generation_prompt=True,
                                              return_tensors="pt", return_dict=True)
        inputs = processor.apply_chat_template(conversation + [{"role": "assistant", "content": "4."}],
                                              tokenize=True, return_tensors="pt", return_dict=True).to(device)
        length = prefix["input_ids"].shape[1]
        assert torch.equal(prefix["input_ids"].to(device), inputs["input_ids"][:, :length])
        labels = inputs["input_ids"].clone()
        labels[:, :length] = -100
        output = model(**inputs, labels=labels, use_cache=False)
        assert torch.isfinite(output.loss)
        output.loss.backward()
        assert weight.grad is not None and torch.isfinite(weight.grad).all()
        report["backward"] = {"loss": float(output.loss.detach()), "trainable": "embedding_norm.weight",
                              "gradient_norm": float(weight.grad.float().norm()), "trace": dict(events)}
    for handle in handles:
        handle.remove()
    (args.output / "trace.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("backward OK", flush=True)
    if any("error" in case for case in report["cases"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
