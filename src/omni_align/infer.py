import argparse
import json
from pathlib import Path

import soundfile as sf
import torch

from .data import encode, read_rows
from .lora import inject, load_adapters
from .runtime import ROOT, digest, load_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--question", default="What is 2 + 2?")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--mode", choices=["text", "audio", "interleaved"], default="text")
    parser.add_argument("--output", type=Path, default=Path("outputs/inference"))
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    model_path = ROOT / config["model"]
    if digest(model_path / "config.json") != state["signature"]["model"]:
        raise ValueError("Checkpoint base model configuration mismatch")
    for name, expected in state["signature"].get("model_code", {}).items():
        if digest(model_path / name) != expected:
            raise ValueError("Checkpoint model source mismatch")
    for name, expected in state["signature"]["weights"].items():
        if digest(model_path / name) != expected:
            raise ValueError("Checkpoint base model weights mismatch")
    torch.set_num_threads(4)
    torch.manual_seed(config["seed"])
    model, processor = load_model(model_path, args.device, state["signature"]["tiny"], checkpointing=False)
    inject(model, config["rank"], config["alpha"], config.get("adapt_projectors", False))
    load_adapters(model, state["adapters"])
    model.eval()
    messages = [{"role": "user", "content": args.question}]
    folder = ROOT
    soundtrack = False
    if args.data:
        row = read_rows(args.data)[args.index]
        messages = row["messages"]
        if messages[-1]["role"] == "assistant":
            messages = messages[:-1]
        folder, soundtrack = args.data.resolve().parent, row.get("soundtrack", False)
    inputs = encode(processor, messages, folder, prompt=True, soundtrack=soundtrack).to(args.device)
    with torch.inference_mode():
        output = model.generate(**inputs, generation_mode=args.mode, max_new_tokens=64,
                                do_sample=False, return_dict_in_generate=True)
    text = processor.decode(output.sequences[0, inputs["input_ids"].shape[1]:output.sequence_lengths[0]],
                            skip_special_tokens=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode != "text" and int(output.audio_lengths[0]) > 0:
        codec = processor.audio_tokenizer.to(args.device)
        with torch.inference_mode():
            waveform = codec.decode(output.audio_codes[:1, :, :output.audio_lengths[0]]).audio_values[0]
        sf.write(args.output / "reply.wav", waveform.squeeze(0).float().cpu().numpy(), 24000)
    (args.output / "answer.json").write_text(json.dumps({"answer": text}, ensure_ascii=False, indent=2))
    print(text)


if __name__ == "__main__":
    main()
