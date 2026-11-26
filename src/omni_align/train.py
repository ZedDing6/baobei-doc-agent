"""Run one-device LoRA SFT or on-policy, text-completion GRPO."""
import argparse
import fcntl
import json
import inspect
from pathlib import Path

import torch

from .data import prepare, read_rows
from .lora import adapters, freeze_reference, inject, load_adapters, reference_policy
from .objectives import advantages, completion_logps, grpo_loss, reward
from .runtime import ROOT, digest, load_model, save_checkpoint


def sft_step(model, processor, row, folder, config, device):
    inputs = prepare(processor, row, folder, "sft", config["max_length"]).to(device)
    model.train()
    output = model(**inputs, use_cache=False)
    if output.loss is None or not torch.isfinite(output.loss):
        raise RuntimeError("Nonfinite or missing SFT loss")
    output.loss.backward()
    return {"loss": float(output.loss.detach())}


def grpo_step(model, processor, row, folder, config, device):
    prompt = prepare(processor, row, folder, "grpo", config["max_length"]).to(device)
    size = prompt["input_ids"].shape[1]
    suppressed = model._placeholder_token_ids + [
        model.config.mixed_start_token_id, model.config.audio_start_token_id]
    completions, old, reference, rewards, texts = [], [], [], [], []
    model.eval()
    for _ in range(config["group_size"]):
        with torch.no_grad():
            output = model.generate(
                **prompt, max_new_tokens=config["max_new_tokens"], generation_mode="text",
                do_sample=True, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0,
                repetition_penalty=1.0, return_dict_in_generate=True)
            tokens = output.sequences[:, size:int(output.sequence_lengths[0])].clone()
            if tokens.numel() == 0:
                raise RuntimeError("Empty GRPO completion")
            text = processor.decode(tokens[0], skip_special_tokens=True)
            old.append(completion_logps(model, prompt, tokens, suppressed).detach())
            with reference_policy(model):
                reference.append(completion_logps(model, prompt, tokens, suppressed).detach())
        completions.append(tokens)
        texts.append(text)
        rewards.append(reward(text, row, config["reward"]))
    group_advantages = advantages(rewards).to(device)
    model.train()
    loss_value = 0.0
    for tokens, old_logps, ref_logps, advantage in zip(completions, old, reference, group_advantages):
        logps = completion_logps(model, prompt, tokens, suppressed)
        loss = grpo_loss(logps, old_logps, ref_logps, advantage,
                         config["beta"], config["clip"]) / len(completions)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite GRPO loss")
        loss.backward()
        loss_value += float(loss.detach())
    return {"loss": loss_value, "rewards": rewards, "advantages": group_advantages.tolist(),
            "completions": texts, "zero_advantages": bool((group_advantages == 0).all())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--tiny", action="store_true", help="Random, reduced official architecture for debugging")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--init", type=Path, help="Initialize policy adapters from an SFT checkpoint")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.device:
        config["device"] = args.device
    if args.max_steps is not None:
        config["max_steps"] = args.max_steps
    if args.output:
        config["output"] = str(args.output)
    required = {"stage", "model", "data", "output", "device", "max_steps", "max_length",
                "learning_rate", "rank", "alpha", "seed", "checkpointing"}
    if not required <= config.keys() or config["stage"] not in {"sft", "grpo"}:
        parser.error("Invalid training configuration")
    if config["max_steps"] < 1 or config["learning_rate"] <= 0:
        parser.error("max_steps and learning_rate must be positive")
    if config["stage"] == "grpo":
        if config["group_size"] < 2 or config["max_new_tokens"] < 1:
            parser.error("GRPO needs group_size >= 2 and max_new_tokens >= 1")
        if config["reward"] not in {"exact", "length"} or config["beta"] < 0 or not 0 < config["clip"] < 1:
            parser.error("Invalid GRPO reward, beta or clip")
    if config["max_length"] < 2 or config["max_length"] + config.get("max_new_tokens", 0) > 32768:
        parser.error("Sequence length must fit within 32768 tokens")
    if args.resume and args.init:
        parser.error("--resume and --init cannot be combined")
    output = ROOT / config["output"]
    output.mkdir(parents=True, exist_ok=True)
    run_lock = (output / ".train.lock").open("a")
    try:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("Another training process is using this output directory")
    latest = output / "latest.pt"
    if latest.exists() and not args.resume:
        parser.error("Output contains a checkpoint. Use --resume or a different --output.")
    device = config["device"]
    torch.set_num_threads(4)
    torch.manual_seed(config["seed"])
    model_path, data_path = ROOT / config["model"], ROOT / config["data"]
    rows = read_rows(data_path)
    media = {}
    for row in rows:
        for message in row["messages"]:
            if isinstance(message["content"], list):
                for item in message["content"]:
                    if "path" in item:
                        media[item["path"]] = digest(data_path.parent / item["path"])
    weights = {} if args.tiny else {path.name: digest(path) for path in sorted(model_path.glob("*.safetensors"))}
    signature = {"format": 2, "weights": weights, "media": media,
                 "model_code": {path.name: digest(path) for path in sorted(model_path.glob("*.py"))},
                 "model": digest(model_path / "config.json"), "data": digest(data_path),
                 "tiny": args.tiny, "config": {k: v for k, v in config.items()
                                               if k not in {"output", "max_steps", "device"}}}
    model, processor = load_model(model_path, device, args.tiny, config["checkpointing"])
    sources = {"model": inspect.getfile(type(model)), "processor": inspect.getfile(type(processor)),
               "language_model": inspect.getfile(type(model.model.language_model)),
               "vision_tower": inspect.getfile(type(model.model.vision_tower))}
    (output / "sources.json").write_text(json.dumps(sources, indent=2))
    matched = inject(model, config["rank"], config["alpha"], config.get("adapt_projectors", False))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=config["learning_rate"], weight_decay=0.0)
    start = 0
    if args.init:
        state = torch.load(args.init, map_location="cpu", weights_only=True)
        if "model_code" in state["signature"] and state["signature"]["model_code"] != signature["model_code"]:
            raise ValueError("Initial checkpoint uses different model source files")
        if state["signature"]["model"] != signature["model"] or state["signature"]["tiny"] != args.tiny or state["signature"]["weights"] != weights:
            raise ValueError("Initial checkpoint has a different base model or tiny setting")
        if state["config"]["rank"] != config["rank"] or state["config"]["alpha"] != config["alpha"]:
            raise ValueError("Initial checkpoint uses a different LoRA configuration")
        load_adapters(model, state["adapters"])
    freeze_reference(model)
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["signature"].get("format") != 2:
            raise ValueError("v1 checkpoint: use --init to start a new v2 run, or resume with the v1 code")
        if state["signature"] != signature:
            raise ValueError("Resume configuration or dataset does not match checkpoint")
        load_adapters(model, state["adapters"])
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
        torch.set_rng_state(state["rng"])
        if device == "cuda" and state["cuda_rng"]:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    output.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"stage": config["stage"], "device": device, "tiny": args.tiny,
                      "lora_modules": matched, "start_step": start}), flush=True)
    for step in range(start, config["max_steps"]):
        optimizer.zero_grad(set_to_none=True)
        row = rows[step % len(rows)]
        if config["stage"] == "sft":
            record = sft_step(model, processor, row, data_path.parent, config, device)
        else:
            record = grpo_step(model, processor, row, data_path.parent, config, device)
        norm = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True)
        optimizer.step()
        record.update(step=step + 1, grad_norm=float(norm))
        save_checkpoint(latest, {
            "step": step + 1, "config": config, "signature": signature, "adapters": adapters(model),
            "optimizer": optimizer.state_dict(), "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else []})
        with (output / "train.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
