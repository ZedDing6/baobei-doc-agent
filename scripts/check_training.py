"""Check optimizer updates, resume and adapter inference on the official tiny architecture."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--media", action="store_true")
    args = parser.parse_args()
    (ROOT / "reports").mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="omni-align-training-", dir=ROOT / "reports"))
    def run(*arguments):
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + environment.get("PYTHONPATH", "")
        subprocess.run([sys.executable, *arguments], cwd=ROOT, check=True, env=environment)
    def train(config, destination, steps, *extra):
        run("-m", "omni_align.train", "--config", config,
            "--tiny", "--device", "cpu", "--max-steps", str(steps),
            "--output", str(destination), *extra)
    sft, grpo = output / "sft", output / "grpo"
    train("configs/sft.json", sft, 1)
    first = torch.load(sft / "latest.pt", weights_only=True)
    assert any(torch.count_nonzero(v) for k, v in first["adapters"].items() if k.endswith("lora_b"))
    train("configs/sft.json", sft, 2, "--resume", str(sft / "latest.pt"))
    resumed = torch.load(sft / "latest.pt", weights_only=True)
    assert resumed["step"] == 2
    assert any(not torch.equal(first["adapters"][k], v) for k, v in resumed["adapters"].items())
    train("configs/sft.json", output / "uninterrupted", 2)
    uninterrupted = torch.load(output / "uninterrupted/latest.pt", weights_only=True)
    assert all(torch.equal(v, uninterrupted["adapters"][k]) for k, v in resumed["adapters"].items())
    train("configs/grpo_smoke.json", grpo, 1, "--init", str(sft / "latest.pt"))
    state = torch.load(grpo / "latest.pt", weights_only=True)
    assert any(not torch.equal(v, resumed["adapters"][k]) for k, v in state["adapters"].items()
               if k.endswith("lora_b"))
    train("configs/grpo_smoke.json", grpo, 2, "--resume", str(grpo / "latest.pt"))
    run("-m", "omni_align.infer", "--checkpoint", str(grpo / "latest.pt"),
        "--device", "cpu", "--output", str(output / "inference"))
    if args.media:
        run("scripts/prepare_training_data.py")
        train("configs/sft_multimodal.json", output / "multimodal", 6)
    (output / "CHECKS.json").write_text(json.dumps(
        {"sft_update": True, "deterministic_resume": True, "grpo_update": True,
         "grpo_resume": True, "inference": True, "multimodal_sft": args.media}, indent=2))
    print(f"Training checks passed. Results: {output}")


if __name__ == "__main__":
    main()
