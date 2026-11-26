"""Launch one debug run in a fresh directory while importing this checkout."""
import argparse
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/sft.json"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--max-steps", type=int, default=1)
    parser.add_argument("--init", type=Path)
    args = parser.parse_args()
    base = ROOT / "outputs/debug-runs"
    base.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="run-", dir=base))
    sys.path.insert(0, str(ROOT / "src"))
    sys.argv = ["omni-align-debug", "--config", str(ROOT / args.config),
                "--device", args.device, "--max-steps", str(args.max_steps), "--output", str(output)]
    if args.tiny:
        sys.argv.append("--tiny")
    if args.init:
        sys.argv.extend(["--init", str(args.init.resolve())])
    from omni_align.train import main as train_main
    print(f"Debug output: {output}", flush=True)
    train_main()


if __name__ == "__main__":
    main()
