"""Resolve immutable revisions and record them before downloading checkpoints."""
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

root = Path("models")
root.mkdir(exist_ok=True)
manifest = Path("model-revisions.json")
revisions = json.loads(manifest.read_text()) if manifest.exists() else {}
for repo in ("SoMarkAI/OXR-1.0", "LiquidAI/LFM3-Omni-2B"):
    revision = revisions.get(repo) or HfApi().model_info(repo).sha
    revisions[repo] = revision
    staging = manifest.with_suffix(".json.tmp")
    staging.write_text(json.dumps(revisions, indent=2), encoding="utf-8")
    staging.replace(manifest)
    snapshot_download(repo, revision=revision, local_dir=root / repo.split("/")[-1],
                      ignore_patterns=["assets/*", ".eval_results/*"], max_workers=4)
