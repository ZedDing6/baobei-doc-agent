#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/.cache/huggingface"
export HF_MODULES_CACHE="$PWD/.cache/modules"
exec .conda-env/bin/python -m uvicorn document_agent.api:app --host 127.0.0.1 --port 8000 --workers 1
