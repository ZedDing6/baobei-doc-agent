#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
conda_executable="${CONDA_EXE:-$HOME/miniconda3/bin/conda}"
conda_base="$("$conda_executable" info --base)"
train_prefix="$conda_base/envs/omni-align"
export PIP_CACHE_DIR="$PWD/.cache/pip"
if [[ ! -x "$train_prefix/bin/python" ]]; then
    "$conda_executable" create -y -p "$train_prefix" python=3.12 pip
fi
"$train_prefix/bin/python" -m pip install -r requirements.lock.txt
"$train_prefix/bin/python" -m pip install --no-build-isolation --no-deps -e '.[dev]'
"$train_prefix/bin/python" -m pip check
"$train_prefix/bin/python" -c 'import sys,torch; print("Python:",sys.executable); print("CUDA available:",torch.cuda.is_available()); print("GPU:",torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unavailable")'
echo "Activate with: conda activate omni-align"
