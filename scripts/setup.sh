#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
CONDA_EXE="${CONDA_EXE:-$HOME/miniconda3/bin/conda}"
export CONDA_PKGS_DIRS="$PWD/.conda-pkgs"
export PIP_CACHE_DIR="$PWD/.cache/pip"
if [[ ! -x .conda-env/bin/python ]]; then
    "$CONDA_EXE" create -y -p "$PWD/.conda-env" python=3.12 pip
fi
if [[ -f requirements.lock.txt ]]; then
    .conda-env/bin/python -m pip install -r requirements.lock.txt
fi
.conda-env/bin/python -m pip install -e '.[dev]'
.conda-env/bin/python -m pip check
