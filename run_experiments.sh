#!/bin/sh
set -eu
cd "$(dirname "$0")"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$PWD/.cache/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$PWD/.cache/datasets}"
if [ -x .venv/bin/python ]; then
    exec .venv/bin/python src/baseline.py "$@"
fi
exec python3 src/baseline.py "$@"
