#!/bin/sh
set -eu
cd "$(dirname "$0")"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$PWD/.cache/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$PWD/.cache/datasets}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.cache/matplotlib}"
python=python3
if [ -x .venv/bin/python ]; then
    python=.venv/bin/python
fi
if [ "${1:-}" = "--reproduce" ]; then
    shift
    exec "$python" scripts/reproduce.py "$@"
fi
exec "$python" src/baseline.py "$@"
