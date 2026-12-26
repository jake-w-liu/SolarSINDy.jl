#!/bin/bash
# chain.sh NAME FIRST LAST, from the installed research/storm_forecaster folder or with STORM_HOME set.
set -euo pipefail
P="$(cd "$(dirname "$0")" && pwd)"
cd "${STORM_HOME:-.}"
export STORM_HOME="$PWD" WORKERS="${WORKERS:-4}" OMP_NUM_THREADS=1
exec "${PYTHON:-python3}" -u "$P/run_chain.py" "$@"
