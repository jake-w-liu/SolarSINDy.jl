#!/bin/bash
# chain.sh NAME FIRST LAST, from the installed research/storm_forecaster folder or with STORM_HOME set.
set -euo pipefail
P="$(cd "$(dirname "$0")" && pwd)"
cd "${STORM_HOME:-.}"
export STORM_HOME="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "${JULIA:-julia}" --startup-file=no --project="$P/native" --threads="${JL_THREADS:-4}" "$P/storm.jl" train "$@"
