#!/bin/bash
# Compatibility launcher. The synthetic run, checks and replay all use Julia.
set -euo pipefail
RESEARCH="$(cd "${1:?research folder required}" && pwd)"
WORK="${2:?new working folder required}"
PROJECT="${3:-$RESEARCH/native}"
# The former launcher took the package root. Resolve that layout to the fitting environment.
if [[ -f "$PROJECT/research/storm_forecaster/native/Project.toml" ]]; then
    PROJECT="$PROJECT/research/storm_forecaster/native"
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export JULIA_PKG_OFFLINE=true
exec "${JULIA:-julia}" --startup-file=no --project="$PROJECT" --threads="${JL_THREADS:-3}" \
    --check-bounds=yes "$RESEARCH/test/synthetic/pipeline.jl" "$WORK"
