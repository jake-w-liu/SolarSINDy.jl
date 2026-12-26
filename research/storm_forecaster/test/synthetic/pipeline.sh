#!/bin/bash
# Run the generated research code on a fresh synthetic fixture.
# Arguments are the research/storm_forecaster folder, a new working folder and optionally a Julia project path.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RESEARCH="$(cd "${1:?generated research folder required}" && pwd)"
WORK="${2:?a new working folder required}"
JULIA_PROJECT="${3:-$RESEARCH/../..}"
mkdir "$WORK"
export STORM_HOME="$(cd "$WORK" && pwd)/fixture"
export STORM_ARCHIVE_STORE="$STORM_HOME/archive" STORM_REALTIME_STORE="$STORM_HOME/realtime"
export STORM_SHOWN_STORE="$STORM_HOME/shown" STORM_TABLE="$STORM_HOME/table/"
export STORM_OLD="$STORM_HOME/no_baselines.pkl" HOLD_SCORES=1 WORKERS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JULIA_NUM_THREADS=1
export JULIA_PKG_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
unset STORM_ALLOW_POST2019 STORM_ANY_START_ROWS
mkdir -p "$STORM_HOME"/{archive,realtime,shown,runs/synthetic,table}
RUN="$STORM_HOME/runs/synthetic"
run_fixture_julia() {
    timeout --kill-after=10 1200 "${JULIA:-julia}" --startup-file=no --threads=1,0 --project="$JULIA_PROJECT" "$@"
}
run_fixture_stage() {
    run_fixture_julia "$SCRIPT_DIR/fixture_stage.jl" "$RESEARCH" "$1"
}
run_fixture_python() {
    timeout --kill-after=10 1800 "${PYTHON:-python3}" -B -u "$RESEARCH/train.py" "$1" "$RUN" "${@:2}"
}
"${PYTHON:-python3}" -B "$SCRIPT_DIR/fixture.py"
run_fixture_stage targets
run_fixture_stage wind
run_fixture_python preflight 720 43608
run_fixture_python split
run_fixture_julia "$RESEARCH/fit_equation.jl" "$RUN" 720 43608
for STAGE in wind pressure spread; do run_fixture_python "$STAGE"; done
run_fixture_stage main
for STAGE in mean share range; do run_fixture_python "$STAGE"; done
run_fixture_stage references
run_fixture_python package "$STORM_HOME/model" synthetic
run_fixture_stage check
timeout --kill-after=10 300 "${PYTHON:-python3}" -B -W error::RuntimeWarning "$SCRIPT_DIR/fixture_replay.py" "$RESEARCH"
