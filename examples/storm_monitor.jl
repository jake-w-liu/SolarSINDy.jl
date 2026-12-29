#!/usr/bin/env julia
# storm_monitor.jl — Real-time geomagnetic storm monitor (Operational inertial-SINDy)
#
# Usage:
#   julia --project=. examples/storm_monitor.jl
#
# Fetches live solar wind data from NOAA SWPC, forward-integrates the
# eleven-term SINDy-discovered Dst* equation at hourly cadence, and propagates a
# 500-member coefficient ensemble to produce ensemble prediction intervals with
# configurable storm-severity alarms.
#
# Bounded runs (verification / CI): set the environment variable
#   STORM_MONITOR_MAX_CYCLES=<n>
# to exit after n poll cycles instead of running until Ctrl-C.
#
# Press Ctrl-C to stop.

using SolarSINDy
using Dates

const CORE_VERSION = OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION
const CORE_ARTIFACTS = operational_core_artifacts(CORE_VERSION)
const DATA_DIR = get_data_dir()
const COEF_CSV  = CORE_ARTIFACTS.coefficients_csv
const INCL_CSV  = CORE_ARTIFACTS.ensemble_csv
const DRAWS_CSV = CORE_ARTIFACTS.draws_csv

# All three current artifacts are versioned with the package and validated as
# one exact 20-candidate/11-active-term identity before monitoring begins.
for f in (COEF_CSV, INCL_CSV, DRAWS_CSV)
    isfile(f) || error("Missing Operational inertial-SINDy artifact: $f")
end
load_operational_core(CORE_VERSION)

function print_banner()
    println("=" ^ 60)
    println("  SINDy Real-Time Storm Monitor")
    println("  Equation: Operational inertial-SINDy (20 candidates, 11 active terms)")
    println("  Ensemble: 500 coefficient sets for UQ")
    println("  Data: NOAA SWPC (DSCOVR L1)")
    println("=" ^ 60)
end

# Alarm thresholds on the ensemble 5th-percentile (worst-case) Dst*.
const ALARM_CONFIG = AlarmConfig(
    Dict(MODERATE => -50.0, INTENSE => -100.0, SUPERINTENSE => -200.0),
    true,          # alarm on worst-case (5th percentile)
    alarm_print,   # print to terminal
    6,             # 6-hour cooldown between alarms
)

"""
    build_inertial_sindy_state(swd, t_tags; history_cap=2000)

Warm the current inertial-SINDy forecaster over the newest strictly-hourly contiguous
driver block and return `(state, last_result, last_obs_time)`. The versioned
initializer validates and loads the canonical 20/11 point and joint-draw
artifacts. Row `k` advances the state from
`t[k]` to `t[k+1]`, so the transition into row `i` uses driver row `i-1`.
"""
function build_inertial_sindy_state(swd::SolarWindData, t_tags::AbstractVector{DateTime};
                          history_cap::Int=2000)
    return SolarSINDy._warmup_and_init_monitor(_operational_start, swd, t_tags; history_cap)
end

_operational_start(t0, dst0) = init_operational_forecast(; version=CORE_VERSION, t0, dst0)

"""
    run_inertial_sindy_monitor(; poll_interval_min=5, forecast_horizon_hr=6,
                        alarm_config=ALARM_CONFIG, log_file="storm_monitor.log",
                        display=true, max_cycles=typemax(Int))

Live monitoring loop for the current inertial-SINDy forecaster. Each new hourly bin
advances exactly one hour of ODE dynamics (`step_forecast!` via the shared
per-cycle advance), re-anchors on the most recent observed Dst*, projects the
multi-hour forecast with ensemble prediction intervals, and checks alarms.
`poll_interval_min` controls how often the feed is refreshed; model time stays
synchronized with the wall clock. `max_cycles` bounds the loop for verification.

The per-cycle advance and warm-up reuse the package's tested monitor internals,
so the direct monitor and the locked operational workflow use the same core.
"""
function run_inertial_sindy_monitor(; alarm_config::AlarmConfig=ALARM_CONFIG,
                                    log_file::String="storm_monitor.log", kwargs...)
    return SolarSINDy._run_monitor(_operational_start; alarm_config, log_file, kwargs...)
end

function main()
    print_banner()
    max_cycles = let v = get(ENV, "STORM_MONITOR_MAX_CYCLES", "")
        isempty(v) ? typemax(Int) : parse(Int, v)
    end
    run_inertial_sindy_monitor(; alarm_config=ALARM_CONFIG, log_file="storm_monitor.log",
                     display=true, max_cycles=max_cycles)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
