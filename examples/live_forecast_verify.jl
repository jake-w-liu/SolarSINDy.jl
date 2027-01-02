#!/usr/bin/env julia
# Issue live Dst forecasts and verify locked predictions against future Dst.
#
# Usage:
#   julia --project=. examples/live_forecast_verify.jl --wait
#
# The forecast row is written before the target observation exists. Verification
# only updates that row after the exact target timestamp appears in the Dst feed.

using SolarSINDy
using CSV
using DataFrames
using Dates
using HTTP
using JSON
using SHA
using Statistics
using FileWatching: Pidfile

isdefined(@__MODULE__, :CalibrationShadowTrials) ||
    include(joinpath(@__DIR__, "..", "src", "calibration_shadow_trials.jl"))

isdefined(@__MODULE__, :LiveObservationEvidence) ||
    include(joinpath(@__DIR__, "live_observation_evidence.jl"))
const LIVE_VERIFY_SOURCE_SHA256 = bytes2hex(sha256(read(@__FILE__)))

const KYOTO_DST_JSON_URL = "https://services.swpc.noaa.gov/products/kyoto-dst.json"
const SOLARSINDY_PACKAGE_ROOT = normpath(joinpath(@__DIR__, ".."))
const DEFAULT_MONITOR_DIR = joinpath(SOLARSINDY_PACKAGE_ROOT, "var", "monitor")
const DEFAULT_LOG_PATH = joinpath(DEFAULT_MONITOR_DIR, "live_forecast_log.csv")
const DEFAULT_REPORT_PATH = joinpath(DEFAULT_MONITOR_DIR, "live_comparison_report.md")
const DEFAULT_OPERATIONAL_CALIBRATION_PATH = operational_calibration_artifacts().point_csv
const DEFAULT_OMNI_EXTRACTED_PATH = normpath(joinpath(
    @__DIR__, "..", "data", "omni_extracted.csv"
))

Base.@kwdef struct LiveVerifyConfig
    mode::Symbol = :issue
    model::Symbol = :inertial_sindy
    poll_seconds::Int = 300
    timeout_hours::Float64 = 4.0
    horizon_hours::Int = 1
    campaign_horizons::Vector{Int} = Int[1, 2, 3, 6]
    log_path::String = DEFAULT_LOG_PATH
    report_path::String = DEFAULT_REPORT_PATH
    replay_hours::Int = 48
    replay_horizons::Vector{Int} = Int[1]
    table_path::String = joinpath(DEFAULT_MONITOR_DIR, "live_replay_table.csv")
    table_limit::Int = 24
    omni_path::String = DEFAULT_OMNI_EXTRACTED_PATH
    omni_year_start::Int = 2024
    omni_year_end::Int = 2025
    inertial_sindy_calibration_path::String = DEFAULT_OPERATIONAL_CALIBRATION_PATH
    operational_train_fraction::Float64 = 0.70
    operational_validation_fraction::Float64 = 0.15
    operational_ridge::Float64 = 100.0
    operational_ridge_grid::Vector{Float64} = Float64[0.0, 1.0, 10.0, 100.0, 1000.0]
    inertial_sindy_interval_coverage::Float64 = 0.90
    operational_selector_margin_nt::Float64 = 0.5
    operational_coverage_floor::Float64 = 0.85
end

# Below this many fit rows, do not let a baseline component win the selector on
# noise — serve the corrected operational center (robustness guard against tiny-sample
# selection).
const OPERATIONAL_MIN_COMPONENT_ROWS = 12

# F5/M3: minimum validation rows before the coverage-floor acceptance gate is
# trusted. With a 1–2 row validation split the empirical coverage collapses to a
# degenerate 0/1 (or 0/0.5/1) estimate, so the gate cannot meaningfully enforce
# the 0.85 floor; below this count the operational candidate is rejected in favor of the
# SINDy-core-equivalent fallback. Set to the smallest validation size already exercised
# by the deployed-calibration regression fixtures so the guard rejects only the
# genuinely degenerate splits and stays a no-op on valid multi-row calibrations.
const OPERATIONAL_MIN_VALIDATION_ROWS = 3
const OPERATIONAL_PRODUCT_HORIZONS = (1, 2, 3, 6)

function _usage()
    return """
    Usage:
      julia --project=. examples/live_forecast_verify.jl [options]

    Modes:
      --issue                Issue and lock one future forecast row. This is the default.
      --verify-pending       Score all pending rows whose target Dst is now available.
      --refresh-observations Reconcile logged observations with the current Dst feed.
      --backfill-baselines   Fill baseline forecasts/residuals for existing rows.
      --replay-recent        Build a recent causal replay table from live feeds.
      --replay-omni          Build a longer causal replay table from local OMNI CSV.
      --fit-operational-calibration   Fit Operational calibration from --table CSV.
      --wait                 Issue one row, then poll until its target observation arrives.
      --campaign             Issue multiple operational horizons, verify, and report.
      --summary              Print aggregate live-log scores.
      --comparison-report    Write standard locked-live comparison report.

    Options:
      --model=sindy-core|inertial-sindy  Base forecast operator. The `operational` alias resolves to
                            inertial-SINDy, from which normal issuance constructs super-learner;
                            every row records the final effective served identity.
                            Default base: inertial-SINDy. Use sindy-core only for an explicit
                            uncalibrated discovery-core comparison.
      --poll-seconds=N       Poll interval for --wait/--campaign. Default: 300.
      --timeout-hours=N      Maximum wait time for --wait/--campaign. Default: 4.
      --horizon-hours=N      Hourly target index after issue time. Default: 1.
      --campaign-horizons=A,B
                            Comma-separated target horizons for --campaign.
                            Default: 1,2,3,6.
      --log=PATH             CSV log path. Default: <package>/var/monitor/live_forecast_log.csv.
      --report=PATH          Markdown output path for --comparison-report.
                            Default: <package>/var/monitor/live_comparison_report.md.
      --replay-hours=N       Recent hourly anchors for --replay-recent. Default: 48.
      --replay-horizons=A,B  Lead times [hr] emitted per anchor in replay tables.
                            Default: 1. Use e.g. 1,2,3,6 to build a multi-horizon
                            conformal calibration table.
      --table=PATH           CSV output path for --replay-recent.
                            Default: <package>/var/monitor/live_replay_table.csv.
      --table-limit=N        Number of recent rows to print for --replay-recent. Default: 24.
      --omni=PATH            Extracted OMNI CSV for --replay-omni.
                            Default: data/omni_extracted.csv.
      --omni-year-start=N    First OMNI year loaded for --replay-omni. Default: 2024.
      --omni-year-end=N      Last OMNI year loaded for --replay-omni. Default: 2025.
      --operational-calibration=PATH  Calibration path for --model=operational or --fit-operational-calibration.
                            Default: <package>/deploy/inertial_sindy_calibration.csv.
      --operational-train-fraction=N  Chronological fraction used to fit operational candidates. Default: 0.70.
      --operational-validation-fraction=N
                            Chronological fraction used to select operational candidates. Default: 0.15.
      --operational-ridge=N           Single ridge penalty for operational residual calibration.
                            Overrides --operational-ridge-grid when provided. Default: 100.
      --operational-ridge-grid=A,B    Ridge penalties to tune on validation rows.
                            Default: 0,1,10,100,1000.
      --operational-coverage=N        Target train coverage for operational interval inflation. Default: 0.90.
      --operational-selector-margin=N Guard margin retained in operational calibration metadata.
                            Default: 0.5 nT.
      --operational-coverage-floor=N  Minimum validation 90% interval coverage a operational
                            candidate must meet to deploy; otherwise a
                            SINDy-core-equivalent fallback is used. Default: 0.85.
      --help                 Print this message.
    """
end

function _parse_model(s::AbstractString)
    s in ("sindy_core", "sindy-core", "sindycore", "v1") && return :sindy_core
    s in ("inertial_sindy", "inertial-sindy", "inertialsindy", "operational") && return :inertial_sindy
    throw(ArgumentError("--model must be sindy-core or inertial-sindy (operational alias accepted), got $s"))
end

function _parse_horizons(s::AbstractString)
    vals = Int[]
    for part in split(s, ",")
        stripped = strip(part)
        isempty(stripped) && continue
        push!(vals, parse(Int, stripped))
    end
    isempty(vals) && throw(ArgumentError("--campaign-horizons must not be empty"))
    any(<=(0), vals) && throw(ArgumentError("--campaign-horizons must be positive integers"))
    return unique(vals)
end

function _parse_float_list(s::AbstractString, name::AbstractString)
    vals = Float64[]
    for part in split(s, ",")
        stripped = strip(part)
        isempty(stripped) && continue
        push!(vals, parse(Float64, stripped))
    end
    isempty(vals) && throw(ArgumentError("$name must not be empty"))
    return unique(vals)
end

function _parse_args(args)::LiveVerifyConfig
    cfg = LiveVerifyConfig()
    mode = cfg.mode
    model = cfg.model
    model_explicit = false
    inertial_sindy_calibration_explicit = false
    poll_seconds = cfg.poll_seconds
    timeout_hours = cfg.timeout_hours
    horizon_hours = cfg.horizon_hours
    campaign_horizons = cfg.campaign_horizons
    log_path = cfg.log_path
    report_path = cfg.report_path
    replay_hours = cfg.replay_hours
    replay_horizons = copy(cfg.replay_horizons)
    table_path = cfg.table_path
    table_limit = cfg.table_limit
    omni_path = cfg.omni_path
    omni_year_start = cfg.omni_year_start
    omni_year_end = cfg.omni_year_end
    inertial_sindy_calibration_path = cfg.inertial_sindy_calibration_path
    operational_train_fraction = cfg.operational_train_fraction
    operational_validation_fraction = cfg.operational_validation_fraction
    operational_ridge = cfg.operational_ridge
    operational_ridge_grid = copy(cfg.operational_ridge_grid)
    inertial_sindy_interval_coverage = cfg.inertial_sindy_interval_coverage
    operational_selector_margin_nt = cfg.operational_selector_margin_nt
    operational_coverage_floor = cfg.operational_coverage_floor

    for arg in args
        if arg == "--help"
            println(_usage())
            exit(0)
        elseif arg == "--issue" || arg == "--no-wait"
            mode = :issue
        elseif arg == "--verify-pending"
            mode = :verify_pending
        elseif arg == "--refresh-observations"
            mode = :refresh_observations
        elseif arg == "--backfill-baselines"
            mode = :backfill_baselines
        elseif arg == "--replay-recent"
            mode = :replay_recent
        elseif arg == "--replay-omni"
            mode = :replay_omni
        elseif arg == "--fit-operational-calibration"
            mode = :fit_inertial_sindy_calibration
        elseif arg == "--wait"
            mode = :wait
        elseif arg == "--campaign"
            mode = :campaign
        elseif arg == "--summary"
            mode = :summary
        elseif arg == "--comparison-report"
            mode = :comparison_report
        elseif startswith(arg, "--model=")
            model = _parse_model(split(arg, "=", limit=2)[2])
            model_explicit = true
        elseif startswith(arg, "--poll-seconds=")
            poll_seconds = parse(Int, split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--timeout-hours=")
            timeout_hours = parse(Float64, split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--horizon-hours=")
            horizon_hours = parse(Int, split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--campaign-horizons=")
            campaign_horizons = _parse_horizons(split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--log=")
            log_path = split(arg, "=", limit=2)[2]
        elseif startswith(arg, "--report=")
            report_path = split(arg, "=", limit=2)[2]
        elseif startswith(arg, "--replay-hours=")
            replay_hours = parse(Int, split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--replay-horizons=")
            replay_horizons = _parse_horizons(split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--table=")
            table_path = split(arg, "=", limit=2)[2]
        elseif startswith(arg, "--table-limit=")
            table_limit = parse(Int, split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--omni=")
            omni_path = split(arg, "=", limit=2)[2]
        elseif startswith(arg, "--omni-year-start=")
            omni_year_start = parse(Int, split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--omni-year-end=")
            omni_year_end = parse(Int, split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--operational-calibration=")
            inertial_sindy_calibration_path = split(arg, "=", limit=2)[2]
            inertial_sindy_calibration_explicit = true
        elseif startswith(arg, "--operational-train-fraction=")
            operational_train_fraction = parse(Float64, split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--operational-validation-fraction=")
            operational_validation_fraction = parse(Float64, split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--operational-ridge=")
            operational_ridge = parse(Float64, split(arg, "=", limit=2)[2])
            operational_ridge_grid = Float64[operational_ridge]
        elseif startswith(arg, "--operational-ridge-grid=")
            operational_ridge_grid = _parse_float_list(
                split(arg, "=", limit=2)[2],
                "--operational-ridge-grid",
            )
        elseif startswith(arg, "--operational-coverage=")
            inertial_sindy_interval_coverage = parse(Float64, split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--operational-selector-margin=")
            operational_selector_margin_nt = parse(Float64, split(arg, "=", limit=2)[2])
        elseif startswith(arg, "--operational-coverage-floor=")
            operational_coverage_floor = parse(Float64, split(arg, "=", limit=2)[2])
        else
            error("Unknown argument: $arg\n$(_usage())")
        end
    end

    poll_seconds > 0 || throw(ArgumentError("--poll-seconds must be positive"))
    timeout_hours > 0 || throw(ArgumentError("--timeout-hours must be positive"))
    horizon_hours > 0 || throw(ArgumentError("--horizon-hours must be positive"))
    isempty(campaign_horizons) && throw(ArgumentError("--campaign-horizons must not be empty"))
    any(<=(0), campaign_horizons) &&
        throw(ArgumentError("--campaign-horizons must be positive integers"))
    replay_hours > 0 || throw(ArgumentError("--replay-hours must be positive"))
    (isempty(replay_horizons) || any(<=(0), replay_horizons)) &&
        throw(ArgumentError("--replay-horizons must be positive integers"))
    table_limit >= 0 || throw(ArgumentError("--table-limit must be nonnegative"))
    omni_year_start <= omni_year_end ||
        throw(ArgumentError("--omni-year-start must be <= --omni-year-end"))
    0 < operational_train_fraction < 1 ||
        throw(ArgumentError("--operational-train-fraction must lie in (0, 1)"))
    0 < operational_validation_fraction < 1 ||
        throw(ArgumentError("--operational-validation-fraction must lie in (0, 1)"))
    operational_train_fraction + operational_validation_fraction < 1 ||
        throw(ArgumentError("--operational-train-fraction + --operational-validation-fraction must be < 1"))
    operational_ridge >= 0 || throw(ArgumentError("--operational-ridge must be nonnegative"))
    isempty(operational_ridge_grid) && throw(ArgumentError("--operational-ridge-grid must not be empty"))
    all(x -> isfinite(x) && x >= 0.0, operational_ridge_grid) ||
        throw(ArgumentError("--operational-ridge-grid entries must be finite and nonnegative"))
    0 < inertial_sindy_interval_coverage < 1 ||
        throw(ArgumentError("--operational-coverage must lie in (0, 1)"))
    operational_selector_margin_nt >= 0 ||
        throw(ArgumentError("--operational-selector-margin must be nonnegative"))
    0 < operational_coverage_floor < 1 ||
        throw(ArgumentError("--operational-coverage-floor must lie in (0, 1)"))

    if mode == :campaign && !model_explicit
        model = :inertial_sindy
    end
    if mode == :fit_inertial_sindy_calibration && !inertial_sindy_calibration_explicit
        inertial_sindy_calibration_path = joinpath(DEFAULT_MONITOR_DIR, "inertial_sindy_calibration.csv")
    end

    return LiveVerifyConfig(;
        mode=mode,
        model=model,
        poll_seconds=poll_seconds,
        timeout_hours=timeout_hours,
        horizon_hours=horizon_hours,
        campaign_horizons=campaign_horizons,
        log_path=log_path,
        report_path=report_path,
        replay_hours=replay_hours,
        replay_horizons=replay_horizons,
        table_path=table_path,
        table_limit=table_limit,
        omni_path=omni_path,
        omni_year_start=omni_year_start,
        omni_year_end=omni_year_end,
        inertial_sindy_calibration_path=inertial_sindy_calibration_path,
        operational_train_fraction=operational_train_fraction,
        operational_validation_fraction=operational_validation_fraction,
        operational_ridge=operational_ridge,
        operational_ridge_grid=operational_ridge_grid,
        inertial_sindy_interval_coverage=inertial_sindy_interval_coverage,
        operational_selector_margin_nt=operational_selector_margin_nt,
        operational_coverage_floor=operational_coverage_floor,
    )
end

_floor_hour(t::DateTime) = DateTime(year(t), month(t), day(t), hour(t))
_parse_dt(x) = x isa DateTime ? x : DateTime(String(x))
_dst_from_dst_star(dst_star::Real, pdyn::Real) = dst_star + 7.26 * sqrt(max(pdyn, 0.0)) - 11.0

function _next_hourly_target(issue_time::DateTime, horizon_hours::Int,
                             latest_dst_time::DateTime)
    target_time = _floor_hour(issue_time) + Hour(horizon_hours)
    while target_time <= issue_time || target_time <= latest_dst_time
        target_time += Hour(1)
    end
    return target_time
end

# Bounded-retry Kyoto Dst fetch. _fetch_dst gates every issuance, verification, refresh, and the
# wait/campaign polling loop, so a single transient network hiccup must not abort the cycle while
# the sibling solar-wind fetchers retry. The catch-all retries connect/read timeouts and truncated
# JSON alike; the finite/sentinel filter (|Dst| < 9000, drop null) is kept so a feed outage cannot
# anchor the monitor at a nonphysical value.
function _fetch_dst(; max_retries::Int=3, retry_delay_sec::Real=1.0,
                    fetch_fn=HTTP.get,
                    evidence_root::Union{Nothing,AbstractString}=nothing,
                    receipt_ref=nothing,
                    utc_clock::Function=()->now(UTC),
                    monotonic_clock::Function=time_ns)
    max_retries >= 1 || throw(ArgumentError("max_retries must be >= 1"))
    receipt_ref === nothing || (receipt_ref[] = nothing)
    last_error = nothing
    for attempt in 1:max_retries
        started = utc_clock()
        started_ns = monotonic_clock()
        response_received = false
        try
            resp = fetch_fn(KYOTO_DST_JSON_URL; connect_timeout=15, read_idle_timeout=30, retries=0,
                           status_exception=false)
            completed = utc_clock()
            completed_ns = monotonic_clock()
            response_received = true
            if evidence_root !== nothing
                receipt = LiveObservationEvidence.capture_response!(evidence_root, resp;
                    request_started_utc=started, receipt_completed_utc=completed,
                    monotonic_started_ns=started_ns, monotonic_completed_ns=completed_ns,
                    consumer_source_sha256=LIVE_VERIFY_SOURCE_SHA256)
                receipt_ref === nothing || (receipt_ref[] = receipt)
                record = LiveObservationEvidence.load_receipt(evidence_root, receipt)
                LiveObservationEvidence.receipt_clock_eligible(record) ||
                    throw(ArgumentError("Kyoto Dst response retained with ineligible actual clocks"))
            end
            resp.status == 200 || error("Kyoto Dst HTTP status $(resp.status)")
            rows = JSON.parse(SolarSINDy.without_padding(String(resp.body)); duplicate_keys=:error)
            rows isa AbstractVector || error("Kyoto Dst response is not an array")
            times = DateTime[]; dst = Float64[]
            observations = Dict{DateTime,Float64}()
            ambiguous = Set{DateTime}()
            for r in rows
                r isa AbstractDict || continue
                tt = get(r, :time_tag, nothing)
                tt isa AbstractString || continue
                t = tryparse(DateTime, chopsuffix(String(tt), "Z"))
                (t === nothing || floor(t, Hour) != t) && continue
                dv = get(r, :dst, nothing)
                v = dv === nothing ? nothing : tryparse(Float64, string(dv))
                (v === nothing || !isfinite(v) || abs(v) > SolarSINDy.DST_SENTINEL_ABS) && continue
                if haskey(observations, t)
                    # Nothing shows which value is right. The hour is neither a start value nor an outcome.
                    observations[t] == v || push!(ambiguous, t)
                    continue
                end
                observations[t] = v
                push!(times, t); push!(dst, v)
            end
            if !isempty(ambiguous)
                @warn "Kyoto Dst hours with two different values were left out" hours=sort!(collect(ambiguous))
                keep = map(t -> !(t in ambiguous), times)
                times, dst = times[keep], dst[keep]
            end
            isempty(dst) && error("Kyoto Dst feed returned no finite values")
            return times, dst
        catch e
            e isa InterruptException && rethrow()
            if evidence_root !== nothing && !response_received
                completed = utc_clock()
                completed_ns = monotonic_clock()
                # A thrown status error may still contain actual response bytes.
                # A transport error has no received body and is recorded as such.
                response = hasproperty(e, :response) ? getproperty(e, :response) : nothing
                receipt = if response !== nothing && hasproperty(response, :body) && hasproperty(response, :status)
                    LiveObservationEvidence.capture_response!(evidence_root, response;
                        request_started_utc=started, receipt_completed_utc=completed,
                        monotonic_started_ns=started_ns, monotonic_completed_ns=completed_ns,
                        consumer_source_sha256=LIVE_VERIFY_SOURCE_SHA256)
                else
                    LiveObservationEvidence.capture_transport_failure!(evidence_root, e;
                        request_started_utc=started, receipt_completed_utc=completed,
                        monotonic_started_ns=started_ns, monotonic_completed_ns=completed_ns,
                        consumer_source_sha256=LIVE_VERIFY_SOURCE_SHA256)
                end
                receipt_ref === nothing || (receipt_ref[] = receipt)
            end
            last_error = e
            attempt == max_retries && rethrow(e)
            sleep(retry_delay_sec)
        end
    end
    error("Kyoto Dst fetch failed after $max_retries attempts: " * sprint(showerror, last_error))
end

function _dst_lookup(dst_times, dst_vals; verification::Bool=false)
    length(dst_times) == length(dst_vals) ||
        throw(DimensionMismatch("Dst times and values must have equal length"))
    lookup = Dict{DateTime,Float64}()
    for (t, v) in zip(dst_times, dst_vals)
        when = _parse_dt(t)
        if verification
            v isa Real && !(v isa Bool) && isfinite(v) && abs(Float64(v)) <= SolarSINDy.DST_SENTINEL_ABS ||
                throw(ArgumentError("invalid Kyoto Dst observation at $when"))
        end
        value = Float64(v)
        if haskey(lookup, when)
            old = lookup[when]
            old == value || isequal(old, value) ||
                throw(ArgumentError("conflicting Kyoto Dst values at $when"))
        end
        lookup[when] = value
    end
    return lookup
end

function _window(df::DataFrame, t0::DateTime, t1::DateTime)
    mask = (df.time_tag .>= t0) .& (df.time_tag .< t1)
    return df[mask, :]
end

function _finite_mean(v, default::Float64)
    vals = Float64[Float64(x) for x in v if isfinite(Float64(x))]
    return isempty(vals) ? default : mean(vals)
end

const LIVE_MIN_HOURLY_DRIVER_SAMPLES = SolarSINDy.MIN_HOURLY_DRIVER_SAMPLES
# Source-clock skew band. Below the tolerance a future-dated feed sample is not even remarked on;
# between the tolerance and the sanity limit it is reported and the post-issue samples are excluded
# as non-causal; beyond the sanity limit the timestamps no longer describe the same clock as the
# issue time and issuance fails closed. Both are env-overridable in whole minutes so an operator can
# tighten (or, on a host with known drift, widen) the band without a code change.
#
# These are resolved at load time, so a malformed value must NOT abort the load: this file is the
# engine behind the supervised daemon, and one typo in a launchd EnvironmentVariables entry would
# otherwise turn every restart into a 60 s crash loop that issues nothing. A bad value is reported
# and the documented default is used instead — the daemon keeps forecasting on the shipped band.
# Install time is where a typo is fatal: `deploy/install_launchd.sh` rejects a non-numeric or
# inconsistent pair before it can be written into a plist.
const LIVE_FUTURE_CLOCK_TOLERANCE_DEFAULT_MIN = 2
const LIVE_MAX_FUTURE_CLOCK_SKEW_DEFAULT_MIN = 15

function _live_minutes_from_env(name::AbstractString, default::Int)
    default >= 0 || throw(ArgumentError("default must be a nonnegative number of minutes"))
    haskey(ENV, name) || return Minute(default)
    raw = ENV[name]
    parsed = tryparse(Int, strip(raw))
    if parsed === nothing || parsed < 0
        @warn "ignoring $name: expected a nonnegative whole number of minutes; " *
              "continuing on the documented default" value=repr(raw) default_minutes=default
        return Minute(default)
    end
    return Minute(parsed)
end

# Resolve the band as a pair: the sanity limit must not sit below the tolerance, or the "report and
# exclude" band would be empty and a mildly future-dated sample would fail issuance closed. An
# inconsistent pair falls back to BOTH documented defaults rather than widening the sanity limit to
# match, because widening relaxes the fail-closed guard the operator never asked to relax.
function _live_clock_skew_band()
    tolerance = _live_minutes_from_env(
        "LIVE_FUTURE_CLOCK_TOLERANCE_MIN", LIVE_FUTURE_CLOCK_TOLERANCE_DEFAULT_MIN,
    )
    limit = _live_minutes_from_env(
        "LIVE_MAX_FUTURE_CLOCK_SKEW_MIN", LIVE_MAX_FUTURE_CLOCK_SKEW_DEFAULT_MIN,
    )
    if limit < tolerance
        @warn "ignoring the configured source-clock skew band: " *
              "LIVE_MAX_FUTURE_CLOCK_SKEW_MIN is below LIVE_FUTURE_CLOCK_TOLERANCE_MIN; " *
              "continuing on the documented defaults" tolerance limit
        return (tolerance=Minute(LIVE_FUTURE_CLOCK_TOLERANCE_DEFAULT_MIN),
                limit=Minute(LIVE_MAX_FUTURE_CLOCK_SKEW_DEFAULT_MIN))
    end
    return (tolerance=tolerance, limit=limit)
end

const _LIVE_CLOCK_SKEW_BAND = _live_clock_skew_band()
const LIVE_FUTURE_CLOCK_TOLERANCE = _LIVE_CLOCK_SKEW_BAND.tolerance
const LIVE_MAX_FUTURE_CLOCK_SKEW = _LIVE_CLOCK_SKEW_BAND.limit
const LIVE_MAX_SOLAR_WIND_AGE_HOURS = 6.0
const LIVE_MAX_DST_ANCHOR_LAG_STEPS = 1
const LIVE_WARN_SOLAR_WIND_AGE_HOURS = 2.0

function _finite_mean(v, default::Float64, min_samples::Int)
    min_samples >= 1 || throw(ArgumentError("min_samples must be at least 1"))
    vals = Float64[Float64(x) for x in v if !ismissing(x) && isfinite(Float64(x))]
    return length(vals) < min_samples ? default : mean(vals)
end

function _drivers_for_window(plasma::DataFrame, mag::DataFrame,
                             t0::DateTime, t1::DateTime;
                             fallback=nothing, min_samples::Int=1)
    if fallback === nothing
        v0, n0, bz0, by0 = 400.0, 5.0, 0.0, 0.0
    else
        v0, n0, bz0, by0 = fallback.V, fallback.n, fallback.Bz, fallback.By
    end

    p = _window(plasma, t0, t1)
    m = _window(mag, t0, t1)
    V = _finite_mean(p.speed, v0, min_samples)
    n = _finite_mean(p.density, n0, min_samples)
    Bz = _finite_mean(m.bz_gsm, bz0, min_samples)
    By = _finite_mean(m.by_gsm, by0, min_samples)
    Pdyn = dynamic_pressure(n, V)
    return (; V, n, Bz, By, Pdyn)
end

function _window_finite_count(df::DataFrame, col::Symbol, t0::DateTime, t1::DateTime)
    w = _window(df, t0, t1)
    String(col) in names(w) || return 0
    return count(x -> !ismissing(x) && isfinite(Float64(x)), w[!, col])
end

"""
    _step_driver_fallback(plasma, mag, source_hour)

True when any driver in the intermediate forecast hour
`[source_hour, source_hour+1h)` has fewer than the operational minimum number of
finite samples. In that case the hourly mean is not observationally supported
and the rollout must use its explicit fallback policy. Pure, so the coverage
decision is testable without live feeds.
"""
function _step_driver_fallback(plasma::DataFrame, mag::DataFrame, source_hour::DateTime)
    src_end = source_hour + Hour(1)
    return any(<(LIVE_MIN_HOURLY_DRIVER_SAMPLES), (
        _window_finite_count(plasma, :speed, source_hour, src_end),
        _window_finite_count(mag, :bz_gsm, source_hour, src_end),
        _window_finite_count(plasma, :density, source_hour, src_end),
        _window_finite_count(mag, :by_gsm, source_hour, src_end),
    ))
end

"""
    _driver_gap_status(n_speed_finite, n_bz_finite[, n_density_finite, n_by_finite])

Classify solar-wind coverage of the trailing forecast window over all four
drivers that `_drivers_for_window` would otherwise silently replace with quiet
defaults (speed→400, density→5, Bz→0, By→0). Matches the documented safety
contract: `:hard` (refuse to issue) when speed or Bz has fewer than the required
samples, because fabricating either primary driver can under-warn during a fast
storm; `:partial` (issue but flag) when only density or By is under-covered; and
`:ok` when all four meet the sample floor. Density and By default to the
operational floor so two-argument callers retain their primary-driver meaning.
Pure function so the data-gap decision is unit-testable without live feeds.
"""
function _driver_gap_status(n_speed_finite::Int, n_bz_finite::Int,
                            n_density_finite::Int=LIVE_MIN_HOURLY_DRIVER_SAMPLES,
                            n_by_finite::Int=LIVE_MIN_HOURLY_DRIVER_SAMPLES;
                            min_samples::Int=LIVE_MIN_HOURLY_DRIVER_SAMPLES)
    min_samples >= 1 || throw(ArgumentError("min_samples must be at least 1"))
    all(>=(0), (n_speed_finite, n_bz_finite, n_density_finite, n_by_finite)) ||
        throw(ArgumentError("driver sample counts must be nonnegative"))
    (n_speed_finite < min_samples || n_bz_finite < min_samples) && return :hard
    (n_density_finite < min_samples || n_by_finite < min_samples) && return :partial
    return :ok
end

# Atomic CSV write: write and fsync a sibling .tmp before the same-filesystem
# rename, so readers see either the old complete file or the new complete file.
function _durable_flush(io::IO)
    flush(io)
    rc = Sys.iswindows() ?
         ccall(:_commit, Cint, (Cint,), fd(io)) :
         ccall(:fsync, Cint, (Cint,), fd(io))
    systemerror("durable file flush", rc != 0)
    return nothing
end

function _sync_file(path::AbstractString)
    open(path, "a") do io
        _durable_flush(io)
    end
    return path
end

function _sync_parent_directory(path::AbstractString)
    Sys.iswindows() && return nothing
    parent = dirname(path)
    isempty(parent) && (parent = ".")
    open(parent, "r") do io
        rc = ccall(:fsync, Cint, (Cint,), fd(io))
        systemerror("durable directory flush", rc != 0)
    end
    return nothing
end

function _live_require_regular_target(path::AbstractString)
    islink(path) && throw(ArgumentError(
        "operational output target must not be a symbolic link: $path",
    ))
    ispath(path) && !isfile(path) && throw(ArgumentError(
        "operational output target exists but is not a regular file: $path",
    ))
    return path
end

function _live_atomic_replace(source::AbstractString, target::AbstractString)
    isfile(source) && !islink(source) || throw(ArgumentError(
        "operational replacement source must be a regular non-symlink file: $source",
    ))
    _live_require_regular_target(target)
    Base.Filesystem.rename(source, target)
    isfile(target) && !islink(target) || throw(ErrorException(
        "operational replacement did not install a regular file: $target",
    ))
    return target
end

# Buffer the bytes before parsing: a memory-mapped read pins the source file, which blocks the
# atomic retention/rewrite path on filesystems that lock mapped files.
_csv_rows(path::AbstractString; kwargs...) = CSV.Rows(IOBuffer(read(path)); kwargs...)

function _atomic_csv(path::AbstractString, table)
    parent = dirname(abspath(path))
    mkpath(parent)
    _live_require_regular_target(path)
    tmp, io = mktemp(parent; cleanup=false)
    close(io)
    try
        write_table(tmp, table)
        _sync_file(tmp)
        _live_atomic_replace(tmp, path)
        _sync_parent_directory(path)
    catch
        isfile(tmp) && rm(tmp; force=true)
        rethrow()
    end
    return table
end

function _atomic_json(path::AbstractString, value)
    parent = dirname(abspath(path))
    mkpath(parent)
    _live_require_regular_target(path)
    tmp, initial_io = mktemp(parent; cleanup=false)
    close(initial_io)
    try
        open(tmp, "w") do io
            JSON.json(io, value)
            _durable_flush(io)
        end
        _live_atomic_replace(tmp, path)
        _sync_parent_directory(path)
    catch
        isfile(tmp) && rm(tmp; force=true)
        rethrow()
    end
    return value
end

function _write_subhour_trajectory!(payload::Function, path::AbstractString,
                                    appended::Bool)
    appended || return false
    _atomic_json(path, payload())
    return true
end

const L1_DIST_KM = 1.5e6   # L1 standoff [km]; solar-wind transit lag to Earth = L1_DIST_KM / V / 3600 h
const OPERATIONAL_TAIL_TAU0_H = 3.0
const OPERATIONAL_TAIL_R0_NT_PER_H = 7.5
const OPERATIONAL_TAIL_TAU_MAX_H = 48.0
const OPERATIONAL_EXTREME_INERTIA_DST_NT = -240.0
const OPERATIONAL_EXTREME_INERTIA_MAX_H = 2
const OPERATIONAL_RAPID_DEEPENING_RATE_NT_PER_H = -15.0
const OPERATIONAL_RATE_PROJECTION_FACTOR = 0.375
const OPERATIONAL_RATE_PROJECTION_EXTREME_RATE_NT_PER_H = -60.0
const OPERATIONAL_RATE_PROJECTION_MAX_DROP_NT = 50.0
const OPERATIONAL_RATE_PROJECTION_EXTREME_MAX_DROP_NT = 120.0
const OPERATIONAL_ONE_HOUR_INERTIA_WEIGHT = 0.75
const OPERATIONAL_STATE_INERTIA_H1_QUIET_WEIGHT = 0.75
const OPERATIONAL_STATE_INERTIA_H1_DEEPENING_WEIGHT = 0.0
const OPERATIONAL_STATE_INERTIA_H2_QUIET_WEIGHT = 0.625
const OPERATIONAL_STATE_INERTIA_H3_QUIET_WEIGHT = 0.875
const OPERATIONAL_STATE_INERTIA_QUIET_DST_NT = -30.0
const OPERATIONAL_STATE_INERTIA_DEEPENING_LO_NT_PER_H = -15.0
const OPERATIONAL_STATE_INERTIA_DEEPENING_HI_NT_PER_H = -5.0
const OPERATIONAL_SERVED_TAIL_VERSION = "inertial-sindy+sindy20x11+L1A+Bregime+Rprojection+H1inertia+Sinertia+Pinertia"
const SINDY_CORE_SERVED_TAIL_VERSION = "sindy-core+L1A+Bregime"
const OPERATIONAL_DRIVER_ASSUMPTION = "ballistically_propagated_l1_then_regime_aware_relaxation_then_rate_projection_then_one_hour_inertia_blend_then_state_inertia_then_extreme_inertia_guard"
const SINDY_CORE_DRIVER_ASSUMPTION = "ballistically_propagated_l1_then_regime_aware_relaxation"
# Served product: the whole inertial-SINDy operator followed by the fitted static regime stack over the six
# point components. `OPERATIONAL_SERVED_TAIL_VERSION` remains the label of a row whose stack stage could not
# act, so the log never claims a stage that did not run.
const STATIC_STACK_SERVED_TAIL_VERSION = STATIC_STACK_SERVED_IDENTITY
const STATIC_STACK_DRIVER_ASSUMPTION = STATIC_STACK_SERVED_DRIVER_ASSUMPTION
# A staged run may serve weights whose digest is not pinned. The center really is a stack center, so
# the row keeps the stack driver assumption, but the identity must not claim the fitted stack the
# published label names: this string is deliberately outside the accepted set of both the dashboard
# and the readiness audit, so an unpinned configuration fails closed instead of passing as product.
const STATIC_STACK_UNPINNED_SERVED_TAIL_VERSION = STATIC_STACK_SERVED_IDENTITY * "+unpinned"
# Served product: the super-learner ten-expert super-learner with the SINDy-family mass floor, which counts
# the fixed static stack among the family and takes it as an expert rather than as a minimum. The
# stack label remains the label of a cycle whose super-learner stage could not act, and the inertial-SINDy label remains
# the label of a cycle that also lost the stack, so the log always names the stage that actually
# produced the center.
const SUPERLEARNER_SERVED_TAIL_VERSION = SUPERLEARNER_SERVED_IDENTITY
const SUPERLEARNER_DRIVER_ASSUMPTION = SUPERLEARNER_SERVED_DRIVER_ASSUMPTION
# Separately identified interval shadow selected by the 2026-08-25 A3 causal replay. It never
# supplies the served band, the severity center, the watch edge or the served product identity.
const SUPERLEARNER_CALIBRATION_SHADOW_VERSION =
    "superlearner_e-cal-shadow-A3+median24+width1h1.50+widthOther1.20+warm30"
const SUPERLEARNER_CALIBRATION_SHADOW_CONFIG_SHA256 =
    "31d67e5077ae6fe69cee133fa07dceec3aa639903a17861d179d3877ed0c21af"
const SUPERLEARNER_CALIBRATION_SHADOW_SERVED_MANIFEST_SHA256 =
    "057aec0df488314cd682e212e9ba64233e2674a7c641d68b72aa729982093ede"
const SUPERLEARNER_CALIBRATION_SHADOW_WINDOW = 24
const SUPERLEARNER_CALIBRATION_SHADOW_WARMUP = 30

function _superlearner_calibration_shadow_width_scale(model_steps::Integer)
    model_steps == 1 && return 1.50
    model_steps in SUPERLEARNER_SERVING_MODEL_STEPS && return 1.20
    throw(ArgumentError("unsupported super-learner calibration-shadow model step: $model_steps"))
end

function _served_driver_assumption(model_version::AbstractString)
    canonical = canonical_operational_model_version(model_version)
    canonical == OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION && return OPERATIONAL_DRIVER_ASSUMPTION
    canonical == OPERATIONAL_SINDY_CORE_MODEL_VERSION && return SINDY_CORE_DRIVER_ASSUMPTION
    throw(ArgumentError("unsupported served model version: $model_version"))
end

function _blend_drivers(frac::Real, measured, recent)
    f = clamp(Float64(frac), 0.0, 1.0)
    V = f * measured.V + (1 - f) * recent.V
    n = f * measured.n + (1 - f) * recent.n
    return (
        V=V,
        Bz=f * measured.Bz + (1 - f) * recent.Bz,
        By=f * measured.By + (1 - f) * recent.By,
        n=n,
        Pdyn=dynamic_pressure(n, V),
    )
end

function _operational_tail_tau(dst_rate_nt_per_h::Real;
                      tau0::Real=OPERATIONAL_TAIL_TAU0_H,
                      r0::Real=OPERATIONAL_TAIL_R0_NT_PER_H,
                      tau_max::Real=OPERATIONAL_TAIL_TAU_MAX_H)
    rate = Float64(dst_rate_nt_per_h)
    scale = 1.0 + (isfinite(rate) ? max(0.0, -rate) / Float64(r0) : 0.0)
    return min(Float64(tau_max), Float64(tau0) * scale)
end

function _relaxed_tail_driver(last_known, hours_since_l1::Integer, dst_rate_nt_per_h::Real)
    hours_since_l1 <= 0 && return last_known
    tau = _operational_tail_tau(dst_rate_nt_per_h)
    relax = exp(-Float64(hours_since_l1) / tau)
    return (
        V=last_known.V,
        Bz=last_known.Bz * relax,
        By=last_known.By * relax,
        n=last_known.n,
        Pdyn=last_known.Pdyn,
    )
end

function _near_term_extreme_inertia_guard(latest_dst::Real, model_steps::Integer;
                                          threshold::Real=OPERATIONAL_EXTREME_INERTIA_DST_NT,
                                          max_steps::Integer=OPERATIONAL_EXTREME_INERTIA_MAX_H)
    latest = Float64(latest_dst)
    return isfinite(latest) && 0 < model_steps <= max_steps && latest <= Float64(threshold)
end

"""
    _rapid_deepening_projection_guard(pred, latest_dst, model_steps, dst_rate)

Apply the validation-selected causal rate-projection floor during rapid Dst
deepening. The projection continues a fixed fraction of the observed one-hour
rate, while a rate-stratified cap limits how far it may move the model center.
The separate extreme-core inertia guard remains authoritative at 1–2 h.
"""
function _rapid_deepening_projection_guard(
    pred::Real,
    latest_dst::Real,
    model_steps::Integer,
    dst_rate_nt_per_h::Real;
    activation_rate::Real=OPERATIONAL_RAPID_DEEPENING_RATE_NT_PER_H,
    factor::Real=OPERATIONAL_RATE_PROJECTION_FACTOR,
    extreme_rate::Real=OPERATIONAL_RATE_PROJECTION_EXTREME_RATE_NT_PER_H,
    max_drop::Real=OPERATIONAL_RATE_PROJECTION_MAX_DROP_NT,
    extreme_max_drop::Real=OPERATIONAL_RATE_PROJECTION_EXTREME_MAX_DROP_NT,
)
    point = Float64(pred)
    latest = Float64(latest_dst)
    rate = Float64(dst_rate_nt_per_h)
    all(isfinite, (point, latest, rate)) || return point
    model_steps > 0 || return point
    rate < Float64(activation_rate) || return point
    cap = rate <= Float64(extreme_rate) ? Float64(extreme_max_drop) : Float64(max_drop)
    cap >= 0.0 || throw(ArgumentError("rate-projection caps must be nonnegative"))
    projection = latest + Float64(factor) * model_steps * rate
    guarded = min(point, max(point - cap, projection))
    return clamp(guarded, -2000.0, 50.0)
end

"""
    _one_hour_inertia_blend(pred, latest_dst, model_steps)

Shrink only the one-hour inertial-SINDy center toward causal persistence. The fixed
weight was selected on the broad-replay training/validation partitions;
historical SINDy core is never evaluated or served by this operator.
"""
function _one_hour_inertia_blend(
    pred::Real,
    latest_dst::Real,
    model_steps::Integer;
    weight::Real=OPERATIONAL_ONE_HOUR_INERTIA_WEIGHT,
)
    point = Float64(pred)
    latest = Float64(latest_dst)
    all(isfinite, (point, latest)) || return point
    model_steps == 1 || return point
    0.0 <= Float64(weight) <= 1.0 || throw(ArgumentError(
        "one-hour inertia weight must lie in [0, 1]",
    ))
    return clamp(latest + Float64(weight) * (point - latest), -2000.0, 50.0)
end

"""
    _state_inertia_blend(pred, latest_dst, model_steps, dst_rate)

Apply the validation-selected causal state-inertia safeguard after the general
one-hour blend. Near-quiet one-hour centers receive the least additional
shrinkage among development candidates tied at observational precision, while
moderate issue-time deepening uses persistence. At two and three hours, a
near-quiet issue and near-quiet model center receive a smaller persistence
blend. Historical SINDy core is used only by offline selection gates and is never an
input to this operator.
"""
function _state_inertia_blend(
    pred::Real,
    latest_dst::Real,
    model_steps::Integer,
    dst_rate_nt_per_h::Real;
    h1_quiet_weight::Real=OPERATIONAL_STATE_INERTIA_H1_QUIET_WEIGHT,
    h1_deepening_weight::Real=OPERATIONAL_STATE_INERTIA_H1_DEEPENING_WEIGHT,
    h2_quiet_weight::Real=OPERATIONAL_STATE_INERTIA_H2_QUIET_WEIGHT,
    h3_quiet_weight::Real=OPERATIONAL_STATE_INERTIA_H3_QUIET_WEIGHT,
    quiet_threshold::Real=OPERATIONAL_STATE_INERTIA_QUIET_DST_NT,
    deepening_lo::Real=OPERATIONAL_STATE_INERTIA_DEEPENING_LO_NT_PER_H,
    deepening_hi::Real=OPERATIONAL_STATE_INERTIA_DEEPENING_HI_NT_PER_H,
)
    point = Float64(pred)
    latest = Float64(latest_dst)
    rate = Float64(dst_rate_nt_per_h)
    all(isfinite, (point, latest, rate)) || return point
    weights = Float64[
        h1_quiet_weight, h1_deepening_weight,
        h2_quiet_weight, h3_quiet_weight,
    ]
    all(w -> 0.0 <= w <= 1.0, weights) || throw(ArgumentError(
        "state-inertia weights must lie in [0, 1]",
    ))
    dlo, dhi = Float64(deepening_lo), Float64(deepening_hi)
    dlo < dhi || throw(ArgumentError("state-inertia deepening bounds must be ordered"))
    q = Float64(quiet_threshold)
    weight = if model_steps == 1 && dlo <= rate < dhi
        weights[2]
    elseif model_steps == 1 && latest > q && point > q
        weights[1]
    elseif model_steps == 2 && latest > q && point > q
        weights[3]
    elseif model_steps == 3 && latest > q && point > q
        weights[4]
    else
        return point
    end
    return clamp(latest + weight * (point - latest), -2000.0, 50.0)
end

"Apply the published inertial-SINDy point-center operator in its declared order."
function _apply_inertial_sindy_safeguards(
    pred::Real,
    latest_dst::Real,
    model_steps::Integer,
    dst_rate_nt_per_h::Real;
    apply_rate_guard::Bool=true,
    apply_one_hour_inertia::Bool=true,
    apply_state_inertia::Bool=true,
    apply_extreme_inertia::Bool=true,
)
    # Equation (13) defines z from the projected raw tail-plus-correction
    # center. The rate and inertia maps act on z, not on an unclamped precursor.
    point = clamp(Float64(pred), -2000.0, 50.0)
    apply_rate_guard && (point = _rapid_deepening_projection_guard(
        point, latest_dst, model_steps, dst_rate_nt_per_h,
    ))
    apply_one_hour_inertia && (point = _one_hour_inertia_blend(
        point, latest_dst, model_steps,
    ))
    apply_state_inertia && (point = _state_inertia_blend(
        point, latest_dst, model_steps, dst_rate_nt_per_h,
    ))
    if apply_extreme_inertia && _near_term_extreme_inertia_guard(latest_dst, model_steps)
        return clamp(Float64(latest_dst), -2000.0, 50.0)
    end
    return clamp(point, -2000.0, 50.0)
end

function _shift_interval_to_center(center::Real, reference_center::Real,
                                   reference_ci05::Real, reference_ci95::Real)
    vals = Float64[center, reference_center, reference_ci05, reference_ci95]
    all(isfinite, vals) || throw(ArgumentError(
        "cannot shift non-finite forecast interval: center/reference/ci05/ci95=$(vals)"
    ))
    c, rc, lo, hi = vals
    return (c + (lo - rc), c + (hi - rc))
end

function _served_interval_with_source(ci05::Real, ci95::Real,
                                      interval_source::AbstractString, aci)
    aci === nothing && return (Float64(ci05), Float64(ci95), String(interval_source))
    length(aci) == 2 || throw(ArgumentError("ACI interval must contain exactly two endpoints"))
    lo, hi = Float64(aci[1]), Float64(aci[2])
    (isfinite(lo) && isfinite(hi) && lo <= hi) || throw(ArgumentError(
        "ACI interval must be finite and ordered, got ($lo, $hi)",
    ))
    return (lo, hi, "aci")
end

# Minute (sub-hourly) layer: for a frozen-tail forecast step, drive it with the 1-min L1 wind that PROPAGATES
# into that Earth-hour and is ALREADY measured by issue time. Leakage-safe by construction: the source window is
# capped at `latest_common_sw` (the freshest sample available at issue), so only measured wind enters. Reduces
# to the frozen `recent` driver (== operational) when no measured wind maps into the step (continuity). Blends the
# measured sub-window with the frozen driver by the known fraction f, mirroring the validated sub-hourly-A.
function _subhourly_driver_with_status(plasma::DataFrame, mag::DataFrame,
                                       step_time::DateTime, recent,
                                       latest_common_sw::DateTime;
                                       min_samples::Int=LIVE_MIN_HOURLY_DRIVER_SAMPLES)
    V = max(recent.V, 1.0)
    lag = Millisecond(round(Int, (L1_DIST_KM / V / 3600.0) * 3_600_000))   # transit L1 -> Earth
    src_lo = step_time - Hour(1) - lag
    src_hi = min(step_time - lag, latest_common_sw)                        # only minutes measured at L1 by issue
    src_hi <= src_lo && return (driver=recent, l1_measured=false)          # nothing measured maps here -> operational/B tail
    counts = (
        _window_finite_count(plasma, :speed, src_lo, src_hi),
        _window_finite_count(mag, :bz_gsm, src_lo, src_hi),
        _window_finite_count(plasma, :density, src_lo, src_hi),
        _window_finite_count(mag, :by_gsm, src_lo, src_hi),
    )
    all(>=(min_samples), counts) || return (driver=recent, l1_measured=false)
    f = clamp(Dates.value(src_hi - src_lo) / 3_600_000.0, 0.0, 1.0)
    meas = _drivers_for_window(
        plasma, mag, src_lo, src_hi; fallback=recent, min_samples=min_samples,
    )
    return (driver=_blend_drivers(f, meas, recent), l1_measured=true)
end

_subhourly_driver(plasma::DataFrame, mag::DataFrame, step_time::DateTime,
                  recent, latest_common_sw::DateTime) =
    _subhourly_driver_with_status(plasma, mag, step_time, recent, latest_common_sw).driver

# Optional legacy diagnostic: integrate the inertial-SINDy base operator at a sub-hour step. This is neither
# a super-learner forecast nor a validated sub-hour product: Dst is published hourly and the sparse equation
# was fitted on hourly data. Operational issuance leaves this diagnostic disabled, and the dashboard
# uses only the issued target-hour centers.
function _fork_forecast_state(template::ForecastState, t0::DateTime, dst0::Real;
                              dt::Real=template.dt)
    # The library and coefficient arrays are immutable during forecasting, so all
    # horizon states can share them. Only clock, Dst, and history are per forecast.
    return ForecastState(
        t0, Float64(dst0), template.lib, template.ξ_primary, template.ξ_ensemble,
        Float64(dt), ForecastResult[],
    )
end

function _subhour_trajectory(template::ForecastState,
                             latest_dst_time::DateTime, anchor_dst_star::Float64,
                             plasma::DataFrame, mag::DataFrame, recent,
                             latest_common_sw::DateTime, inertial_sindy_correction;
                             dst_rate_nt_per_h::Real=0.0,
                             window_h::Int=6, substeps::Int=4)
    st = _fork_forecast_state(template, latest_dst_time, anchor_dst_star;
                              dt=1.0 / substeps)
    pts = NamedTuple[]
    correction = ismissing(inertial_sindy_correction) ? 0.0 : Float64(inertial_sindy_correction)
    last_known = recent
    hours_since_l1 = 0
    for k in 1:window_h
        step_time = latest_dst_time + Hour(k)
        s = _subhourly_driver_with_status(
            plasma, mag, step_time, recent, latest_common_sw,
        )
        drv = if s.l1_measured
            hours_since_l1 = 0
            last_known = s.driver
        else
            hours_since_l1 += 1
            _relaxed_tail_driver(last_known, hours_since_l1, dst_rate_nt_per_h)
        end
        for s in 1:substeps
            t = latest_dst_time + Millisecond(round(Int, ((k - 1) + s / substeps) * 3_600_000))
            res = step_forecast!(st, t, drv.V, drv.Bz, drv.By, drv.n, drv.Pdyn)
            # Eq. (13) projection Π_[-2000,50] on the display trajectory point (per-step target-time Pdyn).
            push!(pts, (t=string(t), dst=clamp(_dst_from_dst_star(res.dst_predicted, drv.Pdyn) + correction, -2000.0, 50.0)))
        end
    end
    return pts
end

include(joinpath(@__DIR__, "live_log_lock.jl"))

const _LIVE_STATE_VERSION = 3
const _LIVE_STATE_TAIL_BYTES = 4096
# Exact O(1) duplicate lookup for the most recently appended unresolved rows.
# Older unresolved identities remain authoritative in the CSV and are streamed
# only when a caller retries an identity outside this operational cache.
const _LIVE_PENDING_CACHE_LIMIT = 512
const _LIVE_ACI_STREAM_LIMIT = 32

_live_state_path(log_path::AbstractString) = string(log_path, ".state.json")
_append_transaction_path(log_path::AbstractString) = string(log_path, ".append.json")
_retention_transaction_path(log_path::AbstractString) = string(log_path, ".retention.json")
_retention_table_path(log_path::AbstractString) = string(log_path, ".retention.csv")

function _tail_digest(path::AbstractString; upto::Integer=filesize(path))
    stop = Int(upto)
    0 <= stop <= filesize(path) || throw(ArgumentError("invalid digest boundary $stop for $path"))
    count = min(stop, _LIVE_STATE_TAIL_BYTES)
    bytes = open(path, "r") do io
        seek(io, stop - count)
        read(io, count)
    end
    return bytes2hex(sha256(bytes))
end

function _log_fingerprint(path::AbstractString)
    st = stat(path)
    return Dict{String,Any}(
        "size" => Int(st.size),
        "mtime" => Float64(st.mtime),
        "device" => string(st.device),
        "inode" => string(st.inode),
        "tail_sha256" => _tail_digest(path),
    )
end

function _pending_key(issue, target, model)
    issue_hour = _floor_hour(_parse_dt(issue))
    return string(issue_hour, '\x1f', _parse_dt(target), '\x1f', String(model))
end

function _incoming_pending_key(row::DataFrame)
    nrow(row) == 1 || throw(ArgumentError("forecast append requires exactly one row"))
    required = (:issue_time_utc, :target_time_utc, :model_version)
    all(String(c) in names(row) for c in required) || return nothing
    any(ismissing(row[1, c]) for c in required) && return nothing
    return _pending_key(row[1, :issue_time_utc], row[1, :target_time_utc],
                        row[1, :model_version])
end

function _csv_pending_key(csv_row, columns::Set{Symbol})
    required = (:issue_time_utc, :target_time_utc, :model_version,
                :observation_dst_nt)
    all(in(columns), required) || return nothing
    ismissing(getproperty(csv_row, :observation_dst_nt)) || return nothing
    vals = (getproperty(csv_row, :issue_time_utc),
            getproperty(csv_row, :target_time_utc),
            getproperty(csv_row, :model_version))
    any(ismissing, vals) && return nothing
    return _pending_key(vals...)
end

function _new_live_state(path::AbstractString, columns, row_count::Integer, pending;
                         pending_cache_complete::Bool=true,
                         streams=Dict{String,Any}(),
                         has_current_model::Bool=false,
                         has_historical_model::Bool=false,
                         has_ambiguous_model::Bool=false)
    return Dict{String,Any}(
        "version" => _LIVE_STATE_VERSION,
        "fingerprint" => _log_fingerprint(path),
        "columns" => String.(columns),
        "row_count" => Int(row_count),
        "pending" => Dict{String,Any}(String(k) => Int(v) for (k, v) in pairs(pending)),
        "pending_cache_complete" => pending_cache_complete,
        "aci_streams" => streams,
        "has_current_model" => has_current_model,
        "has_historical_model" => has_historical_model,
        "has_ambiguous_model" => has_ambiguous_model,
    )
end

function _state_matches_log(state, path::AbstractString)
    state isa AbstractDict || return false
    get(state, "version", nothing) == _LIVE_STATE_VERSION || return false
    get(state, "fingerprint", nothing) == _log_fingerprint(path) || return false
    columns = get(state, "columns", nothing)
    pending = get(state, "pending", nothing)
    streams = get(state, "aci_streams", nothing)
    pending_cache_complete = get(state, "pending_cache_complete", nothing)
    row_count = get(state, "row_count", nothing)
    has_current_model = get(state, "has_current_model", nothing)
    has_historical_model = get(state, "has_historical_model", nothing)
    has_ambiguous_model = get(state, "has_ambiguous_model", nothing)
    columns isa AbstractVector || return false
    all(c -> c isa AbstractString, columns) || return false
    pending isa AbstractDict || return false
    pending_cache_complete isa Bool || return false
    streams isa AbstractDict || return false
    row_count isa Integer && row_count >= 0 || return false
    has_current_model isa Bool || return false
    has_historical_model isa Bool || return false
    has_ambiguous_model isa Bool || return false
    all(v -> v isa Integer && 1 <= v <= row_count, values(pending)) || return false
    length(pending) <= _LIVE_PENDING_CACHE_LIMIT || return false
    length(streams) <= _LIVE_ACI_STREAM_LIMIT || return false
    return true
end

function _update_model_flags!(flags::AbstractDict, value)
    if ismissing(value) || isempty(strip(String(value)))
        flags["has_ambiguous_model"] = true
        return flags
    end
    canonical = canonical_operational_model_version(strip(String(value)))
    if canonical == OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION
        flags["has_current_model"] = true
    elseif canonical == OPERATIONAL_SINDY_CORE_MODEL_VERSION
        flags["has_historical_model"] = true
    else
        flags["has_ambiguous_model"] = true
    end
    return flags
end

function _model_flags(df::DataFrame)
    flags = Dict{String,Any}(
        "has_current_model" => false,
        "has_historical_model" => false,
        "has_ambiguous_model" => false,
    )
    if String(:model_version) ∉ names(df)
        nrow(df) > 0 && (flags["has_ambiguous_model"] = true)
        return flags
    end
    for value in df[!, :model_version]
        _update_model_flags!(flags, value)
    end
    return flags
end

function _read_live_state(path::AbstractString)
    state_path = _live_state_path(path)
    isfile(state_path) || return nothing
    try
        envelope = JSON.parse(read(state_path, String); dicttype=Dict{String,Any})
        payload = get(envelope, "payload", nothing)
        checksum = get(envelope, "sha256", nothing)
        payload isa AbstractString || return nothing
        checksum isa AbstractString || return nothing
        bytes2hex(sha256(Vector{UInt8}(payload))) == checksum || return nothing
        return JSON.parse(String(payload); dicttype=Dict{String,Any})
    catch e
        e isa InterruptException && rethrow()
        return nothing
    end
end

function _write_live_state!(path::AbstractString, state)
    state["fingerprint"] = _log_fingerprint(path)
    payload = JSON.json(state)
    envelope = Dict{String,Any}(
        "sha256" => bytes2hex(sha256(Vector{UInt8}(payload))),
        "payload" => payload,
    )
    _atomic_json(_live_state_path(path), envelope)
    return state
end

function _cache_pending!(pending::AbstractDict, key::String, row_idx::Integer,
                         complete::Bool)
    if !haskey(pending, key) && length(pending) >= _LIVE_PENDING_CACHE_LIMIT
        oldest_key = first(keys(pending))
        oldest_row = Int(pending[oldest_key])
        for (candidate, candidate_row) in pairs(pending)
            if Int(candidate_row) < oldest_row
                oldest_key = candidate
                oldest_row = Int(candidate_row)
            end
        end
        delete!(pending, oldest_key)
        complete = false
    end
    pending[key] = Int(row_idx)
    return complete
end

function _rebuild_live_state(path::AbstractString)
    rows = _csv_rows(path; strict=true, reusebuffer=true)
    columns = Symbol.(names(rows))
    column_set = Set(columns)
    pending = Dict{String,Int}()
    pending_cache_complete = true
    row_count = 0
    flags = Dict{String,Any}(
        "has_current_model" => false,
        "has_historical_model" => false,
        "has_ambiguous_model" => false,
    )
    for csv_row in rows
        row_count += 1
        if :model_version in column_set
            _update_model_flags!(flags, getproperty(csv_row, :model_version))
        else
            flags["has_ambiguous_model"] = true
        end
        key = _csv_pending_key(csv_row, column_set)
        if key !== nothing && !haskey(pending, key)
            pending_cache_complete = _cache_pending!(pending, key, row_count,
                                                      pending_cache_complete)
        end
    end
    return _new_live_state(path, columns, row_count, pending;
                           pending_cache_complete=pending_cache_complete,
                           has_current_model=Bool(flags["has_current_model"]),
                           has_historical_model=Bool(flags["has_historical_model"]),
                           has_ambiguous_model=Bool(flags["has_ambiguous_model"]))
end

function _find_pending_row(path::AbstractString, wanted_key::String)
    rows = _csv_rows(path; strict=true, reusebuffer=true)
    columns = Set(Symbol.(names(rows)))
    for (row_idx, row) in enumerate(rows)
        _csv_pending_key(row, columns) == wanted_key && return row_idx
    end
    return nothing
end

function _load_or_rebuild_live_state!(path::AbstractString)
    state = _read_live_state(path)
    if state === nothing || !_state_matches_log(state, path)
        state = _rebuild_live_state(path)
        _write_live_state!(path, state)
    end
    return state
end

function _project_row(source, schema::Tuple, available::Set{Symbol})
    T = NamedTuple{schema}
    return T(ntuple(i -> begin
        col = schema[i]
        col in available ? getproperty(source, col) : missing
    end, length(schema)))
end

function _project_row(row::DataFrame, schema::Tuple)
    available = Set(Symbol.(names(row)))
    T = NamedTuple{schema}
    return T(ntuple(i -> begin
        col = schema[i]
        col in available ? row[1, col] : missing
    end, length(schema)))
end

function _append_row_bytes(path::AbstractString, bytes::Vector{UInt8})
    open(path, "a") do io
        write(io, bytes)
        _durable_flush(io)
    end
    return nothing
end

# Retention owns two files, so its write-ahead receipt must be recovered before any subsequent
# append or observation rewrite. File identity distinguishes the original and installed hot logs
# even when repeated forecast occurrences have identical contents.
function _retention_prefix_sha256(io::IO, count::Integer, path::AbstractString)
    count >= 0 || error("invalid retention digest boundary at $path")
    ctx = SHA.SHA2_256_CTX()
    remaining = count
    while remaining > 0
        requested = min(remaining, 64 * 1024)
        bytes = read(io, requested)
        length(bytes) == requested || error(
            "retention file ended while hashing $path; expected $requested bytes, read $(length(bytes))",
        )
        SHA.update!(ctx, bytes)
        remaining -= length(bytes)
    end
    return bytes2hex(SHA.digest!(ctx))
end

function _retention_prefix_sha256(path::AbstractString, count::Integer)
    count >= 0 || error("invalid retention digest boundary at $path")
    count == 0 && return bytes2hex(sha256(UInt8[]))
    isfile(path) && filesize(path) >= count || error("retention file is truncated at $path")
    return open(io -> _retention_prefix_sha256(io, count, path), path, "r")
end

function _retention_file_receipt(path::AbstractString)
    st = stat(path)
    return Dict{String,Any}(
        "size" => Int(st.size), "device" => string(st.device), "inode" => string(st.inode),
        "sha256" => _retention_prefix_sha256(path, st.size),
    )
end

function _retention_file_matches(path::AbstractString, receipt)
    isfile(path) && !islink(path) || return false
    receipt isa AbstractDict || return false
    st = stat(path)
    get(receipt, "size", nothing) == st.size || return false
    get(receipt, "device", nothing) == string(st.device) || return false
    get(receipt, "inode", nothing) == string(st.inode) || return false
    return get(receipt, "sha256", nothing) == _retention_prefix_sha256(path, st.size)
end

function _clear_retention_transaction!(path::AbstractString)
    staged = _retention_table_path(path)
    isfile(staged) && rm(staged)
    rm(_retention_transaction_path(path))
    _sync_parent_directory(path)
    return nothing
end

function _recover_retention_transaction!(log_path::AbstractString)
    path = abspath(log_path)
    transaction_path = _retention_transaction_path(path)
    isfile(transaction_path) || return 0
    _live_require_regular_target(transaction_path)
    isfile(_append_transaction_path(path)) && error(
        "conflicting append and retention transactions at $path; inspect both receipts before retrying",
    )
    transaction = try
        JSON.parse(read(transaction_path, String); dicttype=Dict{String,Any})
    catch e
        e isa InterruptException && rethrow()
        error("corrupt forecast retention transaction $transaction_path: $(sprint(showerror, e))")
    end
    get(transaction, "version", nothing) == 1 || error(
        "unsupported forecast retention transaction in $transaction_path",
    )
    pruned_rows = get(transaction, "pruned_rows", nothing)
    index = get(transaction, "archive_index", nothing)
    pre_size = get(transaction, "archive_pre_size", nothing)
    pruned_rows isa Integer && pruned_rows > 0 || error("invalid retention row count")
    index isa Integer && index >= 0 || error("invalid retention archive index")
    pre_size isa Integer && pre_size >= 0 || error("invalid retention archive boundary")
    archive = joinpath(dirname(path), "archive", index == 0 ?
        "live_forecast_log_archive.csv" : "live_forecast_log_archive.$index.csv")
    manifest_path = string(archive, ".manifest.json")
    staged = _retention_table_path(path)
    for target in (path, staged, archive, manifest_path)
        _live_require_regular_target(target)
    end
    before = get(transaction, "pre_log", nothing)
    after = get(transaction, "post_log", nothing)
    original = _retention_file_matches(path, before)
    installed = _retention_file_matches(path, after)
    original || installed || error(
        "forecast log changed outside pending retention at $path; inspect $transaction_path before retrying",
    )
    (original || isfile(staged)) && !_retention_file_matches(staged, after) && error(
        "staged retention table is missing or changed at $staged; inspect $transaction_path before retrying",
    )
    payload = try
        hex2bytes(transaction["archive_hex"])
    catch e
        e isa InterruptException && rethrow()
        error("invalid archive payload in $transaction_path: $(sprint(showerror, e))")
    end
    bytes2hex(sha256(payload)) == get(transaction, "archive_sha256", nothing) ||
        error("retention archive payload checksum mismatch in $transaction_path")
    manifest = get(transaction, "manifest", nothing)
    manifest isa AbstractDict || error("invalid retention manifest in $transaction_path")
    get(manifest, "archive_bytes", nothing) == pre_size + length(payload) ||
        error("retention manifest byte count mismatch in $transaction_path")
    get(manifest, "segment_index", nothing) == index &&
        get(manifest, "last_segment_rows", nothing) == pruned_rows &&
        get(manifest, "last_segment_sha256", nothing) == transaction["archive_sha256"] ||
        error("retention manifest segment receipt mismatch in $transaction_path")
    manifest_ok = if isfile(manifest_path)
        old_digest = get(transaction, "pre_manifest_sha256", nothing)
        _retention_prefix_sha256(manifest_path, filesize(manifest_path)) == old_digest ||
            try
                JSON.parse(read(manifest_path, String); dicttype=Dict{String,Any}) == manifest
            catch e
                e isa InterruptException && rethrow()
                false
            end
    else
        get(transaction, "pre_manifest_sha256", nothing) === nothing
    end
    manifest_ok || error(
        "cold archive manifest changed during retention at $manifest_path; inspect $transaction_path before retrying",
    )
    archive_size = isfile(archive) ? filesize(archive) : 0
    pre_size <= archive_size <= pre_size + length(payload) ||
        error("cold archive size changed during retention at $archive")
    _retention_prefix_sha256(archive, pre_size) == transaction["archive_pre_sha256"] ||
        error("cold archive prefix changed during retention at $archive")
    written = archive_size - pre_size
    if written > 0
        prefix_matches = open(archive, "r") do io
            seek(io, pre_size)
            read(io, written) == @view(payload[1:written])
        end
        prefix_matches || error("cold archive append changed during retention at $archive")
    end
    written < length(payload) && _append_row_bytes(archive, payload[(written + 1):end])
    _atomic_json(manifest_path, manifest)
    if original
        _live_atomic_replace(staged, path)
        _sync_parent_directory(path)
    end
    # This streaming rebuild does not call either transaction-recovery entry point.
    _write_live_state!(path, _rebuild_live_state(path))
    _clear_retention_transaction!(path)
    return original ? Int(pruned_rows) : 0
end

function _recover_append_transaction!(path::AbstractString)
    _recover_retention_transaction!(path)
    transaction_path = _append_transaction_path(path)
    isfile(transaction_path) || return false
    transaction = try
        JSON.parse(read(transaction_path, String); dicttype=Dict{String,Any})
    catch e
        e isa InterruptException && rethrow()
        error("corrupt forecast append transaction $transaction_path: $(sprint(showerror, e))")
    end
    get(transaction, "version", nothing) == 1 ||
        error("unsupported forecast append transaction in $transaction_path")
    pre_size = get(transaction, "pre_size", nothing)
    row_hex = get(transaction, "row_hex", nothing)
    row_digest = get(transaction, "row_sha256", nothing)
    pre_digest = get(transaction, "pre_tail_sha256", nothing)
    pre_size isa Integer && pre_size >= 0 || error("invalid append transaction size")
    row_hex isa AbstractString || error("invalid append transaction row")
    row_digest isa AbstractString || error("invalid append transaction row digest")
    pre_digest isa AbstractString || error("invalid append transaction digest")
    isfile(path) || error("forecast log disappeared while append transaction was pending")
    filesize(path) >= pre_size || error("forecast log shrank during append transaction")
    _tail_digest(path; upto=pre_size) == pre_digest ||
        error("forecast log prefix changed during append transaction")
    bytes = try
        hex2bytes(row_hex)
    catch e
        e isa InterruptException && rethrow()
        error("invalid append transaction bytes: $(sprint(showerror, e))")
    end
    bytes2hex(sha256(bytes)) == row_digest || error("append transaction row checksum mismatch")
    final_size = pre_size + length(bytes)
    filesize(path) <= final_size || error("forecast log advanced past a pending append transaction")
    complete = if filesize(path) == final_size
        open(path, "r") do io
            seek(io, pre_size)
            read(io, length(bytes)) == bytes
        end
    else
        false
    end
    if !complete
        open(path, "r+") do io
            truncate(io, pre_size)
            _durable_flush(io)
        end
        _append_row_bytes(path, bytes)
    end
    rm(transaction_path; force=true)
    return true
end

function _transactional_append!(path::AbstractString, row_bytes::Vector{UInt8})
    pre_size = filesize(path)
    transaction = Dict{String,Any}(
        "version" => 1,
        "pre_size" => pre_size,
        "pre_tail_sha256" => _tail_digest(path),
        "row_hex" => bytes2hex(row_bytes),
        "row_sha256" => bytes2hex(sha256(row_bytes)),
    )
    _atomic_json(_append_transaction_path(path), transaction)
    _append_row_bytes(path, row_bytes)
    rm(_append_transaction_path(path); force=true)
    return nothing
end

function _stream_schema_upgrade!(path::AbstractString, old_columns::Vector{Symbol},
                                 schema::Tuple, row::DataFrame)
    available = Set(old_columns)
    rows = _csv_rows(path; strict=true, reusebuffer=true)
    old_rows = (_project_row(csv_row, schema, available) for csv_row in rows)
    new_row = _project_row(row, schema)
    _atomic_csv(path, Iterators.flatten((old_rows, (new_row,))))
    return nothing
end

function _assert_append_model_compatibility(path::AbstractString, state, row::DataFrame)
    String(:model_version) in names(row) || return nothing
    incoming_value = row[1, :model_version]
    ismissing(incoming_value) && return nothing
    incoming = canonical_operational_model_version(strip(String(incoming_value)))
    incoming_current = incoming == OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION
    incoming_historical = incoming == OPERATIONAL_SINDY_CORE_MODEL_VERSION
    (incoming_current || incoming_historical) || return nothing

    has_current = Bool(state["has_current_model"])
    has_historical = Bool(state["has_historical_model"])
    has_ambiguous = Bool(state["has_ambiguous_model"])
    incoming_current && (has_historical || has_ambiguous) && throw(ArgumentError(
        "cannot append inertial-SINDy to a historical or ambiguously versioned forecast log; " *
        "run the inertial-SINDy log migration first",
    ))
    incoming_historical && has_current && throw(ArgumentError(
        "cannot append a historical SINDy core row to a current inertial-SINDy forecast log",
    ))
    return nothing
end

function _append_forecast!(log_path::String, row::DataFrame; return_status::Bool=false)
    dir = dirname(log_path)
    !isempty(dir) && mkpath(dir)
    return _with_forecast_log_lock(log_path) do
        _recover_append_transaction!(log_path)
        if !isfile(log_path)
            _atomic_csv(log_path, row)
            key = _incoming_pending_key(row)
            pending = key === nothing ? Dict{String,Int}() : Dict(key => 1)
            flags = _model_flags(row)
            state = _new_live_state(
                log_path, names(row), 1, pending;
                has_current_model=Bool(flags["has_current_model"]),
                has_historical_model=Bool(flags["has_historical_model"]),
                has_ambiguous_model=Bool(flags["has_ambiguous_model"]),
            )
            _write_live_state!(log_path, state)
            return return_status ? (; row_idx=1, appended=true) : 1
        end

        state = _load_or_rebuild_live_state!(log_path)
        _assert_append_model_compatibility(log_path, state, row)
        key = _incoming_pending_key(row)
        dup_idx = key === nothing ? nothing : get(state["pending"], key, nothing)
        if key !== nothing && !state["pending_cache_complete"]
            dup_idx = _find_pending_row(log_path, key)
        end
        if dup_idx !== nothing
            println(
                "Skipped duplicate pending forecast row $dup_idx: " *
                "issue_hour=$(_floor_hour(_parse_dt(row[1, :issue_time_utc]))) " *
                "target=$(row[1, :target_time_utc]) " *
                "model=$(row[1, :model_version])"
            )
            return return_status ? (; row_idx=Int(dup_idx), appended=false) : Int(dup_idx)
        end

        old_columns = Symbol.(state["columns"])
        old_column_set = Set(old_columns)
        extras = [Symbol(c) for c in names(row) if Symbol(c) ∉ old_column_set]
        schema = Tuple(vcat(old_columns, extras))
        if isempty(extras)
            buffer = IOBuffer()
            write_table(buffer, [_project_row(row, schema)]; header=false)
            row_bytes = take!(buffer)
            if filesize(log_path) > 0
                final_byte = open(log_path, "r") do io
                    seekend(io)
                    skip(io, -1)
                    read(io, UInt8)
                end
                final_byte == UInt8('\n') || (row_bytes = vcat(UInt8('\n'), row_bytes))
            end
            _transactional_append!(log_path, row_bytes)
        else
            _stream_schema_upgrade!(log_path, old_columns, schema, row)
            state["columns"] = String.(schema)
        end

        row_idx = Int(state["row_count"]) + 1
        state["row_count"] = row_idx
        if String(:model_version) in names(row)
            _update_model_flags!(state, row[1, :model_version])
        else
            state["has_ambiguous_model"] = true
        end
        key === nothing || (state["pending_cache_complete"] = _cache_pending!(
            state["pending"], key, row_idx, state["pending_cache_complete"]
        ))
        _write_live_state!(log_path, state)
        return return_status ? (; row_idx=row_idx, appended=true) : row_idx
    end
end

function _pending_duplicate_forecast_row(df::DataFrame, row::DataFrame)
    required = (:issue_time_utc, :target_time_utc, :model_version, :observation_dst_nt)
    all(String(c) in names(df) for c in required) || return nothing
    all(String(c) in names(row) for c in required[1:3]) || return nothing
    issue_hour = _floor_hour(_parse_dt(row[1, :issue_time_utc]))
    target = _parse_dt(row[1, :target_time_utc])
    model = String(row[1, :model_version])
    for i in 1:nrow(df)
        ismissing(df[i, :observation_dst_nt]) || continue
        _floor_hour(_parse_dt(df[i, :issue_time_utc])) == issue_hour || continue
        _parse_dt(df[i, :target_time_utc]) == target || continue
        String(df[i, :model_version]) == model || continue
        return i
    end
    return nothing
end

# Locate a forecast row by its product identity key (issue hour, target time, model version), returning
# the row index or nothing. Positional row indices go stale across processes once a concurrent
# writer rewrites the log, so cross-process score-and-write paths re-locate by identity under the
# lock rather than trusting a stored index.
function _locate_forecast_row(df::DataFrame, issue_time::DateTime,
                              target_time::DateTime, model_version::AbstractString)
    required = (:issue_time_utc, :target_time_utc, :model_version)
    all(String(c) in names(df) for c in required) || return nothing
    issue_hour = _floor_hour(issue_time)
    for i in 1:nrow(df)
        _floor_hour(_parse_dt(df[i, :issue_time_utc])) == issue_hour || continue
        _parse_dt(df[i, :target_time_utc]) == target_time || continue
        String(df[i, :model_version]) == model_version || continue
        return i
    end
    return nothing
end

function _set_value!(df::DataFrame, row_idx::Int, col::Symbol, value)
    if !(String(col) in names(df))
        df[!, col] = fill(missing, nrow(df))
    end
    if eltype(df[!, col]) === Missing
        df[!, col] = Vector{Union{Missing, typeof(value)}}(missing, nrow(df))
    else
        allowmissing!(df, col)
    end
    df[row_idx, col] = value
    return nothing
end

function _optional_float(df::DataFrame, row_idx::Int, col::Symbol)
    String(col) in names(df) || return missing
    value = df[row_idx, col]
    ismissing(value) && return missing
    return Float64(value)
end

function _score_row!(df::DataFrame, row_idx::Int, observed_dst::Float64)
    pred = Float64(df[row_idx, :pred_dst_nt])
    ci05 = Float64(df[row_idx, :pred_dst_ci05_nt])
    ci95 = Float64(df[row_idx, :pred_dst_ci95_nt])
    _set_value!(df, row_idx, :observation_dst_nt, observed_dst)
    _set_value!(df, row_idx, :residual_dst_nt, observed_dst - pred)
    _set_value!(df, row_idx, :observed_in_90ci, min(ci05, ci95) <= observed_dst <= max(ci05, ci95))

    inertial_sindy_pred = _optional_float(df, row_idx, :inertial_sindy_pred_dst_nt)
    if !ismissing(inertial_sindy_pred)
        _set_value!(df, row_idx, :operational_residual_dst_nt, observed_dst - inertial_sindy_pred)
        operational_ci05 = _optional_float(df, row_idx, :inertial_sindy_pred_dst_ci05_nt)
        operational_ci95 = _optional_float(df, row_idx, :inertial_sindy_pred_dst_ci95_nt)
        if !ismissing(operational_ci05) && !ismissing(operational_ci95)
            _set_value!(
                df,
                row_idx,
                :operational_observed_in_90ci,
                min(operational_ci05, operational_ci95) <= observed_dst <= max(operational_ci05, operational_ci95),
            )
        end
    end

    # Score the served inertial-SINDy forecast alongside its frozen-tail ablation, so live
    # skill is tracked on identical rows.
    served_pred = _optional_float(df, row_idx, :served_pred_dst_nt)
    if !ismissing(served_pred)
        _set_value!(df, row_idx, :served_residual_dst_nt, observed_dst - served_pred)
        s05 = _optional_float(df, row_idx, :served_pred_dst_ci05_nt)
        s95 = _optional_float(df, row_idx, :served_pred_dst_ci95_nt)
        (!ismissing(s05) && !ismissing(s95)) &&
            _set_value!(df, row_idx, :served_observed_in_90ci, min(s05, s95) <= observed_dst <= max(s05, s95))
    end

    # The calibration shadow is scored only when that row was issued with an available shadow band.
    # It remains a separate prospective evidence stream and never overwrites the served score.
    shadow_status = String(:superlearner_cal_shadow_status) in names(df) ?
                    df[row_idx, :superlearner_cal_shadow_status] : missing
    if shadow_status isa AbstractString && shadow_status == "ok"
        shadow_lo = _optional_float(df, row_idx, :superlearner_cal_shadow_ci05_nt)
        shadow_hi = _optional_float(df, row_idx, :superlearner_cal_shadow_ci95_nt)
        if !ismissing(shadow_lo) && !ismissing(shadow_hi)
            _set_value!(
                df, row_idx, :superlearner_cal_shadow_observed_in_90ci,
                min(shadow_lo, shadow_hi) <= observed_dst <= max(shadow_lo, shadow_hi),
            )
        end
    end

    for (pred_col, residual_col) in (
        (:persistence_dst_nt, :persistence_residual_dst_nt),
        (:burton_dst_nt, :burton_residual_dst_nt),
        (:burton_full_dst_nt, :burton_full_residual_dst_nt),
        (:obrien_dst_nt, :obrien_residual_dst_nt),
    )
        baseline_pred = _optional_float(df, row_idx, pred_col)
        ismissing(baseline_pred) || _set_value!(df, row_idx, residual_col, observed_dst - baseline_pred)
    end

    return (; observed_dst, residual=observed_dst - pred)
end

function _advance_baselines(dst_star::Float64, drivers)
    Bs = max(-drivers.Bz, 0.0)
    V = [drivers.V]
    Bs_vec = [Bs]
    dst_vec = [dst_star]
    d_burton = clamp(burton_model(V, Bs_vec, dst_vec)[1], -200.0, 200.0)
    d_burton_full = clamp(burton_model_full(V, Bs_vec, dst_vec)[1], -200.0, 200.0)
    d_obrien = clamp(obrien_mcpherron_model(V, Bs_vec, dst_vec)[1], -200.0, 200.0)
    return (
        burton=clamp(dst_star + d_burton, -2000.0, 50.0),
        burton_full=clamp(dst_star + d_burton_full, -2000.0, 50.0),
        obrien=clamp(dst_star + d_obrien, -2000.0, 50.0),
    )
end

# Baseline panel with the issue-hour driver held for every step. The ridge layers of the frozen-tail
# and analog-tail experts were fitted on this panel, not on the look-ahead panel that is logged.
function _held_driver_baselines(anchor_dst_star::Real, latest_dst::Real, drivers, model_steps::Int)
    burton = burton_full = obrien = Float64(anchor_dst_star)
    for _ in 1:model_steps
        burton = _advance_baselines(burton, drivers).burton
        burton_full = _advance_baselines(burton_full, drivers).burton_full
        obrien = _advance_baselines(obrien, drivers).obrien
    end
    return (persistence=Float64(latest_dst), burton=_dst_from_dst_star(burton, drivers.Pdyn),
            burton_full=_dst_from_dst_star(burton_full, drivers.Pdyn),
            obrien=_dst_from_dst_star(obrien, drivers.Pdyn))
end

function _model_step_hours(df::DataFrame, row_idx::Int)
    existing = _optional_float(df, row_idx, :model_step_hours)
    ismissing(existing) || return max(1, round(Int, existing))

    target = _parse_dt(df[row_idx, :target_time_utc])
    latest_dst = _parse_dt(df[row_idx, :latest_dst_time_utc])
    return max(1, round(Int, (target - latest_dst) / Hour(1)))
end

function _row_drivers(df::DataFrame, row_idx::Int)
    return (
        V=Float64(df[row_idx, :V_kms]),
        Bz=Float64(df[row_idx, :Bz_nt]),
        By=Float64(df[row_idx, :By_nt]),
        n=Float64(df[row_idx, :n_cm3]),
        Pdyn=Float64(df[row_idx, :Pdyn_npa]),
    )
end

function _baseline_predictions_from_row(df::DataFrame, row_idx::Int)
    drivers = _row_drivers(df, row_idx)
    n_steps = _model_step_hours(df, row_idx)
    burton_star = Float64(df[row_idx, :anchor_dst_star_nt])
    burton_full_star = burton_star
    obrien_star = burton_star

    for _ in 1:n_steps
        baselines = _advance_baselines(burton_star, drivers)
        burton_star = baselines.burton
        baselines = _advance_baselines(burton_full_star, drivers)
        burton_full_star = baselines.burton_full
        baselines = _advance_baselines(obrien_star, drivers)
        obrien_star = baselines.obrien
    end

    return (
        persistence=Float64(df[row_idx, :latest_dst_nt]),
        burton=_dst_from_dst_star(burton_star, drivers.Pdyn),
        burton_full=_dst_from_dst_star(burton_full_star, drivers.Pdyn),
        obrien=_dst_from_dst_star(obrien_star, drivers.Pdyn),
        model_steps=n_steps,
    )
end

function _operational_expert_features(sindy_core_pred_dst::Real, baselines)
    if baselines === nothing
        return (
            baseline_spread_nt=0.0,
            v1_minus_persistence_nt=0.0,
            obrien_minus_v1_nt=0.0,
            burton_minus_v1_nt=0.0,
        )
    end
    values = Float64[
        Float64(sindy_core_pred_dst),
        Float64(baselines.persistence),
        Float64(baselines.burton),
        Float64(baselines.burton_full),
        Float64(baselines.obrien),
    ]
    return (
        baseline_spread_nt=maximum(values) - minimum(values),
        v1_minus_persistence_nt=Float64(sindy_core_pred_dst) - Float64(baselines.persistence),
        obrien_minus_v1_nt=Float64(baselines.obrien) - Float64(sindy_core_pred_dst),
        burton_minus_v1_nt=Float64(baselines.burton) - Float64(sindy_core_pred_dst),
    )
end

function _zero_operational_memory_features()
    return (
        dst_delta_1h_nt=0.0,
        dst_delta_3h_nt=0.0,
        Bz_delta_1h_nt=0.0,
        VBsouth_delta_1h_mvm=0.0,
        VBsouth_mean_3h_mvm=0.0,
        Bsouth_mean_3h_nt=0.0,
    )
end

function _vb_south(drivers)
    return 1e-3 * Float64(drivers.V) * max(-Float64(drivers.Bz), 0.0)
end

function _live_operational_memory_features(plasma::DataFrame, mag::DataFrame,
                                  dst_times, dst_vals,
                                  latest_dst_time::DateTime,
                                  current_drivers,
                                  latest_common_sw::DateTime)
    dst_map = _dst_lookup(dst_times, dst_vals)
    # Sparse/provisional Dst: if any of the three required hours is missing, return neutral (zeroed) memory features
    # rather than cascading fallbacks that can make the 3 h delta wrongly equal the 1 h delta.
    all(haskey(dst_map, t) for t in (latest_dst_time, latest_dst_time - Hour(1), latest_dst_time - Hour(3))) ||
        return _zero_operational_memory_features()
    latest_dst = get(dst_map, latest_dst_time, Float64(dst_vals[end]))
    prev1_dst = get(dst_map, latest_dst_time - Hour(1), latest_dst)
    prev3_dst = get(dst_map, latest_dst_time - Hour(3), prev1_dst)
    propagated(end_time) = _subhourly_driver_with_status(
        plasma, mag, end_time, current_drivers, latest_common_sw,
    ).driver
    # Match `add_inertial_sindy_features!`: the issue-anchor driver at t is
    # differenced against the independently propagated issue-anchor driver at
    # t-1 h.  The former live path compared the final rollout-step driver with
    # the anchor driver, which leaked the forecast horizon into a feature that
    # was calibrated on consecutive issue anchors.
    prev_drivers = propagated(latest_dst_time - Hour(1))
    vb_values = Float64[]
    bs_values = Float64[]
    for h in 0:2
        d = propagated(latest_dst_time - Hour(h))
        push!(vb_values, _vb_south(d))
        push!(bs_values, max(-Float64(d.Bz), 0.0))
    end
    return (
        dst_delta_1h_nt=latest_dst - prev1_dst,
        dst_delta_3h_nt=latest_dst - prev3_dst,
        Bz_delta_1h_nt=Float64(current_drivers.Bz) - Float64(prev_drivers.Bz),
        VBsouth_delta_1h_mvm=_vb_south(current_drivers) - _vb_south(prev_drivers),
        VBsouth_mean_3h_mvm=mean(vb_values),
        Bsouth_mean_3h_nt=mean(bs_values),
    )
end

# True whenever _live_operational_memory_features would fall back to neutral (zeroed) memory because the Dst
# history at latest, latest-1h, or latest-3h is missing — the interior-gap condition an operator
# needs flagged, since it collapses the regime-aware tail rate to the quiet default.
function _dst_memory_fallback(dst_times, dst_vals, latest_dst_time::DateTime)
    dst_map = _dst_lookup(dst_times, dst_vals)
    return !all(haskey(dst_map, t) for t in
                (latest_dst_time, latest_dst_time - Hour(1), latest_dst_time - Hour(3)))
end

# Freshest 1-hour Dst rate [nT/h] for the tail relaxation: scan back from latest_dst_time for the
# newest hour t (within max_age_h) that has both t and t-1h present, returning Dst(t) - Dst(t-1h);
# 0.0 when no contiguous pair exists. Decoupled from the calibrated memory-feature tuple (which
# zeros out on any interior gap and would collapse tau to the quiet default during a rapid-deepening
# storm with a one-hour provisional-Dst gap — the shallow-bias failure the regime relaxation removes).
function _freshest_dst_rate(dst_times, dst_vals, latest_dst_time::DateTime; max_age_h::Int=6)
    dst_map = _dst_lookup(dst_times, dst_vals)
    for age in 0:max_age_h
        t = latest_dst_time - Hour(age)
        (haskey(dst_map, t) && haskey(dst_map, t - Hour(1))) && return dst_map[t] - dst_map[t - Hour(1)]
    end
    return 0.0
end

function _inertial_sindy_features(latest_dst::Real, drivers;
                      memory=_zero_operational_memory_features(),
                      baselines=nothing,
                      sindy_core_pred_dst::Real=NaN,
                      model_steps::Integer=1)
    model_steps >= 1 || throw(ArgumentError("model_steps must be positive"))
    base = inertial_sindy_feature_tuple(
        latest_dst,
        drivers.V,
        drivers.Bz,
        drivers.By,
        drivers.n,
        drivers.Pdyn,
    )
    expert = _operational_expert_features(sindy_core_pred_dst, baselines)
    h = Float64(model_steps)
    lead = (
        lead_2h_indicator=Float64(model_steps == 2),
        lead_3h_indicator=Float64(model_steps == 3),
        lead_6h_indicator=Float64(model_steps == 6),
        lead_latest_dst_interaction=h * Float64(latest_dst),
        lead_v1_persistence_interaction=h * expert.v1_minus_persistence_nt,
    )
    return merge(base, memory, expert, lead)
end

"Build the exact ordered feature tuple required by an operational calibration."
function _inertial_sindy_calibration_features(cal, latest_dst::Real, drivers;
                                  sindy_core_pred_dst::Real=NaN,
                                  model_steps::Integer=1,
                                  feature_source=nothing,
                                  context::AbstractString="inertial-SINDy forecast")
    source = feature_source === nothing ? _inertial_sindy_features(
        latest_dst, drivers; sindy_core_pred_dst=sindy_core_pred_dst, model_steps=model_steps,
    ) : feature_source
    available = propertynames(source)
    missing_features = [c for c in cal.feature_names if !(c in available)]
    isempty(missing_features) || error(
        "$context calibration feature source omits: $(join(String.(missing_features), ", "))",
    )
    return NamedTuple{Tuple(cal.feature_names)}(
        Tuple(Float64(getproperty(source, c)) for c in cal.feature_names),
    )
end

# ---- Served static regime stack ---------------------------------------------------------
# The served point center is the fitted static stack applied to the six point components this engine
# already computes. The stack stage is the only thing that changes: the inertial-SINDy operator still produces
# `served_inertial_sindy`, and its value stays in the log so the change is auditable row by row and so the
# alerting severity can stay depth-safe against it.
#
# Loading is fail-closed and cached: an absent, tampered or relabelled weights file leaves the served
# center at inertial-SINDy and the row carries the inertial-SINDy identity instead of claiming a stack it did not apply.

const STATIC_STACK_DEFAULT_STACK_PATH =
    normpath(joinpath(SOLARSINDY_PACKAGE_ROOT, "deploy", STATIC_STACK_SERVED_FILE))
const STATIC_STACK_PATH_ENV = "SOLARSINDY_STATIC_STACK"
const STATIC_STACK_SHA256_ENV = "SOLARSINDY_STATIC_STACK_SHA256"
# An explicitly empty digest override removes the only check that ties the weights file to the fitted
# stack the served identity names; the label check alone passes for any file that copies the label.
# Serving under that configuration is therefore refused unless the operator states the intent, and
# even then the row must not claim the pinned identity.
const STATIC_STACK_ALLOW_UNPINNED_STACK_ENV = "SOLARSINDY_ALLOW_UNPINNED_STACK"
const STATIC_STACK_OK_STATUS = "ok"
const STATIC_STACK_OK_UNPINNED_STATUS = "ok_unpinned"

# A failed load is remembered so the engine does not re-read a broken file every cycle, but it is
# remembered for a bounded time: a weights file that is briefly absent during a redeploy must heal
# without a daemon restart, while a persistently bad one must not be re-read every issuance.
const STATIC_STACK_RETRY_SECONDS = 300.0

const _STATIC_STACK_CACHE = Ref{Any}(nothing)
const _STATIC_STACK_CACHE_KEY = Ref{String}("")
const _STATIC_STACK_STATUS = Ref{String}("")
const _STATIC_STACK_STATUS_TIME = Ref{Float64}(0.0)

"Path of the served static stack weights; the environment override exists for tests and staging."
function _static_stack_path()
    override = strip(get(ENV, STATIC_STACK_PATH_ENV, ""))
    return isempty(override) ? STATIC_STACK_DEFAULT_STACK_PATH : abspath(String(override))
end

"Pinned digest the served weights must carry; an empty override removes the pin (see below)."
_static_stack_sha256() = strip(get(ENV, STATIC_STACK_SHA256_ENV, STATIC_STACK_SERVED_SHA256))

"True when the operator has explicitly accepted serving weights whose digest is not pinned."
_static_stack_allow_unpinned_stack() = strip(get(ENV, STATIC_STACK_ALLOW_UNPINNED_STACK_ENV, "")) == "1"

"""
    _static_stack_acted(status) -> Bool

Whether a `static_stack_status` records a stack stage that produced the served center. Both the pinned and
the staged unpinned load serve a stack center; every other status is a disclosed fallback to the inertial-SINDy
operator. Keeping the predicate in one place is what keeps the served center, the served identity and
the logged status consistent row by row.
"""
_static_stack_acted(status) = status isa AbstractString &&
    (status == STATIC_STACK_OK_STATUS || status == STATIC_STACK_OK_UNPINNED_STATUS)

"Drop the cached stack so a test (or a redeploy) can switch weights inside one process."
function reset_static_stack!()
    _STATIC_STACK_CACHE[] = nothing
    _STATIC_STACK_CACHE_KEY[] = ""
    _STATIC_STACK_STATUS[] = ""
    _STATIC_STACK_STATUS_TIME[] = 0.0
    return nothing
end

"""
    _static_stack()

Cached served static stack, or `nothing` with a status string when the weights cannot be served. A
failed load is recorded so the engine does not re-read a broken file every cycle, and the status
string is what the row's identity is derived from.
"""
function _static_stack()
    path = _static_stack_path()
    expected = _static_stack_sha256()
    unpinned = isempty(expected)
    allow_unpinned = _static_stack_allow_unpinned_stack()
    key = string(path, "|", expected, "|", allow_unpinned)
    ok_status = unpinned ? STATIC_STACK_OK_UNPINNED_STATUS : STATIC_STACK_OK_STATUS
    if _STATIC_STACK_CACHE_KEY[] != key
        _STATIC_STACK_CACHE[] = nothing
        _STATIC_STACK_STATUS[] = ""
        _STATIC_STACK_STATUS_TIME[] = 0.0
        _STATIC_STACK_CACHE_KEY[] = key
    end
    _STATIC_STACK_CACHE[] === nothing || return (stack=_STATIC_STACK_CACHE[], status=ok_status)
    if !isempty(_STATIC_STACK_STATUS[])
        # A backward clock correction expires the failed attempt immediately.
        0 <= time() - _STATIC_STACK_STATUS_TIME[] < STATIC_STACK_RETRY_SECONDS &&
            return (stack=nothing, status=_STATIC_STACK_STATUS[])
        _STATIC_STACK_STATUS[] = ""
    end
    remember(status) = (_STATIC_STACK_STATUS[] = status;
                        _STATIC_STACK_STATUS_TIME[] = time();
                        (stack=nothing, status=status))
    # Refuse an unpinned configuration outright unless the operator has stated the intent. The label
    # check alone cannot distinguish the fitted weights from an edited copy that keeps the label, so
    # an accidental empty digest must not silently serve arbitrary weights under the pinned identity.
    if unpinned && !allow_unpinned
        @error(
            "Served static stack digest pin is empty; refusing to serve unpinned weights and " *
            "serving the inertial-SINDy center. Set $(STATIC_STACK_ALLOW_UNPINNED_STACK_ENV)=1 only for a staged " *
            "run, which is served under a separate unpinned identity.",
            path,
        )
        return remember("fallback_inertial_sindy:stack_unpinned")
    end
    if !isfile(path)
        @warn "Served static stack weights are absent; serving the inertial-SINDy center" path
        return remember("fallback_inertial_sindy:stack_absent")
    end
    try
        stack = load_static_stack(path; expect_sha256=String(expected))
        _STATIC_STACK_CACHE[] = stack
        unpinned && @warn(
            "Served static stack loaded without a digest pin; the row carries the unpinned identity " *
            "and neither the dashboard nor the readiness audit accepts it as the published product.",
            path,
        )
        return (stack=stack, status=ok_status)
    catch e
        e isa InterruptException && rethrow()
        @error "Served static stack failed verification; serving the inertial-SINDy center" path exception=(e, catch_backtrace())
        return remember("fallback_inertial_sindy:stack_invalid")
    end
end

"""
    _static_stack_served_center(; model_steps, latest_dst, features, served_inertial_sindy, frozen_inertial_sindy, baselines)

Served static stack point center of the current issue, or a fallback record naming why the stack stage could
not act. `features` supplies the issue-time rectified coupling and the one-hour Dst rate under the
same neutral-fallback convention the replay used, so an interior Kyoto-Dst gap keeps the regime at
its quiet default instead of inventing a deepening regime.
"""
function _static_stack_served_center(; model_steps::Integer, latest_dst::Real, features,
                             served_inertial_sindy::Real, frozen_inertial_sindy, baselines)
    unavailable(status) = (
        status=status, center=missing, regime=missing, coupling_active_mvm=missing,
        used_pooled_fallback=missing,
    )
    ismissing(frozen_inertial_sindy) && return unavailable("fallback_inertial_sindy:frozen_center_unavailable")
    loaded = _static_stack()
    loaded.stack === nothing && return unavailable(loaded.status)
    Int(model_steps) in loaded.stack.supported_model_steps ||
        return unavailable("fallback_inertial_sindy:unsupported_model_step")
    try
        result = static_stack_serving_center(
            loaded.stack;
            model_steps=Int(model_steps),
            latest_dst=Float64(latest_dst),
            dst_delta_1h_nt=Float64(features.dst_delta_1h_nt),
            vbsouth_mvm=Float64(features.VBsouth_mvm),
            served_inertial_sindy=Float64(served_inertial_sindy),
            frozen_inertial_sindy=Float64(frozen_inertial_sindy),
            persistence=Float64(baselines.persistence),
            burton=Float64(baselines.burton),
            burton_full=Float64(baselines.burton_full),
            obrien=Float64(baselines.obrien),
        )
        isfinite(result.center) || return unavailable("fallback_inertial_sindy:non_finite_center")
        return (status=loaded.status, center=result.center, regime=String(result.regime),
                coupling_active_mvm=result.coupling_active_mvm,
                used_pooled_fallback=result.used_pooled_fallback)
    catch e
        e isa InterruptException && rethrow()
        @error "Served static stack stage failed; serving the inertial-SINDy center" exception=(e, catch_backtrace())
        return unavailable("fallback_inertial_sindy:stack_error")
    end
end

# ---- Served super-learner center: ten-expert super-learner over the causal panel ----------------------
# The served center is the super-learner: a fitted non-negative combination of the ten causal
# experts, with a 0.60 mass floor on the SINDy family, where the family counts the fixed static stack
# stack because that product is itself a composition of the deployed SINDy operators. Seven experts are
# the panel this engine already computes, the static stack among them; three are formed here from the
# deployed bundle — the analog driver-continuation center under the bundle's own extended archive and
# refit correction, the tuned direct increment-GBM on the live 29-column design, and the
# climatology-relaxed persistence of the bundle's fitted recovery timescale. The point forecast carries
# no guard; depth safety of the published severity is taken downstream against the static stack and the
# inertial-SINDy center.
#
# Loading and every stage of the center are fail-closed: an absent, tampered or unloadable bundle, an
# incomplete issue-time key, an unavailable static-stack expert or a non-finite center all leave the
# served center where the previous stage put it (the static stack, and the inertial-SINDy operator when the
# stack could not act either) and record the exact reason in `superlearner_status`.
#
# The frozen inertial-SINDy expert is recomputed here rather than taken from the logged `inertial_sindy_pred_dst_nt`: the
# study's `frozen_inertial_sindy` column is a rollout that holds the issue driver for every step, while the
# logged column admits L1-measured hours into the core rollout. Using the logged column would silently
# hand the stack a different expert from the one its weights were fitted on.

const SUPERLEARNER_DEFAULT_DEPLOY_DIR = normpath(joinpath(SOLARSINDY_PACKAGE_ROOT, "deploy", "dst_superlearner"))
const SUPERLEARNER_DEPLOY_DIR_ENV = "SOLARSINDY_SUPERLEARNER_DEPLOY_DIR"
const SUPERLEARNER_STATUS_OK = "ok"
# Rebuilding the bundle's analog archive costs a full frame parse, so an unavailable bundle is retried
# on a long cool-down rather than on every issuance.
const SUPERLEARNER_RETRY_SECONDS = 3600.0
const SUPERLEARNER_INTERVAL_SOURCE = "superlearner_conformal_depth"

const _SUPERLEARNER_CACHE = Ref{Any}(nothing)
const _SUPERLEARNER_CACHE_DIR = Ref{String}("")
const _SUPERLEARNER_MANIFEST_SHA256 = Ref{String}("")
const _SUPERLEARNER_STATUS = Ref{String}("")
const _SUPERLEARNER_STATUS_TIME = Ref{Float64}(0.0)

"Directory holding the deployed super-learner bundle; the environment override exists for tests and staging."
function _superlearner_deploy_dir()
    override = strip(get(ENV, SUPERLEARNER_DEPLOY_DIR_ENV, ""))
    return isempty(override) ? SUPERLEARNER_DEFAULT_DEPLOY_DIR : abspath(String(override))
end

"""
    _superlearner_served_acted(status) -> Bool

Whether a `superlearner_status` records a super-learner stage that produced the served center. Every other status is a
disclosed fallback to the static stack or, when that stage could not act either, to the inertial-SINDy
operator. Keeping the predicate in one place is what keeps the served center, the served identity and
the logged status consistent row by row.
"""
_superlearner_served_acted(status) = status isa AbstractString && status == SUPERLEARNER_STATUS_OK

"Drop the cached bundle so a test (or a redeploy) can switch artifacts inside one process."
function reset_superlearner_serving!()
    _SUPERLEARNER_CACHE[] = nothing
    _SUPERLEARNER_CACHE_DIR[] = ""
    _SUPERLEARNER_MANIFEST_SHA256[] = ""
    _SUPERLEARNER_STATUS[] = ""
    _SUPERLEARNER_STATUS_TIME[] = 0.0
    return nothing
end

"""
Cached, digest-verified super-learner bundle, or `nothing` with the reason it is unavailable.

The digest of the bundle's own manifest travels with the artifacts and is logged per row: the cache is
keyed on the directory alone and the served identity is fixed at build time, so a redeployment of
different artifacts into the same directory would otherwise be invisible in the log.
"""
function _superlearner_artifacts()
    dir = _superlearner_deploy_dir()
    if _SUPERLEARNER_CACHE_DIR[] != dir
        _SUPERLEARNER_CACHE[] = nothing
        _SUPERLEARNER_MANIFEST_SHA256[] = ""
        _SUPERLEARNER_STATUS[] = ""
        _SUPERLEARNER_STATUS_TIME[] = 0.0
        _SUPERLEARNER_CACHE_DIR[] = dir
    end
    _SUPERLEARNER_CACHE[] === nothing || return (artifacts=_SUPERLEARNER_CACHE[], status=SUPERLEARNER_STATUS_OK,
                                        manifest_sha256=_SUPERLEARNER_MANIFEST_SHA256[])
    if !isempty(_SUPERLEARNER_STATUS[])
        # A backward clock correction expires the failed attempt immediately.
        0 <= time() - _SUPERLEARNER_STATUS_TIME[] < SUPERLEARNER_RETRY_SECONDS &&
            return (artifacts=nothing, status=_SUPERLEARNER_STATUS[], manifest_sha256="")
        _SUPERLEARNER_STATUS[] = ""
    end
    remember(status) = (_SUPERLEARNER_STATUS[] = status;
                        _SUPERLEARNER_STATUS_TIME[] = time();
                        (artifacts=nothing, status=status, manifest_sha256=""))
    isdir(dir) || return remember("fallback:deployment_absent")
    try
        artifacts = load_superlearner_serving_artifacts(dir)
        # The identity is compared against what the bundle records on disk, not against the loaded
        # struct's `identity` field: that field is filled with the package constant by the type's own
        # constructor, so comparing it with the same constant can never fail and would leave this line
        # reading like a check while enforcing nothing. `load_superlearner_serving_artifacts` is the real gate;
        # this restates it against the artifact so a loader change cannot silently drop it here.
        recorded_identity = String(get(artifacts.selection, "identity", ""))
        recorded_identity == SUPERLEARNER_SERVED_IDENTITY || error(
            "the super-learner bundle at $dir records identity $(repr(recorded_identity)); the served " *
            "product is $(SUPERLEARNER_SERVED_IDENTITY)",
        )
        _SUPERLEARNER_CACHE[] = artifacts
        _SUPERLEARNER_MANIFEST_SHA256[] = artifacts.manifest_sha256
        return (artifacts=artifacts, status=SUPERLEARNER_STATUS_OK,
                manifest_sha256=artifacts.manifest_sha256)
    catch e
        e isa InterruptException && rethrow()
        @error "super-learner bundle failed verification; serving the static regime stack" dir exception=(e, catch_backtrace())
        return remember("fallback:deployment_invalid")
    end
end

"""
    _superlearner_served_center(; …) -> NamedTuple

Served super-learner center of the current issue and model step, or a status naming why the stage could not
act. Every failure is a status, never an exception: the served stage must fail back to the stack it
replaced rather than interrupt an issuance.

`static_stack` is the static-stack center of this row. Amendment A3 made it expert ten of the stack, so
the stage cannot act without it; a cycle whose stack stage fell back therefore serves the inertial-SINDy operator
and says so.

`static_pinned` records whether that center came from digest-pinned stack weights. An unpinned staged
load is a different provenance question from an absent one: the number is finite, but nothing ties it
to the fitted stack the super-learner's tenth weight was estimated against, so the combination would be
formed over an expert the study never scored. Serving it would also publish those weights under the
pinned super-learner identity, erasing the separate unpinned label that exists precisely so a staged
configuration cannot pass as the product. The stage therefore refuses and the row falls back to the
unpinned stack center under the unpinned label.

Every status this stage can record, which is the complete set `superlearner_status` ever holds:

| status | meaning |
|---|---|
| `ok` | the row's served center is the super-learner center |
| `fallback:model_not_inertial_sindy` | the issuance is not a inertial-SINDy issuance, so the stage never runs |
| `fallback:unsupported_model_step` | the requested model step is outside the fitted grid |
| `fallback:calibration_absent` | no inertial-SINDy point calibration, so expert E3's correction cannot be formed |
| `fallback:static_expert_unavailable` | the static-stack center is missing, so expert ten is missing |
| `fallback:static_expert_unpinned` | that center came from stack weights carrying no digest pin |
| `fallback:deployment_absent` | the bundle directory is absent |
| `fallback:deployment_invalid` | the bundle is present but fails verification |
| `fallback:missing_anchor_dst` | the analog key has no observed Dst at the anchor hour |
| `fallback:missing_previous_dst` | the analog key's one-hour Dst difference has no `t-1` observation, so the key's rate feature cannot be formed causally |
| `fallback:missing_driver_lag<N>` | driver hour `N` of the analog key or the direct design has no measured L1 coverage |
| `fallback:incomplete_analog_key` | the key is incomplete for a reason none of the named inputs accounts for |
| `fallback:missing_dst_lag<N>` | the direct design's Dst ladder has no observation at lag `N` |
| `fallback:incomplete_direct_design` | the design is incomplete for a reason none of its named inputs accounts for |
| `fallback:non_finite_center` | the formed center or an interval endpoint is not finite |
| `fallback:serving_error` | any exception inside the stage, which is caught rather than propagated |

Three of these are defence-in-depth branches rather than reachable ones under the deployed loader, and
the unit suite records which:

- `fallback:non_finite_center` — `superlearner_serving_center` refuses a non-finite expert and a non-finite
  combination, and the loader refuses a conformal stratum whose half-width is not positive and finite,
  so a finite center with a non-finite endpoint cannot be produced;
- `fallback:incomplete_analog_key` — the key's own defect finder tests the same five driver channels,
  with the same positivity condition, that the feature block's usability predicate tests, and the
  block's two remaining rejections are the anchor and previous Dst, so every rejection already has a
  named reason;
- `fallback:incomplete_direct_design` — the analog key is formed before the design and refuses the same
  driver defects at the lags the design's own feature block reads.

They are retained because each is the check that would catch a future stage, artifact or feature block
that broke one of those guarantees, and each costs one comparison. `test_live_forecast_verify.jl`
enumerates the single-input defects that would otherwise reach the second one, so a new rejection
condition in the feature block surfaces there rather than as an unexplained status in the live log.
"""

"""
    _analog_driver_history(plasma, mag, latest_dst_time, recent, latest_common_sw; lags)

At-Earth hourly driver means for the records tagged `anchor - 1 … anchor - lags`, built with the same
ballistic mapping the served L1 look-ahead uses. Record `anchor - j` covers `[anchor - j, anchor - j + 1)`,
which is the hour `_subhourly_driver_with_status` produces for step time `anchor - j + 1`. An hour with
no measured L1 coverage is reported as `nothing` rather than as a relaxed or persisted driver, because
an imputed analog key would silently change which archive origins are retrieved.
"""
function _analog_driver_history(plasma::DataFrame, mag::DataFrame, latest_dst_time::DateTime,
                                recent, latest_common_sw::DateTime;
                                lags::Int=ANALOG_SOUTH_RUN_CAP_H)
    history = Vector{Any}(undef, lags)
    for lag in 1:lags
        status = _subhourly_driver_with_status(
            plasma, mag, latest_dst_time - Hour(lag - 1), recent, latest_common_sw,
        )
        history[lag] = status.l1_measured ? status.driver : nothing
    end
    return history
end

function _superlearner_served_center(; plasma::DataFrame, mag::DataFrame, dst_times, dst_vals,
                             latest_dst_time::DateTime, latest_dst::Real, anchor_drivers,
                             anchor_dst_star::Real, recent, latest_common_sw::DateTime,
                             model_steps::Integer, features, memory, baselines,
                             served_inertial_sindy::Real, static_stack, calibration,
                             static_pinned::Bool=true)
    unavailable(status; history_hours=missing) = (
        status=status, center=missing, l1_center=missing, guard_applied=false,
        projection_applied=false,
        deepening_cell=missing, regime_cell=missing, regime=missing, depth_bin=missing,
        used_pooled_fallback=missing, half_width_nt=missing, ci05=missing, ci95=missing,
        t1r_analog=missing, t1r_raw=missing, direct_gbm=missing, climatology=missing,
        frozen_inertial_sindy=missing, history_hours=history_hours, manifest_sha256=missing,
    )
    Int(model_steps) in SUPERLEARNER_SERVING_MODEL_STEPS ||
        return unavailable("fallback:unsupported_model_step")
    calibration === nothing && return unavailable("fallback:calibration_absent")
    (static_stack isa Real && isfinite(Float64(static_stack))) ||
        return unavailable("fallback:static_expert_unavailable")
    static_pinned || return unavailable("fallback:static_expert_unpinned")
    loaded = _superlearner_artifacts()
    loaded.artifacts === nothing && return unavailable(loaded.status)
    artifacts = loaded.artifacts
    driver_hours = missing
    try
        history = _analog_driver_history(plasma, mag, latest_dst_time, recent, latest_common_sw)
        driver_hours = count(record -> record !== nothing, history)
        dst_map = _dst_lookup(dst_times, dst_vals)
        dst_previous = get(dst_map, latest_dst_time - Hour(1), NaN)
        key = superlearner_serving_analog_features(artifacts, latest_dst_time, history, latest_dst,
                                         dst_previous)
        key.ok || return unavailable("fallback:" * key.reason; history_hours=driver_hours)
        design = superlearner_serving_direct_features(artifacts, latest_dst_time, history, dst_map;
                                            analog_features=key.features)
        design.ok || return unavailable("fallback:" * design.reason; history_hours=driver_hours)
        step_driver = function (k::Int, last_known)
            status = _subhourly_driver_with_status(
                plasma, mag, latest_dst_time + Hour(k), recent, latest_common_sw,
            )
            return (driver=status.l1_measured ? status.driver : last_known,
                    l1_measured=status.l1_measured)
        end
        ensemble = superlearner_serving_analog_members(
            artifacts, key.features; anchor_time=latest_dst_time, issue_drv=anchor_drivers,
            anchor_dst_star=Float64(anchor_dst_star), model_steps=Int(model_steps),
            step_driver=step_driver,
        )
        held_baselines = _held_driver_baselines(anchor_dst_star, latest_dst, anchor_drivers,
                                                Int(model_steps))
        t1r = superlearner_serving_t1r_center(
            artifacts; raw_reported=ensemble.raw_reported, latest_dst=Float64(latest_dst),
            anchor_drivers=anchor_drivers, memory=memory, baselines=held_baselines,
            model_steps=Int(model_steps), anchor_time=latest_dst_time,
        )
        frozen = analog_serving_frozen_center(
            artifacts.analog; inertial_sindy_calibration=calibration, issue_drv=anchor_drivers,
            anchor_dst_star=Float64(anchor_dst_star), latest_dst=Float64(latest_dst),
            memory=memory, baselines=held_baselines, model_steps=Int(model_steps),
            anchor_time=latest_dst_time,
        )
        direct = superlearner_serving_direct_center(artifacts, design.features, Int(model_steps))
        climatology = superlearner_serving_climatology_center(artifacts, Float64(latest_dst),
                                                    Int(model_steps))
        experts = (served_inertial_sindy=Float64(served_inertial_sindy), frozen_inertial_sindy=frozen.center,
                   t1r_analog=t1r.center, persistence=Float64(baselines.persistence),
                   burton=Float64(baselines.burton), burton_full=Float64(baselines.burton_full),
                   obrien=Float64(baselines.obrien), direct_gbm=direct,
                   climatology=climatology, static_stack=Float64(static_stack))
        result = superlearner_serving_center(
            artifacts; model_steps=Int(model_steps), latest_dst=Float64(latest_dst),
            dst_delta_1h_nt=Float64(features.dst_delta_1h_nt),
            vbsouth_mvm=Float64(features.VBsouth_mvm), experts=experts,
        )
        (isfinite(result.center) && isfinite(result.ci05_nt) && isfinite(result.ci95_nt)) ||
            return unavailable("fallback:non_finite_center"; history_hours=driver_hours)
        return (status=SUPERLEARNER_STATUS_OK, center=result.center, l1_center=result.l1_center,
                guard_applied=result.guard_applied,
                projection_applied=result.projection_applied,
                deepening_cell=result.deepening_cell,
                regime_cell=result.regime_cell, regime=String(result.regime),
                depth_bin=String(result.depth_bin),
                used_pooled_fallback=result.used_pooled_fallback,
                half_width_nt=result.half_width_nt, ci05=result.ci05_nt, ci95=result.ci95_nt,
                t1r_analog=t1r.center, t1r_raw=ensemble.raw_reported, direct_gbm=direct,
                climatology=climatology, frozen_inertial_sindy=frozen.center,
                history_hours=driver_hours, manifest_sha256=loaded.manifest_sha256)
    catch e
        e isa InterruptException && rethrow()
        @error "super-learner served stage failed; serving the static regime stack" exception=(e, catch_backtrace())
        return unavailable("fallback:serving_error"; history_hours=driver_hours)
    end
end

const _ANCHOR_FEATURE_DRIVER_BASIS = "anchor_aligned_ballistically_propagated_l1_hour"

function _driver_audit_fields(anchor_drivers, target_step_drivers)
    return (
        V_kms=Float64(anchor_drivers.V),
        Bz_nt=Float64(anchor_drivers.Bz),
        By_nt=Float64(anchor_drivers.By),
        n_cm3=Float64(anchor_drivers.n),
        Pdyn_npa=Float64(anchor_drivers.Pdyn),
        target_step_V_kms=Float64(target_step_drivers.V),
        target_step_Bz_nt=Float64(target_step_drivers.Bz),
        target_step_By_nt=Float64(target_step_drivers.By),
        target_step_n_cm3=Float64(target_step_drivers.n),
        target_step_Pdyn_npa=Float64(target_step_drivers.Pdyn),
    )
end

function _load_calibration_for_model(cfg::LiveVerifyConfig)
    cfg.model == :sindy_core && return nothing
    cfg.model == :inertial_sindy || error("Unsupported model: $(cfg.model)")
    isfile(cfg.inertial_sindy_calibration_path) || error(
        "Operational calibration not found at $(cfg.inertial_sindy_calibration_path). " *
        "Run --fit-operational-calibration first."
    )
    cal = read_inertial_sindy_calibration(cfg.inertial_sindy_calibration_path)
    startswith(cal.label, "operational_inertial_sindy_") || throw(ArgumentError(
        "live inertial-SINDy issuance requires an operational_inertial_sindy_* calibration; " *
        "$(cfg.inertial_sindy_calibration_path) identifies $(repr(cal.label))",
    ))
    cal.supported_model_steps == OPERATIONAL_INERTIAL_SINDY_SUPPORTED_MODEL_STEPS ||
        throw(ArgumentError(
            "live inertial-SINDy calibration must cover model steps " *
            "$(join(OPERATIONAL_INERTIAL_SINDY_SUPPORTED_MODEL_STEPS, ',')); found " *
            "$(join(cal.supported_model_steps, ','))",
        ))
    return cal
end

# Load the conformal interval calibration sidecar if present (operational only). A
# sidecar is accepted only when its metadata contains the SHA-256 digest of the
# exact point-calibration file used for issuance.
function _load_conformal_for_model(cfg::LiveVerifyConfig; calibration=nothing)
    cfg.model == :inertial_sindy || return nothing
    path = _conformal_path(cfg.inertial_sindy_calibration_path)
    isfile(path) || return nothing
    # A hash-matched SINDy core point/sidecar pair is still the wrong model for the
    # current live path. Validate the point identity before accepting its band.
    calibration === nothing && (calibration = _load_calibration_for_model(cfg))
    rows = _csv_rows(path; select=[:stratum, :point_calibration_sha256,
                                  :supported_model_steps],
                    strict=true, reusebuffer=true)
    first_row = iterate(rows)
    first_row === nothing && throw(ArgumentError("empty conformal sidecar: $path"))
    meta = first(first_row)
    String(meta.stratum) == "__meta__" ||
        throw(ArgumentError("conformal sidecar metadata row is missing: $path"))
    expected = bytes2hex(sha256(read(cfg.inertial_sindy_calibration_path)))
    actual = ismissing(meta.point_calibration_sha256) ? "" :
             String(meta.point_calibration_sha256)
    actual == expected || throw(ArgumentError(
        "conformal sidecar does not match its point calibration: $path",
    ))
    supported = ismissing(meta.supported_model_steps) ? "" :
                String(meta.supported_model_steps)
    supported == join(calibration.supported_model_steps, ";") ||
        throw(ArgumentError(
            "conformal sidecar model-step support does not match its point calibration: $path",
        ))
    return read_conformal_calibration(path)
end

# N2: online adaptive-conformal (ACI) interval derived from the verified forecast
# log. A checksummed log fingerprint and bounded ACI checkpoint live beside the CSV;
# the log is streamed once when that checkpoint is absent or stale, then new verified
# rows advance it causally. The new forecast uses a predict-only (gap) step that does
# not mutate the checkpoint. Returns
# (lo, hi), or `nothing` when there is too little verified history for this horizon
# (the caller then keeps the static interval). Fail-safe: any error returns
# `nothing`, so a malformed log can never break issuance.
# The α recursion still replays every eligible observation, while the empirical
# residual distribution retains only the configured trailing window.
# Activity regime for the residual pool — same rule and threshold as the stratified
# conformal calibration (SolarSINDy._activity_regime / CONFORMAL_ACTIVITY_THRESHOLD_NT):
# :disturbed when latest_dst ≤ threshold, else :quiet; non-finite Dst → :disturbed.
const _ACI_ACTIVITY_THRESHOLD_NT = -30.0
const _ACI_HISTORY_WINDOW = 500
# Stream configuration. Named rather than repeated as literals so the stream key, the readiness
# probe and the monitor's immature-stream diagnostic all describe the same stream.
const _ACI_TARGET_COVERAGE = 0.90
const _ACI_GAMMA = 0.03
const _ACI_WARMUP = 30
# Extra verified residuals a pool must hold beyond `warmup` before it may be served from.
const _ACI_POOL_MARGIN = 5
_aci_regime(latest_dst::Real, thr::Real=_ACI_ACTIVITY_THRESHOLD_NT) =
    (isfinite(latest_dst) && latest_dst > thr) ? :quiet : :disturbed

function _aci_stream_key(pred_col::Symbol, horizon_steps::Integer,
                         activity_threshold::Real, target_coverage::Real,
                         gamma::Real, warmup::Integer, history_window::Integer)
    config = join((String(pred_col), string(Int(horizon_steps)),
                   repr(Float64(activity_threshold)), repr(Float64(target_coverage)),
                   repr(Float64(gamma)), string(Int(warmup)),
                   string(Int(history_window))), '|')
    return bytes2hex(sha256(codeunits(config)))
end

_csv_float(value) = value isa Real ? Float64(value) : parse(Float64, String(value))

function _aci_snapshot(ac::AdaptiveConformal, count::Integer)
    return Dict{String,Any}(
        "alpha_t" => ac.alpha_t,
        "history" => copy(ac.history),
        "count" => Int(count),
    )
end

function _restore_aci(snapshot, target_coverage::Real, gamma::Real,
                      warmup::Integer, history_window::Integer)
    snapshot isa AbstractDict || return nothing
    alpha = get(snapshot, "alpha_t", nothing)
    history = get(snapshot, "history", nothing)
    count = get(snapshot, "count", nothing)
    alpha isa Real && isfinite(alpha) && 0 <= alpha <= 1 || return nothing
    history isa AbstractVector || return nothing
    count isa Integer && !(count isa Bool) && length(history) == min(history_window, count) ||
        return nothing
    all(v -> v isa Real && isfinite(v) && v >= 0, history) || return nothing
    ac = init_adaptive_conformal(; target_coverage=target_coverage, gamma=gamma,
                                 warmup=warmup, window=history_window)
    ac.alpha_t = Float64(alpha)
    append!(ac.history, Float64.(history))
    return ac
end

_aci_required_model_version(pred_col::Symbol) =
    pred_col in (:inertial_sindy_pred_dst_nt, :served_pred_dst_nt) ?
    OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION : nothing

function _valid_aci_entry(entry, pred_col::Symbol, horizon_steps::Integer,
                          activity_threshold::Real, target_coverage::Real,
                          gamma::Real, warmup::Integer, history_window::Integer;
                          latest_dst_time::Union{Nothing,DateTime}=nothing)
    entry isa AbstractDict || return false
    get(entry, "pred_col", nothing) == String(pred_col) || return false
    get(entry, "model_version", nothing) == _aci_required_model_version(pred_col) || return false
    get(entry, "horizon_steps", nothing) == Int(horizon_steps) || return false
    get(entry, "activity_threshold", nothing) == Float64(activity_threshold) || return false
    get(entry, "target_coverage", nothing) == Float64(target_coverage) || return false
    get(entry, "gamma", nothing) == Float64(gamma) || return false
    get(entry, "warmup", nothing) == Int(warmup) || return false
    get(entry, "history_window", nothing) == Int(history_window) || return false
    # Pre-clock checkpoints lack target bounds and are rebuilt once from the log.
    haskey(entry, "max_target_time_utc") && haskey(entry, "clipped_at_utc") || return false
    clipped = entry["clipped_at_utc"]
    if clipped !== nothing
        latest_dst_time !== nothing && clipped == string(latest_dst_time) || return false
    end
    for pool in ("all", "quiet", "disturbed")
        _restore_aci(get(entry, pool, nothing), target_coverage, gamma,
                     warmup, history_window) === nothing && return false
    end
    last_issue = get(entry, "last_issue_time_utc", nothing)
    last_target = entry["max_target_time_utc"]
    n = entry["all"]["count"]
    entry["quiet"]["count"] <= n - entry["disturbed"]["count"] || return false
    n == 0 && return last_issue === nothing && last_target === nothing
    last_issue isa AbstractString || return false
    issue = tryparse(DateTime, last_issue)
    issue === nothing && return false
    # Legacy logs without targets can serve unbounded offline diagnostics only.
    last_target === nothing && return latest_dst_time === nothing
    last_target isa AbstractString || return false
    target = tryparse(DateTime, last_target)
    target === nothing && return false
    floor(target, Hour) == target && issue < target <= issue + Hour(horizon_steps) || return false
    return latest_dst_time === nothing || target <= latest_dst_time
end

function _aci_target_time(issue::DateTime, anchor_value, target_value, h::Int)
    anchor = _parse_dt(anchor_value)
    target = _parse_dt(target_value)
    floor(anchor, Hour) == anchor && anchor <= issue < target && target == anchor + Hour(h) ||
        throw(ArgumentError("ACI residual has inconsistent forecast times"))
    return target
end

function _build_aci_entry(path::AbstractString, pred_col::Symbol,
                          horizon_steps::Integer, activity_threshold::Real,
                          target_coverage::Real, gamma::Real,
                          warmup::Integer, history_window::Integer;
                          latest_dst_time::Union{Nothing,DateTime}=nothing)
    rows = _csv_rows(path; strict=true, reusebuffer=true)
    columns = Set(Symbol.(names(rows)))
    required = (:model_step_hours, pred_col, :observation_dst_nt,
                :issue_time_utc, :latest_dst_nt)
    required_model = _aci_required_model_version(pred_col)
    required_model === nothing || (required = (required..., :model_version))
    all(in(columns), required) || return nothing
    timed = :target_time_utc in columns && :latest_dst_time_utc in columns
    latest_dst_time !== nothing && !timed && return nothing
    max_target = nothing
    clipped_at = nothing
    states = Dict(
        :all => init_adaptive_conformal(; target_coverage=target_coverage,
                                        gamma=gamma, warmup=warmup,
                                        window=history_window),
        :quiet => init_adaptive_conformal(; target_coverage=target_coverage,
                                          gamma=gamma, warmup=warmup,
                                          window=history_window),
        :disturbed => init_adaptive_conformal(; target_coverage=target_coverage,
                                              gamma=gamma, warmup=warmup,
                                              window=history_window),
    )
    counts = Dict(:all => 0, :quiet => 0, :disturbed => 0)
    last_issue = nothing
    h = Int(horizon_steps)
    for row in rows
        if required_model !== nothing
            model = getproperty(row, :model_version)
            (!ismissing(model) &&
             canonical_operational_model_version(String(model)) == required_model) || continue
        end
        hv = getproperty(row, :model_step_hours)
        pv = getproperty(row, pred_col)
        ov = getproperty(row, :observation_dst_nt)
        (ismissing(hv) || ismissing(pv) || ismissing(ov)) && continue
        _csv_float(hv) == h || continue
        point = _csv_float(pv)
        observed = _csv_float(ov)
        (isfinite(point) && isfinite(observed)) || continue
        issue = _parse_dt(getproperty(row, :issue_time_utc))
        if timed
            target = _aci_target_time(issue, row.latest_dst_time_utc, row.target_time_utc, h)
            if latest_dst_time !== nothing && target > latest_dst_time
                clipped_at = latest_dst_time
                continue
            end
            max_target = max(something(max_target, target), target)
        end
        last_issue !== nothing && issue <= last_issue && error(
            "ACI log is not chronological at $issue; refusing an order-dependent checkpoint"
        )
        last_issue = issue
        adaptive_conformal_step!(states[:all], point, observed)
        counts[:all] += 1
        latest = getproperty(row, :latest_dst_nt)
        if !ismissing(latest)
            latest_value = _csv_float(latest)
            if isfinite(latest_value)
                regime = _aci_regime(latest_value, activity_threshold)
                adaptive_conformal_step!(states[regime], point, observed)
                counts[regime] += 1
            end
        end
    end
    return Dict{String,Any}(
        "pred_col" => String(pred_col),
        "model_version" => required_model,
        "horizon_steps" => h,
        "activity_threshold" => Float64(activity_threshold),
        "target_coverage" => Float64(target_coverage),
        "gamma" => Float64(gamma),
        "warmup" => Int(warmup),
        "history_window" => Int(history_window),
        "last_issue_time_utc" => last_issue === nothing ? nothing : string(last_issue),
        "max_target_time_utc" => max_target === nothing ? nothing : string(max_target),
        "clipped_at_utc" => clipped_at === nothing ? nothing : string(clipped_at),
        "all" => _aci_snapshot(states[:all], counts[:all]),
        "quiet" => _aci_snapshot(states[:quiet], counts[:quiet]),
        "disturbed" => _aci_snapshot(states[:disturbed], counts[:disturbed]),
    )
end

function _select_aci_state(entry, latest_dst::Real, activity_threshold::Real,
                           target_coverage::Real, gamma::Real,
                           warmup::Integer, history_window::Integer)
    pool = "all"
    if isfinite(Float64(latest_dst))
        candidate = String(_aci_regime(Float64(latest_dst), activity_threshold))
        snapshot = entry[candidate]
        Int(snapshot["count"]) >= warmup + _ACI_POOL_MARGIN && (pool = candidate)
    end
    snapshot = entry[pool]
    Int(snapshot["count"]) >= warmup + _ACI_POOL_MARGIN || return nothing
    return _restore_aci(snapshot, target_coverage, gamma, warmup, history_window)
end

function _advance_aci_entry!(entry, df::DataFrame, changed_rows::Vector{Int})
    # A new verification can cross the bound used in a rollback. Replay
    # those streams in issue order on their next use.
    get(entry, "clipped_at_utc", missing) === nothing || return false
    haskey(entry, "max_target_time_utc") || return false
    timed = hasproperty(df, :target_time_utc) && hasproperty(df, :latest_dst_time_utc)
    pred_col = Symbol(entry["pred_col"])
    required = (:model_step_hours, pred_col, :observation_dst_nt,
                :issue_time_utc, :latest_dst_nt)
    required_model = _aci_required_model_version(pred_col)
    required_model === nothing || (required = (required..., :model_version))
    all(c -> String(c) in names(df), required) || return true
    target_coverage = Float64(entry["target_coverage"])
    gamma = Float64(entry["gamma"])
    warmup = Int(entry["warmup"])
    history_window = Int(entry["history_window"])
    activity_threshold = Float64(entry["activity_threshold"])
    states = Dict{Symbol,AdaptiveConformal}()
    counts = Dict{Symbol,Int}()
    for pool in (:all, :quiet, :disturbed)
        snapshot = entry[String(pool)]
        ac = _restore_aci(snapshot, target_coverage, gamma, warmup, history_window)
        ac === nothing && return false
        states[pool] = ac
        counts[pool] = Int(snapshot["count"])
    end
    last_issue_raw = entry["last_issue_time_utc"]
    last_issue = last_issue_raw === nothing ? nothing : _parse_dt(last_issue_raw)
    raw_target = entry["max_target_time_utc"]
    max_target = raw_target === nothing ? nothing : _parse_dt(raw_target)
    last_issue !== nothing && timed != (max_target !== nothing) && return false
    ordered_rows = sort(changed_rows; by=i -> _parse_dt(df[i, :issue_time_utc]))
    h = Int(entry["horizon_steps"])
    for row_idx in ordered_rows
        if required_model !== nothing
            model = df[row_idx, :model_version]
            (!ismissing(model) &&
             canonical_operational_model_version(String(model)) == required_model) || continue
        end
        hv = df[row_idx, :model_step_hours]
        pv = df[row_idx, pred_col]
        ov = df[row_idx, :observation_dst_nt]
        (ismissing(hv) || ismissing(pv) || ismissing(ov)) && continue
        Float64(hv) == h || continue
        point = Float64(pv)
        observed = Float64(ov)
        (isfinite(point) && isfinite(observed)) || continue
        issue = _parse_dt(df[row_idx, :issue_time_utc])
        last_issue !== nothing && issue <= last_issue && return false
        if timed
            target = _aci_target_time(issue, df[row_idx, :latest_dst_time_utc],
                                      df[row_idx, :target_time_utc], h)
            max_target = max(something(max_target, target), target)
        end
        last_issue = issue
        adaptive_conformal_step!(states[:all], point, observed)
        counts[:all] += 1
        latest = df[row_idx, :latest_dst_nt]
        if !ismissing(latest) && isfinite(Float64(latest))
            regime = _aci_regime(Float64(latest), activity_threshold)
            adaptive_conformal_step!(states[regime], point, observed)
            counts[regime] += 1
        end
    end
    entry["max_target_time_utc"] = max_target === nothing ? nothing : string(max_target)
    entry["last_issue_time_utc"] = last_issue === nothing ? nothing : string(last_issue)
    for pool in (:all, :quiet, :disturbed)
        entry[String(pool)] = _aci_snapshot(states[pool], counts[pool])
    end
    return true
end

function _pending_from_dataframe(df::DataFrame)
    columns = Set(Symbol.(names(df)))
    required = (:issue_time_utc, :target_time_utc, :model_version,
                :observation_dst_nt)
    all(in(columns), required) || return (Dict{String,Int}(), true)
    pending = Dict{String,Int}()
    complete = true
    for row_idx in 1:nrow(df)
        ismissing(df[row_idx, :observation_dst_nt]) || continue
        vals = (df[row_idx, :issue_time_utc], df[row_idx, :target_time_utc],
                df[row_idx, :model_version])
        any(ismissing, vals) && continue
        key = _pending_key(vals...)
        haskey(pending, key) && continue
        complete = _cache_pending!(pending, key, row_idx, complete)
    end
    return (pending, complete)
end

function _valid_live_state(path::AbstractString)
    state = _read_live_state(path)
    return state !== nothing && _state_matches_log(state, path) ? state : nothing
end

function _persist_live_state_after_table_write!(path::AbstractString, previous_state,
                                                df::DataFrame,
                                                changed_rows::Vector{Int};
                                                revised::Bool=false)
    streams = previous_state === nothing ? Dict{String,Any}() :
              previous_state["aci_streams"]
    if revised
        empty!(streams)
    else
        for key in collect(keys(streams))
            entry = streams[key]
            # A corrupt derived checkpoint must not interrupt the verified
            # log write. Discard it and replay the retained CSV on demand.
            advanced = try
                entry isa AbstractDict && _advance_aci_entry!(entry, df, changed_rows)
            catch err
                err isa InterruptException && rethrow()
                false
            end
            advanced || delete!(streams, key)
        end
    end
    pending, pending_cache_complete = _pending_from_dataframe(df)
    flags = _model_flags(df)
    state = _new_live_state(path, names(df), nrow(df), pending;
                            pending_cache_complete=pending_cache_complete,
                            streams=streams,
                            has_current_model=Bool(flags["has_current_model"]),
                            has_historical_model=Bool(flags["has_historical_model"]),
                            has_ambiguous_model=Bool(flags["has_ambiguous_model"]))
    _write_live_state!(path, state)
    return state
end

function _aci_interval_from_log(log_path::AbstractString, center::Real,
                                horizon_steps::Integer;
                                latest_dst::Real=NaN,
                                latest_dst_time::Union{Nothing,DateTime}=nothing,
                                pred_col::Symbol=:inertial_sindy_pred_dst_nt,
                                activity_threshold::Real=_ACI_ACTIVITY_THRESHOLD_NT,
                                target_coverage::Float64=_ACI_TARGET_COVERAGE,
                                gamma::Float64=_ACI_GAMMA,
                                warmup::Int=_ACI_WARMUP,
                                history_window::Int=_ACI_HISTORY_WINDOW)
    try
        isfile(log_path) || return nothing
        path = String(log_path)
        return _with_forecast_log_lock(path) do
            _recover_append_transaction!(path)
            state = _load_or_rebuild_live_state!(path)
            key = _aci_stream_key(pred_col, horizon_steps, activity_threshold,
                                  target_coverage, gamma, warmup, history_window)
            streams = state["aci_streams"]
            entry = get(streams, key, nothing)
            if !_valid_aci_entry(entry, pred_col, horizon_steps, activity_threshold,
                                 target_coverage, gamma, warmup, history_window; latest_dst_time)
                entry = _build_aci_entry(path, pred_col, horizon_steps, activity_threshold,
                                         target_coverage, gamma, warmup, history_window; latest_dst_time)
                entry === nothing && return nothing
                while !haskey(streams, key) && length(streams) >= _LIVE_ACI_STREAM_LIMIT
                    delete!(streams, first(keys(streams)))
                end
                streams[key] = entry
                _write_live_state!(path, state)
            end
            ac = _select_aci_state(entry, latest_dst, activity_threshold,
                                   target_coverage, gamma, warmup, history_window)
            ac === nothing && return nothing
            s = adaptive_conformal_step!(ac, Float64(center), NaN)
            (isfinite(s.lo) && isfinite(s.hi)) || return nothing
            return (s.lo, s.hi)
        end
    catch e
        e isa InterruptException && rethrow()
        return nothing
    end
end

function _superlearner_calibration_shadow_from_log(log_path::AbstractString,
                                            point::Real, static_lo::Real,
                                            static_hi::Real, model_steps::Integer,
                                            latest_dst_time::DateTime,
                                            issue_time::DateTime;
                                            dst_times=nothing, dst_vals=nothing,
                                            shadow_trial=CalibrationShadowTrials.LEGACY_A3)
    unavailable(status::AbstractString; history_n::Integer=0) =
        (status=String(status), lo=missing, hi=missing, location=missing,
         history_n=Int(history_n))
    try
        !shadow_trial.legacy && issue_time<shadow_trial.start_utc && return unavailable("unavailable:trial_not_started")
        isfile(log_path) || return unavailable("unavailable:no_log")
        (dst_times === nothing) == (dst_vals === nothing) ||
            throw(ArgumentError("Dst times and values must be provided together"))
        dst_times === nothing || length(dst_times) == length(dst_vals) ||
            throw(DimensionMismatch("Dst times and values must have equal length"))
        current_dst = dst_times === nothing ? Dict{DateTime,Float64}() :
                      _dst_lookup(dst_times, dst_vals)
        all(isfinite, values(current_dst)) ||
            throw(ArgumentError("current Dst snapshot contains a non-finite value"))
        history = _with_forecast_log_lock(String(log_path)) do
            _recover_append_transaction!(String(log_path))
            required = (:issue_time_utc, :latest_dst_time_utc, :target_time_utc,
                        :model_step_hours, :observation_dst_nt, :served_pred_dst_nt,
                        :sub_hourly_model_version, :superlearner_status, :superlearner_manifest_sha256)
            trial_fields=(:superlearner_cal_shadow_model_version,:superlearner_cal_shadow_config_sha256)
            selected=shadow_trial.legacy ? collect(required) : vcat(collect(required),collect(trial_fields))
            df = read_table(log_path; select=selected)
            all(String(column) in names(df) for column in selected) || return nothing
            chosen = Dict{Tuple{DateTime,DateTime,String},NamedTuple}()
            for row_idx in 1:nrow(df)
                identity = df[row_idx, :sub_hourly_model_version]
                status = df[row_idx, :superlearner_status]
                (identity isa AbstractString && String(identity) == SUPERLEARNER_SERVED_TAIL_VERSION) ||
                    continue
                (status isa AbstractString && String(status) == SUPERLEARNER_STATUS_OK) || continue
                manifest = df[row_idx, :superlearner_manifest_sha256]
                (manifest isa AbstractString &&
                 String(manifest) == shadow_trial.served_manifest_sha256) || continue
                center = _optional_float(df, row_idx, :served_pred_dst_nt)
                step = _optional_float(df, row_idx, :model_step_hours)
                issue = _parse_dt(df[row_idx, :issue_time_utc])
                issue < issue_time || continue
                if !shadow_trial.legacy
                    issue>=shadow_trial.start_utc || continue
                    isequal(df[row_idx,:superlearner_cal_shadow_model_version],shadow_trial.identity) || continue
                    isequal(df[row_idx,:superlearner_cal_shadow_config_sha256],shadow_trial.config_sha256) || continue
                end
                target = _parse_dt(df[row_idx, :target_time_utc])
                observation = get(current_dst, target,
                                  _optional_float(df, row_idx, :observation_dst_nt))
                (ismissing(observation) || ismissing(center) || ismissing(step)) && continue
                isfinite(observation) && isfinite(center) && isfinite(step) || continue
                step == model_steps || continue
                row_latest = _parse_dt(df[row_idx, :latest_dst_time_utc])
                row_latest <= issue < target || continue
                target - row_latest == Hour(model_steps) || continue
                target <= latest_dst_time || continue
                key = (_floor_hour(issue), target, SUPERLEARNER_SERVED_TAIL_VERSION)
                record = (issue=issue, target=target,
                          residual=Float64(observation) - Float64(center))
                isfinite(record.residual) || continue
                previous = get(chosen, key, nothing)
                if previous === nothing || record.issue > previous.issue
                    chosen[key] = record
                elseif record.issue == previous.issue && record.residual != previous.residual
                    error("conflicting exact-time super-learner calibration-shadow duplicate for $key")
                end
            end
            ordered = sort!(collect(values(chosen));
                            by=record -> (record.target, record.issue))
            return Float64[record.residual for record in ordered]
        end
        history === nothing && return unavailable("unavailable:log_schema")
        result = SolarSINDy._superlearner_calibration_shadow_interval(
            point, static_lo, static_hi, history;
            window=SUPERLEARNER_CALIBRATION_SHADOW_WINDOW,
            warmup=SUPERLEARNER_CALIBRATION_SHADOW_WARMUP,
            width_scale=_superlearner_calibration_shadow_width_scale(model_steps),
        )
        result.available || return unavailable(
            "warmup:$(result.history_n)/$(SUPERLEARNER_CALIBRATION_SHADOW_WARMUP)";
            history_n=result.history_n,
        )
        return (status="ok", lo=Float64(result.lo), hi=Float64(result.hi),
                location=Float64(result.location), history_n=result.history_n)
    catch e
        e isa InterruptException && rethrow()
        @warn "super-learner calibration shadow unavailable; the served interval is unchanged" exception=(e, catch_backtrace())
        return unavailable("unavailable:history_error")
    end
end

const _ISSUE_INTERVAL_POLICIES = (:auto, :static, :aci)

function _checked_interval_policy(policy::Symbol)
    policy in _ISSUE_INTERVAL_POLICIES || throw(ArgumentError(
        "interval_policy must be one of $(join(_ISSUE_INTERVAL_POLICIES, ", ")), got $policy",
    ))
    return policy
end

# Standalone issuance keeps `:auto`: use ACI when this row's residual stream is ready and otherwise
# retain the static/conformal interval. The live monitor passes one explicit policy to every horizon.
# An explicit `:aci` selection must never silently degrade between the batch preflight and issuance.
function _aci_interval_for_policy(policy::Symbol, log_path::AbstractString, center::Real,
                                  horizon_steps::Integer;
                                  latest_dst::Real, pred_col::Symbol,
                                  latest_dst_time::Union{Nothing,DateTime}=nothing,
                                  interval_fn::Function=_aci_interval_from_log)
    selected = _checked_interval_policy(policy)
    selected == :static && return nothing
    interval = interval_fn(
        log_path, center, horizon_steps; latest_dst=latest_dst, pred_col=pred_col, latest_dst_time,
    )
    interval === nothing && selected == :aci && error(
        "Explicit ACI interval policy is unavailable for $pred_col at " *
        "model_step_hours=$(Int(horizon_steps))",
    )
    return interval
end

"""
    _resolve_interval(conformal, center, model_steps, latest_dst, ci05, ci95)

Choose the logged 90% interval. With a deployed conformal calibration, return the
stratified conformal interval around `center` and the tag `"conformal"`;
otherwise pass through the supplied `(ci05, ci95)` and the tag
`"interval_scale"`. Pure, so the interval-source decision is unit-testable
without the network-bound issuance path.
"""
function _resolve_interval(conformal, center::Real, model_steps::Integer,
                           latest_dst::Real, ci05::Real, ci95::Real)
    conformal === nothing && return (Float64(ci05), Float64(ci95), "interval_scale")
    lo, hi = conformal_interval(conformal, center, Float64(model_steps), latest_dst)
    return (lo, hi, "conformal")
end

function _select_model_prediction(model::Symbol, calibration,
                                  latest_dst::Real, drivers,
                                  sindy_core_pred_dst::Real,
                                  sindy_core_ci05_dst::Real,
                                  sindy_core_ci95_dst::Real;
                                  baselines=nothing,
                                  features=nothing,
                                  model_steps::Integer=1)
    if model == :sindy_core
        return (
            model_version="sindy_core",
            pred_dst=Float64(sindy_core_pred_dst),
            ci05_dst=Float64(sindy_core_ci05_dst),
            ci95_dst=Float64(sindy_core_ci95_dst),
            inertial_sindy_pred_dst=missing,
            operational_ci05_dst=missing,
            operational_ci95_dst=missing,
            inertial_sindy_correction=missing,
            inertial_sindy_interval_scale=missing,
            operational_label=missing,
            inertial_sindy_selected_component=missing,
            inertial_sindy_selected_component_pred=missing,
        )
    elseif model == :inertial_sindy
        calibration === nothing && error("operational model requested without calibration")
        operational = operational_inertial_sindy_predict(
            calibration,
            sindy_core_pred_dst,
            sindy_core_ci05_dst,
            sindy_core_ci95_dst,
            features === nothing ?
                _inertial_sindy_features(
                    latest_dst,
                    drivers;
                    baselines=baselines,
                    sindy_core_pred_dst=sindy_core_pred_dst,
                    model_steps=model_steps,
                ) :
                features,
            baselines=baselines,
        )
        return (
            model_version=OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION,
            pred_dst=operational.pred_dst,
            ci05_dst=operational.ci05_dst,
            ci95_dst=operational.ci95_dst,
            inertial_sindy_pred_dst=operational.pred_dst,
            operational_ci05_dst=operational.ci05_dst,
            operational_ci95_dst=operational.ci95_dst,
            inertial_sindy_correction=operational.correction,
            inertial_sindy_interval_scale=operational.interval_scale,
            operational_label=operational.label,
            inertial_sindy_selected_component=operational.selected_component,
            inertial_sindy_selected_component_pred=operational.selected_component_pred,
        )
    else
        error("Unsupported model: $model")
    end
end

function _replay_anchor_hours(plasma::DataFrame, mag::DataFrame, dst_times, replay_hours::Int)
    (isempty(plasma) || isempty(mag) || isempty(dst_times)) &&
        error("No finite OMNI/Dst rows inside replay window")
    dst_dt = DateTime[_parse_dt(t) for t in dst_times]
    latest_complete_sw = _floor_hour(min(maximum(plasma.time_tag), maximum(mag.time_tag)))
    first_complete_sw = _floor_hour(max(minimum(plasma.time_tag), minimum(mag.time_tag))) + Hour(1)
    latest_dst_time = maximum(dst_dt)
    earliest_dst_time = minimum(dst_dt)

    last_anchor = min(latest_complete_sw, latest_dst_time - Hour(1))
    first_anchor = max(first_complete_sw, earliest_dst_time)
    first_anchor <= last_anchor || error("No overlapping replay window between SWPC solar wind and Kyoto Dst feeds")

    requested_start = last_anchor - Hour(replay_hours - 1)
    start_anchor = max(first_anchor, requested_start)
    return collect(start_anchor:Hour(1):last_anchor)
end

function _forecast_one_replay(anchor_time::DateTime, target_time::DateTime,
                              anchor_dst::Float64, drivers;
                              n_steps::Int=1, model::Symbol=:sindy_core, calibration=nothing,
                              core_version::Union{AbstractString,Symbol}=OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION)
    n_steps >= 1 || throw(ArgumentError("n_steps must be ≥ 1"))
    anchor_dst_star = pressure_correct_dst([anchor_dst], [drivers.Pdyn])[1]
    state = init_operational_forecast(;
        version=core_version,
        t0=anchor_time,
        dst0=anchor_dst_star,
    )
    # Integrate n_steps hours forward holding the anchor drivers (persistence of
    # drivers), matching the issuance assumption beyond the last complete hour.
    # forecast_ahead does not mutate state and propagates the ensemble per member;
    # for n_steps=1 it is numerically identical to a single step_forecast! call.
    fc = forecast_ahead(state, drivers.V, drivers.Bz, drivers.By,
                        drivers.n, drivers.Pdyn, n_steps)
    result = fc[n_steps]
    # Advance the baseline ring-current state the same number of steps.
    burton_star = anchor_dst_star
    burton_full_star = anchor_dst_star
    obrien_star = anchor_dst_star
    for _ in 1:n_steps
        burton_star = _advance_baselines(burton_star, drivers).burton
        burton_full_star = _advance_baselines(burton_full_star, drivers).burton_full
        obrien_star = _advance_baselines(obrien_star, drivers).obrien
    end
    baselines = (burton=burton_star, burton_full=burton_full_star, obrien=obrien_star)
    sindy_core_pred = _dst_from_dst_star(result.dst_predicted, drivers.Pdyn)
    sindy_core_ci05 = _dst_from_dst_star(result.dst_ci_05, drivers.Pdyn)
    sindy_core_ci95 = _dst_from_dst_star(result.dst_ci_95, drivers.Pdyn)
    baseline_predictions = (
        persistence=anchor_dst,
        burton=_dst_from_dst_star(baselines.burton, drivers.Pdyn),
        burton_full=_dst_from_dst_star(baselines.burton_full, drivers.Pdyn),
        obrien=_dst_from_dst_star(baselines.obrien, drivers.Pdyn),
    )
    selected = _select_model_prediction(
        model,
        calibration,
        anchor_dst,
        drivers,
        sindy_core_pred,
        sindy_core_ci05,
        sindy_core_ci95,
        baselines=baseline_predictions,
        model_steps=n_steps,
    )

    return (
        model_version=selected.model_version,
        anchor_dst_star=anchor_dst_star,
        pred_dst_star=result.dst_predicted,
        pred_dst=selected.pred_dst,
        ci05_dst=selected.ci05_dst,
        ci95_dst=selected.ci95_dst,
        sindy_core_pred_dst=sindy_core_pred,
        sindy_core_ci05_dst=sindy_core_ci05,
        sindy_core_ci95_dst=sindy_core_ci95,
        inertial_sindy_pred_dst=selected.inertial_sindy_pred_dst,
        operational_ci05_dst=selected.operational_ci05_dst,
        operational_ci95_dst=selected.operational_ci95_dst,
        inertial_sindy_correction=selected.inertial_sindy_correction,
        inertial_sindy_interval_scale=selected.inertial_sindy_interval_scale,
        operational_label=selected.operational_label,
        inertial_sindy_selected_component=selected.inertial_sindy_selected_component,
        inertial_sindy_selected_component_pred=selected.inertial_sindy_selected_component_pred,
        persistence_dst=baseline_predictions.persistence,
        burton_dst=baseline_predictions.burton,
        burton_full_dst=baseline_predictions.burton_full,
        obrien_dst=baseline_predictions.obrien,
    )
end

"""
    _replay_min_hourly_samples(plasma) -> Int

Cadence-aware minimum finite samples per hourly driver window for
[`replay_recent_table`](@ref)'s gap gate. The live gate assumes 1-min RTSW cadence
(~60 samples/hour) and demands `LIVE_MIN_HOURLY_DRIVER_SAMPLES` (~17% coverage) to
reject feed-brownout hours. Archived OMNI is hourly (1 sample/hour), where that floor
is unreachable and every anchor would be rejected. The cadence-aware floor is the
number of samples the observed cadence can supply in one hour, capped at the live
floor: a 1-min (or any sub-6-min) feed still resolves to the full live floor, so the
live-feed gate is never weakened, while hourly archival replay resolves to 1. Cadence
is the median positive inter-sample spacing, robust to the larger gaps between hourly
blocks in sub-hourly fixtures.
"""
function _replay_min_hourly_samples(plasma::DataFrame)
    t = plasma.time_tag
    length(t) < 2 && return 1
    gaps_ms = Int64[]
    for i in 2:length(t)
        d = t[i] - t[i - 1]
        d > Millisecond(0) && push!(gaps_ms, Dates.value(Millisecond(d)))
    end
    isempty(gaps_ms) && return 1
    cadence_min = median(gaps_ms) / 60_000.0
    cadence_min <= 0 && return LIVE_MIN_HOURLY_DRIVER_SAMPLES
    expected = round(Int, 60.0 / cadence_min)
    return clamp(expected, 1, LIVE_MIN_HOURLY_DRIVER_SAMPLES)
end

function replay_recent_table(plasma::DataFrame, mag::DataFrame,
                             dst_times, dst_vals; replay_hours::Int=48,
                             horizons::Vector{Int}=[1],
                             model::Symbol=:sindy_core, calibration=nothing,
                             core_version::Union{AbstractString,Symbol}=OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION,
                             min_samples::Union{Nothing,Int}=nothing)
    isempty(horizons) && throw(ArgumentError("horizons must not be empty"))
    any(<=(0), horizons) && throw(ArgumentError("horizons must be positive"))
    min_samples !== nothing && min_samples < 1 &&
        throw(ArgumentError("min_samples must be at least 1"))
    # Cadence-aware driver-gap floor: keep the live 1-min gate at
    # LIVE_MIN_HOURLY_DRIVER_SAMPLES; admit hourly archival replay (1 sample/hour).
    # An explicit min_samples overrides the inference.
    gate_min = min_samples === nothing ? _replay_min_hourly_samples(plasma) : min_samples
    dst_map = _dst_lookup(dst_times, dst_vals)
    anchors = _replay_anchor_hours(plasma, mag, dst_times, replay_hours)
    rows = NamedTuple[]

    for anchor_time in anchors
        haskey(dst_map, anchor_time) || continue

        source_start = anchor_time - Hour(1)
        source_end = anchor_time
        drivers = _drivers_for_window(plasma, mag, source_start, source_end)
        if !all(isfinite, (drivers.V, drivers.n, drivers.Bz, drivers.By, drivers.Pdyn))
            continue
        end
        # Mirror the issuance C1 guard: `_drivers_for_window` (no fallback) fills an
        # all-NaN window with finite quiet defaults, so the isfinite check above
        # cannot see a fabricated driver. Drop the anchor whenever ANY of the four
        # solar-wind drivers had no finite trailing sample. A no-op on valid data
        # (every window has finite samples), it only rejects fabricated rows.
        if _driver_gap_status(
                _window_finite_count(plasma, :speed, source_start, source_end),
                _window_finite_count(mag, :bz_gsm, source_start, source_end),
                _window_finite_count(plasma, :density, source_start, source_end),
                _window_finite_count(mag, :by_gsm, source_start, source_end);
                min_samples=gate_min,
            ) != :ok
            continue
        end
        features = _inertial_sindy_features(dst_map[anchor_time], drivers)

        for h in horizons
            target_time = anchor_time + Hour(h)
            haskey(dst_map, target_time) || continue

            forecast = _forecast_one_replay(
                anchor_time,
                target_time,
                dst_map[anchor_time],
                drivers,
                n_steps=h,
                model=:sindy_core,
                calibration=nothing,
                core_version=core_version,
            )
            observed = dst_map[target_time]
            in_ci = min(forecast.ci05_dst, forecast.ci95_dst) <= observed <=
                    max(forecast.ci05_dst, forecast.ci95_dst)

            push!(rows, (
                issue_time_utc=string(anchor_time),
                source_driver_start_utc=string(source_start),
                source_driver_end_utc=string(source_end),
                latest_dst_time_utc=string(anchor_time),
                target_time_utc=string(target_time),
                model_step_hours=h,
                model_version=forecast.model_version,
                latest_dst_nt=dst_map[anchor_time],
                observation_dst_nt=observed,
                pred_dst_nt=forecast.pred_dst,
                residual_dst_nt=observed - forecast.pred_dst,
                pred_dst_ci05_nt=forecast.ci05_dst,
                pred_dst_ci95_nt=forecast.ci95_dst,
                observed_in_90ci=in_ci,
                sindy_core_pred_dst_nt=forecast.sindy_core_pred_dst,
                sindy_core_pred_dst_ci05_nt=forecast.sindy_core_ci05_dst,
                sindy_core_pred_dst_ci95_nt=forecast.sindy_core_ci95_dst,
                inertial_sindy_pred_dst_nt=forecast.inertial_sindy_pred_dst,
                inertial_sindy_pred_dst_ci05_nt=forecast.operational_ci05_dst,
                inertial_sindy_pred_dst_ci95_nt=forecast.operational_ci95_dst,
                inertial_sindy_correction_dst_nt=forecast.inertial_sindy_correction,
                inertial_sindy_interval_scale=forecast.inertial_sindy_interval_scale,
                inertial_sindy_calibration_label=forecast.operational_label,
                inertial_sindy_selected_component=forecast.inertial_sindy_selected_component,
                inertial_sindy_selected_component_pred_nt=forecast.inertial_sindy_selected_component_pred,
                persistence_dst_nt=forecast.persistence_dst,
                persistence_residual_dst_nt=observed - forecast.persistence_dst,
                burton_dst_nt=forecast.burton_dst,
                burton_residual_dst_nt=observed - forecast.burton_dst,
                burton_full_dst_nt=forecast.burton_full_dst,
                burton_full_residual_dst_nt=observed - forecast.burton_full_dst,
                obrien_dst_nt=forecast.obrien_dst,
                obrien_residual_dst_nt=observed - forecast.obrien_dst,
                V_kms=drivers.V,
                Bz_nt=drivers.Bz,
                By_nt=drivers.By,
                n_cm3=drivers.n,
                Pdyn_npa=drivers.Pdyn,
                Bsouth_nt=features.Bsouth_nt,
                VBsouth_mvm=features.VBsouth_mvm,
                Bperp_nt=features.Bperp_nt,
                clock_angle_sin2=features.clock_angle_sin2,
                sqrt_Pdyn_npa=features.sqrt_Pdyn_npa,
                replay_note="causal_replay_previous_complete_hour_driver_persistence",
            ))
        end
    end

    isempty(rows) && error("No replay rows could be scored from the available feeds")
    out = SolarSINDy.add_inertial_sindy_features!(DataFrame(rows))
    if model == :inertial_sindy
        calibration === nothing && error("Operational replay requires calibration")
        scored = score_inertial_sindy(out, calibration)
        scored[!, :model_version] = fill(OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION, nrow(scored))
        scored[!, :pred_dst_nt] = scored.inertial_sindy_pred_dst_nt
        scored[!, :pred_dst_ci05_nt] = scored.inertial_sindy_pred_dst_ci05_nt
        scored[!, :pred_dst_ci95_nt] = scored.inertial_sindy_pred_dst_ci95_nt
        scored[!, :residual_dst_nt] = scored.observation_dst_nt .- scored.pred_dst_nt
        scored[!, :observed_in_90ci] = scored.operational_observed_in_90ci
        return scored
    elseif model == :sindy_core
        return out
    else
        error("Unsupported replay model: $model")
    end
end

function _markdown_path(table_path::String)
    root, ext = splitext(table_path)
    return isempty(ext) ? table_path * ".md" : root * ".md"
end

function _fmt_cell(value)
    value isa AbstractString && return value
    value isa Bool && return string(value)
    value isa Real && return string(round(Float64(value); digits=2))
    return string(value)
end

function write_markdown_table(path::String, df::DataFrame; limit::Int=24)
    cols = [
        :issue_time_utc,
        :target_time_utc,
        :model_version,
        :observation_dst_nt,
        :pred_dst_nt,
        :residual_dst_nt,
        :observed_in_90ci,
        :sindy_core_pred_dst_nt,
        :inertial_sindy_pred_dst_nt,
        :inertial_sindy_selected_component,
        :persistence_dst_nt,
        :burton_dst_nt,
        :obrien_dst_nt,
    ]
    view_df = limit == 0 || nrow(df) <= limit ? df : last(df, limit)
    open(path, "w") do io
        println(io, "| ", join(String.(cols), " | "), " |")
        println(io, "| ", join(fill("---", length(cols)), " | "), " |")
        for row in eachrow(view_df)
            println(io, "| ", join((_fmt_cell(row[col]) for col in cols), " | "), " |")
        end
    end
    return path
end

# Scored coverage over the rows that were actually observable. `score_inertial_sindy` records
# `missing` for a row whose observation is absent or non-finite — such a row is neither a hit nor a
# miss — so both the numerator and the DENOMINATOR must exclude it. Returns `(fraction, n)` with
# `fraction = NaN` and `n = 0` when nothing in the frame has been verified yet.
function _observable_coverage(flags)
    hits = 0
    n = 0
    for value in flags
        ismissing(value) && continue
        n += 1
        Bool(value) && (hits += 1)
    end
    return (fraction = n == 0 ? NaN : hits / n, n = n)
end

function _print_replay_metrics(df::DataFrame)
    println("Recent causal replay rows: $(nrow(df))")
    for (name, col) in (
        ("Operational", :inertial_sindy_pred_dst_nt),
        ("SINDy core", :sindy_core_pred_dst_nt),
        ("Persistence", :persistence_dst_nt),
        ("Burton", :burton_dst_nt),
        ("BurtonFull", :burton_full_dst_nt),
        ("OBrien", :obrien_dst_nt),
        ("Logged model", :pred_dst_nt),
    )
        String(col) in names(df) || continue
        vals = df[!, col]
        all(ismissing, vals) && continue
        idx = .!ismissing.(vals)
        _print_metric(name, Float64.(vals[idx]), Float64.(df.observation_dst_nt[idx]))
    end
    coverage = _observable_coverage(df.observed_in_90ci)
    println(
        "Logged-model 90% coverage n=$(coverage.n) coverage=",
        round(coverage.fraction; digits=3),
    )
    return nothing
end

function run_replay_recent(cfg::LiveVerifyConfig)
    plasma = fetch_swpc_plasma(; max_retries=3, retry_delay_sec=1.0)
    mag = fetch_swpc_mag(; max_retries=3, retry_delay_sec=1.0)
    dst_times, dst_vals = _fetch_dst()
    calibration = _load_calibration_for_model(cfg)
    df = replay_recent_table(plasma, mag, dst_times, dst_vals;
        replay_hours=cfg.replay_hours,
        horizons=cfg.replay_horizons,
        model=cfg.model,
        calibration=calibration,
    )

    dir = dirname(cfg.table_path)
    !isempty(dir) && mkpath(dir)
    write_table(cfg.table_path, df)
    md_path = _markdown_path(cfg.table_path)
    write_markdown_table(md_path, df; limit=cfg.table_limit)

    _print_replay_metrics(df)
    println("Wrote CSV table: $(cfg.table_path)")
    println("Wrote Markdown table: $md_path")
    return df
end

function _omni_replay_inputs(path::String, year_start::Int, year_end::Int)
    isfile(path) || error(
        "OMNI CSV not found: $path. Run the OMNI extraction workflow or pass --omni=PATH."
    )
    df = parse_omni2(path; year_start=year_start, year_end=year_end)
    # Replay drivers are issue-time inputs: use the strictly causal (forward-fill)
    # cleaning so no gap hour is filled with a value measured after it.
    clean_omni_data!(df; causal=true)
    required = [:datetime, :V, :Bz, :By, :n, :Pdyn, :Dst]
    _require_live_columns(df, required)

    # Split the validity masks. Anchors need finite DRIVERS (an anchor cannot be issued without
    # observed solar wind — leakage-safe), so the plasma/mag frames keep the joint driver filter
    # (identical to the previous behavior: `quality==1` already requires V/Bz/Dst present). A TARGET
    # hour, however, only needs a finite observed Dst to be scored: gating the returned Dst series on
    # driver completeness silently dropped known-Dst target hours during archive-era driver outages
    # (e.g. severe-storm main phases with V/n fill), biasing pooled skill toward easier hours. The
    # target Dst series is therefore built from all finite-Dst rows, independent of driver presence.
    driver_valid = trues(nrow(df))
    for col in (:V, :Bz, :By, :n, :Pdyn)
        driver_valid .&= isfinite.(Float64.(df[!, col]))
    end
    String(:quality) in names(df) && (driver_valid .&= df.quality .== 1)
    dst_valid = isfinite.(Float64.(df.Dst))

    df_drivers = df[driver_valid, :]
    sort!(df_drivers, :datetime)
    nrow(df_drivers) >= 3 || error("Need at least 3 finite-driver OMNI rows for replay")
    df_dst = df[dst_valid, :]
    sort!(df_dst, :datetime)
    nrow(df_dst) >= 3 || error("Need at least 3 finite-Dst OMNI rows for replay")

    plasma = DataFrame(
        time_tag=DateTime.(df_drivers.datetime),
        speed=Float64.(df_drivers.V),
        density=Float64.(df_drivers.n),
    )
    mag = DataFrame(
        time_tag=DateTime.(df_drivers.datetime),
        bz_gsm=Float64.(df_drivers.Bz),
        by_gsm=Float64.(df_drivers.By),
    )
    return plasma, mag, DateTime.(df_dst.datetime), Float64.(df_dst.Dst)
end

"""Slice replay drivers and Dst observations independently to `[t0, t1]`.

The finite-driver frames and finite-Dst vector intentionally have different row
support. A Dst-derived Boolean mask must therefore never index the driver
frames. This helper preserves each source's own timestamps and fails closed on
malformed paired inputs.
"""
function _slice_replay_window(plasma::DataFrame, mag::DataFrame,
                              dst_times, dst_vals,
                              t0::DateTime, t1::DateTime)
    t0 <= t1 || throw(ArgumentError("replay window starts after it ends"))
    length(dst_times) == length(dst_vals) || throw(DimensionMismatch(
        "Dst timestamp/value lengths differ: $(length(dst_times)) vs $(length(dst_vals))",
    ))
    :time_tag in propertynames(plasma) || throw(ArgumentError("plasma omits time_tag"))
    :time_tag in propertynames(mag) || throw(ArgumentError("mag omits time_tag"))
    mp = (plasma.time_tag .>= t0) .& (plasma.time_tag .<= t1)
    mm = (mag.time_tag .>= t0) .& (mag.time_tag .<= t1)
    md = (dst_times .>= t0) .& (dst_times .<= t1)
    return plasma[mp, :], mag[mm, :], dst_times[md], dst_vals[md]
end

function run_replay_omni(cfg::LiveVerifyConfig)
    plasma, mag, dst_times, dst_vals =
        _omni_replay_inputs(cfg.omni_path, cfg.omni_year_start, cfg.omni_year_end)
    calibration = _load_calibration_for_model(cfg)
    df = replay_recent_table(plasma, mag, dst_times, dst_vals;
        replay_hours=cfg.replay_hours,
        horizons=cfg.replay_horizons,
        model=cfg.model,
        calibration=calibration,
    )

    dir = dirname(cfg.table_path)
    !isempty(dir) && mkpath(dir)
    write_table(cfg.table_path, df)
    md_path = _markdown_path(cfg.table_path)
    write_markdown_table(md_path, df; limit=cfg.table_limit)

    println(
        "OMNI causal replay years: $(cfg.omni_year_start)-$(cfg.omni_year_end); " *
        "finite rows available=$(length(dst_vals)); scored rows=$(nrow(df))"
    )
    _print_replay_metrics(df)
    println("Wrote CSV table: $(cfg.table_path)")
    println("Wrote Markdown table: $md_path")
    return df
end

const OPERATIONAL_FULL_FEATURES = Symbol[
    :latest_dst_nt,
    :V_kms,
    :Bz_nt,
    :By_nt,
    :n_cm3,
    :Pdyn_npa,
    :Bsouth_nt,
    :VBsouth_mvm,
    :Bperp_nt,
    :clock_angle_sin2,
    :sqrt_Pdyn_npa,
]

const OPERATIONAL_MEMORY_FEATURES = vcat(OPERATIONAL_FULL_FEATURES, Symbol[
    :dst_delta_1h_nt,
    :dst_delta_3h_nt,
    :Bz_delta_1h_nt,
    :VBsouth_delta_1h_mvm,
    :VBsouth_mean_3h_mvm,
    :Bsouth_mean_3h_nt,
])

const OPERATIONAL_MEMORY_EXPERT_FEATURES = vcat(OPERATIONAL_MEMORY_FEATURES, Symbol[
    :baseline_spread_nt,
    :v1_minus_persistence_nt,
    :obrien_minus_v1_nt,
    :burton_minus_v1_nt,
])

# Lead-aware terms are restricted to the declared operational horizons. The
# indicators provide lead-specific intercepts, while the interactions scale only
# issue-time state and core/persistence disagreement. No target-time value enters.
const OPERATIONAL_MEMORY_EXPERT_LEAD_FEATURES = vcat(OPERATIONAL_MEMORY_EXPERT_FEATURES, Symbol[
    :lead_2h_indicator,
    :lead_3h_indicator,
    :lead_6h_indicator,
    :lead_latest_dst_interaction,
    :lead_v1_persistence_interaction,
])

const OPERATIONAL_BASE_FEATURES = Symbol[
    :latest_dst_nt,
    :V_kms,
    :Bz_nt,
    :By_nt,
    :n_cm3,
    :Pdyn_npa,
]

const OPERATIONAL_COUPLING_FEATURES = Symbol[
    :latest_dst_nt,
    :Bsouth_nt,
    :VBsouth_mvm,
    :Bperp_nt,
    :clock_angle_sin2,
    :sqrt_Pdyn_npa,
]

function _operational_feature_sets()
    return Pair{String,Vector{Symbol}}[
        "memory_expert_lead" => copy(OPERATIONAL_MEMORY_EXPERT_LEAD_FEATURES),
        "memory_expert" => copy(OPERATIONAL_MEMORY_EXPERT_FEATURES),
        "memory" => copy(OPERATIONAL_MEMORY_FEATURES),
        "full" => copy(OPERATIONAL_FULL_FEATURES),
        "base" => copy(OPERATIONAL_BASE_FEATURES),
        "coupling" => copy(OPERATIONAL_COUPLING_FEATURES),
        "latest_dst" => Symbol[:latest_dst_nt],
    ]
end

function _chronological_train_validation_test(df::DataFrame,
                                              train_fraction::Float64,
                                              validation_fraction::Float64)
    sort_cols = Symbol[]
    String(:issue_time_utc) in names(df) && push!(sort_cols, :issue_time_utc)
    !isempty(sort_cols) && sort!(df, sort_cols)
    n = nrow(df)
    n >= 3 || throw(ArgumentError("Need at least 3 rows for fit/validation/holdout split"))

    # F3: split by ANCHOR (issue_time), not by raw row index. With multi-horizon
    # replay an anchor contributes several rows (one per lead); a raw-index cut can
    # straddle one anchor's rows across train/validation/holdout, leaking the same
    # issue time into multiple splits. Partition the unique sorted anchors by
    # fraction and assign each anchor's whole row block to one split, so the
    # issue_time sets are pairwise disjoint. With one row per anchor (the
    # single-horizon table) this reduces to the original index split.
    if String(:issue_time_utc) in names(df)
        anchors = unique(df.issue_time_utc)            # sorted: df is sorted above
        na = length(anchors)
        na >= 3 || throw(ArgumentError("Need at least 3 distinct anchors for fit/validation/holdout split"))
        na_train = clamp(floor(Int, train_fraction * na), 1, na - 2)
        na_validation = clamp(floor(Int, validation_fraction * na), 1, na - na_train - 1)
        split_of = Dict{eltype(anchors),Int}()
        for (i, a) in enumerate(anchors)
            split_of[a] = i <= na_train ? 1 : (i <= na_train + na_validation ? 2 : 3)
        end
        s = [split_of[a] for a in df.issue_time_utc]
        return _embargo_splits(df[s .== 1, :], df[s .== 2, :], df[s .== 3, :])
    end

    n_train = clamp(floor(Int, train_fraction * n), 1, n - 2)
    n_validation = clamp(floor(Int, validation_fraction * n), 1, n - n_train - 1)
    train = df[1:n_train, :]
    validation = df[n_train + 1:n_train + n_validation, :]
    holdout = df[n_train + n_validation + 1:end, :]
    return _embargo_splits(train, validation, holdout)
end

# Purged/embargoed split: drop whole later-split anchor blocks until each retained issue time is
# strictly after the previous split's last target observation. Comparing target-to-target is not
# sufficient: it can retain a forecast issued before an earlier split's longest-horizon target was
# observed. The issue-time filter preserves all horizons for each retained anchor. When issue time
# is unavailable, retain the older target-time-only fallback; with no target time this is a no-op.
function _embargo_splits(train::DataFrame, validation::DataFrame, holdout::DataFrame)
    target_col = :target_time_utc
    issue_col = :issue_time_utc
    _max_target(d) = (nrow(d) == 0 || !(String(target_col) in names(d))) ? nothing :
        maximum(_parse_dt(x) for x in d[!, target_col] if !ismissing(x); init=typemin(DateTime))
    function _issued_after(d, t)
        (t === nothing || nrow(d) == 0) && return d
        filter_col = String(issue_col) in names(d) ? issue_col : target_col
        String(filter_col) in names(d) || return d
        return d[[(!ismissing(x) && _parse_dt(x) > t) for x in d[!, filter_col]], :]
    end
    tr_max = _max_target(train)
    validation = _issued_after(validation, tr_max)
    va_max = _max_target(validation)
    # Purge holdout against the latest PRIOR target: validation's when it survived, else train's
    # (an embargo-emptied validation split must not leave holdout un-purged against train).
    holdout = _issued_after(holdout, va_max === nothing ? tr_max : va_max)
    return train, validation, holdout
end

function _operational_base_prediction_table(df::DataFrame)
    out = copy(df)
    core_cols = [:sindy_core_pred_dst_nt, :sindy_core_pred_dst_ci05_nt, :sindy_core_pred_dst_ci95_nt]
    if all(String(c) in names(out) for c in core_cols)
        out[!, :pred_dst_nt] = Float64.(out.sindy_core_pred_dst_nt)
        out[!, :pred_dst_ci05_nt] = Float64.(out.sindy_core_pred_dst_ci05_nt)
        out[!, :pred_dst_ci95_nt] = Float64.(out.sindy_core_pred_dst_ci95_nt)
    end
    return out
end

function _scored_metric(scored::DataFrame, pred_col::Symbol)
    preds, obs = _metric_rows(scored, pred_col)
    m = _metric_values(preds, obs)
    m === nothing && throw(ArgumentError("no finite rows for metric column $pred_col"))
    return m
end

"""
    _paired_gate_metrics(scored, pred_cols)

Compute metrics for several predictor columns over a SINGLE common finite-row
mask: a row counts only when its observation and EVERY listed prediction are
present and finite (`isfinite`, not just `!ismissing`). F6: the validation gate
compares the calibrated center against the uncorrected SINDy center,
persistence, and O'Brien, so a
missing/NaN baseline row must drop the whole comparison row from all metrics.
Otherwise the comparison is unpaired (different n per column) and a baseline can
look artificially better or worse than operational. Returns a `Dict{Symbol,NamedTuple}`
keyed by predictor column.
"""
function _paired_gate_metrics(scored::DataFrame, pred_cols::Vector{Symbol})
    cols = Symbol[c for c in pred_cols if String(c) in names(scored)]
    isempty(cols) && throw(ArgumentError("no listed predictor columns present in scored frame"))
    finite(df, i, c) = begin
        v = _optional_float(df, i, c)
        !ismissing(v) && isfinite(Float64(v))
    end
    obs = Float64[]
    series = Dict(c => Float64[] for c in cols)
    for i in 1:nrow(scored)
        (finite(scored, i, :observation_dst_nt) && all(finite(scored, i, c) for c in cols)) || continue
        push!(obs, Float64(_optional_float(scored, i, :observation_dst_nt)))
        for c in cols
            push!(series[c], Float64(_optional_float(scored, i, c)))
        end
    end
    out = Dict{Symbol,NamedTuple}()
    for c in cols
        m = _metric_values(series[c], obs)
        m === nothing && throw(ArgumentError("no common finite rows for paired gate metric $c"))
        out[c] = m
    end
    return out
end

function _require_live_columns(df::DataFrame, cols)
    missing_cols = [String(c) for c in cols if !(String(c) in names(df))]
    isempty(missing_cols) || throw(ArgumentError(
        "missing required live workflow column(s): $(join(missing_cols, ", "))"
    ))
    return nothing
end

function _calibration_with_validation_selector(cal::InertialSindyCalibration,
                                               selector;
                                               label::AbstractString=cal.label)
    return InertialSindyCalibration(
        copy(cal.feature_names),
        copy(cal.feature_mean),
        copy(cal.feature_scale),
        copy(cal.coefficients),
        cal.interval_scale,
        label,
        selector_names=copy(selector.selector_names),
        selector_rmse=copy(selector.selector_rmse),
        selector_mae=copy(selector.selector_mae),
        selector_half_width=copy(selector.selector_half_width),
        selector_weights=selector.selector_weights === nothing ? nothing : copy(selector.selector_weights),
        selected_component=selector.selected_component,
        guard_margin_nt=cal.guard_margin_nt,
        supported_model_steps=copy(cal.supported_model_steps),
    )
end

function _calibration_with_forced_component(cal::InertialSindyCalibration,
                                            component::Symbol;
                                            label::AbstractString=cal.label)
    component in cal.selector_names ||
        throw(ArgumentError("cannot force unavailable operational component: $component"))
    selector = (
        selector_names=copy(cal.selector_names),
        selector_rmse=copy(cal.selector_rmse),
        selector_mae=copy(cal.selector_mae),
        selector_half_width=copy(cal.selector_half_width),
        selector_weights=nothing,
        selected_component=component,
    )
    return _calibration_with_validation_selector(cal, selector; label=label)
end

function _operational_gate_pass(operational_metric, baseline_metric)
    return operational_metric.rmse < baseline_metric.rmse && operational_metric.mae <= baseline_metric.mae
end

function _selection_path(calibration_path::String)
    out = replace(calibration_path, r"\.csv$" => "_selection.csv")
    return out == calibration_path ? calibration_path * "_selection.csv" : out
end

function _conformal_path(calibration_path::String)
    out = replace(calibration_path, r"\.csv$" => "_conformal.csv")
    return out == calibration_path ? calibration_path * "_conformal.csv" : out
end

# Lead time [hr] for each scored row: prefer model_step_hours, else 1.0 (the
# replay calibration table is 1-step; multi-horizon stratification needs the
# multi-horizon replay).
function _scored_horizons(scored::DataFrame)
    String(:model_step_hours) in names(scored) || return fill(1.0, nrow(scored))
    return Float64[ismissing(x) ? 1.0 : Float64(x) for x in scored.model_step_hours]
end

function _supported_horizon_edges(model_steps::AbstractVector{<:Integer})
    steps = sort!(unique(Int.(model_steps)))
    !isempty(steps) && all(>(0), steps) || throw(ArgumentError(
        "supported model steps must contain positive integers",
    ))
    edges = Float64[0.0]
    for i in 1:(length(steps) - 1)
        push!(edges, (steps[i] + steps[i + 1]) / 2)
    end
    push!(edges, Inf)
    return edges
end

"""
    _fit_deployed_conformal(scored, cfg)

Fit a stratified conformal calibration from the DEPLOYED model's residuals on
`scored` (the validation split — out-of-sample for the ridge β, model frozen),
using the operational point forecast, horizon, and issue-time Dst. Returns `nothing` if
there are no finite calibration rows.
"""
function _fit_deployed_conformal(
    scored::DataFrame,
    cfg::LiveVerifyConfig;
    supported_model_steps::AbstractVector{<:Integer}=Int[],
)
    nrow(scored) >= 1 || return nothing
    pts = Float64.(scored.inertial_sindy_pred_dst_nt)
    obs = Float64.(scored.observation_dst_nt)
    hor = _scored_horizons(scored)
    latest = Float64.(scored.latest_dst_nt)
    any(i -> isfinite(pts[i]) && isfinite(obs[i]), eachindex(pts)) || return nothing
    isempty(supported_model_steps) &&
        return fit_conformal(pts, obs, hor, latest; coverage=cfg.inertial_sindy_interval_coverage)
    return fit_conformal(
        pts, obs, hor, latest;
        coverage=cfg.inertial_sindy_interval_coverage,
        horizon_edges=_supported_horizon_edges(supported_model_steps),
    )
end

function _select_validated_inertial_sindy_calibration(train::DataFrame,
                                          validation::DataFrame,
                                          cfg::LiveVerifyConfig)
    # Leakage-free selection: the ridge coefficients AND the component selector
    # are fit on `train` only (inside fit_inertial_sindy_calibration). The
    # feature set / ridge / component are then chosen by performance on
    # `validation` — rows used to fit neither. The holdout is never seen here.
    candidates = NamedTuple[]
    best = nothing
    for feature_spec in _operational_feature_sets()
        feature_set, feature_names = first(feature_spec), last(feature_spec)
        all(String(c) in names(train) for c in feature_names) || continue
        nrow(train) > length(feature_names) + 1 || continue
        for ridge in cfg.operational_ridge_grid
            label = "operational_inertial_sindy_$(feature_set)_ridge$(ridge)_fit$(nrow(train))"
            cal = try
                cal0 = fit_inertial_sindy_calibration(
                    train;
                    feature_names=feature_names,
                    ridge=ridge,
                    interval_coverage=cfg.inertial_sindy_interval_coverage,
                    guard_margin_nt=cfg.operational_selector_margin_nt,
                    label=label,
                )
                # Robustness guard: on a small fit set a baseline component can
                # win on noise. Force the corrected operational center instead.
                (nrow(train) < OPERATIONAL_MIN_COMPONENT_ROWS && cal0.selected_component != :inertial_sindy) ?
                    _calibration_with_forced_component(cal0, :inertial_sindy; label=label * "_minsample_operational") :
                    cal0
            catch err
                err isa InterruptException && rethrow()
                push!(candidates, (
                    feature_set=feature_set,
                    ridge=ridge,
                    selected_component="failed",
                    validation_n=0,
                    validation_rmse_nt=NaN,
                    validation_mae_nt=NaN,
                    validation_bias_nt=NaN,
                    validation_preupgrade_rmse_nt=NaN,
                    validation_persistence_rmse_nt=NaN,
                    validation_obrien_rmse_nt=NaN,
                    validation_coverage=NaN,
                    beats_preupgrade=false,
                    beats_persistence=false,
                    beats_obrien=false,
                    coverage_ok=false,
                    gate_pass=false,
                    error=String(nameof(typeof(err))),
                ))
                continue
            end

            # Evaluate purely on the held-out validation split. F6: operational, the
            # uncorrected SINDy center, persistence, and O'Brien metrics share ONE
            # common finite-row mask so the gate comparison is paired (equal n);
            # a missing/NaN baseline row drops from all columns rather than only
            # its own column.
            vs = score_inertial_sindy(validation, cal)
            has_obrien = String(:obrien_dst_nt) in names(vs)
            gate_cols = has_obrien ?
                Symbol[:inertial_sindy_pred_dst_nt, :pred_dst_nt, :latest_dst_nt, :obrien_dst_nt] :
                Symbol[:inertial_sindy_pred_dst_nt, :pred_dst_nt, :latest_dst_nt]
            gate_metrics = _paired_gate_metrics(vs, gate_cols)
            inm = gate_metrics[:inertial_sindy_pred_dst_nt]
            basem = gate_metrics[:pred_dst_nt]
            # Persistence forecast = latest observed Dst at issue time.
            persm = gate_metrics[:latest_dst_nt]
            obrm = has_obrien ? gate_metrics[:obrien_dst_nt] : nothing
            # Coverage over observable rows only: an unverified row is not a coverage failure, and
            # counting it as one would push a sound candidate below operational_coverage_floor.
            cov = _observable_coverage(vs.operational_observed_in_90ci).fraction
            beats_base = _operational_gate_pass(inm, basem)
            beats_pers = _operational_gate_pass(inm, persm)
            beats_obr = obrm === nothing ? true : _operational_gate_pass(inm, obrm)
            cov_ok = isfinite(cov) && cov >= cfg.operational_coverage_floor
            gate = beats_base && beats_pers && beats_obr && cov_ok
            row = (
                feature_set=feature_set,
                ridge=ridge,
                selected_component=String(cal.selected_component),
                validation_n=inm.n,
                validation_rmse_nt=inm.rmse,
                validation_mae_nt=inm.mae,
                validation_bias_nt=inm.bias,
                validation_preupgrade_rmse_nt=basem.rmse,
                validation_persistence_rmse_nt=persm.rmse,
                validation_obrien_rmse_nt=(obrm === nothing ? NaN : obrm.rmse),
                validation_coverage=cov,
                beats_preupgrade=beats_base,
                beats_persistence=beats_pers,
                beats_obrien=beats_obr,
                coverage_ok=cov_ok,
                gate_pass=gate,
                error="",
            )
            push!(candidates, row)
            # Rank gate-passers first, then by validation RMSE/MAE.
            key = (gate ? 0 : 1, inm.rmse, inm.mae, ridge)
            if best === nothing || key < best.key
                best = (;
                    key, cal, row, gate_pass=gate,
                    validation_rmse=inm.rmse,
                    validation_mae=inm.mae,
                    validation_coverage=cov,
                )
            end
        end
    end
    best === nothing && throw(ArgumentError("no Operational calibration candidate could be fit"))
    return (; best..., candidates=DataFrame(candidates))
end

function fit_inertial_sindy_calibration!(cfg::LiveVerifyConfig)
    isfile(cfg.table_path) || error("Replay table not found: $(cfg.table_path)")
    raw_table = _operational_base_prediction_table(read_table(cfg.table_path))
    # Force a fresh, timestamp-based recompute of the derived memory features: add_inertial_sindy_
    # features! skips columns already present, so a persisted table written before the row-lag→hour-lag
    # fix would otherwise deploy hour-mislabeled coefficients. Dropping them guarantees fit-time and
    # live-issuance memory features share the true-hourly-delta semantics.
    for c in (:dst_delta_1h_nt, :dst_delta_3h_nt, :dst_delta_6h_nt, :Bz_delta_1h_nt,
              :VBsouth_delta_1h_mvm, :VBsouth_mean_3h_mvm, :VBsouth_mean_6h_mvm,
              :Bsouth_mean_3h_nt, :Bsouth_mean_6h_nt)
        String(c) in names(raw_table) && select!(raw_table, Not(c))
    end
    df = SolarSINDy.add_inertial_sindy_features!(raw_table)
    nrow(df) >= 8 || error("Need at least 8 replay rows to fit/select/test operational calibration")
    train, validation, holdout = _chronological_train_validation_test(
        df,
        cfg.operational_train_fraction,
        cfg.operational_validation_fraction,
    )
    # The purge/embargo can delete every validation anchor (multi-horizon, short replay). The paired
    # validation gate cannot be evaluated on zero rows, so fail closed with a named reason instead of
    # an opaque metric error from inside candidate selection.
    nrow(validation) == 0 && throw(ArgumentError(
        "validation_split_too_thin: the purge/embargo left 0 validation rows " *
        "(every validation anchor was issued at or before the last train target). Use a longer " *
        "replay, fewer/shorter replay horizons, or a larger operational_validation_fraction.",
    ))
    selection = _select_validated_inertial_sindy_calibration(train, validation, cfg)
    candidate_cal = selection.cal

    # F5: the coverage-floor gate is only trustworthy when the validation split is
    # large enough to estimate coverage. With a single-row validation it degenerates
    # into a 0/1 check, so refuse to trust the operational acceptance gate below this count
    # and deploy the SINDy-core-equivalent fallback instead (M3 minimum-validation guard).
    validation_trusted = nrow(validation) >= OPERATIONAL_MIN_VALIDATION_ROWS

    # F1+F2 (M8): the OPERATIONALLY-SERVED interval is the conformal sidecar, not
    # the legacy interval_scale band the validation gate inspects. Fit the sidecar
    # from the operational CANDIDATE's validation residuals and require its holdout coverage
    # to clear the floor as part of the deploy decision; otherwise the candidate is
    # rejected even when the legacy band over-covered on validation. The candidate
    # splits are scored here only to drive that served-interval gate.
    candidate_validation_scored = score_inertial_sindy(validation, candidate_cal)
    candidate_holdout_scored = score_inertial_sindy(holdout, candidate_cal)
    candidate_conformal = _fit_deployed_conformal(
        candidate_validation_scored, cfg;
        supported_model_steps=candidate_cal.supported_model_steps,
    )
    candidate_conformal_holdout_coverage = NaN
    if candidate_conformal !== nothing && nrow(candidate_holdout_scored) >= 1
        candidate_conformal_holdout_coverage = conformal_coverage(
            candidate_conformal,
            Float64.(candidate_holdout_scored.inertial_sindy_pred_dst_nt),
            Float64.(candidate_holdout_scored.observation_dst_nt),
            _scored_horizons(candidate_holdout_scored),
            Float64.(candidate_holdout_scored.latest_dst_nt),
        )
    end
    # The served (conformal) interval must clear the floor on the held-out split.
    # If it cannot be measured (no holdout rows / no conformal fit), treat it as
    # not satisfied so the gate fails closed rather than shipping an unchecked band.
    conformal_gate_ok = isfinite(candidate_conformal_holdout_coverage) &&
        candidate_conformal_holdout_coverage >= cfg.operational_coverage_floor

    deploy = selection.gate_pass && validation_trusted && conformal_gate_ok
    deploy_block_reason = if !selection.gate_pass
        "validation_acceptance_gate"
    elseif !validation_trusted
        "validation_split_too_thin"
    elseif !conformal_gate_ok
        "conformal_holdout_undercover"
    else
        ""
    end

    # Acceptance gate decides deployment. A operational candidate that does not strictly
    # beat the uncorrected SINDy center and persistence on validation, fails O'Brien,
    # has too thin a validation split, or whose SERVED conformal interval
    # under-covers the holdout is NOT shipped; a SINDy-core-equivalent (zero-correction)
    # fallback is deployed instead.
    cal = if deploy
        candidate_cal
    else
        default_inertial_sindy_calibration(
            feature_names=copy(candidate_cal.feature_names),
            label="operational_inertial_sindy_fallback_v1_equiv",
            supported_model_steps=copy(candidate_cal.supported_model_steps),
        )
    end
    write_inertial_sindy_calibration(cfg.inertial_sindy_calibration_path, cal)

    train_scored = score_inertial_sindy(train, cal)
    validation_scored = score_inertial_sindy(validation, cal)
    # Holdout is never used to select feature set, ridge, component, or any tuning
    # parameter — those are chosen on validation only. It is read for honest
    # out-of-sample reporting and, since F1+F2, as a single final go/no-go safety
    # gate on the Operational conformal interval's coverage (M8); it does not feed back
    # into model selection.
    holdout_scored = score_inertial_sindy(holdout, cal)
    holdout_operational = _scored_metric(holdout_scored, :inertial_sindy_pred_dst_nt)
    # Observable rows only: the holdout safety gate must not read an unverified row as an interval
    # failure, or a split that simply has not been scored yet blocks deployment of a sound interval.
    holdout_coverage = _observable_coverage(holdout_scored.operational_observed_in_90ci).fraction

    selection_audit = copy(selection.candidates)
    selected_mask = (selection_audit.feature_set .== selection.row.feature_set) .&
                    (selection_audit.ridge .== selection.row.ridge)
    selection_audit[!, :selected_by_validation] = selected_mask
    selection_audit[!, :deployed] = selected_mask .& deploy
    selection_audit[!, :final_component] = fill(String(cal.selected_component), nrow(selection_audit))
    selection_audit[!, :acceptance_gate_pass] = fill(deploy, nrow(selection_audit))
    selection_audit[!, :validation_trusted] = fill(validation_trusted, nrow(selection_audit))
    selection_audit[!, :conformal_holdout_coverage] =
        fill(candidate_conformal_holdout_coverage, nrow(selection_audit))
    selection_audit[!, :conformal_gate_pass] = fill(conformal_gate_ok, nrow(selection_audit))
    selection_audit[!, :deploy_block_reason] = fill(deploy_block_reason, nrow(selection_audit))
    selection_audit[!, :holdout_n] = fill(holdout_operational.n, nrow(selection_audit))
    selection_audit[!, :holdout_rmse_nt] = fill(holdout_operational.rmse, nrow(selection_audit))
    selection_audit[!, :holdout_mae_nt] = fill(holdout_operational.mae, nrow(selection_audit))
    selection_audit[!, :holdout_coverage] = fill(holdout_coverage, nrow(selection_audit))
    selection_path = _selection_path(cfg.inertial_sindy_calibration_path)
    write_table(selection_path, selection_audit)

    train_scored[!, :operational_split] = fill("fit", nrow(train_scored))
    validation_scored[!, :operational_split] = fill("validation", nrow(validation_scored))
    holdout_scored[!, :operational_split] = fill("holdout", nrow(holdout_scored))
    scored = vcat(train_scored, validation_scored, holdout_scored; cols=:union)
    scored_path = replace(cfg.inertial_sindy_calibration_path, r"\.csv$" => "_scored.csv")
    scored_path == cfg.inertial_sindy_calibration_path &&
        (scored_path = cfg.inertial_sindy_calibration_path * "_scored.csv")
    write_table(scored_path, scored)

    # Conformal predictive-interval calibration (N1). Fit from the DEPLOYED model's
    # validation residuals (out-of-sample for β), persist a sidecar, and report
    # coverage on the untouched holdout — the honest out-of-sample check. When operational
    # deploys, this reproduces the candidate sidecar already gated above.
    conformal = _fit_deployed_conformal(
        validation_scored, cfg;
        supported_model_steps=cal.supported_model_steps,
    )
    conformal_path = _conformal_path(cfg.inertial_sindy_calibration_path)
    holdout_conformal_coverage = NaN
    if conformal === nothing
        @warn "No finite validation rows for conformal calibration; conformal sidecar not written."
    else
        write_conformal_calibration(
            conformal_path, conformal;
            point_calibration_sha256=bytes2hex(sha256(read(cfg.inertial_sindy_calibration_path))),
            supported_model_steps=join(cal.supported_model_steps, ";"),
        )
        if nrow(holdout_scored) >= 1
            holdout_conformal_coverage = conformal_coverage(
                conformal,
                Float64.(holdout_scored.inertial_sindy_pred_dst_nt),
                Float64.(holdout_scored.observation_dst_nt),
                _scored_horizons(holdout_scored),
                Float64.(holdout_scored.latest_dst_nt),
            )
        end
    end

    println("Fitted Operational calibration: $(cfg.inertial_sindy_calibration_path)")
    println("Wrote operational candidate selection audit: $selection_path")
    conformal === nothing || println("Wrote conformal calibration: $conformal_path")
    println("Scored replay rows: $scored_path")
    println(
        "Fit rows: $(nrow(train)); validation rows: $(nrow(validation)); " *
        "holdout rows: $(nrow(holdout)) (holdout scored once; not used to rank/tune candidates — only as the single-use deploy safety gate)"
    )
    if deploy
        println(
            "Deployed operational candidate: feature_set=$(selection.row.feature_set), " *
            "ridge=$(selection.row.ridge), component=$(cal.selected_component) " *
            "(passed validation acceptance gate)"
        )
    else
        @warn(
            "Best operational candidate failed the acceptance gate " *
            "(validation baseline beats + thick-enough validation split + Operational conformal " *
            "interval holdout coverage ≥ floor); deployed SINDy-core-equivalent fallback.",
            block_reason=deploy_block_reason,
            best_validation_rmse=selection.validation_rmse,
            best_validation_coverage=selection.validation_coverage,
            conformal_holdout_coverage=candidate_conformal_holdout_coverage,
            validation_rows=nrow(validation),
            coverage_floor=cfg.operational_coverage_floor,
        )
    end
    _print_metric(
        "Validation operational",
        Float64.(validation_scored.inertial_sindy_pred_dst_nt),
        Float64.(validation_scored.observation_dst_nt),
    )
    _print_metric(
        "Validation persistence",
        Float64.(validation_scored.latest_dst_nt),
        Float64.(validation_scored.observation_dst_nt),
    )
    _print_metric(
        "Holdout operational (honest; unused for selection)",
        Float64.(holdout_scored.inertial_sindy_pred_dst_nt),
        Float64.(holdout_scored.observation_dst_nt),
    )
    println("Holdout operational 90% coverage (interval-scale): $(round(holdout_coverage; digits=3))")
    isnan(holdout_conformal_coverage) ||
        println("Holdout operational 90% coverage (conformal): $(round(holdout_conformal_coverage; digits=3))")
    isnan(candidate_conformal_holdout_coverage) ||
        println(
            "Operational interval (conformal) holdout coverage gated against floor " *
            "$(cfg.operational_coverage_floor): $(round(candidate_conformal_holdout_coverage; digits=3)) " *
            "($(conformal_gate_ok ? "PASS" : "FAIL"))"
        )
    println("Operational interval scale: $(round(cal.interval_scale; digits=3))")
    println("Acceptance gate: $(deploy ? "PASS — operational deployed" : "FAIL — SINDy-core-equivalent fallback deployed")")
    return cal
end

"""
    _assert_issuable_model(model, horizon_hours)

P1-3 guard: multi-step SINDy-core issuance loops `step_forecast!`, whose per-step
ensemble spread is ~5× narrower than the `forecast_ahead` propagation the
calibration/replay path uses, so a SINDy-core row at horizon > 1 would log a badly
under-wide band. Deployment is operational (which resolves its interval from the
conformal sidecar), so multi-step SINDy-core issuance is latent; reject it explicitly rather
than risk the core integrator. Pure, so the guard is testable without the feeds.
"""
function _assert_issuable_model(model::Symbol, horizon_hours::Integer)
    (model == :sindy_core && horizon_hours > 1) && throw(ArgumentError(
        "multi-step SINDy-core issuance (horizon_hours=$horizon_hours) is unsupported: the " *
        "per-step ensemble band is structurally too narrow at horizon > 1. Issue operational " *
        "(conformal interval) or use the forecast_ahead-based replay path instead."
    ))
    (model == :inertial_sindy && !(horizon_hours in OPERATIONAL_PRODUCT_HORIZONS)) &&
        throw(ArgumentError(
            "inertial-SINDy product horizon $horizon_hours h is unsupported; choose one of " *
            "$(join(OPERATIONAL_PRODUCT_HORIZONS, ',')) h",
        ))
    return nothing
end

function _assert_supported_model_step(calibration::InertialSindyCalibration,
                                      model_steps::Integer)
    model_steps in calibration.supported_model_steps || throw(ArgumentError(
        "model_step_hours=$model_steps is outside the point/conformal calibration support " *
        "{$(join(calibration.supported_model_steps, ','))}",
    ))
    return nothing
end

# Diagnose source-clock skew without turning it into an outage.
#
# Post-issue samples never enter a forecast: `_latest_causal_index` selects the newest sample at or
# before the issue time for every source, and every downstream solar-wind window is capped at
# `latest_common_sw`. A feed whose newest row is minutes ahead of the local clock is therefore a
# clock-agreement diagnostic, not a causality violation. Failing the whole issuance on it converted a
# 0.05 h skew into 4/4 failed horizons on 2026-07-30 and, sustained, into a dead-man restart loop
# that a restart cannot fix because the clocks do not converge on restart.
#
# So: silent below `tolerance`; reported (with the skew and how many samples are being excluded as
# non-causal) between `tolerance` and `sanity_limit`; fail closed beyond `sanity_limit`, where the
# timestamps no longer plausibly describe the same clock. The remaining hard failure — a feed with no
# causal sample at all — stays in `_latest_causal_index`.
function _validate_feed_timestamps(issue_time::DateTime,
                                   latest_plasma::DateTime,
                                   latest_mag::DateTime,
                                   latest_dst::DateTime;
                                   tolerance::Minute=LIVE_FUTURE_CLOCK_TOLERANCE,
                                   sanity_limit::Minute=LIVE_MAX_FUTURE_CLOCK_SKEW,
                                   future_sample_counts=nothing)
    tolerance >= Minute(0) || throw(ArgumentError("future-clock tolerance must be nonnegative"))
    sanity_limit >= tolerance || throw(ArgumentError(
        "future-clock sanity limit must be at least the tolerance",
    ))
    limit = issue_time + tolerance
    hard_limit = issue_time + sanity_limit
    for (source, latest) in (("Plasma", latest_plasma),
                             ("Magnetic-field", latest_mag),
                             ("Kyoto Dst", latest_dst))
        latest <= limit && continue
        skew_hours = round(Dates.value(latest - issue_time) / 3_600_000; digits=2)
        latest <= hard_limit || error(
            "$source feed timestamp is in the future by $skew_hours h",
        )
        dropped = future_sample_counts === nothing ? missing :
                  get(future_sample_counts, source, missing)
        @warn("$source feed timestamp is ahead of the issue clock; post-issue samples are " *
              "excluded as non-causal and issuance continues on the causal remainder",
              source, skew_hours, non_causal_samples=dropped,
              tolerance_minutes=Dates.value(tolerance),
              sanity_limit_minutes=Dates.value(sanity_limit))
    end
    return nothing
end

# Only the forecast anchor and its history use forecast support. Preserve
# the original observations for verification, clock checks and replay.
function _issuance_dst(times, values)
    length(times) == length(values) ||
        throw(DimensionMismatch("Dst times and values must have equal length"))
    stamps = DateTime[]
    levels = Float64[]
    seen = Dict{DateTime,Float64}()
    for (t,v) in zip(times, values)
        SolarSINDy._usable_dst_anchor(v) || continue
        if haskey(seen, t)
            seen[t] == v || throw(ArgumentError("conflicting Kyoto Dst values at $t"))
            continue
        end
        seen[t] = v
        push!(stamps, t)
        push!(levels, v)
    end
    isempty(levels) && error("Kyoto Dst feed has no observation in the supported forecast range")
    return stamps, levels
end

function _latest_causal_index(times::AbstractVector{<:DateTime},
                              issue_time::DateTime,
                              source::AbstractString)
    best_idx = 0
    for idx in eachindex(times)
        timestamp = times[idx]
        if timestamp <= issue_time &&
           (best_idx == 0 || timestamp > times[best_idx])
            best_idx = idx
        end
    end
    best_idx != 0 || error("$source feed has no sample at or before issue time $issue_time")
    return best_idx
end

function _persist_issue_bytes(path::AbstractString, bytes)
    SolarSINDy._require_regular_output_target(path)
    if isfile(path)
        read(path) == bytes || error("issue-input evidence conflicts at $path")
        return path
    end
    parent = dirname(abspath(path))
    mkpath(parent)
    mktemp(parent) do temporary, io
        write(io, bytes)
        flush(io)
        close(io)
        mv(temporary, path; force=false)
    end
    return path
end

function prepare_issue_inputs(cfg::LiveVerifyConfig;
                              issue_time::Union{Nothing,DateTime}=nothing,
                              plasma_fn::Union{Nothing,Function}=nothing,
                              mag_fn::Union{Nothing,Function}=nothing,
                              dst_fn::Union{Nothing,Function}=nothing,
                              snapshot_dir::Union{Nothing,AbstractString}=nothing,
                              http_get::Function=HTTP.get,
                              utc_clock::Function=() -> now(UTC))
    # The response times of individual feeds can each look plausible
    # after a clock change between requests. Check the joint sequence and
    # keep raw responses even for a cycle that cannot be issued.
    last_time = Ref{DateTime}(utc_clock())
    ordered = Ref(true)
    function input_time()
        current = utc_clock()::DateTime
        current < last_time[] && (ordered[] = false)
        last_time[] = current
        return current
    end

    calibration = _load_calibration_for_model(cfg)
    conformal = _load_conformal_for_model(cfg; calibration=calibration)
    receipts = NamedTuple[]
    capture_get(url; kwargs...) = begin
        started = input_time()
        response = http_get(url; kwargs...)
        received = input_time()
        if snapshot_dir !== nothing
            body = response.body
            bytes = if body isa AbstractVector{UInt8}
                Vector{UInt8}(body)
            elseif body isa Union{String,SubString{String}}
                Vector{UInt8}(codeunits(body))
            else
                throw(ArgumentError("HTTP response evidence requires bytes or UTF-8 text"))
            end
            digest = bytes2hex(sha256(bytes))
            relative = joinpath("responses", digest * ".body")
            _persist_issue_bytes(joinpath(snapshot_dir, relative), bytes)
            push!(receipts, (; url=String(url), status=response.status,
                started_utc=string(started), received_utc=string(received),
                sha256=digest, bytes=length(bytes), path=relative))
            # Persist each response before parsing: failed or partial preparation remains
            # diagnosable even when there will be no issued forecast or completed receipt.
            receipt_bytes = Vector{UInt8}(codeunits(JSON.json(last(receipts))))
            receipt_name = Dates.format(received, "yyyymmddTHHMMSSsss") * "-" * digest * ".json"
            _persist_issue_bytes(joinpath(snapshot_dir, "retrievals", receipt_name), receipt_bytes)
        end
        response
    end
    plasma = plasma_fn === nothing ? fetch_swpc_plasma(; http_get=capture_get) : plasma_fn()
    input_time()
    mag = mag_fn === nothing ? fetch_swpc_mag(; http_get=capture_get) : mag_fn()
    input_time()
    dst_receipt = Ref{Any}(nothing)
    dst = dst_fn === nothing ? _fetch_dst(; fetch_fn=capture_get,
        evidence_root=LiveObservationEvidence.evidence_root(cfg.log_path),
        receipt_ref=dst_receipt, utc_clock=input_time) : dst_fn()
    # The normal decision clock must follow receipt of every input. An explicitly supplied
    # timestamp remains available for deterministic, causally filtered historical replay.
    decision_time = input_time()
    issue_time === nothing && !ordered[] && throw(ArgumentError(
        "UTC regressed while retrieving live inputs. Discard this cycle and fetch again.",
    ))
    prepared = (
        issue_time=something(issue_time, decision_time),
        plasma=plasma,
        mag=mag,
        dst=dst,
        dst_receipt=dst_receipt[],
        calibration=calibration,
        conformal=conformal,
        model=cfg.model,
        calibration_path=abspath(cfg.inertial_sindy_calibration_path),
    )
    if snapshot_dir !== nothing
        length(receipts) >= 3 || error("issue-input capture requires the real HTTP fetch paths")
        receipt = (; issue_time_utc=string(prepared.issue_time), model=string(cfg.model),
            explicit_replay_time=issue_time !== nothing, responses=receipts,
            calibration_path=prepared.calibration_path)
        bytes = Vector{UInt8}(codeunits(JSON.json(receipt)))
        name = Dates.format(prepared.issue_time, "yyyymmddTHHMMSSsss") * ".json"
        _persist_issue_bytes(joinpath(snapshot_dir, "issues", name), bytes)
    end
    return prepared
end

function issue_forecast(cfg::LiveVerifyConfig;
                        inputs=nothing,
                        write_trajectory::Bool=false,
                        verbose::Bool=true,
                        interval_policy::Symbol=:auto,
                        tail_step_fn::Function=step_forecast!,
                        shadow_trial=CalibrationShadowTrials.LEGACY_A3,
                        trial_reference::DateTime=now(UTC))
    CalibrationShadowTrials.require_started(shadow_trial,trial_reference)
    shadow_trial.legacy || CalibrationShadowTrials.verify_legacy_seal(cfg.log_path,shadow_trial)
    _assert_issuable_model(cfg.model, cfg.horizon_hours)
    interval_policy = _checked_interval_policy(interval_policy)
    prepared = inputs === nothing ? prepare_issue_inputs(cfg) : inputs
    prepared.model == cfg.model || throw(ArgumentError(
        "prepared issue inputs were built for model $(prepared.model), not $(cfg.model)",
    ))
    prepared.calibration_path == abspath(cfg.inertial_sindy_calibration_path) || throw(ArgumentError(
        "prepared issue inputs use a different calibration path",
    ))
    issue_time = prepared.issue_time
    CalibrationShadowTrials.require_started(shadow_trial,issue_time)
    plasma = prepared.plasma
    mag = prepared.mag
    dst_times, dst_vals = prepared.dst
    calibration = prepared.calibration
    conformal = prepared.conformal
    # A deployed Operational product is defined by the paired point and conformal calibrations.
    # Serving the legacy interval-scale band under a calibrated-90% label is fail-open.
    if cfg.model == :inertial_sindy && calibration !== nothing &&
       getfield(calibration, :label) != "operational_inertial_sindy_fallback_v1_equiv" && conformal === nothing
        error("Deployed Operational calibration is missing its paired conformal sidecar: " *
              _conformal_path(cfg.inertial_sindy_calibration_path))
    end

    raw_latest_plasma = maximum(plasma.time_tag)
    raw_latest_mag = maximum(mag.time_tag)
    raw_dst_anchor_idx = argmax(dst_times)
    _validate_feed_timestamps(
        issue_time, raw_latest_plasma, raw_latest_mag, dst_times[raw_dst_anchor_idx];
        future_sample_counts=Dict(
            "Plasma" => count(>(issue_time), plasma.time_tag),
            "Magnetic-field" => count(>(issue_time), mag.time_tag),
            "Kyoto Dst" => count(>(issue_time), dst_times),
        ),
    )
    # The tolerance above diagnoses small source-clock skew; it does not make post-issue
    # samples causal. Select the newest sample at or before the recorded issue time for
    # every source. All downstream solar-wind windows are capped at latest_common_sw.
    dst_times, dst_vals = _issuance_dst(dst_times, dst_vals)
    latest_plasma_idx = _latest_causal_index(plasma.time_tag, issue_time, "Plasma")
    latest_mag_idx = _latest_causal_index(mag.time_tag, issue_time, "Magnetic-field")
    dst_anchor_idx = _latest_causal_index(dst_times, issue_time, "Kyoto Dst")
    latest_plasma = plasma.time_tag[latest_plasma_idx]
    latest_mag = mag.time_tag[latest_mag_idx]
    latest_common_sw = min(latest_plasma, latest_mag)
    # Anchor on the newest causal Dst hour by timestamp, not feed position: an out-of-order
    # feed or a trailing stale/future record must not move the Dst* state away from the
    # information set available at issuance.
    latest_dst_time = dst_times[dst_anchor_idx]
    latest_dst = dst_vals[dst_anchor_idx]
    # Staleness guard. The finite-count gap check below catches a HARD gap (no finite samples) but NOT a
    # FROZEN feed that still returns old-but-finite rows. Compare the feed vintage to the issue time: the
    # L1/DSCOVR solar wind is minute-cadence, so a multi-hour age means the uplink has stalled and the
    # forecast would be anchored to stale drivers (model steps silently balloon). The same failure occurs
    # when the Dst state freezes: the rollout advances from an old ring-current state without observational
    # re-anchoring. Solar wind retains its six-hour hard ceiling. Kyoto Dst may lag the issue-hour grid by
    # at most one hourly step; this admits the routine provisional lag while keeping every rollout inside
    # the point/conformal calibration support.
    sw_age_hours  = Dates.value(issue_time - latest_common_sw) / 3_600_000
    dst_age_hours = Dates.value(issue_time - latest_dst_time)  / 3_600_000
    if sw_age_hours > LIVE_MAX_SOLAR_WIND_AGE_HOURS
        error(
            "Solar-wind feed stale: latest common sample is $(round(sw_age_hours; digits=1)) h before the " *
            "issue time (frozen/stalled L1 feed). Refusing to issue a forecast anchored to stale drivers."
        )
    end
    dst_anchor_lag = (_floor_hour(issue_time) - latest_dst_time) / Hour(1)
    if !isinteger(dst_anchor_lag) || !(0 <= dst_anchor_lag <= LIVE_MAX_DST_ANCHOR_LAG_STEPS)
        error(
            "Kyoto Dst anchor is $(round(dst_age_hours; digits=1)) h old and " *
            "$(round(dst_anchor_lag; digits=2)) hourly grid steps behind the issue hour. " *
            "At most $LIVE_MAX_DST_ANCHOR_LAG_STEPS lag step is calibrated; refusing an " *
            "unsupported ring-current rollout."
        )
    end
    sw_age_hours > LIVE_WARN_SOLAR_WIND_AGE_HOURS && @warn(
        "Stale input feed at issuance; forecast anchored to aged data.",
        sw_age_hours=round(sw_age_hours; digits=1), dst_age_hours=round(dst_age_hours; digits=1)
    )

    target_time = _next_hourly_target(issue_time, cfg.horizon_hours, latest_dst_time)
    @assert target_time > issue_time
    @assert target_time > latest_dst_time
    model_steps = Int((target_time - latest_dst_time) / Hour(1))
    cfg.model == :inertial_sindy && _assert_supported_model_step(calibration, model_steps)

    recent_start = latest_common_sw - Hour(1)
    # Data-coverage guard. The trailing solar-wind window backs both `recent`
    # (the persistence driver beyond the last complete hour) and the issued row.
    # An empty window makes `_drivers_for_window` fall back to quiet defaults
    # (V=400, Bz=0, ...), which would silently issue a no-storm forecast during
    # an L1/DSCOVR data gap. Refuse a hard gap; flag a partial gap.
    n_speed_finite = _window_finite_count(plasma, :speed, recent_start, latest_common_sw)
    n_bz_finite = _window_finite_count(mag, :bz_gsm, recent_start, latest_common_sw)
    # density and By back `n`/clock-angle terms; an all-NaN window for either one
    # silently substitutes quiet defaults (n=5, By=0) via `_finite_mean`, which
    # fabricates Pdyn and the clock-angle features. Count them so a fallback in
    # ANY of the four drivers flags `driver_data_gap` rather than passing silently.
    n_density_finite = _window_finite_count(plasma, :density, recent_start, latest_common_sw)
    n_by_finite = _window_finite_count(mag, :by_gsm, recent_start, latest_common_sw)
    gap_status = _driver_gap_status(n_speed_finite, n_bz_finite, n_density_finite, n_by_finite)
    if gap_status == :hard
        error(
            "Solar-wind data gap: the trailing hour [$recent_start, $latest_common_sw] has " *
            "only $n_speed_finite finite speed and $n_bz_finite finite Bz samples; " *
            "at least $LIVE_MIN_HOURLY_DRIVER_SAMPLES of each are required. Refusing to " *
            "issue a forecast built on under-covered primary drivers."
        )
    end
    driver_data_gap = gap_status != :ok
    driver_data_gap && @warn(
        "Partial solar-wind data gap; some drivers fell back to defaults.",
        n_speed_finite, n_bz_finite, n_density_finite, n_by_finite,
        recent_start, latest_common_sw
    )
    recent = _drivers_for_window(
        plasma, mag, recent_start, latest_common_sw;
        min_samples=LIVE_MIN_HOURLY_DRIVER_SAMPLES,
    )
    # Convert the anchor Dst to Dst* with the TRAILING wind hour [t-1h, t), matching the replay
    # convention the deployed β-calibration was fit under (_forecast_one_replay uses source window
    # [anchor-1h, anchor)); the previous following-hour window [t, t+1) applied a slightly different
    # input convention than training at dynamic-pressure jumps. The trailing hour is fully elapsed at
    # issue time (Dst lags the wind feed), so it stays causal and is more reliably populated.
    anchor_status = _subhourly_driver_with_status(
        plasma, mag, latest_dst_time, recent, latest_common_sw,
    )
    anchor_status.l1_measured || error(
        "insufficient propagated L1 coverage for the Dst anchor pressure window",
    )
    anchor_drivers = anchor_status.driver
    anchor_dst_star = pressure_correct_dst([latest_dst], [anchor_drivers.Pdyn])[1]

    state = init_operational_forecast(;
        version=OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION,
        t0=latest_dst_time,
        dst0=anchor_dst_star,
    )

    result = nothing
    used_drivers = recent
    burton_star = anchor_dst_star
    burton_full_star = anchor_dst_star
    obrien_star = anchor_dst_star

    # P1-2: count intermediate steps whose driver window had no finite speed or
    # Bz and therefore fell back to frozen persistence drivers. Persisted so the
    # logged row discloses how many multi-step hours were driven by carried-over
    # rather than observed solar wind (silent before).
    n_steps_driver_fallback = 0
    step_time = latest_dst_time + Hour(1)
    while step_time <= target_time
        step_driver = _subhourly_driver_with_status(
            plasma, mag, step_time, recent, latest_common_sw,
        )
        step_driver.l1_measured || (n_steps_driver_fallback += 1)
        drivers = step_driver.driver
        used_drivers = drivers
        result = step_forecast!(
            state,
            step_time,
            drivers.V,
            drivers.Bz,
            drivers.By,
            drivers.n,
            drivers.Pdyn,
        )
        baselines = _advance_baselines(burton_star, drivers)
        burton_star = baselines.burton
        baselines = _advance_baselines(burton_full_star, drivers)
        burton_full_star = baselines.burton_full
        baselines = _advance_baselines(obrien_star, drivers)
        obrien_star = baselines.obrien
        step_time += Hour(1)
    end

    sindy_core_pred_dst = _dst_from_dst_star(result.dst_predicted, used_drivers.Pdyn)
    sindy_core_ci05_dst = _dst_from_dst_star(result.dst_ci_05, used_drivers.Pdyn)
    sindy_core_ci95_dst = _dst_from_dst_star(result.dst_ci_95, used_drivers.Pdyn)
    persistence_dst = latest_dst
    burton_dst = _dst_from_dst_star(burton_star, used_drivers.Pdyn)
    burton_full_dst = _dst_from_dst_star(burton_full_star, used_drivers.Pdyn)
    obrien_dst = _dst_from_dst_star(obrien_star, used_drivers.Pdyn)
    baseline_predictions = (
        persistence=persistence_dst,
        burton=burton_dst,
        burton_full=burton_full_dst,
        obrien=obrien_dst,
    )
    wall_horizon = (target_time - issue_time) / Hour(1)
    memory_features = _live_operational_memory_features(
        plasma,
        mag,
        dst_times,
        dst_vals,
        latest_dst_time,
        anchor_drivers,
        latest_common_sw,
    )
    # Loud degradation: flag (and warn) when the calibrated memory features fell back to neutral
    # because of an interior Kyoto-Dst gap. The regime-aware tail rate is taken from the freshest
    # contiguous Dst pair instead, so a one-hour provisional-Dst gap during a rapid-deepening storm
    # no longer silently collapses tau to the quiet default and under-predicts storm depth.
    dst_memory_fallback = _dst_memory_fallback(dst_times, dst_vals, latest_dst_time)
    dst_memory_fallback && @warn(
        "Kyoto Dst memory features fell back to neutral (interior hour gap at latest/-1h/-3h); " *
        "tail relaxation rate taken from the freshest available Dst pair.",
        latest_dst_time
    )
    # The ridge correction was fitted on differences between rollouts that hold the anchor-hour driver
    # for every step, so its features use the same rollouts here. A look-ahead rollout already contains
    # the newly arrived wind, and the correction would subtract part of that signal again.
    held_core_star = forecast_ahead(
        _fork_forecast_state(state, latest_dst_time, anchor_dst_star), anchor_drivers.V,
        anchor_drivers.Bz, anchor_drivers.By, anchor_drivers.n, anchor_drivers.Pdyn, model_steps,
    )[model_steps].dst_predicted
    features = _inertial_sindy_features(
        latest_dst,
        anchor_drivers;
        memory=memory_features,
        baselines=_held_driver_baselines(anchor_dst_star, latest_dst, anchor_drivers, model_steps),
        sindy_core_pred_dst=_dst_from_dst_star(held_core_star, anchor_drivers.Pdyn),
        model_steps=model_steps,
    )
    selected = _select_model_prediction(
        cfg.model,
        calibration,
        latest_dst,
        anchor_drivers,
        sindy_core_pred_dst,
        sindy_core_ci05_dst,
        sindy_core_ci95_dst,
        baselines=baseline_predictions,
        features=features,
        model_steps=model_steps,
    )
    pred_dst = selected.pred_dst
    ci05_dst = selected.ci05_dst
    ci95_dst = selected.ci95_dst
    # N1: when a conformal calibration is deployed, the logged 90% interval comes
    # from the stratified conformal half-width (horizon × activity regime),
    # replacing the SINDy-core-ensemble-spread interval-scale machinery that structurally
    # undercovered. The point forecast is unchanged.
    ci05_dst, ci95_dst, interval_source = _resolve_interval(
        conformal, pred_dst, model_steps, latest_dst, ci05_dst, ci95_dst,
    )
    # N2: prefer the online adaptive-conformal (ACI) interval when a causal
    # residual stream is ready. Its realized coverage is an empirical diagnostic;
    # the bounded implementation does not inherit the ideal recursion's long-run
    # guarantee. The state is derived per horizon from the verified log. If history
    # is insufficient or the adaptive path errors, the static interval above is
    # retained and the point forecast is unchanged.
    # Key the ACI residual pool on the SAME model whose center is being banded (sindy-core residuals for a
    # SINDy-core issuance), so a SINDy-core point forecast is never handed a operational-calibrated band tagged "aci".
    aci_pred_col = selected.model_version == OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION ? :inertial_sindy_pred_dst_nt : :sindy_core_pred_dst_nt
    let aci = _aci_interval_for_policy(
        interval_policy, cfg.log_path, pred_dst, model_steps;
        latest_dst=latest_dst, pred_col=aci_pred_col, latest_dst_time,
    )
        if aci !== nothing
            ci05_dst, ci95_dst, interval_source = aci[1], aci[2], "aci"
        end
    end
    # Reflect the deployed interval in the operational CI columns the report scores.
    if selected.model_version == OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION
        operational_ci05_log = interval_source in ("conformal", "aci") ? ci05_dst : selected.operational_ci05_dst
        operational_ci95_log = interval_source in ("conformal", "aci") ? ci95_dst : selected.operational_ci95_dst
        # Guard: a non-finite resolved interval falls back to the operational baseline band so no NaN reaches the log/served band.
        (isfinite(operational_ci05_log) && isfinite(operational_ci95_log)) || (operational_ci05_log = selected.operational_ci05_dst; operational_ci95_log = selected.operational_ci95_dst)
    else
        operational_ci05_log = missing
        operational_ci95_log = missing
    end

    # ---- Legacy schema stability ----
    # The improved_* columns retain the calibrated inertial-SINDy frozen-tail center for
    # CSV-schema stability. The served_* columns
    # carry the Operational product: L1 look-ahead while measured wind is mapped to the target hour, then
    # regime-aware relaxation after the L1-known window, plus a narrow persistence
    # guard for 1-2 h forecasts when observed Dst is already in the extreme core.
    improved_pred_dst = selected.inertial_sindy_pred_dst; improved_ci05 = operational_ci05_log; improved_ci95 = operational_ci95_log

    # ---- Operational tail: L1 look-ahead (A) + regime-aware relaxation (B) ----
    # The L1-measured portion is leakage-safe because it is capped at latest_common_sw. Once no measured L1 wind
    # maps into the target hour, Bz/By relax toward quiet conditions; the relaxation time lengthens during rapid
    # Dst deepening to avoid the shallow severe-storm bias found in the plain-B replay. If Dst is already <= -240 nT
    # and the target is within 2 model hours, the point forecast falls back to persistence; the replay scorecard
    # identifies that near-term extreme-core cell as inertia-dominated.
    reference_pred_dst = selected.model_version == OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION ? selected.inertial_sindy_pred_dst : pred_dst
    reference_ci05_dst = selected.model_version == OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION ? operational_ci05_log : ci05_dst
    reference_ci95_dst = selected.model_version == OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION ? operational_ci95_log : ci95_dst
    sub_hourly_pred_dst = reference_pred_dst
    served_target_drivers = used_drivers
    # Tail relaxation rate from the freshest contiguous Dst pair (not the zeroed memory tuple), so an
    # interior provisional-Dst gap does not collapse the deepening-storm tail to the quiet default.
    dst_rate_nt_per_h = _freshest_dst_rate(dst_times, dst_vals, latest_dst_time)
    try
        sstate = _fork_forecast_state(state, latest_dst_time, anchor_dst_star)
        sresult = nothing; sst = latest_dst_time + Hour(1); sdrv = recent
        last_known = recent
        hours_since_l1 = 0
        while sst <= target_time
            s = _subhourly_driver_with_status(plasma, mag, sst, recent, latest_common_sw)
            sdrv = if s.l1_measured
                hours_since_l1 = 0
                last_known = s.driver
            else
                hours_since_l1 += 1
                _relaxed_tail_driver(last_known, hours_since_l1, dst_rate_nt_per_h)
            end
            sresult = tail_step_fn(sstate, sst, sdrv.V, sdrv.Bz, sdrv.By, sdrv.n, sdrv.Pdyn)
            sst += Hour(1)
        end
        sresult === nothing && error("operational tail produced no target-step result")
        isfinite(sresult.dst_predicted) || error(
            "operational tail produced a non-finite target-step prediction",
        )
        sv1 = _dst_from_dst_star(sresult.dst_predicted, sdrv.Pdyn)   # target-step Pdyn (sub-hourly tail), not the stale operational driver
        # operational mode adds the residual correction; SINDy-core mode (no correction) serves the raw L1 prediction (avoid sv1+missing).
        sub_hourly_pred_dst = ismissing(selected.inertial_sindy_correction) ? sv1 : sv1 + selected.inertial_sindy_correction
        isfinite(sub_hourly_pred_dst) || error(
            "operational tail produced a non-finite served prediction",
        )
        served_target_drivers = sdrv
    catch e
        e isa InterruptException && rethrow()
        @error "Operational tail failed; refusing to append a mislabeled forecast row" exception=(e, catch_backtrace())
        rethrow()
    end
    if selected.model_version == OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION
        sub_hourly_pred_dst = _apply_inertial_sindy_safeguards(
            sub_hourly_pred_dst, latest_dst, model_steps, dst_rate_nt_per_h,
        )
    end
    # Defensive terminal projection (the inertial-SINDy helper already applies Eq. 13
    # before its safeguards); SINDy-core and non-finite fallback branches share the
    # same physical output bounds before the interval shift.
    sub_hourly_pred_dst = clamp(sub_hourly_pred_dst, -2000.0, 50.0)

    # ---- Served stage: static stack regime stack over the six point components ----
    # The inertial-SINDy center computed above is the stack's `served_inertial_sindy` component and stays in the log as
    # `inertial_sindy_served_pred_dst_nt`, so the served center can be audited against the operator it replaced
    # and the alerting severity can stay depth-safe against it.
    inertial_sindy_served_pred_dst = sub_hourly_pred_dst
    static_stack_served = (status="fallback_inertial_sindy:model_not_inertial_sindy", center=missing, regime=missing,
                   coupling_active_mvm=missing, used_pooled_fallback=missing)
    if selected.model_version == OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION
        static_stack_served = _static_stack_served_center(
            model_steps=model_steps, latest_dst=latest_dst, features=features,
            served_inertial_sindy=inertial_sindy_served_pred_dst, frozen_inertial_sindy=selected.inertial_sindy_pred_dst,
            baselines=baseline_predictions,
        )
        if _static_stack_acted(static_stack_served.status)
            sub_hourly_pred_dst = clamp(Float64(static_stack_served.center), -2000.0, 50.0)
        end
    end
    # Static-stack center of this row, kept as a continuity column now that the stack is no longer the
    # served stage: it is expert ten of the super-learner stack and the second partner of the depth-safe
    # severity.
    static_stack_pred_dst = _static_stack_acted(static_stack_served.status) ? sub_hourly_pred_dst : missing

    # ---- Served stage: super-learner over the ten experts, depth-safe at the alerting layer --
    superlearner_served = (status="fallback:model_not_inertial_sindy", center=missing, l1_center=missing,
                   guard_applied=false, projection_applied=false,
                   deepening_cell=missing, regime_cell=missing,
                   regime=missing, depth_bin=missing, used_pooled_fallback=missing,
                   half_width_nt=missing, ci05=missing, ci95=missing, t1r_analog=missing,
                   t1r_raw=missing, direct_gbm=missing, climatology=missing,
                   frozen_inertial_sindy=missing, history_hours=missing, manifest_sha256=missing)
    if selected.model_version == OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION
        superlearner_served = _superlearner_served_center(
            plasma=plasma, mag=mag, dst_times=dst_times, dst_vals=dst_vals,
            latest_dst_time=latest_dst_time, latest_dst=latest_dst,
            anchor_drivers=anchor_drivers, anchor_dst_star=anchor_dst_star, recent=recent,
            latest_common_sw=latest_common_sw, model_steps=model_steps, features=features,
            memory=memory_features, baselines=baseline_predictions,
            served_inertial_sindy=inertial_sindy_served_pred_dst, static_stack=static_stack_pred_dst,
            calibration=calibration,
            static_pinned=(static_stack_served.status == STATIC_STACK_OK_STATUS),
        )
        if _superlearner_served_acted(superlearner_served.status)
            sub_hourly_pred_dst = clamp(Float64(superlearner_served.center), -2000.0, 50.0)
        end
    end
    served_tail_version = if selected.model_version != OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION
        SINDY_CORE_SERVED_TAIL_VERSION
    elseif _superlearner_served_acted(superlearner_served.status)
        SUPERLEARNER_SERVED_TAIL_VERSION
    elseif static_stack_served.status == STATIC_STACK_OK_STATUS
        STATIC_STACK_SERVED_TAIL_VERSION
    elseif static_stack_served.status == STATIC_STACK_OK_UNPINNED_STATUS
        STATIC_STACK_UNPINNED_SERVED_TAIL_VERSION
    else
        OPERATIONAL_SERVED_TAIL_VERSION
    end
    served_driver_assumption = if selected.model_version != OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION
        SINDY_CORE_DRIVER_ASSUMPTION
    elseif _superlearner_served_acted(superlearner_served.status)
        SUPERLEARNER_DRIVER_ASSUMPTION
    elseif _static_stack_acted(static_stack_served.status)
        STATIC_STACK_DRIVER_ASSUMPTION
    else
        OPERATIONAL_DRIVER_ASSUMPTION
    end

    sub_hourly_ci05, sub_hourly_ci95 = _shift_interval_to_center(
        sub_hourly_pred_dst,
        reference_pred_dst,
        reference_ci05_dst,
        reference_ci95_dst,
    )
    served_interval_source = interval_source
    # Served-band honesty: once enough verified served rows exist at this lead/regime, calibrate the
    # served 90% band on the served model's OWN residuals (pool served_pred_dst_nt, ACI step centered
    # on the served center) rather than transplanting the frozen-tail inertial-SINDy band — the exchangeability
    # premise breaks exactly where the L1/relaxation/inertia tail moves the center (storm onsets).
    # Fail-safe to the shifted frozen-tail band while served history is insufficient (returns nothing).
    if selected.model_version == OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION
        served_aci = _aci_interval_for_policy(
            interval_policy, cfg.log_path, sub_hourly_pred_dst, model_steps;
            latest_dst=latest_dst, pred_col=:served_pred_dst_nt, latest_dst_time,
        )
        sub_hourly_ci05, sub_hourly_ci95, served_interval_source =
            _served_interval_with_source(
                sub_hourly_ci05, sub_hourly_ci95, interval_source, served_aci,
            )
    end
    # Predecessor watch edges. The band above is the one the pre-super-learner machinery produces — the frozen
    # tail shifted onto the served center, or the adaptive band centered on it — and both are pure
    # translations of a width that does not depend on the center. The lower edge each earlier stage
    # would have published for this issue is therefore that width applied to that stage's own center,
    # and it is logged so the published watch edge can be the deepest of the three rather than the
    # served edge shifted by the change in the center. The super-learner conformal band replaces the served
    # band below and is narrower than this one in the shallow bins, which is exactly why the shift is
    # not depth-safe.
    predecessor_half_width_lo = Float64(sub_hourly_pred_dst) - Float64(sub_hourly_ci05)
    partner_edge(center) = (center isa Real && isfinite(Float64(center)) &&
                            isfinite(predecessor_half_width_lo)) ?
        Float64(center) - predecessor_half_width_lo : missing
    inertial_sindy_served_ci05_dst = partner_edge(inertial_sindy_served_pred_dst)
    static_stack_ci05_dst = partner_edge(static_stack_pred_dst)
    # A super-learner row carries the band the study calibrated on this center: split-conformal half-widths
    # stratified by model step and ring-current depth, whose coverage the rolling-origin gates scored.
    # The shifted frozen-tail band and the adaptive band are calibrated on residuals of the centers
    # they were pooled from, so transplanting either onto the super-learner center would publish an
    # interval nothing has verified. The disclosure travels with the row in `interval_source`.
    if _superlearner_served_acted(superlearner_served.status) && isfinite(Float64(superlearner_served.ci05)) &&
       isfinite(Float64(superlearner_served.ci95))
        sub_hourly_ci05 = Float64(superlearner_served.ci05)
        sub_hourly_ci95 = Float64(superlearner_served.ci95)
        served_interval_source = SUPERLEARNER_INTERVAL_SOURCE
    end

    # ---- Final product fields: super-learner when its stage acts, otherwise the explicit fallback stage.
    served_pred_dst = sub_hourly_pred_dst
    served_ci05_dst = sub_hourly_ci05
    served_ci95_dst = sub_hourly_ci95
    superlearner_calibration_shadow = if !shadow_trial.legacy && issue_time<shadow_trial.start_utc
        (status="unavailable:trial_not_started", lo=missing, hi=missing,
         location=missing, history_n=0)
    elseif served_tail_version != SUPERLEARNER_SERVED_TAIL_VERSION
        (status="unavailable:served_identity_mismatch", lo=missing, hi=missing,
         location=missing, history_n=0)
    elseif !(superlearner_served.manifest_sha256 isa AbstractString &&
             superlearner_served.manifest_sha256 ==
                 shadow_trial.served_manifest_sha256)
        (status="unavailable:served_manifest_mismatch", lo=missing, hi=missing,
         location=missing, history_n=0)
    else
        _superlearner_calibration_shadow_from_log(
            cfg.log_path, served_pred_dst, served_ci05_dst, served_ci95_dst,
            model_steps, latest_dst_time, issue_time;
            dst_times, dst_vals, shadow_trial,
        )
    end
    driver_audit = _driver_audit_fields(anchor_drivers, served_target_drivers)

    row = DataFrame(
        issue_time_utc=[string(issue_time)],
        latest_solar_wind_utc=[string(latest_common_sw)],
        latest_dst_time_utc=[string(latest_dst_time)],
        latest_dst_nt=[latest_dst],
        anchor_dst_star_nt=[anchor_dst_star],
        target_time_utc=[string(target_time)],
        model_version=[selected.model_version],
        horizon_hours=[wall_horizon],
        wall_clock_lead_hours=[wall_horizon],
        model_step_hours=[model_steps],
        driver_assumption=[served_driver_assumption],
        driver_data_gap=[driver_data_gap],
        dst_memory_fallback=[dst_memory_fallback],
        n_speed_finite_trailing_hour=[n_speed_finite],
        n_bz_finite_trailing_hour=[n_bz_finite],
        n_density_finite_trailing_hour=[n_density_finite],
        n_by_finite_trailing_hour=[n_by_finite],
        n_steps_driver_fallback=[n_steps_driver_fallback],
        interval_source=[served_interval_source],
        # Source of the frozen-tail band columns (`pred_dst_ci05/95_nt`, `inertial_sindy_pred_dst_ci*`,
        # `improved_pred_dst_ci*`), recorded before the super-learner override rewrites `interval_source`.
        # The batch's adaptive and static-conformal policies differ by roughly a factor of four in
        # width, and `observed_in_90ci` / `operational_observed_in_90ci` pool both, so without this column a
        # super-learner-served row leaves no per-row separator for the frozen-tail coverage audit.
        frozen_tail_interval_source=[interval_source],
        feature_driver_basis=[_ANCHOR_FEATURE_DRIVER_BASIS],
        V_kms=[driver_audit.V_kms],
        Bz_nt=[driver_audit.Bz_nt],
        By_nt=[driver_audit.By_nt],
        n_cm3=[driver_audit.n_cm3],
        Pdyn_npa=[driver_audit.Pdyn_npa],
        target_step_V_kms=[driver_audit.target_step_V_kms],
        target_step_Bz_nt=[driver_audit.target_step_Bz_nt],
        target_step_By_nt=[driver_audit.target_step_By_nt],
        target_step_n_cm3=[driver_audit.target_step_n_cm3],
        target_step_Pdyn_npa=[driver_audit.target_step_Pdyn_npa],
        Bsouth_nt=[features.Bsouth_nt],
        VBsouth_mvm=[features.VBsouth_mvm],
        Bperp_nt=[features.Bperp_nt],
        clock_angle_sin2=[features.clock_angle_sin2],
        sqrt_Pdyn_npa=[features.sqrt_Pdyn_npa],
        dst_delta_1h_nt=[features.dst_delta_1h_nt],
        dst_delta_3h_nt=[features.dst_delta_3h_nt],
        Bz_delta_1h_nt=[features.Bz_delta_1h_nt],
        VBsouth_delta_1h_mvm=[features.VBsouth_delta_1h_mvm],
        VBsouth_mean_3h_mvm=[features.VBsouth_mean_3h_mvm],
        Bsouth_mean_3h_nt=[features.Bsouth_mean_3h_nt],
        baseline_spread_nt=[features.baseline_spread_nt],
        v1_minus_persistence_nt=[features.v1_minus_persistence_nt],
        obrien_minus_v1_nt=[features.obrien_minus_v1_nt],
        burton_minus_v1_nt=[features.burton_minus_v1_nt],
        pred_dst_star_nt=[result.dst_predicted],
        pred_dst_nt=[pred_dst],
        pred_dst_ci05_nt=[ci05_dst],
        pred_dst_ci95_nt=[ci95_dst],
        sindy_core_pred_dst_nt=[sindy_core_pred_dst],
        sindy_core_pred_dst_ci05_nt=[sindy_core_ci05_dst],
        sindy_core_pred_dst_ci95_nt=[sindy_core_ci95_dst],
        inertial_sindy_pred_dst_nt=[selected.inertial_sindy_pred_dst],
        inertial_sindy_pred_dst_ci05_nt=[operational_ci05_log],
        inertial_sindy_pred_dst_ci95_nt=[operational_ci95_log],
        inertial_sindy_correction_dst_nt=[selected.inertial_sindy_correction],
        inertial_sindy_interval_scale=[selected.inertial_sindy_interval_scale],
        inertial_sindy_calibration_label=[selected.operational_label],
        inertial_sindy_selected_component=[selected.inertial_sindy_selected_component],
        inertial_sindy_selected_component_pred_nt=[selected.inertial_sindy_selected_component_pred],
        persistence_dst_nt=[persistence_dst],
        burton_dst_nt=[burton_dst],
        burton_full_dst_nt=[burton_full_dst],
        obrien_dst_nt=[obrien_dst],
        improved_model_version=[OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION],
        improved_pred_dst_nt=[improved_pred_dst],
        improved_pred_dst_ci05_nt=[improved_ci05],
        improved_pred_dst_ci95_nt=[improved_ci95],
        served_pred_dst_nt=[served_pred_dst],
        served_pred_dst_ci05_nt=[served_ci05_dst],
        served_pred_dst_ci95_nt=[served_ci95_dst],
        # Continuity column: the inertial-SINDy operator's own center, which is the stack's `served_inertial_sindy`
        # component and the depth-safe partner of the published severity.
        inertial_sindy_served_pred_dst_nt=[inertial_sindy_served_pred_dst],
        # Continuity edge: the lower band edge the inertial-SINDy operator would have published for this issue,
        # under the band machinery it served with. The published watch edge is the deepest of the
        # served edge and the predecessor edges, so this column is what keeps a narrower served band
        # from lowering a watch tier the operator raised on the same physics.
        inertial_sindy_served_ci05_dst_nt=[inertial_sindy_served_ci05_dst],
        static_stack_regime=[static_stack_served.regime],
        static_stack_coupling_active_mvm=[static_stack_served.coupling_active_mvm],
        static_stack_pooled_fallback=[static_stack_served.used_pooled_fallback],
        # Per-row served-stage status: `ok` when the stack produced this center, otherwise the exact
        # reason the row fell back to the inertial-SINDy operator. Without it the reason lives only in the
        # daemon's console log and the readiness audit can only guess why a row was served by inertial-SINDy.
        static_stack_status=[static_stack_served.status],
        # Continuity column: the static-stack center of this row. It was the served center until the
        # super-learner stage was integrated and remains expert ten of the super-learner stack and a depth-safe partner of
        # the published severity, so it stays logged whether or not it is the center being served.
        static_stack_pred_dst_nt=[static_stack_pred_dst],
        # Continuity edge of the static stack, formed the same way as the inertial-SINDy one and `missing` on a
        # row whose stack stage could not act: a stage that published no center published no edge.
        static_stack_ci05_dst_nt=[static_stack_ci05_dst],
        # Served super-learner columns: the super-learner center, the bundle's guard switch, the conformal
        # band, the cell the weights came from, and the two experts no other column carries.
        # `superlearner_status` is `ok` exactly when this row's served center is the super-learner center; every other
        # value names the stage that could not act and therefore why the row fell back to the stack or
        # to the inertial-SINDy operator. `superlearner_guard_applied` is `false` on every row of the deployed bundle,
        # which records no point-forecast guard, and is logged so a later guarded bundle is visible.
        # `superlearner_projection_applied` is the separate physical projection: the +50/-2000 nT clamp the
        # served center is taken through. It is inert on every archived row of the study, but a real
        # anchor above about +52 nT would move the center, and without the flag a projected center is
        # indistinguishable from an unprojected one — which is also what makes the
        # `superlearner_pred_dst_nt == superlearner_l1_center_dst_nt` invariant conditional rather than absolute.
        superlearner_model_version=[SUPERLEARNER_SERVED_TAIL_VERSION],
        superlearner_status=[superlearner_served.status],
        superlearner_manifest_sha256=[superlearner_served.manifest_sha256],
        superlearner_l1_center_dst_nt=[superlearner_served.l1_center],
        superlearner_guard_applied=[superlearner_served.guard_applied],
        superlearner_projection_applied=[superlearner_served.projection_applied],
        superlearner_pred_dst_nt=[superlearner_served.center],
        superlearner_ci05_nt=[superlearner_served.ci05],
        superlearner_ci95_nt=[superlearner_served.ci95],
        superlearner_regime_cell=[superlearner_served.regime_cell],
        superlearner_deepening_cell=[superlearner_served.deepening_cell],
        superlearner_pooled_fallback=[superlearner_served.used_pooled_fallback],
        superlearner_history_hours=[superlearner_served.history_hours],
        superlearner_t1r_pred_dst_nt=[superlearner_served.t1r_analog],
        direct_gbm_pred_dst_nt=[superlearner_served.direct_gbm],
        climatology_pred_dst_nt=[superlearner_served.climatology],
        # Prospective A3 calibration shadow. These endpoints are logged at issuance under a separate
        # immutable identity and never replace the served super-learner interval or enter alerting.
        superlearner_cal_shadow_model_version=[shadow_trial.identity],
        superlearner_cal_shadow_config_sha256=[shadow_trial.config_sha256],
        superlearner_cal_shadow_status=[superlearner_calibration_shadow.status],
        superlearner_cal_shadow_ci05_nt=[superlearner_calibration_shadow.lo],
        superlearner_cal_shadow_ci95_nt=[superlearner_calibration_shadow.hi],
        superlearner_cal_shadow_history_n=[superlearner_calibration_shadow.history_n],
        superlearner_cal_shadow_location_shift_nt=[superlearner_calibration_shadow.location],
        sub_hourly_model_version=[served_tail_version],
        sub_hourly_pred_dst_nt=[sub_hourly_pred_dst],
        sub_hourly_pred_dst_ci05_nt=[sub_hourly_ci05],
        sub_hourly_pred_dst_ci95_nt=[sub_hourly_ci95],
        observation_dst_nt=[missing],
        residual_dst_nt=[missing],
        observed_in_90ci=[missing],
        persistence_residual_dst_nt=[missing],
        burton_residual_dst_nt=[missing],
        burton_full_residual_dst_nt=[missing],
        obrien_residual_dst_nt=[missing],
        served_residual_dst_nt=[missing],
        served_observed_in_90ci=[missing],
    )
    append_result = _append_forecast!(cfg.log_path, row; return_status=true)
    row_idx = append_result.row_idx

    # Opt-in inertial-SINDy base diagnostic for research tests. The live monitor leaves this disabled, and the
    # public API does not expose the sidecar.
    try
        _write_subhour_trajectory!(
            joinpath(dirname(cfg.log_path), "subhour_trajectory.json"),
            write_trajectory && append_result.appended,
        ) do
            # Span the display trajectory over the full anchor->target lead (model_steps hours), not a
            # fixed 6 h window: when the Kyoto Dst anchor lags the issue hour the served h=6 target sits
            # at anchor + model_steps (model_steps > 6), so a fixed window ends one hour short of the
            # furthest issued horizon. Threading model_steps pins the sidecar's last point to the target.
            traj = _subhour_trajectory(
                state, latest_dst_time, anchor_dst_star, plasma, mag,
                recent, latest_common_sw,
                selected.inertial_sindy_correction; dst_rate_nt_per_h=dst_rate_nt_per_h,
                window_h=model_steps,
            )
            Dict("issue_time_utc" => string(issue_time),
                 "anchor_time_utc" => string(latest_dst_time),
                 "anchor_dst_nt" => latest_dst, "points" => traj)
        end
    catch e
        e isa InterruptException && rethrow()
        @warn "sub-hour trajectory write failed" exception=(e, catch_backtrace())
    end

    if verbose && append_result.appended
        println("Logged live forecast row $row_idx: $(cfg.log_path)")
    elseif verbose
        println("Using existing pending forecast row $row_idx: $(cfg.log_path)")
    end
    model_label = selected.model_version == OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION ? "inertial-SINDy" : "SINDy core"
    verbose && println("Issue UTC: $issue_time")
    verbose && println("Latest SWPC solar wind: $latest_common_sw")
    verbose && println("Latest observed Kyoto Dst: $latest_dst_time = $latest_dst nT")
    verbose && println("Target observation UTC: $target_time")
    verbose && println("Forecast model: $model_label")
    verbose && println("Lead time: $(round(wall_horizon; digits=3)) hr wall-clock, $model_steps model steps")
    verbose && println("Forecast Dst*: $(round(result.dst_predicted; digits=2)) nT")
    if verbose && selected.model_version == OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION
        println("Served pipeline: $served_tail_version")
        println(
            "inertial-SINDy operator Dst: $(round(inertial_sindy_served_pred_dst; digits=2)) nT" *
            (_static_stack_acted(static_stack_served.status) ?
             "; static stack Dst=$(round(Float64(static_stack_pred_dst); digits=2)) nT" *
             ", regime=$(static_stack_served.regime)" : "; stack stage=$(static_stack_served.status)")
        )
        println(
            "super-learner served stage: status=$(superlearner_served.status)" *
            (_superlearner_served_acted(superlearner_served.status) ?
             ", Dst=$(round(Float64(superlearner_served.center); digits=2)) nT" *
             ", stack center=$(round(Float64(superlearner_served.l1_center); digits=2)) nT" *
             ", cell=$(superlearner_served.regime_cell)" *
             ", guard=$(superlearner_served.guard_applied)" : "")
        )
        println(
            "Served Dst: $(round(served_pred_dst; digits=2)) nT; 90% CI " *
            "[$(round(served_ci05_dst; digits=2)), $(round(served_ci95_dst; digits=2))]"
        )
        println(
            "inertial-SINDy frozen-tail ablation Dst: $(round(pred_dst; digits=2)) nT; 90% CI " *
            "[$(round(ci05_dst; digits=2)), $(round(ci95_dst; digits=2))]"
        )
        println(
            "SINDy-core Dst: $(round(sindy_core_pred_dst; digits=2)) nT; " *
            "operational correction=$(round(selected.inertial_sindy_correction; digits=2)) nT; " *
            "interval scale=$(round(selected.inertial_sindy_interval_scale; digits=2)); " *
            "component=$(selected.inertial_sindy_selected_component)"
        )
    elseif verbose
        println(
            "$model_label Dst: $(round(pred_dst; digits=2)) nT; 90% CI " *
            "[$(round(ci05_dst; digits=2)), $(round(ci95_dst; digits=2))]"
        )
    end
    verbose && println(
        "Baselines Dst: persistence=$(round(persistence_dst; digits=2)), " *
        "Burton=$(round(burton_dst; digits=2)), " *
        "BurtonFull=$(round(burton_full_dst; digits=2)), " *
        "OBrien=$(round(obrien_dst; digits=2))"
    )
    verbose && println(
        "Forecast drivers: V=$(round(served_target_drivers.V; digits=1)) km/s, " *
        "Bz=$(round(served_target_drivers.Bz; digits=2)) nT, " *
        "By=$(round(served_target_drivers.By; digits=2)) nT, " *
        "n=$(round(served_target_drivers.n; digits=2)) cm^-3, " *
        "Pdyn=$(round(served_target_drivers.Pdyn; digits=3)) nPa"
    )

    return (; row_idx, issue_time, latest_dst_time, target_time,
            pred_dst, ci05_dst, ci95_dst, model_version=selected.model_version)
end

function _persist_observation_table!(cfg::LiveVerifyConfig, df, previous_state, changed_rows,
                                     intent; revised::Bool=false)
    try
        _atomic_csv(cfg.log_path, df)
        _persist_live_state_after_table_write!(cfg.log_path, previous_state, df, changed_rows; revised)
    catch failure
        if intent !== nothing
            try
                LiveObservationEvidence.record_verification_failure!(
                    LiveObservationEvidence.evidence_root(cfg.log_path), intent, failure;
                    log_path=cfg.log_path, failed_at_utc=now(UTC))
            catch evidence_failure
                throw(CompositeException([failure, evidence_failure]))
            end
        end
        rethrow()
    end
    return nothing
end

function verify_pending!(cfg::LiveVerifyConfig; dst_times=nothing, dst_vals=nothing,
                         dst_receipt=nothing, dst_fetch_fn=HTTP.get)
    isfile(cfg.log_path) || error("No forecast log exists at $(cfg.log_path)")
    # Fetch the observation feed BEFORE taking the lock so network latency does not sit inside the
    # 30 s lock window. Then hold the same directory lock the appends take, re-read under the lock,
    # mutate, and atomically write — so a concurrent locked append (e.g. the live monitor issuing a
    # forecast) cannot be clobbered by this read-modify-write.
    (dst_times === nothing) == (dst_vals === nothing) ||
        throw(ArgumentError("Dst times and values must be provided together"))
    if dst_times === nothing
        receipt = Ref{Any}(nothing)
        dst_times, dst_vals = _fetch_dst(; fetch_fn=dst_fetch_fn,
            evidence_root=LiveObservationEvidence.evidence_root(cfg.log_path),
            receipt_ref=receipt)
        dst_receipt = receipt[]
    end
    dst_map = _dst_lookup(dst_times, dst_vals; verification=true)
    # The evidence audit reads the whole retained journal, so it runs once and outside the log lock.
    evidence_root = LiveObservationEvidence.evidence_root(cfg.log_path)
    audited = dst_receipt === nothing ? nothing :
        LiveObservationEvidence.recover_observation_head!(evidence_root)
    verified = _with_forecast_log_lock(cfg.log_path) do
        _recover_append_transaction!(cfg.log_path)
        previous_state = _valid_live_state(cfg.log_path)
        df = read_table(cfg.log_path)
        n = 0
        changed_rows = Int[]
        evidence_entries = NamedTuple[]
        for row_idx in 1:nrow(df)
            if String(:observation_dst_nt) in names(df) && !ismissing(df[row_idx, :observation_dst_nt])
                continue
            end
            target = _parse_dt(df[row_idx, :target_time_utc])
            haskey(dst_map, target) || continue
            observed = dst_map[target]
            if dst_receipt !== nothing
                push!(evidence_entries, (;binding=LiveObservationEvidence.forecast_binding(df[row_idx, :]),
                    previous_observation=missing, observation=observed))
            end
            _score_row!(df, row_idx, observed)
            n += 1
            push!(changed_rows, row_idx)
        end
        if n > 0
            intent = dst_receipt === nothing ? nothing :
                LiveObservationEvidence.prepare_verification!(evidence_root, dst_receipt, evidence_entries;
                    log_path=cfg.log_path, verification_started_utc=now(UTC), audited)
            _persist_observation_table!(cfg, df, previous_state, changed_rows, intent)
            intent === nothing || LiveObservationEvidence.commit_verification!(evidence_root, intent;
                log_path=cfg.log_path, verification_completed_utc=now(UTC), audited)
        end
        n
    end
    println("Verified $verified pending forecast row(s).")
    return verified
end

function refresh_observations!(cfg::LiveVerifyConfig; dst_times=nothing, dst_vals=nothing,
                               dst_receipt=nothing, dst_fetch_fn=HTTP.get)
    isfile(cfg.log_path) || error("No forecast log exists at $(cfg.log_path)")
    # Fetch outside the lock, then read-modify-write under the shared log lock (see verify_pending!).
    (dst_times === nothing) == (dst_vals === nothing) ||
        throw(ArgumentError("Dst times and values must be provided together"))
    if dst_times === nothing
        receipt = Ref{Any}(nothing)
        dst_times, dst_vals = _fetch_dst(; fetch_fn=dst_fetch_fn,
            evidence_root=LiveObservationEvidence.evidence_root(cfg.log_path),
            receipt_ref=receipt)
        dst_receipt = receipt[]
    end
    dst_map = _dst_lookup(dst_times, dst_vals; verification=true)
    # One audit per refresh, outside the log lock (see verify_pending!).
    evidence_root = LiveObservationEvidence.evidence_root(cfg.log_path)
    audited = dst_receipt === nothing ? nothing :
        LiveObservationEvidence.recover_observation_head!(evidence_root)
    updated, changed = _with_forecast_log_lock(cfg.log_path) do
        _recover_append_transaction!(cfg.log_path)
        previous_state = _valid_live_state(cfg.log_path)
        evidence_state = dst_receipt === nothing ? nothing :
            LiveObservationEvidence.current_observation_evidence(evidence_root, audited)
        df = read_table(cfg.log_path)
        u = 0; c = 0
        changed_rows = Int[]
        evidence_entries = NamedTuple[]
        for row_idx in 1:nrow(df)
            String(:target_time_utc) in names(df) || continue
            target = _parse_dt(df[row_idx, :target_time_utc])
            haskey(dst_map, target) || continue
            observed = Float64(dst_map[target])
            old_observed = _optional_float(df, row_idx, :observation_dst_nt)
            changed = ismissing(old_observed) || Float64(old_observed) != observed
            if dst_receipt !== nothing
                binding = LiveObservationEvidence.forecast_binding(df[row_idx, :])
                prior = LiveObservationEvidence.latest_forecast_evidence(evidence_state, binding)
                # An unchanged partial-hour quicklook needs one actual post-end
                # receipt before it can supply mature calibration evidence.
                newly_mature = prior !== nothing &&
                    prior.observation_binding.receipt_precedes_nominal_end &&
                    _parse_dt(LiveObservationEvidence.load_receipt(evidence_root, dst_receipt).receipt_completed_utc) >=
                    _parse_dt(prior.observation_binding.target_nominal_end_utc)
                if changed || prior === nothing || prior.observation != observed || newly_mature
                    push!(evidence_entries, (;binding, previous_observation=old_observed, observation=observed))
                end
            end
            if changed
                !ismissing(old_observed) && (c += 1)
                _score_row!(df, row_idx, observed)
                u += 1
                push!(changed_rows, row_idx)
            end
        end
        intent = isempty(evidence_entries) ? nothing :
            LiveObservationEvidence.prepare_verification!(evidence_root, dst_receipt, evidence_entries;
                log_path=cfg.log_path, verification_started_utc=now(UTC), audited=evidence_state)
        if u > 0
            _persist_observation_table!(cfg, df, previous_state, changed_rows, intent; revised=c > 0)
        end
        intent === nothing || LiveObservationEvidence.commit_verification!(evidence_root, intent;
            log_path=cfg.log_path, verification_completed_utc=now(UTC), audited=evidence_state)
        (u, c)
    end
    println(
        "Refreshed $updated observation row(s); " *
        "$changed previously scored row(s) changed."
    )
    return updated
end

function _set_if_missing!(df::DataFrame, row_idx::Int, col::Symbol, value)
    if !(String(col) in names(df)) || ismissing(df[row_idx, col])
        _set_value!(df, row_idx, col, value)
        return true
    end
    return false
end

"""
    backfill_baselines!(log_path)

Fill baseline forecasts/residuals for rows that lack them. This is a
**fill-if-missing** operation: `issue_forecast` advances the baselines with the
true per-hour drivers, but only the final hour's drivers are stored, so
re-deriving from the row uses a single frozen driver and would NOT reproduce the
issued multi-step baselines. To avoid silently overwriting issued values with
that frozen-driver approximation, existing baseline cells are left untouched;
only missing ones are filled (a documented approximation for legacy rows).
"""
function backfill_baselines!(log_path::String)
    isfile(log_path) || error("No forecast log exists at $log_path")
    # Read-modify-write under the shared log lock so a concurrent locked append is not clobbered.
    updated = _with_forecast_log_lock(log_path) do
        _recover_append_transaction!(log_path)
        df = read_table(log_path)
        u = 0
        for row_idx in 1:nrow(df)
            required = (:anchor_dst_star_nt, :latest_dst_nt, :target_time_utc,
                        :latest_dst_time_utc, :V_kms, :Bz_nt, :By_nt, :n_cm3, :Pdyn_npa)
            all(String(col) in names(df) for col in required) || continue
            baseline = _baseline_predictions_from_row(df, row_idx)

            filled = false
            filled |= _set_if_missing!(df, row_idx, :persistence_dst_nt, baseline.persistence)
            filled |= _set_if_missing!(df, row_idx, :burton_dst_nt, baseline.burton)
            filled |= _set_if_missing!(df, row_idx, :burton_full_dst_nt, baseline.burton_full)
            filled |= _set_if_missing!(df, row_idx, :obrien_dst_nt, baseline.obrien)
            filled |= _set_if_missing!(df, row_idx, :model_step_hours, baseline.model_steps)

            observed = _optional_float(df, row_idx, :observation_dst_nt)
            if filled && !ismissing(observed)
                _score_row!(df, row_idx, observed)
            end
            filled && (u += 1)
        end
        if u > 0
            _atomic_csv(log_path, df)
            _persist_live_state_after_table_write!(log_path, nothing, df, Int[];
                                                   revised=true)
        end
        u
    end
    println("Backfilled baseline forecasts for $updated row(s) (fill-if-missing).")
    return updated
end

function wait_for_observation(cfg::LiveVerifyConfig, forecast; fetch_fn=HTTP.get)
    deadline = now(UTC) + Millisecond(round(Int, cfg.timeout_hours * 3600 * 1000))
    target = forecast.target_time

    while true
        receipt = Ref{Any}(nothing)
        evidence_root = LiveObservationEvidence.evidence_root(cfg.log_path)
        times, dst = _fetch_dst(; fetch_fn, evidence_root, receipt_ref=receipt)
        idx = findfirst(==(target), times)
        latest = times[argmax(times)]

        if idx !== nothing
            observed = Float64(dst[idx])
            # Score-and-write under the shared log lock, and re-locate the row by its identity key
            # rather than the stored positional index (a concurrent writer may have rewritten the
            # log, so the index can be stale — mis-scoring the wrong row).
            audited = LiveObservationEvidence.recover_observation_head!(evidence_root)
            scored = _with_forecast_log_lock(cfg.log_path) do
                _recover_append_transaction!(cfg.log_path)
                previous_state = _valid_live_state(cfg.log_path)
                df = read_table(cfg.log_path)
                ridx = _locate_forecast_row(df, forecast.issue_time, target,
                                            forecast.model_version)
                ridx === nothing && error(
                    "wait_for_observation: forecast row not found by identity " *
                    "(issue_hour=$(_floor_hour(forecast.issue_time)), target=$target, " *
                    "model=$(forecast.model_version)) " *
                    "in $(cfg.log_path)"
                )
                entry = (;binding=LiveObservationEvidence.forecast_binding(df[ridx, :]),
                    previous_observation=_optional_float(df, ridx, :observation_dst_nt), observation=observed)
                intent = LiveObservationEvidence.prepare_verification!(evidence_root, receipt[], [entry];
                    log_path=cfg.log_path, verification_started_utc=now(UTC), audited)
                r = _score_row!(df, ridx, observed)
                in_ci = df[ridx, :observed_in_90ci]
                _persist_observation_table!(cfg, df, previous_state, [ridx], intent)
                LiveObservationEvidence.commit_verification!(evidence_root, intent;
                    log_path=cfg.log_path, verification_completed_utc=now(UTC), audited)
                (; observed_dst=r.observed_dst, residual=r.residual, in_ci)
            end
            println("Observed target Dst arrived: $target = $(scored.observed_dst) nT")
            println(
                "Prediction: $(round(forecast.pred_dst; digits=2)) nT; " *
                "residual obs-pred = $(round(scored.residual; digits=2)) nT; " *
                "in 90% CI = $(scored.in_ci)"
            )
            return (; observed_dst=scored.observed_dst, residual=scored.residual)
        end

        now(UTC) >= deadline && error(
            "Timed out waiting for target $target; latest Dst currently $latest"
        )
        println(
            "Waiting for target $target; latest Dst currently $latest. " *
            "Next check in $(cfg.poll_seconds) s."
        )
        sleep(cfg.poll_seconds)
    end
end

function _copy_config(cfg::LiveVerifyConfig; kwargs...)
    values = Dict{Symbol,Any}(
        :mode => cfg.mode,
        :model => cfg.model,
        :poll_seconds => cfg.poll_seconds,
        :timeout_hours => cfg.timeout_hours,
        :horizon_hours => cfg.horizon_hours,
        :campaign_horizons => copy(cfg.campaign_horizons),
        :log_path => cfg.log_path,
        :report_path => cfg.report_path,
        :replay_hours => cfg.replay_hours,
        :replay_horizons => copy(cfg.replay_horizons),
        :table_path => cfg.table_path,
        :table_limit => cfg.table_limit,
        :inertial_sindy_calibration_path => cfg.inertial_sindy_calibration_path,
        :operational_train_fraction => cfg.operational_train_fraction,
        :operational_validation_fraction => cfg.operational_validation_fraction,
        :operational_ridge => cfg.operational_ridge,
        :operational_ridge_grid => copy(cfg.operational_ridge_grid),
        :inertial_sindy_interval_coverage => cfg.inertial_sindy_interval_coverage,
        :operational_selector_margin_nt => cfg.operational_selector_margin_nt,
        :operational_coverage_floor => cfg.operational_coverage_floor,
    )
    for (key, value) in kwargs
        values[key] = value
    end
    return LiveVerifyConfig(; values...)
end

# Re-locate a campaign forecast's current log row by identity (issue hour, target,
# model version) when those fields are present, else fall back to the stored positional row_idx.
# Identity is robust to a concurrent writer having rewritten the log, where a positional index goes
# stale across processes and would mis-score the wrong row.
function _forecast_row_index(df::DataFrame, f)
    if all(hasproperty(f, k) for k in (:issue_time, :target_time, :model_version))
        ridx = _locate_forecast_row(df, f.issue_time, f.target_time,
                                    String(f.model_version))
        ridx !== nothing && return ridx
    end
    return hasproperty(f, :row_idx) ? Int(f.row_idx) : nothing
end

function _campaign_all_verified(log_path::String, forecasts)
    isfile(log_path) || return false
    df = read_table(log_path)
    String(:observation_dst_nt) in names(df) || return false
    for f in forecasts
        ridx = _forecast_row_index(df, f)
        (ridx === nothing || ridx > nrow(df) || ismissing(df[ridx, :observation_dst_nt])) && return false
    end
    return true
end

# Positions (1-based, into `forecasts`) of campaign forecasts whose target is still unscored.
function _campaign_pending_positions(log_path::String, forecasts)
    isfile(log_path) || return collect(1:length(forecasts))
    df = read_table(log_path)
    String(:observation_dst_nt) in names(df) || return collect(1:length(forecasts))
    out = Int[]
    for (i, f) in enumerate(forecasts)
        ridx = _forecast_row_index(df, f)
        (ridx === nothing || ridx > nrow(df) || ismissing(df[ridx, :observation_dst_nt])) && push!(out, i)
    end
    return out
end

function run_campaign(cfg::LiveVerifyConfig;
                      issue_fn=issue_forecast,
                      verify_fn=verify_pending!,
                      report_fn=write_live_comparison_report,
                      sleep_fn=sleep,
                      clock_fn=() -> now(UTC))
    forecasts = NamedTuple[]
    row_indices = Int[]
    println(
        "Starting locked live campaign: model=$(cfg.model), " *
        "horizons=$(join(cfg.campaign_horizons, ",")) hr"
    )
    for horizon in cfg.campaign_horizons
        issue_cfg = _copy_config(cfg; mode=:issue, horizon_hours=horizon)
        forecast = issue_fn(issue_cfg)
        push!(forecasts, forecast)
        push!(row_indices, Int(forecast.row_idx))
    end

    report_fn(cfg.log_path, cfg.report_path)
    deadline = clock_fn() + Millisecond(round(Int, cfg.timeout_hours * 3600 * 1000))
    while !_campaign_all_verified(cfg.log_path, forecasts)
        verified = verify_fn(cfg)
        report_fn(cfg.log_path, cfg.report_path)
        pending = _campaign_pending_positions(cfg.log_path, forecasts)
        println(
            "Campaign verification pass: newly_verified=$verified, " *
            "campaign_pending=$(length(pending))"
        )
        isempty(pending) && break
        clock_fn() >= deadline && error(
            "Timed out waiting for $(length(pending)) campaign forecast(s); " *
            "report written to $(cfg.report_path)"
        )
        sleep_fn(cfg.poll_seconds)
    end
    println("Campaign complete: all $(length(row_indices)) issued forecast row(s) scored.")
    return (; forecasts, rows=row_indices, report_path=cfg.report_path)
end

function _metric_rows(df::DataFrame, pred_col::Symbol)
    String(pred_col) in names(df) || return Float64[], Float64[]
    preds = Float64[]
    obs = Float64[]
    for row_idx in 1:nrow(df)
        observed = _optional_float(df, row_idx, :observation_dst_nt)
        predicted = _optional_float(df, row_idx, pred_col)
        if !ismissing(observed) && !ismissing(predicted)
            push!(obs, observed)
            push!(preds, predicted)
        end
    end
    return preds, obs
end

function _print_metric(name::String, preds::Vector{Float64}, obs::Vector{Float64})
    if isempty(preds)
        println(rpad(name, 16), " no verified rows")
        return nothing
    end
    residuals = obs .- preds
    rmse_val = sqrt(mean(residuals .^ 2))
    mae_val = mean(abs.(residuals))
    bias_val = mean(residuals)
    println(
        rpad(name, 16),
        " n=", length(preds),
        " RMSE=", round(rmse_val; digits=2),
        " MAE=", round(mae_val; digits=2),
        " bias=", round(bias_val; digits=2),
    )
    return nothing
end

_fmt2(x) = ismissing(x) ? "" : string(round(Float64(x); digits=2))
_fmt3(x) = ismissing(x) ? "" : string(round(Float64(x); digits=3))
_fmt_bool(x) = ismissing(x) ? "" : string(Bool(x))
_fmt_text(x) = ismissing(x) ? "" : string(x)

function _metric_values(preds::Vector{Float64}, obs::Vector{Float64})
    isempty(preds) && return nothing
    residuals = obs .- preds
    return (
        n=length(preds),
        rmse=sqrt(mean(residuals .^ 2)),
        mae=mean(abs.(residuals)),
        bias=mean(residuals),
    )
end

function _metric_markdown_row(name::String, preds::Vector{Float64}, obs::Vector{Float64})
    m = _metric_values(preds, obs)
    m === nothing && return "| $name | 0 |  |  |  |"
    return "| $name | $(m.n) | $(_fmt2(m.rmse)) | $(_fmt2(m.mae)) | $(_fmt2(m.bias)) |"
end

function _verified_indices(df::DataFrame)
    String(:observation_dst_nt) in names(df) || return Int[]
    return [i for i in 1:nrow(df) if !ismissing(df[i, :observation_dst_nt])]
end

function _pending_indices(df::DataFrame)
    String(:observation_dst_nt) in names(df) || return collect(1:nrow(df))
    return [i for i in 1:nrow(df) if ismissing(df[i, :observation_dst_nt])]
end

function _row_model_version(df::DataFrame, row_idx::Int)
    if hasproperty(df, :model_version)
        value = df[row_idx, :model_version]
        if !ismissing(value) && !isempty(String(value))
            return canonical_operational_model_version(String(value))
        end
    end
    return "sindy_core"
end

# Exact served-stage identity of a row. `model_version` names the inertial-SINDy base operator even when the
# final center is super-learner, so operational reporting must prefer the per-row served label. Older logs
# without that column fall back to their recorded base identity.
function _row_served_model_version(df::DataFrame, row_idx::Int)
    base = _row_model_version(df, row_idx)
    # In pre-migration SINDy core logs, `sub_hourly_model_version` names a display/tail diagnostic rather
    # than the product that supplied the scored center. Bare `sindy_core` is the authoritative historical
    # product identity there. Modern rows write the canonical `inertial_sindy` base plus the effective served
    # stage in the sub-hourly identity column.
    base == OPERATIONAL_SINDY_CORE_MODEL_VERSION && return base
    if hasproperty(df, :sub_hourly_model_version)
        value = df[row_idx, :sub_hourly_model_version]
        if !ismissing(value)
            label = strip(String(value))
            isempty(label) || return label
        end
    end
    return base
end

# Reader-facing name for an exact served identity. Only the selected deployed super-learner bundle earns the
# super-learner suffix; unknown or fallback identities remain visible through their leading version token
# and are always accompanied by the exact identity in generated reports.
function _served_product_name(label::AbstractString)
    value = strip(String(label))
    value == SUPERLEARNER_SERVED_TAIL_VERSION && return "super-learner"
    value == STATIC_STACK_SERVED_TAIL_VERSION && return "static stack"
    value == OPERATIONAL_SERVED_TAIL_VERSION && return "inertial-SINDy"
    isempty(value) && return "unknown"
    token = first(split(value, "+"))
    token in ("sindy-core", "sindy_core") && return "Historical SINDy core"
    token in ("inertial-sindy", "inertial_sindy") && return "inertial-SINDy"
    token == "staticstack" && return "static stack"
    token == "dst-superlearner" && return "super-learner"
    return token
end

function _row_is_strictly_future(df::DataFrame, row_idx::Int)
    try
        issue = _parse_dt(df[row_idx, :issue_time_utc])
        target = _parse_dt(df[row_idx, :target_time_utc])
        target > issue || return false
        if hasproperty(df, :latest_dst_time_utc) && !ismissing(df[row_idx, :latest_dst_time_utc])
            _parse_dt(df[row_idx, :latest_dst_time_utc]) <= issue || return false
        end
        return true
    catch e
        e isa InterruptException && rethrow()
        return false
    end
end

function _coverage_fraction(df::DataFrame, rows::Vector{Int})
    String(:observed_in_90ci) in names(df) || return missing
    flags = Bool[]
    for i in rows
        value = df[i, :observed_in_90ci]
        ismissing(value) || push!(flags, Bool(value))
    end
    isempty(flags) && return missing
    return mean(flags)
end

function _interval_coverage_fraction(df::DataFrame, rows::Vector{Int}, ci05_col::Symbol, ci95_col::Symbol)
    flags = Bool[]
    for i in rows
        value = _interval_contains(df, i, ci05_col, ci95_col)
        ismissing(value) || push!(flags, Bool(value))
    end
    isempty(flags) && return missing
    return mean(flags)
end

function _operational_log_identity(
    df::DataFrame;
    empty_identity::Union{Nothing,Symbol}=nothing,
)
    empty_identity in (nothing, :sindy_core, :inertial_sindy) || throw(ArgumentError(
        "empty forecast-log identity must be :sindy_core, :inertial_sindy, or nothing",
    ))
    versions = Set{String}()
    if String(:model_version) in names(df)
        for value in df[!, :model_version]
            ismissing(value) && continue
            token = strip(String(value))
            isempty(token) || push!(versions, canonical_operational_model_version(token))
        end
    end
    has_current = OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION in versions
    has_historical = OPERATIONAL_SINDY_CORE_MODEL_VERSION in versions
    has_current && has_historical && throw(ArgumentError(
        "forecast log mixes historical SINDy core and inertial-SINDy-base rows; migrate it before reporting",
    ))
    has_current && return :inertial_sindy
    has_historical && return :sindy_core
    isempty(versions) && empty_identity !== nothing && return empty_identity
    # No row-level Operational identity exists. Stay conservative: column presence alone
    # is not evidence that an old expanded schema contains inertial-SINDy forecasts.
    return :sindy_core
end

function _standard_model_columns(df::DataFrame;
                                 identity::Symbol=_operational_log_identity(df),
                                 served_label::Union{Nothing,String}=nothing)
    specs = Pair{String,Symbol}[]
    has_served_product = String(:served_pred_dst_nt) in names(df)
    if has_served_product
        product_label = served_label === nothing ?
            (identity == :inertial_sindy ? "inertial-SINDy" : "Historical SINDy core") : served_label
        push!(specs, product_label => :served_pred_dst_nt)
    end
    if identity == :inertial_sindy && served_label != "static stack" &&
       String(:static_stack_pred_dst_nt) in names(df)
        push!(specs, "Static stack predecessor" => :static_stack_pred_dst_nt)
    end
    base_label = identity == :inertial_sindy ? "inertial-SINDy" : "Historical SINDy core"
    operational_label = has_served_product ? "$base_label frozen-tail ablation" : base_label
    append!(specs, Pair{String,Symbol}[
        operational_label => :inertial_sindy_pred_dst_nt,
        "SINDy core" => :sindy_core_pred_dst_nt,
        "Persistence" => :persistence_dst_nt,
        "Burton" => :burton_dst_nt,
        "BurtonFull" => :burton_full_dst_nt,
        "OBrien" => :obrien_dst_nt,
    ])
    return [spec for spec in specs if String(last(spec)) in names(df)]
end

function _prediction_value(df::DataFrame, row_idx::Int, pred_col::Symbol)
    if pred_col == :sindy_core_pred_dst_nt
        value = _optional_float(df, row_idx, :sindy_core_pred_dst_nt)
        if ismissing(value) && _row_model_version(df, row_idx) == "sindy_core"
            return _optional_float(df, row_idx, :pred_dst_nt)
        end
        return value
    end
    return _optional_float(df, row_idx, pred_col)
end

function _has_prediction(df::DataFrame, row_idx::Int, pred_col::Symbol)
    value = _prediction_value(df, row_idx, pred_col)
    return !ismissing(value) && isfinite(value)
end

# The static stack predecessor center exists only on rows where the stack stage acted; a inertial-SINDy-fallback
# row (stack absent/invalid/refused) carries `missing` by construction. Requiring it on every
# same-row comparison row would silently empty the headline cohort, so keep that comparator only
# when every current-identity row carries it.
function _drop_uncarried_predecessor(df::DataFrame, model_specs::Vector{Pair{String,Symbol}},
                                     rows::Vector{Int})
    all(row_idx -> _has_prediction(df, row_idx, :static_stack_pred_dst_nt), rows) && return model_specs
    return [spec for spec in model_specs if last(spec) != :static_stack_pred_dst_nt]
end

function _same_row_model_indices(df::DataFrame, rows::Vector{Int},
                                 model_specs::Vector{Pair{String,Symbol}})
    required = last.(model_specs)
    return [row_idx for row_idx in rows if all(col -> _has_prediction(df, row_idx, col), required)]
end

function _metric_rows_for_indices(df::DataFrame, pred_col::Symbol, rows::Vector{Int})
    preds = Float64[]
    obs = Float64[]
    if pred_col != :sindy_core_pred_dst_nt && !(String(pred_col) in names(df))
        return preds, obs
    end
    for row_idx in rows
        observed = _optional_float(df, row_idx, :observation_dst_nt)
        predicted = _prediction_value(df, row_idx, pred_col)
        if !ismissing(observed) && !ismissing(predicted)
            push!(obs, observed)
            push!(preds, predicted)
        end
    end
    return preds, obs
end

function _interval_contains(df::DataFrame, row_idx::Int, ci05_col::Symbol, ci95_col::Symbol)
    observed = _optional_float(df, row_idx, :observation_dst_nt)
    ci05 = _optional_float(df, row_idx, ci05_col)
    ci95 = _optional_float(df, row_idx, ci95_col)
    if ismissing(observed) || ismissing(ci05) || ismissing(ci95)
        return missing
    end
    return min(ci05, ci95) <= observed <= max(ci05, ci95)
end

function _operational_residual(df::DataFrame, row_idx::Int)
    return _model_residual(df, row_idx, :inertial_sindy_pred_dst_nt)
end

function _model_residual(df::DataFrame, row_idx::Int, pred_col::Symbol)
    observed = _optional_float(df, row_idx, :observation_dst_nt)
    pred = _prediction_value(df, row_idx, pred_col)
    if ismissing(observed) || ismissing(pred)
        return missing
    end
    return observed - pred
end

# Forecast identity key (issue hour, target time, exact served identity) as strings, falling back to
# the base model identity for legacy logs, or nothing when the time fields are absent/missing.
# Forecasts for the same target in different hourly issue cycles or under different served products
# remain distinct.
function _forecast_identity_key(df::DataFrame, i::Int)
    (String(:issue_time_utc) in names(df) && String(:target_time_utc) in names(df)) || return nothing
    (ismissing(df[i, :issue_time_utc]) || ismissing(df[i, :target_time_utc])) && return nothing
    issue = try
        _floor_hour(_parse_dt(df[i, :issue_time_utc]))
    catch e
        e isa InterruptException && rethrow()
        return nothing
    end
    return (String(string(issue)),
            String(string(df[i, :target_time_utc])),
            _row_served_model_version(df, i))
end

# Deduplicate scored rows by forecast identity (issue hour, target time, exact served identity),
# keeping the earliest issue timestamp. A handful of pre-2026-06-26 rows predate the append-time
# pending-dedup guard, so duplicate rows from the same hourly product cycle remain in the raw log and would be
# double-counted in pooled RMSE/MAE/coverage; scoring-time dedup removes that overweighting without
# mutating the raw log. Rows lacking a usable identity key are kept as-is. Returns (kept_indices in
# input order, n_dropped).
function _dedup_scored_indices(df::DataFrame, indices::Vector{Int})
    earliest = Dict{Tuple{String,String,String},Tuple{Int,String}}()
    for i in indices
        key = _forecast_identity_key(df, i)
        key === nothing && continue
        issue = String(string(_optional_text(df, i, :issue_time_utc)))
        if haskey(earliest, key)
            issue < earliest[key][2] && (earliest[key] = (i, issue))
        else
            earliest[key] = (i, issue)
        end
    end
    kept_set = Set(v[1] for v in values(earliest))
    kept = Int[]; dropped = 0
    for i in indices
        key = _forecast_identity_key(df, i)
        if key === nothing || i in kept_set
            push!(kept, i)
        else
            dropped += 1
        end
    end
    return kept, dropped
end

_optional_text(df::DataFrame, i::Int, col::Symbol) =
    (String(col) in names(df) && !ismissing(df[i, col])) ? string(df[i, col]) : ""

# A report must not credit the audit center to a newer served identity.
# Historical SINDy-core logs used the tail label for diagnostics only.
function _report_row_problem(df::DataFrame, i::Int, reference::DateTime)
    _row_is_strictly_future(df, i) || return "invalid issue, anchor or target chronology"
    _parse_dt(df[i, :issue_time_utc]) <= reference || return "issue follows report time"
    if hasproperty(df, :observation_dst_nt) && !ismissing(df[i, :observation_dst_nt])
        _parse_dt(df[i, :target_time_utc]) <= reference || return "verified target follows report time"
        observation = df[i, :observation_dst_nt]
        observation isa Real && !(observation isa Bool) && isfinite(observation) &&
            abs(Float64(observation)) <= SolarSINDy.DST_SENTINEL_ABS || return "invalid Dst observation"
    end
    _row_model_version(df, i) == OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION || return nothing
    label = _row_served_model_version(df, i)
    fields = (:served_pred_dst_nt, :served_pred_dst_ci05_nt, :served_pred_dst_ci95_nt)
    if label in (OPERATIONAL_SERVED_TAIL_VERSION, OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION) &&
       !any(col -> hasproperty(df, col), fields) &&
       !hasproperty(df, :superlearner_status) && !hasproperty(df, :static_stack_status)
        return nothing
    end
    for col in fields
        value = hasproperty(df, col) ? df[i, col] : missing
        value isa Real && !(value isa Bool) && isfinite(value) || return "missing or invalid served forecast"
    end
    df[i, :served_pred_dst_ci05_nt] <= df[i, :served_pred_dst_nt] <= df[i, :served_pred_dst_ci95_nt] ||
        return "served interval excludes its forecast"
    return nothing
end

function _report_cohort(df::DataFrame, reference::DateTime)
    valid = Int[]
    reasons = Dict{Int,String}()
    for i in 1:nrow(df)
        problem = _report_row_problem(df, i, reference)
        if problem === nothing
            push!(valid, i)
        else
            reasons[i] = problem
        end
    end
    verified = _verified_indices(df)
    pending = _pending_indices(df)
    accepted, duplicates = _dedup_scored_indices(df, intersect(verified, valid))
    return (; valid, reasons, accepted, duplicates, pending=intersect(pending, valid),
            invalid_verified=setdiff(verified, valid), invalid_pending=setdiff(pending, valid))
end

# Newest issue_time_utc in the log as a DateTime, or nothing when absent/unparseable.
function _newest_issue_time(df::DataFrame, rows=1:nrow(df))
    String(:issue_time_utc) in names(df) || return nothing
    latest = nothing
    for i in rows
        s = df[i, :issue_time_utc]
        ismissing(s) && continue
        t = try
            _parse_dt(s)
        catch e
            e isa InterruptException && rethrow()
            nothing
        end
        t === nothing && continue
        (latest === nothing || t > latest) && (latest = t)
    end
    return latest
end

# Exact served labels present in the newest hourly issue cycle. A cycle can legitimately contain
# more than one label if a stage heals between horizons; in that case reporting must say it is mixed
# rather than assigning every row to one product.
function _current_served_labels(df::DataFrame, rows=1:nrow(df))
    newest = _newest_issue_time(df, rows)
    newest === nothing && return String[]
    newest_hour = _floor_hour(newest)
    labels = String[]
    for i in rows
        issue = try
            _parse_dt(df[i, :issue_time_utc])
        catch e
            e isa InterruptException && rethrow()
            continue
        end
        _floor_hour(issue) == newest_hour || continue
        push!(labels, _row_served_model_version(df, i))
    end
    return sort!(unique(labels))
end

function _rows_for_served_labels(df::DataFrame, rows::Vector{Int}, labels::Vector{String})
    wanted = Set(labels)
    return [i for i in rows if _row_served_model_version(df, i) in wanted]
end

function write_live_comparison_report(
    log_path::String,
    report_path::String;
    df=nothing,
    empty_identity::Union{Nothing,Symbol}=nothing,
    reference::DateTime=now(UTC),
)
    isfile(log_path) || error("No forecast log exists at $log_path")
    df = df === nothing ? read_table(log_path) : df
    cohort = _report_cohort(df, reference)
    valid_verified, n_duplicate_dropped = cohort.accepted, cohort.duplicates
    pending, invalid_verified = cohort.pending, cohort.invalid_verified
    identity = _operational_log_identity(df; empty_identity)
    current_labels = _current_served_labels(df, cohort.valid)
    no_issued_rows = isempty(cohort.valid)
    if isempty(current_labels)
        push!(current_labels, identity == :inertial_sindy ? "inertial_sindy" : "sindy_core")
    end
    current_verified = _rows_for_served_labels(df, valid_verified, current_labels)
    headline_name = length(current_labels) == 1 ?
        _served_product_name(only(current_labels)) : "Mixed served stages"
    model_specs = _standard_model_columns(
        df; identity=identity, served_label=headline_name,
    )
    model_specs = _drop_uncarried_predecessor(df, model_specs, current_verified)
    comparison_rows = _same_row_model_indices(df, current_verified, model_specs)
    served_active = any(last(spec) == :served_pred_dst_nt for spec in model_specs)
    base_is_inertial_sindy = identity == :inertial_sindy
    headline_col = served_active ? :served_pred_dst_nt : :inertial_sindy_pred_dst_nt
    headline_ci05 = served_active ? :served_pred_dst_ci05_nt : :inertial_sindy_pred_dst_ci05_nt
    headline_ci95 = served_active ? :served_pred_dst_ci95_nt : :inertial_sindy_pred_dst_ci95_nt
    coverage = served_active ?
        _interval_coverage_fraction(df, comparison_rows, headline_ci05, headline_ci95) :
        _coverage_fraction(df, comparison_rows)

    lines = String[]
    push!(lines, "# Locked Live Forecast Comparison Report")
    push!(lines, "")
    push!(lines, "Source log: `$log_path`")
    push!(lines, "Evidence tier: locked-live forecast, scored only after target observation publication.")
    push!(lines, "Generated UTC: $(Dates.format(reference, dateformat"yyyy-mm-ddTHH:MM:SS"))Z")
    # Issuance-freshness header: the age of the newest issued row vs wall clock, so a frozen
    # issuance path (e.g. a retired upstream feed) cannot read healthy just because pending==0.
    let newest = _newest_issue_time(df, cohort.valid)
        if newest === nothing
            push!(lines, "Newest issued forecast: none")
        else
            age_h = (reference - newest) / Millisecond(3_600_000)
            flag = age_h > 3 ? "  **[STALE ISSUANCE]**" : ""
            push!(lines, "Newest issued forecast UTC: $(newest) ($(round(age_h; digits=1)) h ago)$flag")
        end
    end
    push!(lines, "")
    push!(lines, "Verified rows used across all served identities: $(length(valid_verified))")
    push!(lines, "Invalid verified rows excluded: $(length(invalid_verified))")
    push!(lines, "Duplicate (issue hour, target, served identity) scored rows excluded: $(n_duplicate_dropped)")
    push!(lines, "Pending rows: $(length(pending))")
    push!(lines, "Invalid pending rows excluded: $(length(cohort.invalid_pending))")
    if no_issued_rows && !isempty(cohort.reasons)
        push!(lines, "Current served identity unavailable. All issued rows failed validation.")
    elseif length(current_labels) == 1
        push!(lines, "Current served identity: $headline_name (`$(only(current_labels))`)")
    else
        products = join(["$(_served_product_name(label)) (`$label`)" for label in current_labels], ", ")
        push!(lines, "Current served identities: $products **[MIXED NEWEST CYCLE]**")
    end
    push!(lines, "Verified rows under the current served identity set: $(length(current_verified))")
    push!(lines, "Same-row current-identity comparison rows: $(length(comparison_rows))")
    if !ismissing(coverage)
        push!(lines, "$headline_name 90% interval coverage: $(_fmt3(coverage))")
    end

    push!(lines, "")
    push!(lines, "## Verified Rows by Exact Served Identity")
    push!(lines, "")
    push!(lines, "| served product | exact served identity | n | RMSE nT | 90% interval coverage |")
    push!(lines, "| --- | --- | ---: | ---: | ---: |")
    verified_labels = sort!(unique(_row_served_model_version(df, i) for i in valid_verified))
    for label in verified_labels
        rows = [i for i in valid_verified if _row_served_model_version(df, i) == label]
        pred_col = served_active ? :served_pred_dst_nt : :inertial_sindy_pred_dst_nt
        ci05_col = served_active ? :served_pred_dst_ci05_nt : :inertial_sindy_pred_dst_ci05_nt
        ci95_col = served_active ? :served_pred_dst_ci95_nt : :inertial_sindy_pred_dst_ci95_nt
        metric_rows = [i for i in rows if _has_prediction(df, i, pred_col)]
        preds, obs = _metric_rows_for_indices(df, pred_col, metric_rows)
        metric = _metric_values(preds, obs)
        label_coverage = _interval_coverage_fraction(df, metric_rows, ci05_col, ci95_col)
        rmse_text = metric === nothing ? "" : _fmt2(metric.rmse)
        coverage_text = ismissing(label_coverage) ? "" : _fmt3(label_coverage)
        push!(lines, "| $(_served_product_name(label)) | `$label` | $(length(metric_rows)) | $rmse_text | $coverage_text |")
    end

    push!(lines, "")
    push!(lines, "## Same-Row Model Comparison")
    push!(lines, "")
    if no_issued_rows && !isempty(cohort.reasons)
        push!(lines, "No valid forecast is available for comparison.")
    elseif no_issued_rows && base_is_inertial_sindy
        push!(lines, "No issued row is available; inertial-SINDy is the recorded base method for this empty log.")
    elseif no_issued_rows
        push!(lines, "No issued row is available; Historical SINDy core is the recorded base method for this empty log.")
    elseif served_active && length(current_labels) == 1 && base_is_inertial_sindy
        push!(lines, "$headline_name is the effective served product in the newest issue cycle. The headline cohort uses only rows carrying its exact served identity; the inertial-SINDy frozen-tail center remains an audit comparator on the same verified targets.")
    elseif served_active && length(current_labels) == 1
        push!(lines, "Historical SINDy core is the archived operational method. Its served and frozen-tail centers, the raw SINDy core, and physical baselines are compared on identical verified rows.")
    elseif served_active
        push!(lines, "The newest issue cycle contains more than one disclosed served stage. The headline cohort is therefore labelled as mixed and includes only rows carrying one of those exact identities; results for every identity remain separated above.")
    elseif base_is_inertial_sindy
        push!(lines, "inertial-SINDy is the recorded base method in this legacy-schema log; all rows are identical verified targets.")
    else
        push!(lines, "Historical SINDy core is the archived operational method. This table compares the calibrated and raw SINDy cores and baselines on identical verified rows.")
    end
    push!(lines, "")
    push!(lines, "| model | n | RMSE nT | MAE nT | bias nT |")
    push!(lines, "| --- | ---: | ---: | ---: | ---: |")
    for spec in model_specs
        preds, obs = _metric_rows_for_indices(df, last(spec), comparison_rows)
        push!(lines, _metric_markdown_row(first(spec), preds, obs))
    end

    # Pooled live skill can hide a weak model step. Keep every comparator on the same rows within
    # each recorded internal step and omit malformed step values instead of assigning them a bin.
    step_rows = Dict{Int,Vector{Int}}()
    if String(:model_step_hours) in names(df)
        for row_idx in comparison_rows
            value = df[row_idx, :model_step_hours]
            (ismissing(value) || value isa Bool || !(value isa Real)) && continue
            numeric = Float64(value)
            (0 < numeric <= typemax(Int) && isinteger(numeric)) || continue
            push!(get!(step_rows, round(Int, numeric), Int[]), row_idx)
        end
    end
    if !isempty(step_rows)
        push!(lines, "")
        push!(lines, "## Same-Row Model Comparison by Internal Step")
        push!(lines, "")
        push!(lines, "Each step uses its own matched comparison rows. Bias is observation minus prediction; small cells remain descriptive.")
        push!(lines, "")
        push!(lines, "| model step h | model | n | RMSE nT | MAE nT | bias nT |")
        push!(lines, "| ---: | --- | ---: | ---: | ---: | ---: |")
        for step in sort!(collect(keys(step_rows)))
            rows = step_rows[step]
            for spec in model_specs
                preds, obs = _metric_rows_for_indices(df, last(spec), rows)
                metric = _metric_values(preds, obs)
                metric === nothing && continue
                push!(lines,
                    "| $step | $(first(spec)) | $(metric.n) | $(_fmt2(metric.rmse)) | " *
                    "$(_fmt2(metric.mae)) | $(_fmt2(metric.bias)) |",
                )
            end
        end
    end

    push!(lines, "")
    push!(lines, "## Verified $headline_name Rows")
    push!(lines, "")
    frozen_name = base_is_inertial_sindy ? "inertial-SINDy" : "Historical SINDy core"
    ref_header = served_active ? "$frozen_name frozen-tail pred | " : ""
    push!(lines, "| issue UTC | target UTC | lead h | observed | $(lowercase(headline_name)) pred | residual obs-pred | abs error | inside 90% CI | $(ref_header)SINDy core pred | persistence | Burton | OBrien |")
    if served_active
        push!(lines, "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    else
        push!(lines, "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |")
    end
    for row_idx in comparison_rows
        observed = _optional_float(df, row_idx, :observation_dst_nt)
        pred = _prediction_value(df, row_idx, headline_col)
        residual = _model_residual(df, row_idx, headline_col)
        abs_error = ismissing(residual) ? missing : abs(residual)
        lead = _optional_float(df, row_idx, :wall_clock_lead_hours)
        if ismissing(lead)
            lead = _optional_float(df, row_idx, :horizon_hours)
        end
        in_ci = _interval_contains(df, row_idx, headline_ci05, headline_ci95)
        ref_cell = served_active ? "$(_fmt2(_prediction_value(df, row_idx, :inertial_sindy_pred_dst_nt))) | " : ""
        push!(lines,
            "| $(_fmt_text(df[row_idx, :issue_time_utc])) | " *
            "$(_fmt_text(df[row_idx, :target_time_utc])) | " *
            "$(_fmt2(lead)) | $(_fmt2(observed)) | $(_fmt2(pred)) | " *
            "$(_fmt2(residual)) | $(_fmt2(abs_error)) | $(_fmt_bool(in_ci)) | " *
            ref_cell *
            "$(_fmt2(_prediction_value(df, row_idx, :sindy_core_pred_dst_nt))) | " *
            "$(_fmt2(_optional_float(df, row_idx, :persistence_dst_nt))) | " *
            "$(_fmt2(_optional_float(df, row_idx, :burton_dst_nt))) | " *
            "$(_fmt2(_optional_float(df, row_idx, :obrien_dst_nt))) |"
        )
    end

    if !isempty(invalid_verified) || !isempty(cohort.invalid_pending)
        push!(lines, "")
        push!(lines, "## Invalid Forecast Rows Excluded")
        push!(lines, "")
        push!(lines, "| issue UTC | target UTC | reason |")
        push!(lines, "| --- | --- | --- |")
        for row_idx in sort!(collect(keys(cohort.reasons)))
            push!(lines,
                "| $(_fmt_text(_optional_text(df, row_idx, :issue_time_utc))) | " *
                "$(_fmt_text(_optional_text(df, row_idx, :target_time_utc))) | " *
                "$(cohort.reasons[row_idx]) |"
            )
        end
    end

    if !isempty(pending)
        push!(lines, "")
        push!(lines, "## Pending Rows")
        push!(lines, "")
        if served_active
            comparator_name = base_is_inertial_sindy ? "inertial-SINDy frozen-tail" : "Historical SINDy core frozen-tail"
            push!(lines, "| issue UTC | target UTC | served product | exact served identity | served pred | $comparator_name pred | CI05 | CI95 |")
            push!(lines, "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |")
        else
            push!(lines, "| issue UTC | target UTC | model | Historical SINDy core pred | CI05 | CI95 |")
            push!(lines, "| --- | --- | --- | ---: | ---: | ---: |")
        end
        for row_idx in pending
            model_version = _row_model_version(df, row_idx)
            served_version = _row_served_model_version(df, row_idx)
            pred = _prediction_value(df, row_idx, headline_col)
            !served_active && ismissing(pred) && (pred = _optional_float(df, row_idx, :pred_dst_nt))
            ci05 = _optional_float(df, row_idx, headline_ci05)
            !served_active && ismissing(ci05) && (ci05 = _optional_float(df, row_idx, :pred_dst_ci05_nt))
            ci95 = _optional_float(df, row_idx, headline_ci95)
            !served_active && ismissing(ci95) && (ci95 = _optional_float(df, row_idx, :pred_dst_ci95_nt))
            ref_pred = _prediction_value(df, row_idx, :inertial_sindy_pred_dst_nt)
            if served_active
                push!(lines,
                    "| $(_fmt_text(df[row_idx, :issue_time_utc])) | " *
                    "$(_fmt_text(df[row_idx, :target_time_utc])) | " *
                    "$(_served_product_name(served_version)) | `$served_version` | " *
                    "$(_fmt2(pred)) | $(_fmt2(ref_pred)) | $(_fmt2(ci05)) | $(_fmt2(ci95)) |"
                )
            else
                push!(lines,
                    "| $(_fmt_text(df[row_idx, :issue_time_utc])) | " *
                    "$(_fmt_text(df[row_idx, :target_time_utc])) | " *
                    "$(_fmt_text(model_version)) | " *
                    "$(_fmt2(pred)) | $(_fmt2(ci05)) | $(_fmt2(ci95)) |"
                )
            end
        end
    end

    if !isempty(comparison_rows)
        worst = sort(comparison_rows; by=i -> abs(_model_residual(df, i, headline_col)), rev=true)
        push!(lines, "")
        push!(lines, "## Worst $headline_name Misses")
        push!(lines, "")
        push!(lines, "| target UTC | observed | $(lowercase(headline_name)) pred | residual obs-pred | abs error |")
        push!(lines, "| --- | ---: | ---: | ---: | ---: |")
        for row_idx in worst[1:min(10, length(worst))]
            residual = _model_residual(df, row_idx, headline_col)
            push!(lines,
                "| $(_fmt_text(df[row_idx, :target_time_utc])) | " *
                "$(_fmt2(_optional_float(df, row_idx, :observation_dst_nt))) | " *
                "$(_fmt2(_prediction_value(df, row_idx, headline_col))) | " *
                "$(_fmt2(residual)) | $(_fmt2(abs(residual))) |"
            )
        end
    end

    if String(:inertial_sindy_selected_component) in names(df) && !isempty(comparison_rows)
        push!(lines, "")
        audit_version = base_is_inertial_sindy ? "inertial-SINDy base" : "SINDy core"
        push!(lines, "## Operational $audit_version Audit")
        push!(lines, "")
        push!(lines, "The component column is internal $audit_version audit metadata, not a separate headline model.")
        push!(lines, "")
        push!(lines, "| target UTC | operational component |")
        push!(lines, "| --- | --- |")
        for row_idx in comparison_rows
            component = df[row_idx, :inertial_sindy_selected_component]
            component_text = ismissing(component) || isempty(String(component)) ?
                "not recorded" : String(component)
            push!(lines,
                "| $(_fmt_text(df[row_idx, :target_time_utc])) | " *
                "$component_text |"
            )
        end
    end

    push!(lines, "")
    push!(lines, "## Standard Interpretation")
    push!(lines, "")
    push!(lines, "- A row is correct for point accuracy only by its absolute error against the locked target observation.")
    push!(lines, "- A row is correct for probabilistic coverage only if the observation falls inside the locked interval.")
    if served_active && length(current_labels) == 1 && base_is_inertial_sindy
        push!(lines, "- $headline_name is the current effective served product; judge it only on rows carrying its exact served identity and against comparators evaluated on those same targets.")
    elseif served_active && length(current_labels) == 1
        push!(lines, "- These rows are historical SINDy core evidence; judge its served product against the frozen-tail ablation and physical baselines on the same verified rows.")
    elseif served_active
        push!(lines, "- The newest cycle contains mixed served stages; do not attribute the combined headline cohort to any one product, and use the exact-identity table for stage-specific evidence.")
    elseif base_is_inertial_sindy
        push!(lines, "- These legacy-schema rows identify the inertial-SINDy base method; judge its point forecast against physical baselines on the same verified rows.")
    else
        push!(lines, "- These rows are historical SINDy core evidence and must not be attributed to inertial-SINDy.")
    end
    push!(lines, "- Pending rows are not evidence for or against the model.")

    dir = dirname(report_path)
    !isempty(dir) && mkpath(dir)
    write(report_path, join(lines, "\n") * "\n")
    println("Wrote locked-live comparison report: $report_path")
    println(
        "Verified rows across all served identities: $(length(valid_verified)); " *
        "current identity set: $(length(current_verified)); " *
        "invalid verified rows excluded: $(length(invalid_verified)); " *
        "pending rows: $(length(pending))"
    )
    return report_path
end

function summarize_log(log_path::String; reference::DateTime=now(UTC))
    isfile(log_path) || error("No forecast log exists at $log_path")
    df = read_table(log_path)
    println("Live forecast log: $log_path")
    identity = _operational_log_identity(df)
    cohort = _report_cohort(df, reference)
    current_labels = _current_served_labels(df, cohort.valid)
    isempty(current_labels) && push!(current_labels, identity == :inertial_sindy ? "inertial_sindy" : "sindy_core")
    headline = length(current_labels) == 1 ?
        _served_product_name(only(current_labels)) : "Mixed served stages"
    model_specs = _standard_model_columns(df; identity=identity, served_label=headline)
    kept, n_duplicate_dropped = cohort.accepted, cohort.duplicates
    isempty(cohort.reasons) || println("Invalid rows excluded: $(length(cohort.reasons))")
    n_duplicate_dropped > 0 && println(
        "(excluded $n_duplicate_dropped duplicate (issue hour, target, served identity) scored row(s) from pooled metrics)")
    current_verified = _rows_for_served_labels(df, kept, current_labels)
    model_specs = _drop_uncarried_predecessor(df, model_specs, current_verified)
    comparison_rows = _same_row_model_indices(df, current_verified, model_specs)
    println("Verified rows across all served identities: $(length(kept)); current identity set: $(length(current_verified))")
    for (name, col) in model_specs
        (col == :sindy_core_pred_dst_nt || String(col) in names(df)) || continue
        preds, obs = _metric_rows_for_indices(df, col, comparison_rows)
        _print_metric(name, preds, obs)
    end
    served_active = any(last(spec) == :served_pred_dst_nt for spec in model_specs)
    ci05_col = served_active ? :served_pred_dst_ci05_nt : :inertial_sindy_pred_dst_ci05_nt
    ci95_col = served_active ? :served_pred_dst_ci95_nt : :inertial_sindy_pred_dst_ci95_nt
    flags = Bool[]
    for i in comparison_rows
        value = _interval_contains(df, i, ci05_col, ci95_col)
        ismissing(value) || push!(flags, Bool(value))
    end
    if !isempty(flags)
        println(
            "$headline 90% coverage n=$(length(flags)) " *
            "coverage=$(round(mean(flags); digits=3))",
        )
    elseif String(:observed_in_90ci) in names(df) && isempty(model_specs)
        flags = Bool[]
        for i in kept
            value = df[i, :observed_in_90ci]
            ismissing(value) || push!(flags, Bool(value))
        end
        isempty(flags) || println(
            "Unversioned SINDy 90% coverage n=$(length(flags)) " *
            "coverage=$(round(mean(flags); digits=3))",
        )
    end
    return nothing
end

# `invokelatest` keeps Julia from compiling all modes before the first line of the chosen one runs, which took
# three to four minutes for every call, also for --help and --summary.
function main(args=ARGS)
    cfg = _parse_args(args)
    if cfg.mode == :issue
        Base.invokelatest(issue_forecast, cfg)
    elseif cfg.mode == :verify_pending
        Base.invokelatest(verify_pending!, cfg)
    elseif cfg.mode == :refresh_observations
        Base.invokelatest(refresh_observations!, cfg)
    elseif cfg.mode == :backfill_baselines
        Base.invokelatest(backfill_baselines!, cfg.log_path)
    elseif cfg.mode == :replay_recent
        Base.invokelatest(run_replay_recent, cfg)
    elseif cfg.mode == :replay_omni
        Base.invokelatest(run_replay_omni, cfg)
    elseif cfg.mode == :fit_inertial_sindy_calibration
        Base.invokelatest(fit_inertial_sindy_calibration!, cfg)
    elseif cfg.mode == :wait
        forecast = Base.invokelatest(issue_forecast, cfg)
        Base.invokelatest(wait_for_observation, cfg, forecast)
    elseif cfg.mode == :campaign
        Base.invokelatest(run_campaign, cfg)
    elseif cfg.mode == :summary
        Base.invokelatest(summarize_log, cfg.log_path)
    elseif cfg.mode == :comparison_report
        Base.invokelatest(
            write_live_comparison_report,
            cfg.log_path,
            cfg.report_path;
            empty_identity=(cfg.model == :inertial_sindy ? :inertial_sindy : nothing),
        )
    else
        error("Unsupported mode: $(cfg.mode)")
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
