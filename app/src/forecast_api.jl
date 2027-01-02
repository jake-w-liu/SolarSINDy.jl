# forecast_api.jl — data + threat layer for the Space-Weather Threat Monitor.
#
# Reads the locked-live forecast log produced by the SolarSINDy operational daemon and
# turns it into honest JSON payloads. Design principles:
#   * The locked log is the single source of truth. This layer never re-computes a
#     forecast; it serves exactly what was issued and (later) verified.
#   * A watch is assessed from the deepest 90% lower edge across the served and predecessor
#     safety stages, not only from the point forecast. This alerting edge is disclosed separately
#     from the displayed served band; it is not a confidence bound or a storm probability.
#   * Calibration (coverage, RMSE) is recomputed from the log itself, so the dashboard
#     cannot drift from a stale report file.
#

using CSV, DataFrames, Dates, Statistics

# The app runs in a separate environment. It shares the calibration trials,
# depth-safe center, table readers and field quality checks with the package.
# The container image holds these files in `src_shared`.
function _shared_source(name)
    for folder in (joinpath(@__DIR__, "..", "..", "src"), joinpath(@__DIR__, "..", "src_shared"))
        path = normpath(joinpath(folder, name))
        isfile(path) && return path
    end
    error("the shared definition $name was not found; the dashboard publishes nothing that it cannot derive " *
          "from the served contract")
end
isdefined(@__MODULE__, :CalibrationShadowTrials) || include(_shared_source("calibration_shadow_trials.jl"))
include(_shared_source("serving_depth_safe.jl"))
isdefined(@__MODULE__, :read_table) || include(_shared_source("tables.jl"))

# ---- Dst storm-intensity threat scale --------------------------------------------------
# Verified against the geomagnetic-storm literature: the widely adopted Dst classification
# uses primary division points -50 / -100 / -200 nT, with an extended minor tier
# (-30..-50 nT). Sources recorded in app/README.md. Dst is in nT; more negative = stronger.
"Whether a value kept at `stored` (seconds, as given by `time()`) still counts. A time in the future is left from before the clock was set back."
still_fresh(stored::Real, limit::Real) = 0 <= time() - stored <= limit

const THREAT_LABELS = ("Quiet", "Minor storm", "Moderate storm", "Intense storm", "Extreme storm")
const THREAT_BANDS_NT = (-30.0, -50.0, -100.0, -200.0)   # upper edge of levels 1..4
const CURRENT_OPERATIONAL_MODEL_VERSION = "inertial_sindy"
# Served pipeline: the super-learner ten-expert super-learner with the SINDy-family mass floor, which counts
# the fixed static stack among the family and takes it as an expert. The two earlier labels remain
# acceptable
# because the served stage falls back through them and says so per row: a cycle whose super-learner stage could
# not act is served by the static stack, and a cycle that also lost the stack is served by the inertial-SINDy
# operator. Refusing those labels would blank the dashboard during a disclosed degradation instead of
# showing the forecast that was actually issued.
const CURRENT_OPERATIONAL_SERVED_MODEL_VERSION =
    "dst-superlearner+sindyfloor+conformal"
const STACK_OPERATIONAL_SERVED_MODEL_VERSION =
    "staticstack+sindy60_fit407598+sindy20x11+L1A+Bregime+Rprojection+H1inertia+Sinertia+Pinertia"
const PREVIOUS_OPERATIONAL_SERVED_MODEL_VERSION =
    "inertial-sindy+sindy20x11+L1A+Bregime+Rprojection+H1inertia+Sinertia+Pinertia"
# Ordered strongest to weakest: a cycle whose horizons were served by different stages is published
# under the weakest label any of its rows carries, which is the stage that actually produced it.
const ACCEPTED_OPERATIONAL_SERVED_MODEL_VERSIONS =
    (CURRENT_OPERATIONAL_SERVED_MODEL_VERSION, STACK_OPERATIONAL_SERVED_MODEL_VERSION,
     PREVIOUS_OPERATIONAL_SERVED_MODEL_VERSION)
const SUPERLEARNER_CALIBRATION_SHADOW_MODEL_VERSION =
    "superlearner_e-cal-shadow-A3+median24+width1h1.50+widthOther1.20+warm30"
const SUPERLEARNER_CALIBRATION_SHADOW_CONFIG_SHA256 =
    "31d67e5077ae6fe69cee133fa07dceec3aa639903a17861d179d3877ed0c21af"
const SUPERLEARNER_CALIBRATION_SHADOW_SERVED_MANIFEST_SHA256 =
    "057aec0df488314cd682e212e9ba64233e2674a7c641d68b72aa729982093ede"
const SUPERLEARNER_CALIBRATION_SHADOW_SUPPORTED_STEPS = (1, 2, 3, 4, 6, 7)
const LIVE_SKILL_MIN_VERIFIED = 48

# Reader-facing product name of a served-pipeline label. The selected super-learner variant keeps its suffix;
# fallback labels use their leading version token, so the UI still names the stage the log recorded.
function served_product_name(label)
    label isa AbstractString || return "unknown"
    label == CURRENT_OPERATIONAL_SERVED_MODEL_VERSION && return "super-learner"
    token = first(split(String(label), "+"))
    isempty(token) && return "unknown"
    token == "staticstack" && return "static stack"
    token in ("inertial_sindy", "inertial-sindy") && return "inertial-SINDy"
    token == "sindy_core" && return "SINDy core"
    token == "analog" && return "analog ensemble"
    return token
end

# Reader-facing driver-assumption sentence of a served row. The log records a machine token per row,
# and a cycle whose stack stage could not act records the inertial-SINDy token; reading the row is what keeps a
# disclosed degradation from being described as the full stack pipeline.
const _SUPERLEARNER_DRIVER_TOKEN =
    "ballistically_propagated_l1_then_ten_expert_nnls_superlearner_with_sindy_family_floor_over_" *
    "served_frozen_analog_and_the_static_regime_stack_then_depth_stratified_conformal_interval"
const _STATIC_STACK_DRIVER_TOKEN =
    "ballistically_propagated_l1_then_regime_aware_relaxation_then_rate_projection_then_one_hour_" *
    "inertia_blend_then_state_inertia_then_extreme_inertia_guard_then_static_regime_stack"
const _INERTIAL_SINDY_DRIVER_TOKEN =
    "ballistically_propagated_l1_then_regime_aware_relaxation_then_rate_projection_then_one_hour_" *
    "inertia_blend_then_state_inertia_then_extreme_inertia_guard"
const _INERTIAL_SINDY_DRIVER_SENTENCE =
    "Ballistically propagated L1 forcing, then regime-aware relaxation beyond the measured L1 " *
    "window, followed by a causal rate projection, validation-selected one-hour and " *
    "state-conditioned inertia blends, and an extreme-Dst inertia guard"
const _STATIC_STACK_DRIVER_SENTENCE =
    _INERTIAL_SINDY_DRIVER_SENTENCE * ", and a fitted static regime stack over the six point components"
const _SUPERLEARNER_DRIVER_SENTENCE =
    "Ballistically propagated L1 forcing through a fitted combination of ten causal forecasts, " *
    "weighted per lead, activity regime and ring-current depth with a majority weight held by the " *
    "SINDy family, which includes the static regime stack among the combined forecasts, with a " *
    "conformal interval calibrated per lead and depth"
const _DRIVER_ASSUMPTION_SENTENCES = Dict(
    _SUPERLEARNER_DRIVER_TOKEN => _SUPERLEARNER_DRIVER_SENTENCE,
    _STATIC_STACK_DRIVER_TOKEN => _STATIC_STACK_DRIVER_SENTENCE,
    _INERTIAL_SINDY_DRIVER_TOKEN => _INERTIAL_SINDY_DRIVER_SENTENCE,
    "ballistically_propagated_l1_then_regime_aware_relaxation" =>
        "Ballistically propagated L1 forcing, then regime-aware relaxation beyond the measured " *
        "L1 window",
)

function driver_assumption_text(token)
    token isa AbstractString || return "unrecorded"
    key = String(token)
    return get(_DRIVER_ASSUMPTION_SENTENCES, key, key)
end

"True for a served-pipeline label this build knows how to present."
_is_accepted_served_model(value) =
    value isa AbstractString && value in ACCEPTED_OPERATIONAL_SERVED_MODEL_VERSIONS

"""Return `(level, label)` for a finite Dst value in nT; non-finite input is unknown."""
function dst_threat_level(dst::Real)
    isfinite(dst) || return (nothing, "Unknown")
    dst > THREAT_BANDS_NT[1] && return (0, THREAT_LABELS[1])
    dst > THREAT_BANDS_NT[2] && return (1, THREAT_LABELS[2])
    dst > THREAT_BANDS_NT[3] && return (2, THREAT_LABELS[3])
    dst > THREAT_BANDS_NT[4] && return (3, THREAT_LABELS[4])
    return (4, THREAT_LABELS[5])
end

# ---- small helpers ---------------------------------------------------------------------
# JSON-friendly number: finite Float64 or nothing (JSON null). Guards missing/NaN/Inf,
# boolean-as-number coercion, and finite wide values that overflow during Float64 conversion.
function jnum(x)
    (x === missing || x === nothing || !(x isa Real) || x isa Bool) && return nothing
    value = try
        Float64(x)
    catch e
        e isa InterruptException && rethrow()
        return nothing
    end
    return isfinite(value) ? value : nothing
end

# UTC ISO 8601 -> DateTime (handles 0..n fractional-second digits); missing-safe.
# DateTime stores milliseconds, so longer fractions are truncated to millisecond precision.
# Offsets are rejected instead of being silently relabelled as UTC by downstream `jdt` calls.
function parse_dt(s)
    (s === missing || s === nothing) && return missing
    str = try
        strip(String(s))
    catch e
        e isa InterruptException && rethrow()
        return missing
    end
    isempty(str) && return missing
    m = match(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d+))?Z?$", str)
    m === nothing && return missing
    dt = tryparse(DateTime, m.captures[1])
    dt === nothing && return missing
    fraction = m.captures[2]
    fraction === nothing && return dt
    digits = first(fraction, min(length(fraction), 3))
    return dt + Millisecond(parse(Int, rpad(digits, 3, '0')))
end

# DateTime -> ISO UTC string with explicit Z, or nothing.
jdt(dt) = (dt === missing || dt === nothing) ? nothing : string(dt) * "Z"

# ---- log loading (identity-cached, append-safe) ----------------------------------------
const _TIME_COLS = ["issue_time_utc", "latest_solar_wind_utc", "latest_dst_time_utc", "target_time_utc"]
const _LOG_CACHE = Ref{Any}(nothing)
const _LOG_LOCK = ReentrantLock()
# The file identity whose parse failed, the failure itself, and when it was recorded. Guarded by
# `_LOG_LOCK` together with `_LOG_CACHE`.
const _LOG_PARSE_FAILURE = Ref{Any}(nothing)
const _CALIBRATION_CACHE = Ref{Any}(nothing)
const _CALIBRATION_LOCK = ReentrantLock()
const _LATEST_CYCLE_CACHE = Ref{Any}(nothing)
const _LATEST_CYCLE_LOCK = ReentrantLock()
const _SERVING_CYCLE_CACHE = Ref{Any}(nothing)
const _SERVING_CYCLE_LOCK = ReentrantLock()
const _VERIFIED_ROWS_CACHE = Ref{Any}(nothing)
const _VERIFIED_ROWS_LOCK = ReentrantLock()
const _HISTORY_CACHE = Ref{Any}(nothing)
const _HISTORY_LOCK = ReentrantLock()

function _log_file_identity(path::AbstractString)
    resolved = realpath(path)
    info = stat(path)
    return (resolved, info.device, info.inode, info.size, info.mtime, info.ctime)
end

function _cached_log_key(df::DataFrame)
    return lock(_LOG_LOCK) do
        cached = _LOG_CACHE[]
        cached !== nothing && cached[2] === df ? (cached[1], objectid(df)) : nothing
    end
end

function _canonical_missing_log_path(path::AbstractString)
    absolute = abspath(normpath(path))
    parent = dirname(absolute)
    return isdir(parent) ? joinpath(realpath(parent), basename(absolute)) : absolute
end

function _load_log(path::AbstractString)
    # Read time columns as String and parse ourselves (robust to fractional-second variation).
    df = read_table(path; types=Dict(c => String for c in _TIME_COLS), validate=false,
                    missingstring=["", "NaN", "missing"], on_error=:collect)
    for c in _TIME_COLS
        if hasproperty(df, Symbol(c))
            df[!, Symbol(c * "_dt")] = parse_dt.(df[!, Symbol(c)])
        end
    end
    return df
end

"""Return the current forecast log as a DataFrame, reloading only when the file changes.
When the file is absent, serve the last good frame if cached, else an empty frame so the
log-backed endpoints degrade to `available=false` (never a 500). On a read failure mid-append,
serve the last good frame (raising only if none exists).

A parse failure is cached against the failing file identity. Serving the last good frame without
recording the failure left the cache key at the previous file, so every subsequent request re-ran the
full parse — under the monitor's row cap a multi-second parse, serialized behind `_LOG_LOCK`, for as
long as the unreadable file sat there. The identity is what re-arms the attempt: new bytes are always
re-read, and only the exact file that already failed is short-circuited. `loader` is injectable so
the caching contract can be tested against a counting loader."""
function get_log(path::AbstractString; loader = _load_log)
    lock(_LOG_LOCK) do
        c = _LOG_CACHE[]
        if !isfile(path)
            # Absent (fresh install, before the daemon's first write, or log rotation): fall back
            # to the cached frame, or an empty frame — do not throw, so /api/status et al. return
            # available=false rather than propagating a 500 that also leaks the log path.
            wanted = _canonical_missing_log_path(path)
            return c === nothing || c[1][1] != wanted ? DataFrame() : c[2]
        end
        # Resolve the file identity defensively: the file can be unlinked (log rotation/rewrite)
        # between the isfile check above and here, in which case realpath/stat throw. Degrade to
        # the absent-file branch instead of surfacing a 500 (and leaking the log path).
        key = try
            _log_file_identity(path)
        catch e
            e isa InterruptException && rethrow()
            wanted = _canonical_missing_log_path(path)
            return c === nothing || c[1][1] != wanted ? DataFrame() : c[2]
        end
        if c === nothing || c[1] != key
            # Negative cache: these exact bytes already failed to parse. Re-running the parse would
            # produce the same failure at the same cost while holding this lock, so the recorded
            # outcome is replayed instead — the cached frame when one exists for this file, and the
            # original exception when nothing was ever loaded from it.
            failure = _LOG_PARSE_FAILURE[]
            if failure !== nothing && failure.key == key
                (c !== nothing && c[1][1] == key[1]) && return c[2]
                throw(failure.error)
            end
            try
                loaded = loader(path)
                key == _log_file_identity(path) || error(
                    "forecast log changed while it was being loaded",
                )
                _LOG_CACHE[] = (key, loaded)
                _LOG_PARSE_FAILURE[] = nothing
            catch e
                e isa InterruptException && rethrow()
                # If the file vanished mid-load, degrade like the absent branch rather than 500.
                if !isfile(path)
                    wanted = _canonical_missing_log_path(path)
                    return c === nothing || c[1][1] != wanted ? DataFrame() : c[2]
                end
                _LOG_PARSE_FAILURE[] = (key = key, error = e, at = time(),
                                        error_type = string(nameof(typeof(e))))
                (c === nothing || c[1][1] != key[1]) && rethrow(e)
                @warn "log reload failed; serving cached copy" exception=(e, catch_backtrace())
                return c[2]
            end
        end
        return _LOG_CACHE[][2]
    end
end

# A cached forecast is useful for display through a failed reload. It
# cannot establish a fresh all-clear. Use the same snapshot for the
# webhook and the alerts endpoint, including after a process restart.
#
# The monitor appends to this file and rewrites it every hour, so it can change during a reading.
# Read again before this counts as an outage. The pause is outside the lock, and pages do not wait.
function _alert_log(path::AbstractString; attempts::Int=3, pause::Real=0.5)
    for attempt in 1:attempts
        attempt > 1 && sleep(pause)
        df = lock(_LOG_LOCK) do
            try
                df = get_log(path)
                cached = _LOG_CACHE[]
                current = cached !== nothing && cached[2] === df && isfile(path) &&
                          cached[1] == _log_file_identity(path)
                current ? df : nothing
            catch e
                e isa InterruptException && rethrow()
                # A failed parse with no previous frame is still an outage.
                # get_log records the failed file identity for the health API.
                nothing
            end
        end
        df === nothing || return df
        isfile(path) || break
    end
    return DataFrame()
end

"""Whether the current bytes of `path` parse, and how long a standing failure has held.

`get_log` degrades to the last good frame when a reload fails, which is what keeps the endpoints
answering through a mid-append read. Health must not inherit that silence: a payload assembled from a
cached frame while the file on disk cannot be parsed is a forecast from an unknown age presented as
the current one, and the container health probe reads exactly that verdict. Only the failure type is
reported — an exception message can carry the log path."""
function log_parse_state(path::AbstractString)
    failure, cached = lock(_LOG_LOCK) do
        (_LOG_PARSE_FAILURE[], _LOG_CACHE[])
    end
    readable = (readable=true, error_age_min=nothing, error_type=nothing, serving_cached_copy=false)
    failure === nothing && return readable
    key = try
        _log_file_identity(path)
    catch e
        e isa InterruptException && rethrow()
        return readable
    end
    failure.key == key || return readable
    return (readable=false,
            error_age_min=round((time() - failure.at) / 60; digits=1),
            error_type=failure.error_type,
            serving_cached_copy=cached !== nothing && cached[1][1] == key[1])
end

# Pick forecast columns with graceful fallbacks. hasproperty is checked BEFORE
# access so older CSV schemas fall back instead of throwing "column not found".
function _col(row, a::Symbol, b::Symbol)
    hasproperty(row, a) && getproperty(row, a) !== missing && return getproperty(row, a)
    hasproperty(row, b) ? getproperty(row, b) : missing
end
_audit_pred(row) = _col(row, :inertial_sindy_pred_dst_nt,      :pred_dst_nt)
_audit_ci05(row) = _col(row, :inertial_sindy_pred_dst_ci05_nt, :pred_dst_ci05_nt)
_audit_ci95(row) = _col(row, :inertial_sindy_pred_dst_ci95_nt, :pred_dst_ci95_nt)

# Older logs predate the served product. Once a served product is recorded,
# a missing component is a damaged forecast. Its audit baseline belongs to
# another model and cannot fill in the center or either interval endpoint.
function _served_component(row, name::Symbol, legacy)
    hasproperty(row, name) && return getproperty(row, name)
    if hasproperty(row, :served_pred_dst_nt) || hasproperty(row, :served_pred_dst_ci05_nt) ||
       hasproperty(row, :served_pred_dst_ci95_nt) || hasproperty(row, :superlearner_status) ||
       hasproperty(row, :static_stack_status) ||
       !isequal(_rowget(row, :sub_hourly_model_version), PREVIOUS_OPERATIONAL_SERVED_MODEL_VERSION)
        return missing
    end
    return legacy(row)
end
_inertial_sindy_pred(row) = _served_component(row, :served_pred_dst_nt, _audit_pred)
_operational_ci05(row) = _served_component(row, :served_pred_dst_ci05_nt, _audit_ci05)
_operational_ci95(row) = _served_component(row, :served_pred_dst_ci95_nt, _audit_ci95)
_rowget(row, name::Symbol) = hasproperty(row, name) ? getproperty(row, name) : missing

function _row_is_current_operational(row)
    model = _rowget(row, :model_version)
    served_model = _rowget(row, :sub_hourly_model_version)
    return model isa AbstractString && model == CURRENT_OPERATIONAL_MODEL_VERSION &&
           _is_accepted_served_model(served_model)
end

# The live writer copies the final center and both endpoints to the served
# and sub-hourly columns. When the super-learner acted, it logs that same
# triple for the stage too. Contradictory copies cannot certify an alert
# or a scored forecast. Earlier schemas need not have these columns.
function _consistent_served_values(row, pred, lo, hi)
    agrees(name, value) = !hasproperty(row, name) || jnum(getproperty(row, name)) == value
    agrees(:sub_hourly_pred_dst_nt, pred) &&
        agrees(:sub_hourly_pred_dst_ci05_nt, lo) &&
        agrees(:sub_hourly_pred_dst_ci95_nt, hi) || return false
    _row_superlearner_acted(row) || return true
    return agrees(:superlearner_pred_dst_nt, pred) &&
           agrees(:superlearner_ci05_nt, lo) &&
           agrees(:superlearner_ci95_nt, hi)
end

# Depth-safe alerting center. A fitted combination can blend toward persistence and therefore report a
# shallower storm than the stages it replaced; the published threat level is taken against the deepest
# of the served center, the static-stack center and the inertial-SINDy operator center, so a conservative
# candidate cannot lower a warning either predecessor would have raised, while a deeper candidate still
# escalates one. Rows written before a stage existed carry no column for it and are simply skipped.
#
# The comparison itself is `superlearner_serving_depth_safe_center`, loaded from the shared definition the
# package serves under, so the published severity and the packaged serving contract are one rule.
_severity_partners(row) = (_rowget(row, :static_stack_pred_dst_nt),
                           _rowget(row, :inertial_sindy_served_pred_dst_nt))

function _severity_pred(row)
    served = _inertial_sindy_pred(row)
    (served isa Real && !(served isa Bool)) || return served
    partners = Float64[Float64(v) for v in _severity_partners(row)
                       if v isa Real && !(v isa Bool)]
    isempty(partners) && return served
    return superlearner_serving_depth_safe_center(Float64(served), partners...)
end

# Predecessor watch edges of a row: the lower band edge the static-stack stage and the inertial-SINDy operator
# would each have published for this issue, in the same strongest-to-weakest order as the centers. The
# engine forms them from the band machinery those stages served under and logs them per row.
_severity_partner_edges(row) = (_rowget(row, :static_stack_ci05_dst_nt),
                                _rowget(row, :inertial_sindy_served_ci05_dst_nt))

# Names the payload uses for the stage whose own edge is published, aligned with the tuple above.
const _SEVERITY_EDGE_PARTNERS = ("static_stack", "inertial_sindy_served")

# Depth-safe interval lower edge, and the stage whose own edge it is.
#
# The point level is taken on the depth-safe center, but a watch is assessed on the band edge, so a
# candidate that reports a shallower center than a stage it replaced could drop a watch tier that stage
# raised on the same physics. The edge is therefore the deepest of the served edge and the edge each
# predecessor would have published — the same minimum the center takes, applied to the edge itself.
#
# Shifting the served edge by the change in the center is not equivalent and is not depth-safe: the
# edge a predecessor would have published is its own center minus its OWN half-width, and the served
# half-width is a different number, so the shifted edge lands at the deepest partner center less the
# served half-width. Wherever the served band is the narrower of the two that is a shallower edge than
# the predecessor's own, by up to a whole storm tier. That shift is retained only for
# rows written before the predecessor edges were logged, where nothing deeper is on record, and such a
# row is disclosed as using the fallback rule.
function _severity_ci05_with_source(row)
    lower = _operational_ci05(row)
    (lower isa Real && !(lower isa Bool)) || return (lower, "unavailable")
    edge = Float64(lower)
    logged = Union{Nothing,Float64}[
        (v isa Real && !(v isa Bool) && isfinite(Float64(v))) ? Float64(v) : nothing
        for v in _severity_partner_edges(row)
    ]
    recorded = any(v -> v isa Real && !(v isa Bool), _severity_partner_edges(row))
    if recorded
        isfinite(edge) || return (lower, "served")
        finite = Float64[v for v in logged if v !== nothing]
        isempty(finite) && return (lower, "served")
        value = superlearner_serving_depth_safe_center(edge, finite...)
        value == edge && return (value, "served")
        hit = findfirst(v -> v !== nothing && v == value, logged)
        return (value, hit === nothing ? "served" : _SEVERITY_EDGE_PARTNERS[hit])
    end
    # Legacy row: no predecessor edge on record, so the earlier center-shift rule is kept unchanged.
    served = _inertial_sindy_pred(row)
    (served isa Real && !(served isa Bool)) || return (lower, "served")
    partners = Float64[Float64(v) for v in _severity_partners(row)
                       if v isa Real && !(v isa Bool)]
    isempty(partners) && return (lower, "served")
    isfinite(edge) || return (lower, "served")
    shift = superlearner_serving_depth_safe_center(Float64(served), partners...) - Float64(served)
    isfinite(shift) || return (lower, "served")
    shift < 0.0 || return (edge, "served")
    return (edge + shift, "legacy_center_shift")
end

_severity_ci05(row) = first(_severity_ci05_with_source(row))
_severity_ci05_source(row) = last(_severity_ci05_with_source(row))

# Rows of the most recent forecast cycle, defined by ISSUE epoch (not driver vintage). When the
# L1 feed stalls across issue boundaries, several hourly cycles share one latest_solar_wind_utc;
# keying on that vintage would merge superseded issues into one payload (conflicting horizons per
# target, a stale issue/anchor, and threat minima computed over superseded forecasts). Per-row
# issue timestamps within one cycle may differ by seconds, so the product identity is the UTC issue
# hour and `_valid_live_cycle` separately bounds the within-cycle spread. This prevents adjacent-hour
# cycles from mixing while accepting the sequential-per-horizon writer and a short retry. Returns a
# sub-DataFrame sorted by target time.
const _CYCLE_TOL = Minute(5)   # sidecar matching tolerance; live-cycle grouping uses issue hour

_sort_by_target!(cyc) = (hasproperty(cyc, :target_time_utc_dt) && sort!(cyc, :target_time_utc_dt); cyc)

function _latest_cycle_uncached(df::DataFrame)
    nrow(df) == 0 && return df
    if hasproperty(df, :issue_time_utc_dt)
        iss = df.issue_time_utc_dt
        if !isempty(collect(skipmissing(iss)))
            tmax = maximum(skipmissing(iss))
            issue_hour = floor(tmax, Hour)
            keep = map(iss) do issue
                issue !== missing && floor(issue, Hour) == issue_hour
            end
            return _sort_by_target!(df[keep, :])
        end
    end
    # No usable issue time (legacy schema): fall back to the freshest solar-wind vintage.
    if hasproperty(df, :latest_solar_wind_utc_dt)
        sw = df.latest_solar_wind_utc_dt
        if !isempty(collect(skipmissing(sw)))
            newest = maximum(skipmissing(sw))
            return _sort_by_target!(df[coalesce.(sw .== newest, false), :])
        end
    end
    return df[1:0, :]   # nothing usable; downstream build_* handle the no-cycle case
end


function latest_cycle(df::DataFrame)
    key = _cached_log_key(df)
    key === nothing && return _latest_cycle_uncached(df)
    return lock(_LATEST_CYCLE_LOCK) do
        cached = _LATEST_CYCLE_CACHE[]
        if cached === nothing || cached[1] != key
            cached = (key, _latest_cycle_uncached(df))
            _LATEST_CYCLE_CACHE[] = cached
        end
        return cached[2]
    end
end

# How far back the serving fallback looks for a complete cycle when the newest issue hour is not one.
# Six issue hours is the daemon's own issuance dead-man window: past it the deployment is already in
# a declared outage, and the staleness gate rejects the cycle in any case.
const SERVING_FALLBACK_CYCLES = 6

function _cycle_at_issue_hour(df::DataFrame, hour::DateTime)
    keep = map(df.issue_time_utc_dt) do issue
        issue !== missing && floor(issue, Hour) == hour
    end
    return _sort_by_target!(df[keep, :])
end

"""Cycle the payload is served from: the newest issue hour, or the newest one that is complete.

A cycle can arrive incomplete or internally inconsistent — a partial write, a retry that duplicated a
horizon, an anchor that moved between rows — and serving it would publish a trajectory the engine
never issued as one. Rejecting it wholesale is what blanked every log-backed endpoint while a
complete cycle from the previous issue hour sat unread, so the newest complete cycle is served
instead and the fact that it is not the newest issue hour travels with the payload. The selection is
structural (no wall clock), so it caches with the log identity; the freshness gate is applied to the
chosen cycle by the callers, at request time."""
function _serving_cycle_uncached(df::DataFrame)
    newest = _latest_cycle_uncached(df)
    result = (cycle=newest, superseded=false, newest=newest)
    nrow(newest) == 0 && return result
    if _valid_live_cycle(newest)
        # The writer appends each horizon. A final row with an unreadable
        # issue stamp disappeared from the issue-hour grouping above. Keep
        # displaying the dated cycle, but treat the append as incomplete
        # until a coherent dated cycle reaches the end of the log.
        if hasproperty(df, :issue_time_utc_dt) && ismissing(df.issue_time_utc_dt[end])
            return (cycle=newest, superseded=true, newest=newest)
        end
        return result
    end
    hasproperty(df, :issue_time_utc_dt) || return result
    issues = collect(skipmissing(df.issue_time_utc_dt))
    isempty(issues) && return result
    hours = sort(unique(floor.(issues, Hour)); rev=true)
    last_index = min(length(hours), SERVING_FALLBACK_CYCLES + 1)
    for index in 2:last_index
        candidate = _cycle_at_issue_hour(df, hours[index])
        _valid_live_cycle(candidate) &&
            return (cycle=candidate, superseded=true, newest=newest)
    end
    return result
end

function serving_cycle(df::DataFrame)
    key = _cached_log_key(df)
    key === nothing && return _serving_cycle_uncached(df)
    return lock(_SERVING_CYCLE_LOCK) do
        cached = _SERVING_CYCLE_CACHE[]
        if cached === nothing || cached[1] != key
            cached = (key, _serving_cycle_uncached(df))
            _SERVING_CYCLE_CACHE[] = cached
        end
        return cached[2]
    end
end

"""Cycle a live payload is built from, with its freshness and the superseded-cycle disclosure.

The fallback restores availability; it must never manufacture it. A complete cycle that is itself
outside the freshness window is not something to serve in place of the newest issue hour, so the
newest hour is reported exactly as it would be without the fallback and the endpoints degrade as
before."""
function _payload_cycle(df::DataFrame)
    served = serving_cycle(df)
    stale = _cycle_staleness(served.cycle)
    served.superseded || return (cycle=served.cycle, superseded=false, stale=stale)
    (stale.stale || stale.expired || stale.invalid_future) ||
        return (cycle=served.cycle, superseded=true, stale=stale)
    return (cycle=served.newest, superseded=false, stale=_cycle_staleness(served.newest))
end

# Match the live issuer's six-hour wind ceiling and one-step Dst lag.
# Earlier logs can carry sub-hour anchors within this window.
function _valid_input_times(issue, anchor, vintage)
    return issue isa DateTime && anchor isa DateTime && vintage isa DateTime &&
           issue - Hour(6) <= vintage <= issue && floor(issue, Hour) - Hour(1) <= anchor <= issue
end

# Verified rows: a real forecast (target strictly AFTER both the issue time and the last observed Dst — a
# 0-lead row is not a forecast and is what the locked comparison report excludes), with a FINITE observation
# and a finite Operational point + band. jnum(obs) rejects NaN/Inf observations that would otherwise reach the
# calibration summary and make JSON serialization throw.
function _verified_rows_uncached(df::DataFrame)
    nrow(df) == 0 && return view(df, Int[], :)
    (hasproperty(df, :target_time_utc_dt) &&
     hasproperty(df, :observation_dst_nt)) || return view(df, Int[], :)
    has_issue  = hasproperty(df, :issue_time_utc_dt)
    has_anchor = hasproperty(df, :latest_dst_time_utc_dt)
    (has_issue && has_anchor) || return view(df, Int[], :)
    keep = trues(nrow(df))
    for (i, r) in enumerate(eachrow(df))
        tt = _rowget(r, :target_time_utc_dt)
        issue = _rowget(r, :issue_time_utc_dt)
        anchor = _rowget(r, :latest_dst_time_utc_dt)
        vintage = _rowget(r, :latest_solar_wind_utc_dt)
        valid_lead = tt isa DateTime && _valid_input_times(issue, anchor, vintage) && tt > issue
        pred = jnum(_inertial_sindy_pred(r))
        lo = jnum(_operational_ci05(r))
        hi = jnum(_operational_ci95(r))
        keep[i] = _row_is_current_operational(r) && valid_lead &&
                  jnum(_rowget(r, :observation_dst_nt)) !== nothing &&
                  pred !== nothing && lo !== nothing && hi !== nothing && lo <= pred <= hi &&
                  _consistent_served_values(r, pred, lo, hi)
    end
    return view(df, keep, :)
end


function verified_rows(df::DataFrame)
    key = _cached_log_key(df)
    key === nothing && return _verified_rows_uncached(df)
    return lock(_VERIFIED_ROWS_LOCK) do
        cached = _VERIFIED_ROWS_CACHE[]
        if cached === nothing || cached[1] != key
            cached = (key, _verified_rows_uncached(df))
            _VERIFIED_ROWS_CACHE[] = cached
        end
        return cached[2]
    end
end

# ---- calibration summary (computed from the log, not a static report) ------------------
# Honesty note: the *live* interval method (ACI) and the *verified* track record can differ.
# ACI was deployed after most verified rows were issued, so coverage is reported overall AND
# broken down by interval method, and the live method is reported separately. We never imply
# the historical coverage was achieved by a method that has no verified rows yet.
_src_label(s) = (s === missing || s === nothing || s == "") ? "legacy" : string(s)

function _wide_rmse(observed, predicted)
    n = length(observed)
    n == length(predicted) || throw(DimensionMismatch(
        "observed and predicted RMSE vectors must have equal lengths",
    ))
    n >= 1 || return nothing
    squared_sum = BigFloat(0)
    for index in eachindex(observed, predicted)
        difference = BigFloat(observed[index]) - BigFloat(predicted[index])
        squared_sum += difference^2
    end
    value = sqrt(squared_sum / n)
    value <= BigFloat(floatmax(Float64)) || return nothing
    converted = Float64(value)
    return isfinite(converted) ? converted : nothing
end

function _stable_rmse_or_nothing(observed, predicted)
    n = length(observed)
    n == length(predicted) || throw(DimensionMismatch(
        "observed and predicted RMSE vectors must have equal lengths",
    ))
    n >= 1 || return nothing
    scale = 0.0
    scaled_sum = 1.0
    for index in eachindex(observed, predicted)
        left = Float64(observed[index])
        right = Float64(predicted[index])
        isfinite(left) && isfinite(right) || return nothing
        difference = left - right
        isfinite(difference) || return _wide_rmse(observed, predicted)
        magnitude = abs(difference)
        iszero(magnitude) && continue
        if scale < magnitude
            scaled_sum = 1.0 + scaled_sum * (scale / magnitude)^2
            scale = magnitude
        else
            scaled_sum += (magnitude / scale)^2
        end
    end
    iszero(scale) && return 0.0
    value = scale * sqrt(scaled_sum / n)
    return isfinite(value) ? value : _wide_rmse(observed, predicted)
end

_prefer_metric(primary, fallback) = primary === nothing ? fallback : primary

_calibration_shadow_collecting_status(status::AbstractString) =
    status == "ok" || startswith(status, "warmup:")

function _calibration_shadow_time(row, parsed_name::Symbol, raw_name::Symbol)
    parsed = _rowget(row, parsed_name)
    return parsed isa DateTime ? parsed : parse_dt(_rowget(row, raw_name))
end

function _max_consecutive_days(days::Vector{Date})
    ordered = sort!(unique(days))
    isempty(ordered) && return 0
    best = 1
    current = 1
    for index in 2:length(ordered)
        current = ordered[index] == ordered[index - 1] + Day(1) ? current + 1 : 1
        best = max(best, current)
    end
    return best
end

function _calibration_shadow_summary(v::AbstractDataFrame, cyc::DataFrame; trial=CalibrationShadowTrials.LEGACY_A3)
    current_identity = _common_cycle_field(cyc, :superlearner_cal_shadow_model_version)
    current_digest = _common_cycle_field(cyc, :superlearner_cal_shadow_config_sha256)
    current_manifest = _common_cycle_field(cyc, :superlearner_manifest_sha256)
    status_values = hasproperty(cyc, :superlearner_cal_shadow_status) ?
        String[String(value) for value in cyc.superlearner_cal_shadow_status
               if value isa AbstractString] : String[]
    current_status = isempty(status_values) ? "not_logged" :
                     length(unique(status_values)) == 1 ? first(status_values) :
                     "mixed:" * join(sort(unique(status_values)), ",")
    configured = current_identity == trial.identity && current_digest == trial.config_sha256 &&
                 current_manifest == trial.served_manifest_sha256
    if !trial.legacy
        configured = configured && nrow(cyc)>0 && all(eachrow(cyc)) do row
            issue=_calibration_shadow_time(row,:issue_time_utc_dt,:issue_time_utc)
            issue isa DateTime && issue>=trial.start_utc
        end
    end
    collecting = configured && !isempty(status_values) &&
                 all(_calibration_shadow_collecting_status, status_values)
    current_cycle_ready = configured && !isempty(status_values) && all(==("ok"), status_values)

    required = (:superlearner_cal_shadow_model_version, :superlearner_cal_shadow_config_sha256,
                :superlearner_cal_shadow_status, :superlearner_cal_shadow_ci05_nt,
                :superlearner_cal_shadow_ci95_nt, :observation_dst_nt, :model_step_hours,
                :sub_hourly_model_version, :superlearner_status, :superlearner_manifest_sha256)
    has_issue_time = hasproperty(v, :issue_time_utc_dt) || hasproperty(v, :issue_time_utc)
    has_target_time = hasproperty(v, :target_time_utc_dt) || hasproperty(v, :target_time_utc)
    chosen = Dict{Tuple{DateTime,DateTime,String},Tuple{DateTime,Int}}()
    if has_issue_time && has_target_time && all(hasproperty(v, column) for column in required)
        for row_idx in 1:nrow(v)
            row = v[row_idx, :]
            identity = _rowget(row, :superlearner_cal_shadow_model_version)
            digest = _rowget(row, :superlearner_cal_shadow_config_sha256)
            status = _rowget(row, :superlearner_cal_shadow_status)
            served_model = _rowget(row, :sub_hourly_model_version)
            superlearner_status = _rowget(row, :superlearner_status)
            manifest = _rowget(row, :superlearner_manifest_sha256)
            lo = jnum(_rowget(row, :superlearner_cal_shadow_ci05_nt))
            hi = jnum(_rowget(row, :superlearner_cal_shadow_ci95_nt))
            obs = jnum(_rowget(row, :observation_dst_nt))
            valid = identity isa AbstractString &&
                    identity == trial.identity &&
                    digest isa AbstractString &&
                    digest == trial.config_sha256 &&
                    served_model isa AbstractString &&
                    served_model == CURRENT_OPERATIONAL_SERVED_MODEL_VERSION &&
                    manifest isa AbstractString &&
                    manifest == trial.served_manifest_sha256 &&
                    superlearner_status isa AbstractString && superlearner_status == "ok" &&
                    status isa AbstractString && status == "ok" &&
                    lo !== nothing && hi !== nothing &&
                    obs !== nothing && lo <= hi
            valid || continue
            issue = _calibration_shadow_time(row, :issue_time_utc_dt, :issue_time_utc)
            target = _calibration_shadow_time(row, :target_time_utc_dt, :target_time_utc)
            (issue isa DateTime && target isa DateTime) || continue
            !trial.legacy && issue<trial.start_utc && continue
            key = (floor(issue, Hour), target, trial.identity)
            previous = get(chosen, key, nothing)
            (previous === nothing || issue > previous[1]) && (chosen[key] = (issue, row_idx))
        end
    end
    indices = sort!([record[2] for record in values(chosen)];
                    by=index -> (_calibration_shadow_time(v[index, :], :issue_time_utc_dt,
                                                          :issue_time_utc),
                                 _calibration_shadow_time(v[index, :], :target_time_utc_dt,
                                                          :target_time_utc)))
    n = length(indices)
    observations = n == 0 ? Float64[] : Float64[v[index, :observation_dst_nt] for index in indices]
    covered = n == 0 ? Bool[] : Bool[
        Float64(v[index, :superlearner_cal_shadow_ci05_nt]) <= observations[position] <=
        Float64(v[index, :superlearner_cal_shadow_ci95_nt])
        for (position, index) in enumerate(indices)
    ]
    issues = DateTime[]
    horizons = Int[]
    steps = Int[]
    for index in indices
        issue = _calibration_shadow_time(v[index, :], :issue_time_utc_dt, :issue_time_utc)
        target = _calibration_shadow_time(v[index, :], :target_time_utc_dt, :target_time_utc)
        if issue isa DateTime && target isa DateTime
            push!(issues, issue)
            push!(horizons, round(Int, (target - floor(issue, Hour)) / Hour(1)))
        end
        step = jnum(_rowget(v[index, :], :model_step_hours))
        step === nothing || push!(steps, round(Int, step))
    end
    cycle_horizons = Dict{DateTime,Set{Int}}()
    if length(horizons) == length(issues)
        for (issue, horizon) in zip(issues, horizons)
            push!(get!(cycle_horizons, floor(issue, Hour), Set{Int}()), horizon)
        end
    end
    required_horizons = Set(Int.(LIVE_CYCLE_HORIZONS))
    complete_cycles = sort!([issue_hour for (issue_hour, observed) in cycle_horizons
                             if observed == required_horizons])
    issue_cycles = length(complete_cycles)
    issue_days = unique(Date.(complete_cycles))
    consecutive_days = _max_consecutive_days(issue_days)
    by_step = NamedTuple[]
    if n > 0 && length(steps) == n
        for step in sort(unique(steps))
            step_mask = steps .== step
            push!(by_step, (model_step_hours=step, n=count(step_mask),
                            coverage_90=round(mean(covered[step_mask]); digits=3)))
        end
    end
    step_counts = Dict(row.model_step_hours => row.n for row in by_step)
    supported_step_min_rows = minimum([
        get(step_counts, step, 0) for step in SUPERLEARNER_CALIBRATION_SHADOW_SUPPORTED_STEPS
    ])
    return (
        model_version=(current_identity isa AbstractString ? String(current_identity) : nothing),
        config_sha256=(current_digest isa AbstractString ? String(current_digest) : nothing),
        served_manifest_sha256=(current_manifest isa AbstractString ?
                                String(current_manifest) : nothing),
        current_status, configured, collecting, current_cycle_ready,
        scope="prospective_shadow_only_not_served",
        n_verified=n,
        coverage_90=n == 0 ? nothing : round(mean(covered); digits=3),
        issue_cycles, calendar_days=length(issue_days), consecutive_days,
        first_issue_utc=isempty(issues) ? nothing : jdt(minimum(issues)),
        latest_issue_utc=isempty(issues) ? nothing : jdt(maximum(issues)),
        supported_steps=collect(SUPERLEARNER_CALIBRATION_SHADOW_SUPPORTED_STEPS),
        supported_step_min_rows, by_step,
        deepest_obs_dst_nt=n == 0 ? nothing : round(minimum(observations); digits=1),
        n_storm_rows=count(value -> value <= -50.0, observations),
        marginal_minimums=(consecutive_days=30, issue_cycles=500, rows=2000,
                           rows_per_supported_step=400),
        storm_minimums=(independent_events=5, rows=200, rows_per_reported_step=30),
        marginal_claim_ready=false,
        storm_skill_claim_ready=false,
    )
end

function _compute_calibration_summary(df::DataFrame, cyc::DataFrame)
    # Live interval method = the method of the cycle this build publishes, read the way the forecast
    # payload reads it. Two readings were wrong here. Taking the newest issue hour described a cycle
    # the payloads need not be serving: during the superseded-cycle fallback the newest hour is the
    # incomplete one, so the panel reported "unknown" for a forecast that was on the page. And
    # requiring one common `interval_source` across the horizons is the rule per-row disclosure
    # replaced: a cycle whose super-learner stage acted on some horizons and not others carries two
    # sources by design, and the common-field reading of it is empty — published as the string
    # "nothing", which the page then showed as the live interval method.
    valid_cycle = _valid_live_cycle(cyc)
    # Every method the published cycle's horizons carry, and the one it is reported under (the
    # method the rows carrying its weakest served label were issued with). A cycle whose horizons
    # were served by one stage throughout has exactly one of each and they agree.
    live_sources = valid_cycle ? _cycle_interval_sources(cyc) : String[]
    reported_src = valid_cycle ? _cycle_interval_source(cyc) : nothing
    # Three distinguishable states, because they are three different facts: the method the published
    # cycle is reported under; nothing, when there is a published cycle whose horizons carry more
    # than one method and none of them is the one it is reported under (the set below is what the
    # page then states); and "unknown", when there is no publishable cycle to describe at all.
    live_src = valid_cycle ? (reported_src === nothing ? nothing : String(reported_src)) : "unknown"
    # Rows counted as "matured under the live interval method": the reported method when there is
    # one, otherwise any method the published cycle carries. Naming a single method that the cycle
    # does not have would attribute the count to a method that was never solely served.
    live_src_set = live_src === nothing ? Set(live_sources) : Set([live_src])
    # Verified rows accumulate across served pipelines. Pooling them would present a record earned by
    # the previous served label as the current product's record, so the count is broken out per label
    # and the current label's own count is reported separately.
    live_served = valid_cycle ? something(_cycle_served_model(cyc), "unknown") : "unknown"

    v = verified_rows(df)
    n = nrow(v)
    calibration_shadow = _calibration_shadow_summary(v, cyc)
    n == 0 && return (n_verified=0, coverage_90=nothing, rmse_nt=nothing,
                      operational_n_verified=0, operational_coverage_90=nothing, operational_rmse_nt=nothing,
                      frozen_tail_ablation_rmse_nt=nothing,
                      audit_baseline_rmse_nt=nothing,
                      rmse_sindy_core_nt=nothing, rmse_persistence_nt=nothing,
                      rmse_burton_nt=nothing, rmse_burton_full_nt=nothing,
                      rmse_obrien_nt=nothing,
                      comparison_n_verified=0,
                      operational_matched_rmse_nt=nothing,
                      frozen_tail_ablation_matched_rmse_nt=nothing,
                      sindy_core_matched_rmse_nt=nothing,
                      persistence_matched_rmse_nt=nothing,
                      burton_matched_rmse_nt=nothing,
                      burton_full_matched_rmse_nt=nothing,
                      obrien_matched_rmse_nt=nothing,
                      live_skill_min_verified=LIVE_SKILL_MIN_VERIFIED,
                      live_skill_mature=false,
                      live_skill_rows_remaining=LIVE_SKILL_MIN_VERIFIED,
                      interval_target_coverage=0.90,
                      served_interval_coverage_scope="empirical_only",
                      current_interval_source=live_src,
                      current_interval_sources=live_sources,
                      n_verified_current_source=0,
                      current_served_model=live_served, n_verified_current_served_model=0,
                      by_served_model=[],
                      deepest_obs_dst_nt=nothing, n_storm_verified=0, by_source=[],
                      calibration_shadow)
    obs   = Float64.(v.observation_dst_nt)
    pred  = Float64.(_inertial_sindy_pred.(eachrow(v)))
    ci05  = Float64.(_operational_ci05.(eachrow(v)))
    ci95  = Float64.(_operational_ci95.(eachrow(v)))
    audit_pred = [jnum(_audit_pred(r)) for r in eachrow(v)]
    inside = (obs .>= ci05) .& (obs .<= ci95)
    rmse(p) = _stable_rmse_or_nothing(obs, p)
    product_col_mask = falses(n)
    if all(c -> c in names(v), ("served_pred_dst_nt", "served_pred_dst_ci05_nt", "served_pred_dst_ci95_nt"))
        product_col_mask .= [jnum(v[i, :served_pred_dst_nt]) !== nothing &&
                             jnum(v[i, :served_pred_dst_ci05_nt]) !== nothing &&
                             jnum(v[i, :served_pred_dst_ci95_nt]) !== nothing for i in 1:n]
    end
    product_col_n = count(product_col_mask)
    product_col_cov = nothing
    product_col_rmse = nothing
    rmse_optional(values, mask=trues(n)) = begin
        valid = mask .& .!isnothing.(values)
        any(valid) || return nothing
        value = _stable_rmse_or_nothing(obs[valid], Float64.(values[valid]))
        return value === nothing ? nothing : jnum(round(value; digits=2))
    end
    audit_rmse = rmse_optional(audit_pred)
    if product_col_n > 0
        spred = Float64.(v[product_col_mask, :served_pred_dst_nt])
        slo = Float64.(v[product_col_mask, :served_pred_dst_ci05_nt])
        shi = Float64.(v[product_col_mask, :served_pred_dst_ci95_nt])
        sobs = obs[product_col_mask]
        sinside = (sobs .>= slo) .& (sobs .<= shi)
        product_col_cov = jnum(round(mean(sinside); digits=3))
        product_value = _stable_rmse_or_nothing(sobs, spred)
        product_col_rmse = product_value === nothing ? nothing :
            jnum(round(product_value; digits=2))
        audit_rmse = rmse_optional(audit_pred, product_col_mask)
    end
    product_mask = product_col_n > 0 ? product_col_mask : trues(n)
    product_n = count(product_mask)
    product_cov = product_col_n > 0 ? product_col_cov : jnum(round(mean(inside); digits=3))
    fallback_rmse = rmse(pred)
    product_rmse = product_col_n > 0 ? product_col_rmse :
        fallback_rmse === nothing ? nothing : jnum(round(fallback_rmse; digits=2))
    core = "sindy_core_pred_dst_nt" in names(v) ? jnum.(v.sindy_core_pred_dst_nt) : fill(nothing, n)
    pers = "persistence_dst_nt" in names(v) ? jnum.(v.persistence_dst_nt) : fill(nothing, n)
    burt = "burton_dst_nt" in names(v) ? jnum.(v.burton_dst_nt) : fill(nothing, n)
    burf = "burton_full_dst_nt" in names(v) ? jnum.(v.burton_full_dst_nt) : fill(nothing, n)
    obri = "obrien_dst_nt" in names(v) ? jnum.(v.obrien_dst_nt) : fill(nothing, n)

    # The displayed comparison is a genuinely matched cohort: a target enters only when
    # the served product, frozen-tail ablation, and every declared comparator are finite.
    # This prevents a method with missing hard cases from receiving an incomparable RMSE.
    comparison_mask = copy(product_mask)
    for values in (audit_pred, core, pers, burt, burf, obri)
        comparison_mask .&= .!isnothing.(values)
    end
    comparison_n = count(comparison_mask)
    matched_rmse(values) = rmse_optional(values, comparison_mask)
    operational_values = jnum.(pred)
    live_skill_mature = comparison_n >= LIVE_SKILL_MIN_VERIFIED

    # per-method coverage breakdown
    srcs = "interval_source" in names(v) ? _src_label.(v.interval_source) : fill("unknown", n)
    product_srcs = srcs[product_mask]
    product_inside = inside[product_mask]
    by_source = NamedTuple[]
    for s in sort(unique(product_srcs))
        m = product_srcs .== s
        push!(by_source, (source=s, n=count(m),
                         coverage_90=round(mean(product_inside[m]); digits=3)))
    end
    n_live = count(in(live_src_set), product_srcs)

    served_labels = "sub_hourly_model_version" in names(v) ?
        _src_label.(v.sub_hourly_model_version) : fill("unknown", n)
    product_served = served_labels[product_mask]
    by_served_model = NamedTuple[]
    for label in sort(unique(product_served))
        m = product_served .== label
        push!(by_served_model,
              (served_model_version=label, product=served_product_name(label), n=count(m),
               coverage_90=round(mean(product_inside[m]); digits=3),
               rmse_nt=(value = _stable_rmse_or_nothing(obs[product_mask][m],
                                                       Float64.(pred[product_mask][m]));
                        value === nothing ? nothing : jnum(round(value; digits=2)))))
    end
    n_live_served = count(product_served .== live_served)

    return (n_verified=product_n,
            coverage_90=product_cov,
            rmse_nt=product_rmse,
            operational_n_verified=product_n,
            operational_coverage_90=product_cov,
            operational_rmse_nt=product_rmse,
            frozen_tail_ablation_rmse_nt=audit_rmse,
            # Deprecated compatibility alias. New clients should use the
            # explicit inertial-SINDy frozen-tail-ablation field above.
            audit_baseline_rmse_nt=audit_rmse,
            rmse_sindy_core_nt=rmse_optional(core, product_mask),
            rmse_persistence_nt=rmse_optional(pers, product_mask),
            rmse_burton_nt=rmse_optional(burt, product_mask),
            rmse_burton_full_nt=rmse_optional(burf, product_mask),
            rmse_obrien_nt=rmse_optional(obri, product_mask),
            comparison_n_verified=comparison_n,
            operational_matched_rmse_nt=matched_rmse(operational_values),
            frozen_tail_ablation_matched_rmse_nt=matched_rmse(audit_pred),
            sindy_core_matched_rmse_nt=matched_rmse(core),
            persistence_matched_rmse_nt=matched_rmse(pers),
            burton_matched_rmse_nt=matched_rmse(burt),
            burton_full_matched_rmse_nt=matched_rmse(burf),
            obrien_matched_rmse_nt=matched_rmse(obri),
            live_skill_min_verified=LIVE_SKILL_MIN_VERIFIED,
            live_skill_mature=live_skill_mature,
            live_skill_rows_remaining=max(0, LIVE_SKILL_MIN_VERIFIED - comparison_n),
            interval_target_coverage=0.90,
            served_interval_coverage_scope="empirical_only",
            current_interval_source=live_src,
            # Every method the published cycle's horizons carry. A cycle whose stage changed between
            # horizons has more than one, and the page states the set rather than a single name.
            current_interval_sources=live_sources,
            n_verified_current_source=n_live,
            current_served_model=live_served,
            n_verified_current_served_model=n_live_served,
            by_served_model=by_served_model,
            deepest_obs_dst_nt=jnum(round(minimum(obs[product_mask]); digits=1)),
            # Distinct target hours: each target is verified once per horizon that forecast it.
            n_storm_verified=length(unique(v.target_time_utc_dt[product_mask][obs[product_mask] .<= -50])),
            by_source=by_source,
            calibration_shadow)
end

_compute_calibration_summary(df::DataFrame) =
    _compute_calibration_summary(df, _payload_cycle(df).cycle)

function calibration_summary(df::DataFrame)
    # The published cycle is part of what this summary states, and the fallback that chooses it is
    # applied at request time, so the cached value is keyed on that cycle as well as on the log. The
    # selection itself is structural and memoised, so the identity is stable while the choice is.
    cyc = _payload_cycle(df).cycle
    key = _cached_log_key(df)
    key === nothing && return _compute_calibration_summary(df, cyc)
    return lock(_CALIBRATION_LOCK) do
        cached = _CALIBRATION_CACHE[]
        if cached === nothing || cached[1] != key || cached[3] !== cyc
            cached = (key, _compute_calibration_summary(df, cyc), cyc)
            _CALIBRATION_CACHE[] = cached
        end
        return cached[2]
    end
end

# ---- payload builders ------------------------------------------------------------------
# Recent observed Dst straight from the log's latest_dst columns (every row records the freshest Kyoto Dst at
# its issue). This runs to the forecast anchor with no extra network dependency, so the observed line is
# continuous up to where the forecast begins (the verified-row track lags by the verification delay). Later
# rows overwrite earlier ones at the same timestamp, so revised Dst values win.
function _recent_observed(df::DataFrame; hours::Real=48)
    nrow(df) == 0 && return NamedTuple[]
    (hasproperty(df, :latest_dst_time_utc_dt) && hasproperty(df, :latest_dst_nt)) || return NamedTuple[]
    cutoff = now(UTC) - Hour(round(Int, hours))
    seen = Dict{DateTime,Float64}()
    for r in eachrow(df)
        t = r.latest_dst_time_utc_dt; v = jnum(r.latest_dst_nt)
        (t === missing || v === nothing || t < cutoff) && continue
        seen[t] = v
    end
    out = [(target_utc=jdt(t), observed_dst_nt=v) for (t, v) in seen]
    sort!(out, by=x -> x.target_utc)
    return out
end

# Staleness of a served cycle: age since the newest issue time, and whether every target hour is
# already in the past. A daemon crash or feed retirement freezes the log, so a cycle issued
# hours-to-days ago must not be served as the current operational status without a machine-readable
# flag. Threshold is tied to the hourly issue cadence.
const STALE_CYCLE_HOURS = 3.0   # hourly issue cadence; flag stale after ~3 missed issue cycles
const FUTURE_CYCLE_TOL_HOURS = 5 / 60  # tolerate only the documented intra-cycle clock spread

function _cycle_staleness(cyc::DataFrame)
    issue_max = (hasproperty(cyc, :issue_time_utc_dt) && !isempty(collect(skipmissing(cyc.issue_time_utc_dt)))) ?
                maximum(skipmissing(cyc.issue_time_utc_dt)) : missing
    age_hours = issue_max === missing ? nothing : (now(UTC) - issue_max) / Millisecond(3_600_000)
    invalid_future = age_hours !== nothing && age_hours < -FUTURE_CYCLE_TOL_HOURS
    stale = age_hours !== nothing && (age_hours > STALE_CYCLE_HOURS || invalid_future)
    tmax = (hasproperty(cyc, :target_time_utc_dt) && !isempty(collect(skipmissing(cyc.target_time_utc_dt)))) ?
           maximum(skipmissing(cyc.target_time_utc_dt)) : missing
    expired = tmax !== missing && tmax < now(UTC)
    return (age_hours=age_hours, stale=stale, expired=expired,
            invalid_future=invalid_future, issue_max=issue_max)
end

# A batch issues these four requested horizons sequentially. The log stores wall-clock lead in
# `horizon_hours`, so completeness is identified from the hourly target schedule instead.
const LIVE_CYCLE_HORIZONS = (1, 2, 3, 6)

function _common_cycle_field(cyc::DataFrame, name::Symbol)
    hasproperty(cyc, name) || return nothing
    values = [_rowget(r, name) for r in eachrow(cyc)]
    isempty(values) && return nothing
    any(x -> x === missing || x === nothing, values) && return nothing
    value = first(values)
    return all(x -> isequal(x, value), values) ? value : nothing
end

# The interval the super-learner stage serves under, and the per-row status that says the stage
# produced this row's center. The engine writes exactly this pair, and the two must agree row by row:
# the depth-stratified conformal band is calibrated on the super-learner center, so a row carrying that
# source while its own status records a fallback would publish an interval nothing calibrated for the
# center it is drawn around.
const SUPERLEARNER_INTERVAL_SOURCE = "superlearner_conformal_depth"
# The live issuer chooses one of these static bands before any ACI or
# super-learner override. A free-form source cannot establish calibration.
const _STATIC_INTERVAL_SOURCES = ("conformal", "interval_scale")
const SUPERLEARNER_STATUS_OK = "ok"

_row_superlearner_acted(row) = (v = _rowget(row, :superlearner_status);
                        v isa AbstractString && String(v) == SUPERLEARNER_STATUS_OK)

"""Per-row coherence of a cycle's interval disclosure with the stage that served each row.

super-learner made `interval_source` a per-row field: a horizon whose super-learner stage acted carries the
study's depth-stratified conformal band, while a horizon whose stage could not act carries the band
the batch's own interval policy issued. Requiring one source across the four horizons therefore
rejects precisely the cycles that per-row disclosure exists to describe — a stage that healed or
failed between the horizons of one batch — and blanks the product over a degradation the log is
being honest about, exactly as accepting only one served label would.

Coherence is checked instead: a row records the super-learner source when, and only when, its own status
records that the super-learner stage produced its center, and every remaining row carries the one source the
batch issued them under. A cycle written before the per-row status existed carries no `superlearner_status`
column at all, and there the only statement the log can make is the batch one, so those cycles keep
the original common-source rule for sources that predate this stage."""
function _coherent_interval_sources(cyc::DataFrame)
    hasproperty(cyc, :interval_source) || return false
    sources = String[]
    for r in eachrow(cyc)
        value = _rowget(r, :interval_source)
        value isa AbstractString || return false
        value in (_STATIC_INTERVAL_SOURCES..., "aci", SUPERLEARNER_INTERVAL_SOURCE) || return false
        push!(sources, String(value))
    end
    isempty(sources) && return false
    if !hasproperty(cyc, :superlearner_status)
        return first(sources) != SUPERLEARNER_INTERVAL_SOURCE && all(isequal(first(sources)), sources)
    end
    batch = String[]
    for (index, r) in enumerate(eachrow(cyc))
        if _row_superlearner_acted(r)
            sources[index] == SUPERLEARNER_INTERVAL_SOURCE || return false
        else
            sources[index] == SUPERLEARNER_INTERVAL_SOURCE && return false
            push!(batch, sources[index])
        end
    end
    return isempty(batch) || all(isequal(first(batch)), batch)
end

"""Interval source the cycle is reported under, and every source its horizons carry.

A cycle served by one stage throughout has a single source and reports it. A cycle whose stage
changed between horizons is published under its weakest served label, so the reported source is read
from the rows carrying that label — the interval the reported product was actually issued with —
while the per-horizon sources travel with the horizons themselves."""
function _cycle_interval_source(cyc::DataFrame)
    common = _common_cycle_field(cyc, :interval_source)
    common === nothing || return String(common)
    label = _cycle_served_model(cyc)
    label === nothing && return nothing
    mask = [isequal(_rowget(r, :sub_hourly_model_version), label) for r in eachrow(cyc)]
    any(mask) || return nothing
    value = _common_cycle_field(cyc[mask, :], :interval_source)
    return value === nothing ? nothing : String(value)
end

_cycle_interval_sources(cyc::DataFrame) =
    sort(unique(String[String(v) for v in (_rowget(r, :interval_source) for r in eachrow(cyc))
                       if v isa AbstractString]))

"""Weakest served-pipeline label of a cycle, or `nothing` when a row carries an unknown label.

The stack stage is loaded per issuance and can heal or fail between the horizons of one cycle, so the
four rows may legitimately carry different accepted labels. Refusing such a cycle would blank the
dashboard and suppress its alerts over a disclosed per-row degradation, so a cycle is accepted when
every row carries an accepted label and the cycle is then reported under the weakest one: the label
that describes the least-capable stage any of its horizons was served by."""
function _cycle_served_model(cyc::DataFrame)
    hasproperty(cyc, :sub_hourly_model_version) || return nothing
    labels = [_rowget(r, :sub_hourly_model_version) for r in eachrow(cyc)]
    isempty(labels) && return nothing
    all(_is_accepted_served_model, labels) || return nothing
    for candidate in reverse(ACCEPTED_OPERATIONAL_SERVED_MODEL_VERSIONS)
        any(l -> isequal(l, candidate), labels) && return String(candidate)
    end
    return nothing
end

"""Driver-assumption token of the stage the cycle is reported under.

A cycle whose stack stage healed or failed between horizons carries more than one token, so the
common-field reading is empty and the payload would say the assumption was never recorded. The cycle
is published under its weakest served label, so the assumption is read from the rows carrying that
label: the sentence then describes the stage the reported product was actually served by."""
function _cycle_driver_assumption(cyc::DataFrame)
    hasproperty(cyc, :driver_assumption) || return nothing
    common = _common_cycle_field(cyc, :driver_assumption)
    common === nothing || return common
    label = _cycle_served_model(cyc)
    label === nothing && return nothing
    mask = [isequal(_rowget(r, :sub_hourly_model_version), label) for r in eachrow(cyc)]
    any(mask) || return nothing
    return _common_cycle_field(cyc[mask, :], :driver_assumption)
end

"""Validate one current forecast cycle as a complete, ordered, positive-lead trajectory."""
function _valid_live_cycle(cyc::DataFrame)
    nrow(cyc) == length(LIVE_CYCLE_HORIZONS) || return false
    model = _common_cycle_field(cyc, :model_version)
    served_model = _cycle_served_model(cyc)
    anchor = _common_cycle_field(cyc, :latest_dst_time_utc_dt)
    anchor_dst = jnum(_common_cycle_field(cyc, :latest_dst_nt))
    vintage = _common_cycle_field(cyc, :latest_solar_wind_utc_dt)
    model == CURRENT_OPERATIONAL_MODEL_VERSION || return false
    served_model === nothing && return false
    _coherent_interval_sources(cyc) || return false
    anchor isa DateTime && anchor_dst !== nothing && vintage isa DateTime || return false

    issues = DateTime[]
    targets = DateTime[]
    for r in eachrow(cyc)
        issue = _rowget(r, :issue_time_utc_dt)
        target = _rowget(r, :target_time_utc_dt)
        horizon = jnum(_rowget(r, :horizon_hours))
        pred = jnum(_inertial_sindy_pred(r))
        lo = jnum(_operational_ci05(r))
        hi = jnum(_operational_ci95(r))
        issue isa DateTime && target isa DateTime || return false
        _valid_input_times(issue, anchor, vintage) || return false
        target > issue || return false
        target > anchor || return false
        horizon !== nothing && horizon > 0 || return false
        lead_hours = (target - issue) / Millisecond(3_600_000)
        abs(horizon - lead_hours) <= 0.05 || return false
        pred !== nothing && lo !== nothing && hi !== nothing || return false
        lo <= pred <= hi || return false
        _consistent_served_values(r, pred, lo, hi) || return false
        push!(issues, issue)
        push!(targets, target)
    end
    issue_hour = floor(first(issues), Hour)
    all(issue -> floor(issue, Hour) == issue_hour, issues) || return false
    maximum(issues) - minimum(issues) <= _CYCLE_TOL || return false
    expected_targets = [issue_hour + Hour(h) for h in LIVE_CYCLE_HORIZONS]
    return targets == expected_targets
end

"""Forecast trajectory of the most recent cycle: anchor + per-horizon point and 90% band."""
function build_forecast(df::DataFrame, log_path::AbstractString="")
    served = _payload_cycle(df)
    cyc = served.cycle
    nrow(cyc) == 0 && return (available=false, issue_time_utc=nothing, horizons=[])
    stale = served.stale
    if stale.invalid_future || stale.expired || stale.stale
        reason = stale.invalid_future ? "future issue time" :
                 stale.expired ? "expired targets" : "stale issue time"
        return (available=false, issue_time_utc=jdt(stale.issue_max), horizons=[],
                stale=true, expired=stale.expired,
                invalid_future=stale.invalid_future,
                age_hours=(stale.age_hours === nothing ? nothing : round(stale.age_hours; digits=2)),
                message="Latest forecast cycle is unavailable: $reason.")
    end
    _valid_live_cycle(cyc) ||
        return (available=false, issue_time_utc=jdt(stale.issue_max), horizons=[],
                stale=false, expired=false, invalid_future=false,
                message="Latest forecast cycle has incomplete or inconsistent rows.")
    horizons = NamedTuple[]
    for r in eachrow(cyc)
        target = _rowget(r, :target_time_utc_dt)
        pred = jnum(_inertial_sindy_pred(r))
        lo = jnum(_operational_ci05(r))
        hi = jnum(_operational_ci95(r))
        push!(horizons, (target_utc=jdt(target),
                         horizon_hours=jnum(_rowget(r, :horizon_hours)),
                         pred_dst_nt=pred,
                         ci05_dst_nt=lo,
                         ci95_dst_nt=hi,
                         # Which interval this horizon's band came from. The super-learner stage acts
                         # per horizon, so a cycle can carry the study's depth-stratified conformal
                         # band on the horizons it served and the batch's own policy on the rest;
                         # the band a reader sees is only described by the row that produced it.
                         interval_source=(v = _rowget(r, :interval_source);
                                          v isa AbstractString ? String(v) : nothing),
                         # Alerting depth of this horizon and the inertial-SINDy center it is taken against, so
                         # an operator can see why a warning is deeper than the served center.
                         severity_dst_nt=jnum(_severity_pred(r)),
                         severity_ci05_dst_nt=jnum(_severity_ci05(r)),
                         # Which stage's own band edge the watch is assessed on: the served product,
                         # one of the two predecessors, or the legacy center-shift rule for a row
                         # written before the predecessor edges were logged.
                         severity_ci05_source=_severity_ci05_source(r),
                         inertial_sindy_served_pred_dst_nt=jnum(_rowget(r, :inertial_sindy_served_pred_dst_nt)),
                         static_stack_pred_dst_nt=jnum(_rowget(r, :static_stack_pred_dst_nt)),
                         inertial_sindy_served_ci05_dst_nt=jnum(_rowget(r, :inertial_sindy_served_ci05_dst_nt)),
                         static_stack_ci05_dst_nt=jnum(_rowget(r, :static_stack_ci05_dst_nt)),
                         served_model_version=(v = _rowget(r, :sub_hourly_model_version);
                                               v isa AbstractString ? String(v) : nothing),
                         static_stack_status=(v = _rowget(r, :static_stack_status);
                                      v isa AbstractString ? String(v) : nothing),
                         # Per-row served-stage disclosure of the super-learner: `ok` when this
                         # horizon's center is the super-learner center, otherwise the reason it fell back.
                         superlearner_status=(v = _rowget(r, :superlearner_status);
                                     v isa AbstractString ? String(v) : nothing),
                         superlearner_pred_dst_nt=jnum(_rowget(r, :superlearner_pred_dst_nt)),
                         superlearner_guard_applied=(v = _rowget(r, :superlearner_guard_applied);
                                            v isa Bool ? v : nothing),
                         # The physical +50/-2000 nT projection of the served center. Separate from the
                         # guard, and the reason the served center can differ from the combination's
                         # own output on a row where no guard acted.
                         superlearner_projection_applied=(v = _rowget(r, :superlearner_projection_applied);
                                                 v isa Bool ? v : nothing),
                         superlearner_regime_cell=(v = _rowget(r, :superlearner_regime_cell);
                                          v isa AbstractString ? String(v) : nothing),
                         # Prospective interval shadow: disclosed beside the served band, but never
                         # substituted into `pred_dst_nt`, `ci05_dst_nt`, `ci95_dst_nt` or alerting.
                         superlearner_cal_shadow_model_version=(v = _rowget(r, :superlearner_cal_shadow_model_version);
                                                       v isa AbstractString ? String(v) : nothing),
                         superlearner_cal_shadow_status=(v = _rowget(r, :superlearner_cal_shadow_status);
                                                v isa AbstractString ? String(v) : nothing),
                         superlearner_cal_shadow_ci05_nt=jnum(_rowget(r, :superlearner_cal_shadow_ci05_nt)),
                         superlearner_cal_shadow_ci95_nt=jnum(_rowget(r, :superlearner_cal_shadow_ci95_nt)),
                         superlearner_cal_shadow_history_n=jnum(_rowget(r, :superlearner_cal_shadow_history_n)),
                         superlearner_cal_shadow_location_shift_nt=
                             jnum(_rowget(r, :superlearner_cal_shadow_location_shift_nt)),
                         frozen_tail_ablation_dst_nt=jnum(_audit_pred(r)),
                         audit_baseline_dst_nt=jnum(_audit_pred(r))))
    end
    issue = stale.issue_max
    return (available=true,
            issue_time_utc=jdt(issue),
            latest_solar_wind_utc=jdt(_common_cycle_field(cyc, :latest_solar_wind_utc_dt)),
            anchor_dst_nt=jnum(_common_cycle_field(cyc, :latest_dst_nt)),
            anchor_dst_time_utc=jdt(_common_cycle_field(cyc, :latest_dst_time_utc_dt)),
            interval_source=_cycle_interval_source(cyc),
            interval_sources=_cycle_interval_sources(cyc),
            # True when the newest issue hour was not a complete cycle and this payload is the
            # newest one that was. Availability is restored; the incompleteness is not masked, and
            # the health endpoint continues to report the newest issue hour as incomplete.
            superseded_cycle_incomplete=served.superseded,
            model_version=string(_common_cycle_field(cyc, :model_version)),
            served_model_version=string(_cycle_served_model(cyc)),
            served_product=served_product_name(_cycle_served_model(cyc)),
            stale=stale.stale, expired=stale.expired, invalid_future=stale.invalid_future,
            age_hours=(stale.age_hours === nothing ? nothing : round(stale.age_hours; digits=2)),
            recent_observed=_recent_observed(df),
            horizons=horizons)
end

"""Storm-time replay summary: serves the offline replay report and its scored-row provenance.
Defensive (never throws): missing/unreadable artifacts return available=false."""
function build_storm_replay(log_path::AbstractString; evidence_dir=nothing)
    dir = evidence_dir === nothing ? dirname(log_path) : String(evidence_dir)
    report = joinpath(dir, "storm_replay_report.md")
    scored = joinpath(dir, "storm_replay_scored.csv")
    isfile(report) || return (available=false,
                              reason="no storm-replay report; run validation/operational/storm_replay.jl")
    md = try
        read(report, String)
    catch e
        e isa InterruptException && rethrow()
        return (available=false, reason="report unreadable")
    end
    age = round((time() - mtime(report)) / 60; digits=1)
    n = 0; storms = String[]
    if isfile(scored)
        try
            df = read_table(scored)
            n = nrow(df)
            "storm" in names(df) && (storms = unique(string.(skipmissing(df.storm))))
        catch e
            e isa InterruptException && rethrow()
        end
    end
    return (available=true, report_age_min=age, n_scored=n, storms=storms, report_markdown=md)
end

# Number of trailing issue cycles the served/shadow stage health is summarized over. One cycle per
# hour, so this is a day of issuance: long enough that a single transient load failure is visible as a
# rate rather than as a verdict, short enough that a healed deployment clears it within a day.
const SERVED_HEALTH_CYCLES = 24

"""Trailing served- and shadow-stage health of the log, grouped by issue hour.

The served stack and the shadow deployment are both loaded per issuance and both fail closed, so a
degradation shows up as rows that carry the fallback label or an unavailable shadow status rather than
as a missing log. Summarizing them here is what lets the health endpoint state which product is
actually being served instead of only whether a file is fresh."""
function build_served_health(df::DataFrame, cycles::Integer=SERVED_HEALTH_CYCLES)
    empty_result = (cycles_considered=0, pre_stage_cycles_excluded=0, served_model_version=nothing,
                    served_product=nothing, served_fallback_cycles=0, served_fallback_rate=nothing,
                    served_fallback_window_cycles=Int(cycles),
                    window_start_utc=nothing, window_end_utc=nothing, window_span_hours=nothing,
                    served_fallback_cycles_24h=0, served_fallback_window_24h_cycles=0,
                    served_fallback_rate_24h=nothing,
                    newest_cycle_is_fallback=nothing, served_stack_cycles=0,
                    served_inertial_sindy_cycles=0)
    nrow(df) == 0 && return empty_result
    hasproperty(df, :issue_time_utc_dt) || return empty_result
    hours = [issue === missing ? missing : floor(issue, Hour) for issue in df.issue_time_utc_dt]
    keys_present = sort(unique(collect(skipmissing(hours))))
    isempty(keys_present) && return empty_result
    window = keys_present[max(1, length(keys_present) - Int(cycles) + 1):end]
    # The window is the last `cycles` issue hours PRESENT IN THE LOG, which is a day of issuance only
    # while issuance is unbroken. After an outage those hours can span days, and the rate would be
    # described as a trailing day while summarizing cycles far older than that. The window's own
    # bounds and span are published so the rate cannot be read as something it is not, and a
    # wall-clock-bounded rate over the last 24 h of issuance is reported beside it.
    window_start = first(window)
    window_end = last(window)
    window_span = round((window_end - window_start) / Millisecond(3_600_000); digits=1)
    day_cutoff = window_end - Hour(24)
    fallback_24h = 0
    staged_24h = 0
    fallback = 0
    staged = 0
    pre_stage = 0
    stack_served = 0
    inertial_sindy_served = 0
    newest_fallback = nothing
    for (index, hour) in enumerate(window)
        rows = df[coalesce.(hours .== hour, false), :]
        labels = [_rowget(r, :sub_hourly_model_version) for r in eachrow(rows)]
        # Every predicate here is written with `isequal`/`isa` rather than `==`, because a log that
        # was extended with the shadow columns while it was already being appended to carries
        # `missing` in those columns for its earlier rows. `==` against `missing` is three-valued, so
        # `any` would return `missing` and the health summary would throw instead of reporting the
        # trailing window that spans the schema change.
        #
        # Only cycles issued by the current served stage (they carry `superlearner_status`) enter the
        # fallback rate; rows written before the stage existed are disclosed as excluded rather
        # than counted as fallbacks, mirroring the readiness audit's transition rule.
        cycle_staged = any(r -> _rowget(r, :superlearner_status) isa AbstractString, eachrow(rows))
        if cycle_staged
            staged += 1
            is_fallback = any(label -> !isequal(label, CURRENT_OPERATIONAL_SERVED_MODEL_VERSION), labels)
            is_fallback && (fallback += 1)
            if hour >= day_cutoff
                staged_24h += 1
                is_fallback && (fallback_24h += 1)
            end
            any(label -> isequal(label, STACK_OPERATIONAL_SERVED_MODEL_VERSION), labels) &&
                (stack_served += 1)
            any(label -> isequal(label, PREVIOUS_OPERATIONAL_SERVED_MODEL_VERSION), labels) &&
                (inertial_sindy_served += 1)
            index == length(window) && (newest_fallback = is_fallback)
        else
            pre_stage += 1
        end
    end
    newest = df[coalesce.(hours .== last(keys_present), false), :]
    served_label = _cycle_served_model(newest)
    return (cycles_considered=staged,
            pre_stage_cycles_excluded=pre_stage,
            served_model_version=served_label,
            served_product=served_label === nothing ? nothing : served_product_name(served_label),
            served_fallback_cycles=fallback,
            served_fallback_rate=staged == 0 ? nothing : round(fallback / staged; digits=4),
            # What the rate above is measured over: the requested cycle count, the issue hours it
            # actually spans, and the same rate restricted to the trailing 24 h of issuance.
            served_fallback_window_cycles=Int(cycles),
            window_start_utc=jdt(window_start),
            window_end_utc=jdt(window_end),
            window_span_hours=window_span,
            served_fallback_cycles_24h=fallback_24h,
            served_fallback_window_24h_cycles=staged_24h,
            served_fallback_rate_24h=staged_24h == 0 ? nothing :
                round(fallback_24h / staged_24h; digits=4),
            newest_cycle_is_fallback=newest_fallback,
            served_stack_cycles=stack_served,
            served_inertial_sindy_cycles=inertial_sindy_served)
end

"""Threat status: current observation and most negative edge among the latest 90% intervals."""
function build_status(df::DataFrame)
    served = _payload_cycle(df)
    cyc = served.cycle
    cal = calibration_summary(df)
    if nrow(cyc) == 0
        return (generated_utc=jdt(now(UTC)), available=false,
                message="No forecast rows in log yet.", calibration=cal)
    end
    stale = served.stale
    if stale.invalid_future
        return (generated_utc=jdt(now(UTC)), available=false, stale=true, expired=false,
                invalid_future=true,
                age_hours=(stale.age_hours === nothing ? nothing : round(stale.age_hours; digits=2)),
                forecast_issue_utc=jdt(stale.issue_max),
                message="Latest forecast cycle has an issue time too far in the future.",
                calibration=cal)
    end
    if stale.expired
        # Every target hour is in the past: the daemon has stopped issuing (crash or feed
        # retirement). Serve available=false with an explicit stale/expired flag so build_alerts
        # suppresses forecast/watch alerts and the dashboard does not present an expired forecast
        # as the current threat.
        return (generated_utc=jdt(now(UTC)), available=false, stale=true, expired=true,
                age_hours=(stale.age_hours === nothing ? nothing : round(stale.age_hours; digits=2)),
                forecast_issue_utc=jdt(stale.issue_max),
                message="Latest forecast cycle expired; all target hours are in the past.",
                calibration=cal)
    end
    if stale.stale
        return (generated_utc=jdt(now(UTC)), available=false, stale=true,
                expired=false, invalid_future=false,
                age_hours=(stale.age_hours === nothing ? nothing : round(stale.age_hours; digits=2)),
                forecast_issue_utc=jdt(stale.issue_max),
                message="Latest forecast cycle is stale.", calibration=cal)
    end
    if !_valid_live_cycle(cyc)
        return (generated_utc=jdt(now(UTC)), available=false, stale=stale.stale,
                expired=false, invalid_future=false,
                age_hours=(stale.age_hours === nothing ? nothing : round(stale.age_hours; digits=2)),
                forecast_issue_utc=jdt(stale.issue_max),
                message="Latest forecast cycle has incomplete or invalid point/interval rows.",
                calibration=cal)
    end
    # After missed cycles the newest one can contain target hours that are already over. Only the
    # hour in progress and later hours say something about the current threat.
    now_utc = now(UTC)
    ahead = cyc[cyc.target_time_utc_dt .+ Hour(1) .> now_utc, :]
    preds = [Float64(_severity_pred(r)) for r in eachrow(ahead)]
    # Watch edge on the depth-safe edge, not on the served band as issued: a candidate can report a
    # shallower center and a narrower band than the stages it replaced, and a watch assessed on that
    # band could drop a tier the previous product raised on the same physics. `_severity_ci05` takes
    # the deepest of the served edge and each predecessor's own logged edge.
    edges = [_severity_ci05_with_source(r) for r in eachrow(ahead)]
    lbs = [Float64(first(e)) for e in edges]
    point_min = minimum(preds)
    interval_lower_edge_min = minimum(lbs)
    interval_lower_edge_source = last(edges[argmin(lbs)])
    lvl_pt, lbl_pt = dst_threat_level(point_min)
    lvl_wc, lbl_wc = dst_threat_level(interval_lower_edge_min)
    # Reported threat level is the point-forecast level; a "watch" flag fires when the
    # conservative alerting edge reaches a stronger storm tier than the point forecast. This
    # does not turn any constituent marginal interval into a one-sided bound.
    watch = lvl_wc > lvl_pt
    horizon_max = (maximum(ahead.target_time_utc_dt) - now_utc) / Millisecond(3_600_000)
    return (generated_utc=jdt(now(UTC)),
            available=true,
            stale=stale.stale, expired=false,
            # The newest issue hour was not a complete cycle; this is the newest one that was, and
            # its true age is reported below. `/api/health` still calls the newest hour incomplete.
            superseded_cycle_incomplete=served.superseded,
            age_hours=(stale.age_hours === nothing ? nothing : round(stale.age_hours; digits=2)),
            latest_observation=(dst_nt=jnum(_common_cycle_field(cyc, :latest_dst_nt)),
                                time_utc=jdt(_common_cycle_field(cyc, :latest_dst_time_utc_dt))),
            latest_solar_wind_utc=jdt(_common_cycle_field(cyc, :latest_solar_wind_utc_dt)),
            forecast_issue_utc=jdt(stale.issue_max),
            threat=(level=lvl_pt, label=lbl_pt, watch=watch,
                    watch_level=lvl_wc, watch_label=lbl_wc,
                    point_min_dst_nt=point_min,
                    interval_lower_edge_min_dst_nt=interval_lower_edge_min,
                    # The stage whose own band edge the published watch edge came from.
                    interval_lower_edge_source=interval_lower_edge_source,
                    # Deprecated value-equivalent aliases for already-loaded dashboards and API
                    # clients. New code and all visible labels use interval_lower_edge_min_dst_nt.
                    lower_bound_min_dst_nt=interval_lower_edge_min,
                    worst_credible_dst_nt=interval_lower_edge_min,
                    basis="Dst storm-intensity scale (-30/-50/-100/-200 nT)"),
            lead_time=(forecast_horizon_hours=horizon_max,
                       driver_assumption=driver_assumption_text(
                           _cycle_driver_assumption(cyc)),
                       physical_upstream_lead_min=[30, 60],
                       note="Genuine upstream lead for new severity is the L1 advection time (~30-60 min). " *
                            "Multi-day lead requires CME eruption/propagation models, not yet in this system."),
            calibration=cal,
            model_version=string(_common_cycle_field(cyc, :model_version)),
            served_model_version=string(_cycle_served_model(cyc)),
            served_product=served_product_name(_cycle_served_model(cyc)),
            served_model_versions=sort(unique(String[
                String(v) for v in (_rowget(r, :sub_hourly_model_version) for r in eachrow(cyc))
                if v isa AbstractString
            ])))
end

function _build_history_uncached(df::DataFrame, hours::Real, reference_time::DateTime)
    v = verified_rows(df)
    nrow(v) == 0 && return (rows=[], coverage_90=nothing, rmse_nt=nothing, hours=hours)
    cutoff = reference_time - Hour(round(Int, hours))
    rows = NamedTuple[]
    for r in eachrow(v)
        t = _rowget(r, :target_time_utc_dt)
        (t === missing || t < cutoff) && continue
        obs = jnum(_rowget(r, :observation_dst_nt)); p = jnum(_inertial_sindy_pred(r))
        lo = jnum(_operational_ci05(r)); hi = jnum(_operational_ci95(r))
        inside = (obs !== nothing && lo !== nothing && hi !== nothing) ? (obs >= lo && obs <= hi) : nothing
        push!(rows, (target_utc=jdt(t), horizon_hours=jnum(_rowget(r, :horizon_hours)),
                     observed_dst_nt=obs, pred_dst_nt=p, ci05_dst_nt=lo, ci95_dst_nt=hi,
                     frozen_tail_ablation_dst_nt=jnum(_audit_pred(r)),
                     audit_baseline_dst_nt=jnum(_audit_pred(r)),
                     inside_90ci=inside))
    end
    sort!(rows, by=x -> something(x.target_utc, ""))
    # Stats must match the WINDOW the rows show, not the whole log. Compute coverage/RMSE over
    # the windowed rows; also expose the (more robust) all-log figures under explicit names.
    flags = [r.inside_90ci for r in rows if r.inside_90ci !== nothing]
    paired = [(r.observed_dst_nt, r.pred_dst_nt) for r in rows
              if r.observed_dst_nt !== nothing && r.pred_dst_nt !== nothing]
    win_cov = isempty(flags) ? nothing : round(count(flags) / length(flags); digits=3)
    window_value = isempty(paired) ? nothing : _stable_rmse_or_nothing(
        first.(paired), last.(paired),
    )
    win_rmse = window_value === nothing ? nothing : round(window_value; digits=2)
    cal = calibration_summary(df)
    return (rows=rows, hours=hours, n=length(rows),
            coverage_90=win_cov, rmse_nt=win_rmse,
            coverage_90_all=_prefer_metric(cal.operational_coverage_90, cal.coverage_90),
            rmse_nt_all=_prefer_metric(cal.operational_rmse_nt, cal.rmse_nt))
end


"""Recent verified track record (observed vs predicted with band) for the last `hours`."""
function build_history(df::DataFrame, hours::Real=72)
    reference_time = now(UTC)
    log_key = _cached_log_key(df)
    log_key === nothing && return _build_history_uncached(df, hours, reference_time)
    key = (log_key, Float64(hours), floor(reference_time, Hour))
    return lock(_HISTORY_LOCK) do
        cached = _HISTORY_CACHE[]
        if cached === nothing || cached[1] != key
            cached = (key, _build_history_uncached(df, hours, reference_time))
            _HISTORY_CACHE[] = cached
        end
        return cached[2]
    end
end

# Whole-nanotesla text of an alerting depth. `round(x; digits=0)` keeps the value a Float64, so the
# webhook and the API read "-120.0 nT" for a depth the dashboard shows as "-120": the same number
# written two ways across the surfaces an operator reads together. Ties round away from zero, which
# is what the dashboard's own fixed-decimal formatting does.
#
# Total by construction. This runs inside the alert builder, so a value it cannot render must
# degrade to the value written out, never to an exception: a corrupt depth in the log would
# otherwise take `/api/alerts` and the webhook down instead of showing an obviously wrong number.
# `round(Int, ...)` throws on a finite magnitude no Int64 can hold, so the machine range is checked
# before the conversion rather than after it.
function _alert_depth_nt(x::Real)
    isfinite(x) || return string(x)
    rounded = round(float(x), RoundNearestTiesAway)
    # Exact mixed-type comparison: a Float64 outside the Int64 range fails it, and one inside is
    # integral and converts exactly.
    (typemin(Int) <= rounded <= typemax(Int)) || return string(x)
    return string(Int(rounded))
end

"Highest storm class that the forecast expects or watches; 0 without a valid forecast."
expected_class(st) = getproperty(st, :available) == true && get(st, :stale, false) != true ? max(st.threat.level, st.threat.watch ? st.threat.watch_level : 0) : 0

"""Active alert summary derived from the current threat status and the notice of the outlook for the next days."""
function build_alerts(df::DataFrame, st=build_status(df), notice=nothing)
    alerts = NamedTuple[]
    notice !== nothing && notice.class > expected_class(st) &&
        push!(alerts, (severity=notice.label, level=notice.class, kind="outlook", message="There is " * notice.reason * "."))
    getproperty(st, :available) == false && return (active=!isempty(alerts), alerts=alerts, generated_utc=st.generated_utc)
    th = st.threat
    if th.level >= 1
        pushfirst!(alerts, (severity=th.label, level=th.level, kind="forecast",
                       message=haskey(th, :reason) ? uppercasefirst(th.reason) * "." :
                               "Forecast Dst reaches $(_alert_depth_nt(th.point_min_dst_nt)) nT " *
                               "($(th.label)) within the next $(round(something(st.lead_time.forecast_horizon_hours, 0.0); digits=1)) h."))
    end
    if th.watch && th.watch_level > th.level
        push!(alerts, (severity=th.watch_label, level=th.watch_level, kind="watch",
                       message=haskey(th, :watch_reason) ? "There is " * th.watch_reason * "." :
                               "The conservative 90% alerting edge reaches " *
                               "$(_alert_depth_nt(th.interval_lower_edge_min_dst_nt)) nT " *
                               "($(th.watch_label) range) at one or more horizons."))
    end
    return (active=!isempty(alerts), generated_utc=st.generated_utc,
            threat_level=th.level, threat_label=th.label, alerts=alerts)
end
