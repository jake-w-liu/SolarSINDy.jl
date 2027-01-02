# dbdt.jl — live ground-dB/dt nowcast from USGS real-time magnetometer data. Matches the
# dB/dt-paper convention exactly:
#   dB/dt = sqrt(dX^2 + dY^2) / elapsed minutes  [nT/min].
# Pulkkinen et al. (2013) used 18 / 42 / 66 / 90 nT/min as event thresholds for model
# validation. Ground dB/dt is an indicator of potential GIC hazard, not a GIC measurement or
# a universal grid-impact scale.
#
# This is the measured rate. Limits for the next thirty minutes come from the storm service, see `ground_state` in storm.jl.
# Robust: graceful degradation if USGS is unreachable; short-TTL cache so frequent dashboard
# polls do not hammer the public service.
#
# Depends on jnum/jdt from forecast_api.jl (included before this file).

using HTTP, JSON, Dates

const USGS_BASE = "https://geomag.usgs.gov/ws/data/"
const USGS_LIVE_DATA_TYPE = "adjusted"  # provisional near-real-time observatory product
const PULK = (18.0, 42.0, 66.0, 90.0)  # Pulkkinen et al. (2013) validation thresholds [nT/min]
const DBDT_BAND_LABELS = ("Below 18 nT/min", "At least 18 nT/min", "At least 42 nT/min",
                          "At least 66 nT/min", "At least 90 nT/min")
const DBDT_TTL = 55.0
const DBDT_MAX_AGE_MIN = 10.0
const DBDT_CACHE_MAX = 32
const USGS_REFRESH_WAIT_S = 4.0
# Requests run in the background, so that nobody waits for them. A busy computer may need several seconds to open a connection.
const USGS_CONNECT_LIMIT_S = 10
const USGS_SILENCE_LIMIT_S = 15
const _DBDT_CACHE = Dict{Tuple{String,Int},Any}()  # (station, window_minutes) => (fetch_time, nowcast)
const _DBDT_REFRESH_TASKS = Dict{Tuple{String,Int},Task}()
const _DBDT_LOCK = ReentrantLock()

# Start at most one refresh per cache key. The gate makes registry publication happen before the
# worker can finish and clean itself up. Network work never holds the cache lock; callers wait only
# for a bounded interval, while the one worker may finish in the background and populate the cache.
function _start_keyed_refresh!(inflight::Dict, cache_lock::ReentrantLock, key, work::Function)
    return lock(cache_lock) do
        existing = get(inflight, key, nothing)
        existing !== nothing && !istaskdone(existing) && return existing

        gate = Channel{Nothing}(1)
        task = Threads.@spawn begin
            take!(gate)
            try
                try
                    (; value=work(), error=nothing)
                catch e
                    (; value=nothing, error=(e, catch_backtrace()))
                end
            finally
                lock(cache_lock) do
                    get(inflight, key, nothing) === current_task() && delete!(inflight, key)
                end
            end
        end
        inflight[key] = task
        put!(gate, nothing)
        return task
    end
end

function _await_keyed_refresh(task::Task, wait_timeout::Real)
    isfinite(wait_timeout) && wait_timeout >= 0 ||
        throw(ArgumentError("wait_timeout must be finite and nonnegative"))
    # Even a zero timeout in timedwait yields to the refresh for one timer tick.
    if iszero(wait_timeout)
        return istaskdone(task) ? fetch(task) : nothing
    end
    completed = Base.timedwait(
        () -> istaskdone(task), Float64(wait_timeout); pollint=0.01,
    )
    return completed === :ok ? fetch(task) : nothing
end

function dbdt_tier(v)
    (v === nothing || !(v isa Real) || v isa Bool || !isfinite(v) || v < 0) &&
        return (level = nothing, label = "—")
    v < PULK[1] && return (level = 0, label = DBDT_BAND_LABELS[1])
    v < PULK[2] && return (level = 1, label = DBDT_BAND_LABELS[2])
    v < PULK[3] && return (level = 2, label = DBDT_BAND_LABELS[3])
    v < PULK[4] && return (level = 3, label = DBDT_BAND_LABELS[4])
    return (level = 4, label = DBDT_BAND_LABELS[5])
end

function _num(x)
    (x === nothing || x === missing || x isa Bool) && return nothing
    x isa Real && return jnum(x)
    parsed = try
        tryparse(Float64, strip(String(x)))
    catch e
        e isa InterruptException && rethrow()
        nothing
    end
    return jnum(parsed)
end

function _elapsed_minutes(t0, t1)
    d0 = parse_dt(t0); d1 = parse_dt(t1)
    (d0 === missing || d1 === missing) && return nothing
    dt = (d1 - d0) / Millisecond(60_000)
    return isfinite(dt) && dt > 0 ? dt : nothing
end

function _dbdt_series(times, xv, yv)
    n = length(times)
    dbdt = fill(NaN, n)
    (length(xv) == n && length(yv) == n) || return dbdt
    for i in 2:n
        dt_min = _elapsed_minutes(times[i-1], times[i])
        x1 = _num(xv[i]); x0 = _num(xv[i-1]); y1 = _num(yv[i]); y0 = _num(yv[i-1])
        (dt_min === nothing || x1 === nothing || x0 === nothing ||
         y1 === nothing || y0 === nothing) && continue
        dbdt[i] = sqrt((x1 - x0)^2 + (y1 - y0)^2) / dt_min
    end
    return dbdt
end

function _fetch_usgs(station::AbstractString, minutes::Int; http_get::Function=HTTP.get,
                     data_type::AbstractString=USGS_LIVE_DATA_TYPE)
    data_type in ("adjusted", "variation") || throw(ArgumentError("unsupported live USGS product"))
    t1 = now(UTC); t0 = t1 - Minute(minutes)
    f(t) = Dates.format(t, "yyyy-mm-ddTHH:MM:SS") * "Z"
    url = string(USGS_BASE, "?id=", station, "&starttime=", f(t0), "&endtime=", f(t1),
                 "&elements=X,Y&format=json&sampling_period=60&type=", data_type)
    try
        # Valid USGS responses can exceed a few seconds. Retrieval runs behind the bounded
        # background worker; API callers retain their separate, nonblocking wait budget.
        return _upstream_json(http_get, url, UPSTREAM_SMALL_MAX_BYTES;
                              readtimeout=USGS_SILENCE_LIMIT_S, connect_timeout=USGS_CONNECT_LIMIT_S)
    catch e
        e isa InterruptException && rethrow()
        @warn "USGS dB/dt fetch failed" station exception=e
        return nothing
    end
end

# The raw variation product is not geographically calibrated. Its reported X/Y
# changes can support an explicitly uncorrected indicator, never a calibrated
# forecast or geoelectric estimate. Do not splice products within one series.
function _usgs_product(d)
    metadata = get(d, :metadata, nothing)
    metadata === nothing && return nothing
    intermagnet = get(metadata, :intermagnet, nothing)
    intermagnet === nothing && return nothing
    product = get(intermagnet, :data_type, nothing)
    return product in ("adjusted", "variation") ? String(product) : nothing
end

function _usable_usgs_response(d, station, product; reference=now(UTC))
    d === nothing && return false
    try
        _usgs_product(d) == product || return false
        metadata = d.metadata.intermagnet
        String(metadata.imo.iaga_code) == station || return false
        String(metadata.reported_orientation) == "XY" || return false
        metadata.sampling_period == 60 || return false
        times = d.times; length(times) >= 2 || return false
        parsed = parse_dt.(times)
        any(ismissing, parsed) && return false
        all(i -> parsed[i] > parsed[i-1], 2:length(parsed)) || return false
        channels = Dict{String,Any}()
        for channel in d.values
            element = String(channel.metadata.element)
            element in ("X", "Y") || continue
            String(channel.metadata.station) == station || return false
            haskey(channels, element) && return false
            channels[element] = channel.values
        end
        haskey(channels, "X") && haskey(channels, "Y") || return false
        series = _dbdt_series(times, channels["X"], channels["Y"])
        last_good = findlast(isfinite, series)
        last_good === nothing && return false
        return !_source_freshness(parsed[last_good], DBDT_MAX_AGE_MIN; reference).stale
    catch err
        err isa InterruptException && rethrow()
        return false
    end
end

function _fetch_usgs_best(station::AbstractString, minutes::Int;
                          http_get::Function=HTTP.get, reference=nothing)
    for product in (USGS_LIVE_DATA_TYPE, "variation")
        response = _fetch_usgs(station, minutes; http_get, data_type=product)
        _usable_usgs_response(response, station, product;
            reference=something(reference, now(UTC))) && return response
    end
    return nothing
end

# Linear-interpolate `nothing` gaps in a numeric vector -> Float64 vector (edge gaps held flat).
function _interp_gaps(v::Vector)
    n = length(v); out = Vector{Float64}(undef, n)
    valid = [x !== nothing && (x isa Real) && isfinite(x) for x in v]
    any(valid) || return nothing
    for i in 1:n; valid[i] && (out[i] = Float64(v[i])); end
    f = findfirst(valid); l = findlast(valid)
    for i in 1:f-1; out[i] = out[f]; end
    for i in l+1:n; out[i] = out[l]; end
    i = f
    while i <= l
        if valid[i]; i += 1; continue; end
        j = i; while j <= l && !valid[j]; j += 1; end       # gap [i, j-1]; out[i-1], out[j] valid
        for k in i:j-1; out[k] = out[i-1] + (out[j]-out[i-1])*(k-(i-1))/(j-(i-1)); end
        i = j
    end
    return out
end

# Geoelectric-field nowcast (plane-wave, 1-D half-space) on the recent window; nothing if too gappy.
function _geoe_nowcast(xv, yv, dt_s; rho=1000.0, window_minutes=120.0,
                       max_minutes=30.0)
    isfinite(dt_s) && dt_s > 0 || throw(ArgumentError(
        "geoelectric sampling interval must be finite and positive",
    ))
    isfinite(window_minutes) && window_minutes > 0 || throw(ArgumentError(
        "geoelectric window_minutes must be finite and positive",
    ))
    isfinite(max_minutes) && max_minutes > 0 || throw(ArgumentError(
        "geoelectric max_minutes must be finite and positive",
    ))
    length(xv) == length(yv) || throw(DimensionMismatch(
        "geoelectric X/Y series must have equal length",
    ))
    samples_per_window = max(1, floor(Int, window_minutes * 60 / dt_s) + 1)
    n = length(xv); s = max(1, n - samples_per_window + 1)
    xs = [_num(xv[i]) for i in s:n]; ys = [_num(yv[i]) for i in s:n]
    # Same validity criterion _interp_gaps uses, so `last_real` never lands on a value the
    # interpolator would treat as a gap (keeps the served sample and its timestamp honest).
    _real(v) = v !== nothing && (v isa Real) && isfinite(v)
    valid = [_real(xs[i]) && _real(ys[i]) for i in eachindex(xs)]
    count(valid) < 0.9 * length(xs) && return nothing
    last_real = findlast(valid)
    last_real === nothing && return nothing
    xf = _interp_gaps(xs); yf = _interp_gaps(ys)
    (xf === nothing || yf === nothing || length(xf) < 16) && return nothing
    # Causal time-domain half-space response: retains the sustained-ramp (storm main-phase)
    # component that a detrended circular DFT would remove. emag[i] is the physical |E| at
    # sample i, integrating the observed dB/dt up to that sample — no wraparound, no edge trim.
    ex, ey = causal_halfspace_efield(xf, yf, dt_s; rho_ohm_m=rho)
    emag = sqrt.(ex.^2 .+ ey.^2); m = length(emag)
    # Serve "current" from the most recent REAL sample: trailing edge-filled gaps carry ~zero
    # dB/dt and would bias the nowcast low if their flat tail were served as current. Sample 1 is
    # identically zero (no causal history), so never serve it.
    hi = clamp(last_real, 2, m)
    max_samples = max(1, floor(Int, max_minutes * 60 / dt_s) + 1)
    lo = max(2, hi - max_samples + 1)
    inner = @view emag[lo:hi]
    return (current = emag[hi], max = maximum(inner), rho = rho,
            trailing_gap = m - last_real)
end

function _compute_dbdt(station::AbstractString, minutes::Int;
                       fetch_fn=_fetch_usgs_best, reference::Union{Nothing,DateTime}=nothing)
    d = fetch_fn(station, minutes)
    reference = something(reference, now(UTC))
    d === nothing && return (station=station, available=false)
    product = _usgs_product(d)
    product === nothing && return (station=station, available=false)
    times = get(d, :times, nothing)
    (times === nothing || length(times) < 2) && return (station=station, available=false)
    values = get(d, :values, nothing)
    values === nothing && return (station=station, available=false)
    xv = nothing; yv = nothing
    for v in values
        metadata = get(v, :metadata, nothing)
        metadata === nothing && continue
        element = get(metadata, :element, nothing)
        element === nothing && continue
        el = String(element)
        el == "X" && (xv = get(v, :values, nothing))
        el == "Y" && (yv = get(v, :values, nothing))
    end
    (xv === nothing || yv === nothing) && return (station=station, available=false)

    n = length(times)
    dts = parse_dt.(times)
    (any(ismissing, dts) || any(i -> dts[i] <= dts[i-1], 2:n)) &&
        return (station=station, available=false, invalid_time_axis=true)
    dbdt = _dbdt_series(times, xv, yv)
    finite_idx = [i for i in 1:n if isfinite(dbdt[i])]
    isempty(finite_idx) && return (station=station, available=false)

    cur_i = last(finite_idx); current = dbdt[cur_i]
    freshness = _source_freshness(dts[cur_i], DBDT_MAX_AGE_MIN; reference=reference)
    freshness.stale && return (station=station, available=false, stale=true,
                               invalid_future=freshness.invalid_future,
                               age_minutes=freshness.age_min,
                               current_time_utc=jdt(dts[cur_i]))
    cutoff30 = dts[cur_i] - Minute(30)
    w30 = [dbdt[i] for i in finite_idx if dts[i] > cutoff30 && dts[i] <= dts[cur_i]]
    max30 = isempty(w30) ? current : maximum(w30)
    # exceedance counts in the returned window
    valid = dbdt[finite_idx]
    exceed = [(threshold = Int(thr), count = count(>=(thr), valid)) for thr in PULK]
    # series for plotting (finite points only, last ~60 min)
    cutoff60 = dts[cur_i] - Minute(60)
    keep = [i for i in finite_idx if dts[i] > cutoff60 && dts[i] <= dts[cur_i]]
    # Preserve full precision for the downstream forecast; the browser formats display values.
    series = [(t = jdt_str(times[i]), dbdt = dbdt[i]) for i in keep]

    # The plane-wave impedance assumes uniform sampling. Preserve the dB/dt
    # nowcast for an irregular but ordered feed, but do not publish a physically
    # mis-timed geoelectric estimate.
    step_seconds = [(dts[i] - dts[i - 1]) / Millisecond(1000) for i in 2:n]
    uniform_step = all(isfinite, step_seconds) && first(step_seconds) > 0 &&
        all(step -> isapprox(step, first(step_seconds); rtol=0.0, atol=1e-9),
            step_seconds)
    geoe = nothing
    try
        product == "adjusted" && uniform_step &&
            (geoe = _geoe_nowcast(xv, yv, first(step_seconds)))
    catch e
        e isa InterruptException && rethrow()
        @warn "geoE nowcast failed" exception=e
    end
    # The served geoelectric "current" is taken at the most recent real sample, whose global
    # index is n - trailing_gap. Publish that observation time and drop the estimate if it is not
    # sufficiently recent, so a trailing edge-filled tail cannot masquerade as a live value.
    geoe_block = nothing
    if geoe !== nothing
        geoe_idx = n - geoe.trailing_gap
        if 1 <= geoe_idx <= n
            gfresh = _source_freshness(dts[geoe_idx], DBDT_MAX_AGE_MIN; reference=reference)
            if !gfresh.stale
                geoe_block = (current_vkm = round(geoe.current; digits=3),
                              max_vkm = round(geoe.max; digits=3),
                              rho_ohm_m = geoe.rho,
                              current_time_utc = jdt_str(times[geoe_idx]),
                              age_minutes = gfresh.age_min,
                              note = "1-D uniform half-space estimate")
            end
        end
    end

    ct = dbdt_tier(current); mt = dbdt_tier(max30)
    return (station = station, data_type = product, available = true,
            product_fallback = product != USGS_LIVE_DATA_TYPE,
            calibrated = product == "adjusted",
            stale = false, invalid_future = false, age_minutes = freshness.age_min,
            current_dbdt = round(current; digits=2), current_tier = ct,
            current_time_utc = jdt_str(times[cur_i]),
            max30_dbdt = round(max30; digits=2), max30_tier = mt,
            thresholds = collect(PULK), exceedances = exceed,
            geoelectric = geoe_block,
            n_minutes = length(keep), series = series)
end

# USGS times look like "2026-06-20T11:04:00.000Z"; normalize to "...Z" without millis
jdt_str(s) = s === nothing ? nothing : (string(first(String(s), 19)) * "Z")

function _bounded_time_cache_put!(cache::Dict, key, value, max_entries::Int)
    cache[key] = value
    while length(cache) > max_entries
        oldest = first(keys(cache)); oldest_time = cache[oldest][1]
        for k in keys(cache)
            if cache[k][1] < oldest_time
                oldest = k; oldest_time = cache[k][1]
            end
        end
        delete!(cache, oldest)
    end
    return value
end

function _checked_station(station::AbstractString)
    code = uppercase(strip(String(station)))
    occursin(r"^[A-Z0-9]{1,8}$", code) || throw(ArgumentError("invalid USGS station code"))
    return code
end

function _current_dbdt_result(val; reference::Union{Nothing,DateTime}=nothing, cached::Bool=false)
    reference = something(reference, now(UTC))
    available = get(val, :available, false)
    if available || haskey(val, :current_time_utc)
        f = _source_freshness(get(val, :current_time_utc, nothing), DBDT_MAX_AGE_MIN;
                              reference)
        val = merge(val, (available=available && !f.stale, stale=f.stale,
                         invalid_future=f.invalid_future, age_minutes=f.age_min,
                         cached=cached))
    end
    geoe = get(val, :geoelectric, nothing)
    if geoe !== nothing
        f = _source_freshness(get(geoe, :current_time_utc, nothing), DBDT_MAX_AGE_MIN;
                              reference)
        geoe = get(val, :available, false) && !f.stale ?
               merge(geoe, (age_minutes=f.age_min,)) : nothing
        val = merge(val, (geoelectric=geoe,))
    end
    return val
end

function _observation_time(val, field::Symbol)
    dt = parse_dt(get(val, field, nothing))
    return dt === missing ? nothing : dt
end

function _refresh_dbdt(key::Tuple{String,Int}, compute_fn, reference::Union{Nothing,DateTime})
    code, minutes = key
    cached_entry = lock(_DBDT_LOCK) do
        _received_entry(get(_DBDT_CACHE, key, nothing))
    end
    val = try
        _with_upstream_refresh_slot() do
            compute_fn(code, minutes)
        end
    catch e
        e isa InterruptException && rethrow()
        stale = cached_entry === nothing ? nothing :
                _current_dbdt_result(cached_entry[2]; reference=reference, cached=true)
        if stale !== nothing
            lock(_DBDT_LOCK) do
                _bounded_time_cache_put!(
                    _DBDT_CACHE, key, (time(), cached_entry[2]), DBDT_CACHE_MAX,
                )
            end
            @warn "dB/dt nowcast failed; serving cached" station=code exception=e
            return stale
        end
        failed = (station=code, available=false, error=string(e))
        lock(_DBDT_LOCK) do
            _bounded_time_cache_put!(_DBDT_CACHE, key, (time(), failed), DBDT_CACHE_MAX)
        end
        return failed
    end
    val = _current_dbdt_result(val; reference=reference)
    if !get(val, :available, false)
        selected = cached_entry === nothing ? val :
                   _current_dbdt_result(cached_entry[2]; reference=reference, cached=true)
        cached_value = cached_entry === nothing ? val : cached_entry[2]
        lock(_DBDT_LOCK) do
            _bounded_time_cache_put!(
                _DBDT_CACHE, key, (time(), cached_value), DBDT_CACHE_MAX,
            )
        end
        return selected
    end
    # A slower overlapping request must not replace a newer observation that another
    # request stored while this one was fetching.
    selected = lock(_DBDT_LOCK) do
        latest_entry = _received_entry(get(_DBDT_CACHE, key, nothing))
        if latest_entry !== nothing
            latest = _current_dbdt_result(
                latest_entry[2]; reference=reference, cached=true,
            )
            latest_time = _observation_time(latest, :current_time_utc)
            val_time = _observation_time(val, :current_time_utc)
            if get(latest, :available, false) && latest_time !== nothing &&
               (val_time === nothing || latest_time > val_time)
                _bounded_time_cache_put!(
                    _DBDT_CACHE, key, (time(), latest_entry[2]), DBDT_CACHE_MAX,
                )
                return latest
            end
        end
        _bounded_time_cache_put!(_DBDT_CACHE, key, (time(), val), DBDT_CACHE_MAX)
        return val
    end
    return selected
end

_pending_dbdt(code, refreshing) =
    (station=code, available=false, error="dB/dt refresh still in progress",
     refresh_in_progress=refreshing)

function usgs_dbdt(; station::AbstractString = "FRD", minutes::Int = 120,
                   compute_fn::F=_compute_dbdt, reference::Union{Nothing,DateTime}=nothing,
                   wait_timeout::Real=USGS_REFRESH_WAIT_S) where F
    code = _checked_station(station)
    2 <= minutes <= 1440 || throw(ArgumentError("minutes must be in 2:1440"))
    isfinite(wait_timeout) && wait_timeout >= 0 ||
        throw(ArgumentError("wait_timeout must be finite and nonnegative"))
    key = (code, minutes)
    # Hold the lock only to inspect cache/flight state. Each key retains an independent in-flight
    # identity; potentially blocking upstream work then enters the shared execution slot.
    cached_entry, refreshing = lock(_DBDT_LOCK) do
        task = get(_DBDT_REFRESH_TASKS, key, nothing)
        (_received_entry(get(_DBDT_CACHE, key, nothing)), task !== nothing && !istaskdone(task))
    end
    if cached_entry !== nothing && still_fresh(cached_entry[1], DBDT_TTL)
        return merge(_current_dbdt_result(cached_entry[2]; reference, cached=true),
                     (refresh_in_progress=refreshing,))
    end

    task = _start_keyed_refresh!(
        _DBDT_REFRESH_TASKS, _DBDT_LOCK, key,
        () -> _refresh_dbdt(key, compute_fn, reference),
    )
    outcome = _await_keyed_refresh(task, wait_timeout)
    if outcome === nothing
        stale = lock(_DBDT_LOCK) do
            _received_entry(get(_DBDT_CACHE, key, nothing))
        end
        stale === nothing && return _pending_dbdt(code, !istaskdone(task))
        val = _current_dbdt_result(stale[2]; reference=reference, cached=true)
        return merge(val, (refresh_in_progress=!istaskdone(task),))
    end
    if outcome.error !== nothing
        err, _ = outcome.error
        err isa InterruptException && throw(err)
        stale = lock(_DBDT_LOCK) do
            _received_entry(get(_DBDT_CACHE, key, nothing))
        end
        val = stale === nothing ? (station=code, available=false, error=string(err)) :
              _current_dbdt_result(stale[2]; reference, cached=true)
        return merge(val, (refresh_in_progress=false,))
    end
    return merge(_current_dbdt_result(outcome.value; reference,
                     cached=get(outcome.value, :cached, false)),
                 (refresh_in_progress=false,))
end
