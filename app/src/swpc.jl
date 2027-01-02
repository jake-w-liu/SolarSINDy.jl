# swpc.jl — NOAA SWPC public feed ingestion (open, no-auth, real-time space-weather feeds).
#
# Adds the *upstream* picture that complements our Dst nowcast: real-time L1 solar wind
# (DSCOVR Bz/speed/density), planetary Kp, the NOAA G/S/R scales, and official alerts.
#
# Robustness (CRC): every fetch degrades gracefully — a network failure or schema surprise
# returns `available=false`, never throws into the request path. A short-TTL cache keeps the
# dashboard's frequent polls from hammering SWPC (a good-citizen constraint on a public API).
#
# Depends on jnum/jdt helpers from forecast_api.jl (included before this file).

using HTTP, JSON, Dates

include(_shared_source(joinpath("storm_forecaster","field_quality.jl")))

const SWPC_BASE = "https://services.swpc.noaa.gov"
const SWPC_TTL = 50.0                       # seconds; SWPC products update ~1/min
const SWPC_REQUEST_WAIT_S = 2.0              # bounded wait; refresh continues in background
const _SWPC_CACHE = Ref{Any}(nothing)       # (fetch_time::Float64, snapshot)
const _SWPC_LOCK = ReentrantLock()
const _SWPC_REFRESH_TASK = Ref{Union{Nothing,Task}}(nothing)
# All NOAA/USGS refresh workers share one slot. Serializing potentially blocking DNS/TLS/HTTP
# work limits it to one server thread and leaves the rest available for request handlers. Cache
# locks stay independent and are never held here.
const _UPSTREAM_REFRESH_LOCK = ReentrantLock()
_with_upstream_refresh_slot(work::Function) = lock(work, _UPSTREAM_REFRESH_LOCK)
# Solar-wind inputs older than this no longer represent current upstream conditions. RTSW
# products update about once per minute, so a gap longer than 15 minutes is treated as stale.
const SW_INPUT_MAX_AGE_MIN = 15.0
const SWPC_FUTURE_TOL_MIN = 2.0
# Kp is a 3-hour product whose SWPC `time_tag` is the interval START, published only after the
# interval ENDS: the newest row is ~3 h old when it appears and ~6 h old just before its successor
# appears. The limit covers that normal start-labelled latency (2 x 3 h) plus 1 h publication slack,
# so a current Kp is never dropped between publications while a frozen feed still goes stale.
const KP_MAX_AGE_MIN = 420.0
const SCALES_MAX_AGE_MIN = 120.0

# Parse a possibly-string numeric to finite Float64 or nothing. JSON booleans are not
# measurements even though Julia's Bool is a subtype of Real.
function _pf(x)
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

function _swpc_row_field(idx, row, name)
    i = get(idx, name, nothing)
    (i === nothing || i > length(row)) && return nothing
    return jnum(_pf(row[i]))
end

# SWPC times: "2026-06-20 10:52:00.000" or "2026-06-20T06:00:00"
function _swpc_dt(s)
    (s === nothing || s === missing) && return missing
    str = try
        replace(strip(String(s)), " " => "T")
    catch e
        e isa InterruptException && rethrow()
        return missing
    end
    return parse_dt(str)
end

function _source_freshness(timestamp, max_age_min::Real;
                           reference::DateTime=now(UTC),
                           future_tolerance_min::Real=SWPC_FUTURE_TOL_MIN)
    dt = timestamp isa DateTime ? timestamp : parse_dt(timestamp)
    age = dt === missing ? nothing : (reference - dt) / Millisecond(60_000)
    future = age !== nothing && age < -future_tolerance_min
    stale = age === nothing || future || age > max_age_min
    return (age_min = age === nothing ? nothing : round(age; digits=1),
            stale = stale, invalid_future = future)
end

# Keep a single attempt within the shared NOAA/USGS refresh slot. An
# idle timeout alone does not stop a response that keeps dribbling in.
const SWPC_MAX_BYTES = 16 * 1024^2
const UPSTREAM_SMALL_MAX_BYTES = 2 * 1024^2
function _upstream_json(http_get, url, limit; readtimeout, connect_timeout, allownan=false)
    buffer = Vector{UInt8}(undef,limit)
    response = http_get(url; read_idle_timeout=readtimeout, connect_timeout,
                       request_timeout=connect_timeout + 2 * readtimeout,
                       retries=0, status_exception=true, cookies=false, redirect=false,
                       response_stream=buffer, max_decompressed_size=limit)
    # Injected body-only transports need no HTTP metadata.
    hasproperty(response,:status) && response.status != 200 &&
        error("unexpected upstream HTTP status $(response.status)")
    data = response.body
    if data isa AbstractString
        ncodeunits(data) <= limit || error("upstream response too large")
        body = data
    elseif data isa AbstractVector{UInt8}
        length(data) <= limit || error("upstream response too large")
        # Only the scratch buffer belongs to us. Preserve a transport's
        # own storage if it returned the body some other way.
        body = String(data === buffer ? buffer : copy(data))
    else
        error("expected an upstream JSON text or byte response")
    end
    isvalid(body) || error("invalid upstream UTF-8")
    # NOAA sometimes adds NUL bytes after the end of a file.
    return JSON.parse(String(rstrip(body, '\0')); allownan, duplicate_keys=:error)
end

# Limits of one request in seconds. The requests run in one background task and no page waits for
# them, so the limits only have to end a dead connection. Limits of 1 to 3 s failed on a busy computer.
const SWPC_CONNECT_LIMIT_S = 10
const SWPC_SILENCE_LIMIT_S = 15

function _swpc_get(path; readtimeout=SWPC_SILENCE_LIMIT_S, connect_timeout=SWPC_CONNECT_LIMIT_S,
                   http_get::Function=HTTP.get)
    try
        limit = startswith(path,"/json/rtsw/") ? SWPC_MAX_BYTES : UPSTREAM_SMALL_MAX_BYTES
        # NOAA RTSW sometimes emits bare NaN tokens. Field validation
        # still rejects nonfinite measurements after decoding.
        return _upstream_json(http_get, SWPC_BASE * path, limit;
                              readtimeout, connect_timeout, allownan=true)
    catch e
        e isa InterruptException && rethrow()
        @warn "SWPC fetch failed" path exception=e
        return nothing
    end
end

# --- individual products ---------------------------------------------------------------
# RTSW real-time solar wind (the retired /products/solar-wind/{mag,plasma}-1-day.json now 404).
# Both feeds are ARRAYS OF OBJECTS with named keys (never positional columns):
#   mag  (/json/rtsw/rtsw_mag_1m.json):  time_tag, active, source, bt, bz_gsm, ...
#   wind (/json/rtsw/rtsw_wind_1m.json): time_tag, active, source, proton_speed, proton_density, ...
# Records from several spacecraft (e.g. SOLAR1, ACE) are interleaved and can repeat a time_tag;
# `active=true` marks the currently designated primary L1 source. Prefer
# the newest usable active reading and fall back to a secondary source
# only if none of the active readings can be used. The upstream panel
# can display a fresh backup. Forecast inputs have a separate source policy.

# Named-key numeric field from a JSON object, or nothing on
# missing key / null / non-finite value.
function _rtsw_field(obj, key::Symbol)
    obj === nothing && return nothing
    try
        haskey(obj, key) || return nothing
        value = jnum(_pf(obj[key]))
        return value !== nothing && iszero(value) ? 0.0 : value
    catch e
        e isa InterruptException && rethrow()
        return nothing
    end
end

# `active` flag: true when the key is absent (single-source feeds) or explicitly
# Boolean true. Malformed encodings are not preferred as the designated source;
# the fallback can still use their otherwise valid measurements.
function _rtsw_active(obj)
    try
        haskey(obj, :active) || return true
        return obj[:active] === true
    catch e
        e isa InterruptException && rethrow()
        return false
    end
end

# The magnitude and Bz drive this panel. Optional components still
# constrain the norm. A missing component contributes zero to its lower
# bound. A corrupt value invalidates the measurement.
function _rtsw_field_usable(row)
    function component(key)
        v = get(row,key,nothing)
        if v === nothing || (v isa AbstractFloat && isnan(v)) ||
           (v isa AbstractString && lowercase(strip(v)) in ("","nan","null"))
            return 0.
        end
        return _bounded_reading(v, FIELD_COMPONENT_RANGE...)
    end
    bx, by = component(:bx_gsm), component(:by_gsm)
    bz = _rtsw_field(row,:bz_gsm)
    b = _bounded_reading(get(row,:bt,nothing), FIELD_MAGNITUDE_RANGE...)
    any(isnothing,(bx,by,bz,b)) && return false
    return field_vector_ok(bx,by,bz,b)
end

# Use the same spacecraft identity as the multi-sensor forecast. An
# unnamed product can still carry a valid single-source measurement.
function _rtsw_name(obj)
    value = get(obj, :source, nothing)
    isnothing(value) && return nothing
    name = uppercase(strip(value))
    return isempty(name) ? nothing : name
end

# Report the provider's flag only when it is explicit. An omitted
# flag can be usable in a single-source feed but has no designation.
function _primary_flag(obj)
    active = get(obj, :active, nothing)
    return active isa Bool ? active : nothing
end

# Newest physically-valid RTSW record: schema-validated (all `reqkeys` present, finite, within
# `bounds`), preferring the currently-active source and falling back to any valid source. Records
# are documented newest-first but we select by parsed time_tag so ordering is not assumed.
function _rtsw_latest(arr, reqkeys::Vector{Symbol}; compare::Vector{Symbol}=Symbol[],
                      bounds::Dict{Symbol,Tuple{Float64,Float64}} = Dict{Symbol,Tuple{Float64,Float64}}(),
                      reference::DateTime = now(UTC))
    arr isa Union{AbstractVector,Tuple} || return nothing
    magnetic = :bz_gsm in reqkeys && :bt in reqkeys
    _valid(obj) = begin
        time_value = try
            haskey(obj, :time_tag) ? obj[:time_tag] : nothing
        catch e
            e isa InterruptException && rethrow()
            nothing
        end
        t = _swpc_dt(time_value)
        t === missing && return (false, missing)
        # Some historical products omit the quality flag. An explicit flag
        # must be a valid zero, even for a secondary spacecraft.
        haskey(obj, :overall_quality) && _rtsw_field(obj, :overall_quality) != 0 &&
            return (false, missing)
        t > reference + Millisecond(round(Int, SWPC_FUTURE_TOL_MIN * 60_000)) &&
            return (false, missing)
        for k in reqkeys
            v = _rtsw_field(obj, k)
            v === nothing && return (false, missing)
            if haskey(bounds, k)
                lo, hi = bounds[k]
                (v < lo || v > hi) && return (false, missing)
            end
        end
        magnetic && !_rtsw_field_usable(obj) && return (false, missing)
        return (true, t)
    end
    # The product has one sample per minute per source. A disagreement
    # removes that whole source-minute. Equal retransmissions keep the
    # earliest timestamp, so jitter cannot make an old reading fresh.
    seen = Dict{Tuple{DateTime,String},Tuple{Int,DateTime}}()
    for (i, obj) in pairs(arr)
        ok, t = _valid(obj)
        ok || continue
        source = get(obj, :source, nothing)
        (source === nothing || source isa AbstractString) || continue
        key = (floor(t, Minute), something(_rtsw_name(obj), ""))
        j, time = get!(seen, key, (i,t))
        (j == i || j == 0) && continue
        prior = arr[j]
        if _rtsw_active(prior) != _rtsw_active(obj) ||
           any(k -> _rtsw_field(prior, k) != _rtsw_field(obj, k), [reqkeys; compare])
            seen[key] = (0,time)
        elseif t < time || (t == time && isnothing(_primary_flag(prior)) &&
                            !isnothing(_primary_flag(obj)))
            # Prefer explicit status only when the clock and measurements
            # agree. A later copy must never advance the measurement.
            seen[key] = (i,t)
        end
    end
    # Break equal-time ties between spacecraft by name, independent of
    # both the incoming record order and the dictionary iteration order.
    best = nothing
    rank = nothing
    for ((_, source), (i,t)) in seen
        i == 0 && continue
        fresh = !_source_freshness(t, SW_INPUT_MAX_AGE_MIN; reference).stale
        candidate = (fresh, _rtsw_active(arr[i]), t, source)
        if isnothing(rank) || candidate > rank
            rank, best = candidate, arr[i]
        end
    end
    return best
end

function swpc_solar_wind(; fetch_product=_swpc_get, reference::Union{Nothing,DateTime}=nothing)
    sw = Dict{Symbol,Any}(:available => false)
    mag = fetch_product("/json/rtsw/rtsw_mag_1m.json")
    pls = fetch_product("/json/rtsw/rtsw_wind_1m.json")
    instant = isnothing(reference) ? now(UTC) : reference
    magrow = _rtsw_latest(mag, [:bz_gsm, :bt]; reference=instant,
                          bounds = Dict(:bt => FIELD_MAGNITUDE_RANGE, :bz_gsm => FIELD_COMPONENT_RANGE))
    if magrow !== nothing
        sw[:bz_gsm_nt]    = _rtsw_field(magrow, :bz_gsm)
        sw[:bt_nt]        = _rtsw_field(magrow, :bt)
        sw[:mag_time_utc] = jdt(_swpc_dt(magrow[:time_tag]))
        sw[:mag_source]   = _rtsw_name(magrow)
        sw[:mag_active]   = _primary_flag(magrow)
        sw[:available]    = true
    end
    # Solar-wind speed spans ~200-1000 km/s in quiet-to-storm conditions, up to ~3000 in extreme
    # events; density is a few to a few hundred cm^-3. Bounds gate obvious non-physical fills. The
    # warning needs the speed alone, so a record without a usable density still counts.
    plsrow = _rtsw_latest(pls, [:proton_speed]; compare=[:proton_density], reference=instant,
                          bounds = Dict(:proton_speed => (50.0, 5.0e3)))
    if plsrow !== nothing
        sw[:plasma_active]   = _primary_flag(plsrow)
        sw[:available]       = true
        sw[:speed_kms]       = _rtsw_field(plsrow, :proton_speed)
        sw[:density_cm3]     = _bounded_reading(get(plsrow, :proton_density, nothing), 0.0, 1.0e3)
        sw[:plasma_time_utc] = jdt(_swpc_dt(plsrow[:time_tag]))
        sw[:plasma_source]   = _rtsw_name(plsrow)
    end
    return sw
end

# Age [min] of the older mag/plasma feed. Both must be current before the pair can describe
# one contemporaneous upstream state. Returns nothing unless both timestamps are parseable.
function solar_wind_input_age_min(sw)
    f = solar_wind_input_freshness(sw)
    return f.age_min
end

# array of objects {time_tag, Kp, a_running, station_count} — no header row
function _parse_swpc_kp(kp; reference::DateTime=now(UTC))
    kp isa Union{AbstractVector,Tuple} || return nothing
    # A second copy cannot occupy another trend slot. When the same
    # interval carries incompatible values its storm status is unknown.
    by_time = Dict{DateTime,Union{Nothing,Float64}}()
    for row in kp
        t_raw = try get(row, :time_tag, nothing) catch e
            e isa InterruptException && rethrow()
            nothing
        end
        v_raw = try get(row, :Kp, nothing) catch e
            e isa InterruptException && rethrow()
            nothing
        end
        t = _swpc_dt(t_raw)
        value = _bounded_reading(v_raw, 0., 9.)
        (t === missing || value === nothing ||
         t > reference + Millisecond(round(Int, SWPC_FUTURE_TOL_MIN * 60_000))) && continue
        old = get!(by_time,t,value)
        old == value || (by_time[t] = nothing)
    end
    times = sort!([t for (t,x) in by_time if !isnothing(x)])
    isempty(times) && return nothing
    latest = last(times)
    trend = [(time_utc=jdt(t), kp=by_time[t]) for t in @view times[max(1,end-7):end]]
    return (value=by_time[latest], time_utc=jdt(latest), trend=trend)
end

function swpc_kp(; fetch_product=_swpc_get, reference::Union{Nothing,DateTime}=nothing)
    kp = fetch_product("/products/noaa-planetary-k-index.json")
    return _parse_swpc_kp(kp; reference=isnothing(reference) ? now(UTC) : reference)
end

function _bounded_reading(x, lo, hi)
    value = _pf(x)
    return !isnothing(value) && lo <= value <= hi ? value : nothing
end

# NOAA uses a single digit. An unrecognised string is neither G0 nor
# evidence of a storm. Apply the same validation to retained snapshots.
_scale_code(x) = x isa AbstractString && x in ("0","1","2","3","4","5") ? String(x) : nothing

function swpc_scales(; fetch_product=_swpc_get)
    sc = fetch_product("/products/noaa-scales.json")
    sc === nothing && return nothing
    try
        cur = sc[Symbol("0")]
        current = _swpc_dt(string(String(cur.DateStamp), "T", String(cur.TimeStamp)))
        ismissing(current) && return nothing
        function value(k, field)
            item = get(cur, k, nothing)
            item isa Union{AbstractDict,NamedTuple} || return nothing
            return get(item, field, nothing)
        end
        g,s,r = map(k -> _scale_code(value(k, :Scale)), (:G,:S,:R))
        all(isnothing,(g,s,r)) && return nothing
        description = value(:G, :Text)
        text = !isnothing(g) && description isa AbstractString ? String(description) : nothing
        return (time_utc=jdt(current), G=g, G_text=text, S=s, R=r)
    catch e
        e isa InterruptException && rethrow()
        @warn "SWPC scales parse failed" exception=e
        return nothing
    end
end

# Readable summary line from an alert message. Byte-safe: it splits on the first CR/LF rather than
# slicing with a character count (`length`) or a raw byte index (`nl-1`), either of which corrupts
# or throws on a multibyte (non-ASCII) message.
# The whole line is kept: NOAA marks a cancellation only by the word before the keyword
# ("CANCEL WARNING: ...").
function _alert_summary(msg::AbstractString)
    lines = split(msg, r"[\r\n]+")
    for kw in ("WARNING:", "ALERT:", "WATCH:", "SUMMARY:")
        i = findfirst(line -> occursin(kw, line), lines)
        i === nothing || return String(strip(lines[i]))
    end
    return String(strip(replace(first(msg, 80), r"[\r\n]+" => " ")))
end

# Parse one alert record {product_id, issue_datetime, message}. Null message/product_id are handled
# without throwing (a JSON null returns `nothing`, and `String(nothing)` would otherwise error).
function _parse_alert(m)
    mv = get(m, :message, nothing)
    msg = mv === nothing ? "" : String(mv)
    pv = get(m, :product_id, nothing)
    return (product_id = pv === nothing ? "" : String(pv),
            issue_utc = jdt(_swpc_dt(get(m, :issue_datetime, nothing))),
            summary = _alert_summary(msg))
end

# Parse up to `n` alert records in isolation: a malformed record is skipped and logged, never fatal,
# so one bad alert cannot take down the whole SWPC snapshot (the file's fail-soft contract).
function _alerts_from(al, n::Int)
    (al === nothing || isempty(al)) && return NamedTuple[]
    out = NamedTuple[]
    for i in 1:min(n, length(al))
        try
            push!(out, _parse_alert(al[i]))
        catch e
            e isa InterruptException && rethrow()
            @warn "SWPC alert parse skipped" index=i exception=e
        end
    end
    return out
end

# array of {product_id, issue_datetime, message}; extract a readable summary line per alert
swpc_alerts(n::Int = 6; fetch_product=_swpc_get) =
    _alerts_from(fetch_product("/products/alerts.json"), n)

# --- combined snapshot (cached) --------------------------------------------------------
function _build_swpc_snapshot(; fetch_product=_swpc_get, reference::Union{Nothing,DateTime}=nothing)
    sw = swpc_solar_wind(; fetch_product, reference)
    kp = swpc_kp(; fetch_product, reference)
    sc = swpc_scales(; fetch_product)
    al = swpc_alerts(6; fetch_product)
    available = sw[:available] || kp !== nothing || sc !== nothing
    return (source = "NOAA SWPC", fetched_utc = jdt(now(UTC)), available = available,
            solar_wind = sw, kp = kp, scales = sc, alerts = al)
end

# A backward adjustment of the system clock can put a cached receipt
# in the future. It is unsafe as either a fresh reading or an outage fallback.
function _received_entry(entry)
    entry === nothing && return nothing
    return isfinite(entry[1]) && entry[1] <= time() ? entry : nothing
end

function _run_swpc_refresh(; build_fn=_build_swpc_snapshot)
    cache_result = false
    val = nothing
    try
        val = try
            out = _with_upstream_refresh_slot(build_fn)
            if get(out, :available, false)
                cache_result = true
                out
            else
                stale = lock(_SWPC_LOCK) do
                    c = _received_entry(_SWPC_CACHE[]); c === nothing ? nothing : c[2]
                end
                # Preserve the last source snapshot, but advance the retry clock. Otherwise an
                # upstream outage makes every dashboard request launch the same failed refresh.
                cache_result = true
                stale === nothing ? out : stale
            end
        catch e
            e isa InterruptException && rethrow()
            stale = lock(_SWPC_LOCK) do
                c = _received_entry(_SWPC_CACHE[]); c === nothing ? nothing : c[2]
            end
            cache_result = true
            if stale !== nothing
                @warn "SWPC snapshot build failed; serving cached" exception=e
                stale
            else
                (source="NOAA SWPC", available=false, error=string(e))
            end
        end
        return val
    finally
        lock(_SWPC_LOCK) do
            cache_result && (_SWPC_CACHE[] = (time(), val))
            _SWPC_REFRESH_TASK[] = nothing
        end
    end
end

# Caller holds _SWPC_LOCK. Both blocking and stale-while-refresh entry points use this task.
function _start_swpc_refresh_locked()
    task = _SWPC_REFRESH_TASK[]
    if task === nothing || istaskdone(task)
        # HTTP/DNS failures can block an OS thread despite Julia task scheduling. Run refreshes
        # on the thread pool so they cannot stall the request loop when the app uses its
        # multithreaded launcher.
        task = Threads.@spawn _run_swpc_refresh()
        _SWPC_REFRESH_TASK[] = task
    end
    return task
end

function _unavailable_swpc_snapshot()
    return (source = "NOAA SWPC", fetched_utc = jdt(now(UTC)), available = false,
            solar_wind = Dict{Symbol,Any}(:available => false), kp = nothing,
            scales = nothing, alerts = NamedTuple[])
end

function swpc_snapshot(; wait_timeout::Real=SWPC_REQUEST_WAIT_S)
    isfinite(wait_timeout) && wait_timeout >= 0 ||
        throw(ArgumentError("wait_timeout must be finite and nonnegative"))
    fresh, task = lock(_SWPC_LOCK) do
        c = _received_entry(_SWPC_CACHE[])
        c !== nothing && still_fresh(c[1], SWPC_TTL) ? (c[2], nothing) :
            (nothing, _start_swpc_refresh_locked())
    end
    fresh !== nothing && return fresh

    # Never let a stalled DNS/HTTP operation pin an API request. Keep exactly one in-flight task
    # (so repeated polls cannot leak tasks or allocations); its explicit HTTP timeouts normally
    # finish it shortly, after which the next request observes the refreshed cache.
    # Even a zero timeout in timedwait yields to the refresh for one timer tick.
    ready = iszero(wait_timeout) ? istaskdone(task) :
        Base.timedwait(() -> istaskdone(task), Float64(wait_timeout); pollint=0.01) === :ok
    ready && return fetch(task)
    stale = lock(_SWPC_LOCK) do
        c = _received_entry(_SWPC_CACHE[])
        c === nothing ? nothing : c[2]
    end
    return stale === nothing ? _unavailable_swpc_snapshot() : stale
end

# Keep first-request compilation outside the bounded request path.  The app is loaded by
# inclusion rather than as a precompiled package, so without this specialization the first
# keyword call can spend most of its latency budget compiling `Base.timedwait`.
precompile(Core.kwcall,
           (NamedTuple{(:wait_timeout,),Tuple{Float64}}, typeof(swpc_snapshot)))

function swpc_snapshot_cached_or_refresh()
    fresh, stale = lock(_SWPC_LOCK) do
        c = _received_entry(_SWPC_CACHE[])
        if c !== nothing && still_fresh(c[1], SWPC_TTL)
            (c[2], nothing)
        else
            _start_swpc_refresh_locked()
            (nothing, c === nothing ? nothing : c[2])
        end
    end
    fresh !== nothing && return fresh
    stale !== nothing && return stale
    return _unavailable_swpc_snapshot()
end

# Honest threshold-based upstream indicator (NOT a fused scalar): flags "elevated" when any
# standard active-condition marker trips. Thresholds are conventional space-weather markers.
function solar_wind_input_freshness(sw; reference::DateTime=now(UTC))
    mag = _source_freshness(get(sw, :mag_time_utc, nothing), SW_INPUT_MAX_AGE_MIN;
                            reference=reference)
    plasma = _source_freshness(get(sw, :plasma_time_utc, nothing), SW_INPUT_MAX_AGE_MIN;
                               reference=reference)
    ages = filter(!isnothing, (mag.age_min, plasma.age_min))
    return (age_min = length(ages) == 2 ? maximum(ages) : nothing,
            stale = mag.stale || plasma.stale,
            invalid_future = mag.invalid_future || plasma.invalid_future,
            mag = mag, plasma = plasma)
end

# Alert level of a storm that the planetary index Kp shows. Kp is measured, so a great storm in it counts even when the Dst
# forecast has not seen it. G1 to G5 of the NOAA scale stand for Kp of 5 to 9.
planetary_level(kp) = kp >= 9 ? 4 : kp >= 8 ? 3 : kp >= 7 ? 2 : kp >= 5 ? 1 : 0
scale_level(g) = (n = parse(Int, g); n == 0 ? 0 : planetary_level(n + 4))

function upstream_assessment(snap; reference::DateTime=now(UTC))
    (snap === nothing || !get(snap, :available, false)) && return (available = false,)
    reasons = String[]
    sc = get(snap, :scales, nothing)
    kp = get(snap, :kp, nothing)
    sw = get(snap, :solar_wind, Dict{Symbol,Any}())
    g = sc === nothing ? nothing : _scale_code(get(sc, :G, nothing))
    kpv = kp === nothing ? nothing : _bounded_reading(get(kp, :value, nothing), 0., 9.)
    bz = _bounded_reading(get(sw, :bz_gsm_nt, nothing), -1.0e3, 1.0e3)
    sp = _bounded_reading(get(sw, :speed_kms, nothing), 50., 5.0e3)
    scf = _source_freshness(sc === nothing ? nothing : get(sc, :time_utc, nothing),
                            SCALES_MAX_AGE_MIN; reference=reference)
    kpf = _source_freshness(kp === nothing ? nothing : get(kp, :time_utc, nothing),
                            KP_MAX_AGE_MIN; reference=reference)
    swf = solar_wind_input_freshness(sw; reference=reference)
    # Level of each input: 1 or more elevated, 0 quiet, `nothing` without a current reading.
    level(value, freshness, alerting) =
        value === nothing || freshness.stale ? nothing : Int(alerting(value))
    inputs = (scales = level(g, scf, scale_level), kp = level(kpv, kpf, planetary_level),
              bz = level(bz, swf.mag, <(-10)), speed = level(sp, swf.plasma, >(600)))
    # One reason for each raised input, in the order of `inputs`: `compute_alert_state` relies on it.
    something(inputs.scales, 0) >= 1 && push!(reasons, "NOAA G$g geomagnetic storm")
    something(inputs.kp, 0) >= 1 && push!(reasons, "Kp $(kpv) (storm level)")
    inputs.bz === 1 && push!(reasons, "L1 Bz $(round(bz; digits=1)) nT southward")
    inputs.speed === 1 && push!(reasons, "L1 wind $(round(Int, sp)) km/s")
    return (available = any(!isnothing, inputs), elevated = !isempty(reasons), reasons = reasons,
            inputs = inputs,
            g_scale = g, kp = kpv, bz_gsm_nt = bz, speed_kms = sp,
            scales_age_min = scf.age_min, scales_stale = scf.stale || isnothing(g),
            kp_age_min = kpf.age_min, kp_stale = kpf.stale || isnothing(kpv),
            mag_age_min = swf.mag.age_min, mag_stale = swf.mag.stale || isnothing(bz),
            plasma_age_min = swf.plasma.age_min, plasma_stale = swf.plasma.stale || isnothing(sp),
            solar_wind_age_min = swf.age_min, solar_wind_stale = swf.stale || isnothing(bz) || isnothing(sp),
            invalid_future = scf.invalid_future || kpf.invalid_future || swf.invalid_future)
end
