# Real-time solar wind data fetching from NOAA SWPC

using HTTP
using JSON

# Real-time solar wind (RTSW) products. The former /products/solar-wind/{plasma,mag}-7-day.json
# header + array-of-arrays feeds were retired by SWPC (they now return HTTP 404). The live
# replacements are the RTSW 1-minute products, served as ARRAYS OF OBJECTS with named keys
# (never positional columns). Names kept as *_PLASMA_/*_MAG_ for call-site compatibility.
const SWPC_PLASMA_URL = "https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json"
const SWPC_MAG_URL = "https://services.swpc.noaa.gov/json/rtsw/rtsw_mag_1m.json"
const KYOTO_DST_JSON_URL = "https://services.swpc.noaa.gov/products/kyoto-dst.json"

const DEFAULT_SWPC_MAX_RETRIES = 3
const DEFAULT_SWPC_RETRY_DELAY_SEC = 1.0

# Dst fill-sentinel magnitude. Real Dst |x| ≪ 9000 nT (even great storms are a
# few hundred nT), so any |value| beyond this is a feed fill/sentinel (e.g. 9999)
# and must not anchor the forecaster. Matches the hardened live Kyoto parser.
const DST_SENTINEL_ABS = 9000.0

# Minimum finite 1-min samples for an hour bin to count as a measured hourly
# average. The RTSW feed is 1-min cadence (≈60 samples/hour), so 10 is ≈17%
# coverage: it rejects feed-brownout hours where 1–9 noisy minutes would
# otherwise masquerade as the whole hour's average (the model was trained on
# ≈60-min OMNI hourly means) while still admitting legitimately partial boundary
# hours (a live sample showed ≥13 samples in every real hour).
const MIN_HOURLY_DRIVER_SAMPLES = 10

# L1 standoff and speed bounds for ballistic L1 -> Earth propagation. A solar-wind
# parcel measured at L1 at time t with bulk speed V arrives at Earth (magnetosphere
# nose) at t + L1_DIST_KM/V. The SINDy coefficients are fit on NASA OMNI2 hourly
# data, whose L1 measurements are already time-shifted to expected magnetosphere
# arrival before hourly averaging, and the deployed issuance path applies the same
# lag (L1_DIST_KM/V). The speed bounds cap the lag so a spurious near-zero or
# absurd speed sample cannot shift a measurement by an unphysical interval.
# L1_DIST_KM matches the deployed issuance convention (1.5e6 km).
const L1_DIST_KM = 1.5e6
const L1_MIN_SPEED_KMS = 100.0
const L1_MAX_SPEED_KMS = 5.0e3

# Transit lag (milliseconds) for a bulk speed, clamped to physical speed bounds.
_l1_transit_ms(V::Real) =
    round(Int, (L1_DIST_KM / clamp(Float64(V), L1_MIN_SPEED_KMS, L1_MAX_SPEED_KMS) / 3600.0) * 3_600_000)

# Earth-arrival timestamps for the plasma and mag samples. Each plasma parcel is
# shifted by its own-speed transit lag (a non-finite speed falls back to 400 km/s,
# matching the mag branch, so a NaN speed row degrades to the nominal lag instead of
# throwing InexactError in round(Int, NaN)); each mag sample (the feed carries no
# speed) is shifted by the lag of the nearest-in-time finite plasma speed, so a
# parcel's field and plasma get the same lag and remain in one hour bin. Hourly
# binning is order-independent, so no re-sort is required afterward.
function _l1_earth_arrival_times(plasma::DataFrame, mag::DataFrame)
    ptimes = plasma.time_tag
    pspeed = plasma.speed
    p_earth = DateTime[ptimes[j] +
                       Millisecond(_l1_transit_ms(isfinite(pspeed[j]) ? pspeed[j] : 400.0))
                       for j in eachindex(ptimes)]
    m_earth = Vector{DateTime}(undef, nrow(mag))
    mtimes = mag.time_tag
    if isempty(ptimes)
        # No plasma speeds to propagate the field; leave mag times unshifted.
        copyto!(m_earth, mtimes)
        return p_earth, m_earth
    end
    k = 1
    np = length(ptimes)
    for j in eachindex(mtimes)
        t = mtimes[j]
        # Advance to the plasma sample nearest in time (both feeds ascending).
        while k < np && abs(ptimes[k + 1] - t) <= abs(ptimes[k] - t)
            k += 1
        end
        V = pspeed[k]
        m_earth[j] = t + Millisecond(_l1_transit_ms(isfinite(V) ? V : 400.0))
    end
    return p_earth, m_earth
end

function _fetch_swpc_json(url::String;
                          max_retries::Int=DEFAULT_SWPC_MAX_RETRIES,
                          retry_delay_sec::Real=DEFAULT_SWPC_RETRY_DELAY_SEC,
                          http_get::Function=HTTP.get,
                          decode::Function=identity,
                          fallback_url::Union{Nothing,String}=nothing)
    max_retries >= 1 || throw(ArgumentError("max_retries must be >= 1"))
    isfinite(retry_delay_sec) && retry_delay_sec >= 0 ||
        throw(ArgumentError("retry_delay_sec must be finite and nonnegative"))

    # Opt-in secondary vendor: only when fallback_url is supplied do we try a second
    # source after the primary exhausts its retries. Default nothing => unchanged behavior.
    urls = fallback_url === nothing ? (url,) : (url, fallback_url)
    last_error = nothing
    for (ui, u) in enumerate(urls)
        for attempt in 1:max_retries
            try
                resp = http_get(u; connect_timeout=15, read_idle_timeout=30, retries=0)
                status = getproperty(resp, :status)
                status == 200 || error("HTTP status $status")
                # NOAA RTSW occasionally emits bare NaN tokens for missing measurements.
                # `allownan` reads this non-standard form, and the physical bounds of the fields
                # below still reject every non-finite driver before it reaches a model.
                raw = JSON.parse(String(getproperty(resp, :body)); allownan=true)
                raw isa AbstractVector && length(raw) >= 2 || error("response has no data rows")
                # An HTTP 200 can be an outage, e.g. every row is a fill
                # value. Validate before consuming the retry/fallback budget.
                return decode(raw)
            catch e
                e isa InterruptException && rethrow()
                last_error = e
                if ui == length(urls) && attempt == max_retries
                    error(
                        "Failed to fetch SWPC JSON from $(join(urls, " then ")) " *
                        "after $max_retries attempts each: " * sprint(showerror, last_error)
                    )
                end
                sleep(retry_delay_sec)
            end
        end
    end
end

# --- RTSW named-key parsing helpers ---------------------------------------------------
# The RTSW feeds interleave records from several spacecraft (e.g. SOLAR1, ACE) that repeat a
# time_tag; `active=true` marks the currently-designated primary L1 source. We keep only active,
# physically-valid rows so a secondary/sentinel record cannot masquerade as the primary reading.

# NOAA defines `active` as the spacecraft selected by its forecasters at that
# timestamp. Missing or malformed selection is unknown, not permission to use
# every spacecraft. Retain recognized Boolean serializations only.
function _rtsw_active(obj)::Bool
    obj isa AbstractDict || return false
    haskey(obj, :active) || return false
    a = obj[:active]
    a === nothing && return false
    a isa Bool && return a
    if a isa Integer
        return a == 1
    elseif a isa AbstractString || a isa Symbol
        s = lowercase(strip(String(string(a))))
        (s == "true"  || s == "1" || s == "t" || s == "yes") && return true
        (s == "false" || s == "0" || s == "f" || s == "no")  && return false
    elseif a isa Real
        return isfinite(a) && a == 1
    end
    @warn "RTSW row excluded: unrecognized active-spacecraft flag" value=a maxlog=1
    return false
end

# Named-key numeric field parsed to Float64, or NaN when the key is missing/null/unparseable or
# (when finite bounds are given) outside the physical range — a generous schema guard that rejects
# sentinel/garbage fill without discarding real extreme-storm values.
function _rtsw_num(obj, key::Symbol; lo::Float64=-Inf, hi::Float64=Inf)::Float64
    (obj isa AbstractDict && haskey(obj, key)) || return NaN
    v = _parse_swpc_float(obj[key])
    (isfinite(v) && lo <= v <= hi) || return NaN
    return v
end

_rtsw_time(obj) =
    (obj isa AbstractDict && haskey(obj, :time_tag)) ?
    _parse_swpc_time(String(string(obj[:time_tag]))) : nothing

# Older feeds omit the flag. An explicit bad or unreadable flag takes
# precedence over a plausible-looking measurement on the active craft.
_rtsw_usable(obj) = _rtsw_active(obj) &&
    (!haskey(obj, :overall_quality) || _rtsw_num(obj, :overall_quality) == 0)

# Coverage counts distinct measurements before propagation. Identical
# retransmissions count once. Omit a conflicting timestamp altogether.
function _ordered_measurements(data::DataFrame)
    rows = issorted(data.time_tag) ? data : sort(data, :time_tag)
    times = rows.time_tag
    all(i -> times[i] != times[i-1], 2:length(times)) && return rows
    keep = trues(length(times))
    first = 1
    for i in 2:length(times)
        if times[i] == times[first]
            keep[i] = false
            isequal(rows[first, :], rows[i, :]) || (keep[first] = false)
        else
            first = i
        end
    end
    return rows[keep, :]
end

"""
    fetch_swpc_plasma(; url=SWPC_PLASMA_URL, max_retries=3)

Fetch real-time solar-wind plasma (V, n, T) from the NOAA SWPC RTSW wind product
(`rtsw_wind_1m.json`, an array of named-key objects). Keeps only the currently-active L1
source and rows whose speed and density are physically valid (both drive dynamic pressure).
Returns a chronologically sorted DataFrame with columns: time_tag, density, speed, temperature.
"""
function fetch_swpc_plasma(; url::String=SWPC_PLASMA_URL,
                             max_retries::Int=DEFAULT_SWPC_MAX_RETRIES,
                             retry_delay_sec::Real=DEFAULT_SWPC_RETRY_DELAY_SEC,
                             http_get::Function=HTTP.get,
                             fallback_url::Union{Nothing,String}=nothing)
    return _fetch_swpc_json(url;
        decode=_swpc_plasma_rows,
        max_retries=max_retries,
        retry_delay_sec=retry_delay_sec,
        http_get=http_get,
        fallback_url=fallback_url,
    )
end

function _swpc_plasma_rows(raw)
    time_tag = DateTime[]; density = Float64[]; speed = Float64[]; temperature = Float64[]
    for obj in raw
        _rtsw_usable(obj) || continue
        t = _rtsw_time(obj); t === nothing && continue
        V = _rtsw_num(obj, :proton_speed; lo=50.0, hi=5.0e3)
        n = _rtsw_num(obj, :proton_density; lo=0.0, hi=1.0e3)
        (isfinite(V) && isfinite(n)) || continue        # need both for Pdyn = k n V^2
        push!(time_tag, t); push!(speed, V); push!(density, n)
        push!(temperature, _rtsw_num(obj, :proton_temperature; lo=0.0, hi=1.0e9))
    end
    df = _ordered_measurements(DataFrame(; time_tag, density, speed, temperature))
    isempty(df) && error("RTSW wind feed returned no active physically-valid rows")
    return df
end

"""
    fetch_swpc_mag(; url=SWPC_MAG_URL, max_retries=3)

Fetch real-time IMF (Bx, By, Bz, Bt) from the NOAA SWPC RTSW magnetometer product
(`rtsw_mag_1m.json`, an array of named-key objects). Keeps only the currently-active L1
source and rows whose GSM Bz is physically valid; a null/out-of-range component is stored as
NaN (downstream driver averaging tolerates it). Returns a chronologically sorted DataFrame with
columns: time_tag, bx_gsm, by_gsm, bz_gsm, bt.
"""
function fetch_swpc_mag(; url::String=SWPC_MAG_URL,
                          max_retries::Int=DEFAULT_SWPC_MAX_RETRIES,
                          retry_delay_sec::Real=DEFAULT_SWPC_RETRY_DELAY_SEC,
                          http_get::Function=HTTP.get,
                          fallback_url::Union{Nothing,String}=nothing)
    return _fetch_swpc_json(url;
        decode=_swpc_mag_rows,
        max_retries=max_retries,
        retry_delay_sec=retry_delay_sec,
        http_get=http_get,
        fallback_url=fallback_url,
    )
end

function _swpc_mag_rows(raw)
    time_tag = DateTime[]; bx_gsm = Float64[]; by_gsm = Float64[]; bz_gsm = Float64[]; bt = Float64[]
    for obj in raw
        _rtsw_usable(obj) || continue
        t = _rtsw_time(obj); t === nothing && continue
        bz = _rtsw_num(obj, :bz_gsm; lo=-1.0e3, hi=1.0e3)
        isfinite(bz) || continue                          # Bz is the primary southward driver
        push!(time_tag, t); push!(bz_gsm, bz)
        push!(bx_gsm, _rtsw_num(obj, :bx_gsm; lo=-1.0e3, hi=1.0e3))
        push!(by_gsm, _rtsw_num(obj, :by_gsm; lo=-1.0e3, hi=1.0e3))
        push!(bt, _rtsw_num(obj, :bt; lo=0.0, hi=1.0e3))
    end
    df = _ordered_measurements(DataFrame(; time_tag, bx_gsm, by_gsm, bz_gsm, bt))
    isempty(df) && error("RTSW mag feed returned no active physically-valid rows")
    return df
end

function _parse_swpc_float(v)
    v === nothing && return NaN
    s = String(string(v))
    (isempty(s) || s == "null") && return NaN
    val = tryparse(Float64, s)
    return val === nothing ? NaN : val
end

"""
    fetch_swpc_dst(; url=KYOTO_DST_JSON_URL, max_retries=3)

Fetch the hourly Kyoto Dst index (provisional/quicklook, served by NOAA SWPC).
Returns `(times::Vector{DateTime}, dst::Vector{Float64})`. This is the observed
geomagnetic state used to anchor the real-time forecaster, so the monitor does
not free-run from an arbitrary Dst*=0 initial condition.
"""
function fetch_swpc_dst(; url::String=KYOTO_DST_JSON_URL,
                          max_retries::Int=DEFAULT_SWPC_MAX_RETRIES,
                          retry_delay_sec::Real=DEFAULT_SWPC_RETRY_DELAY_SEC,
                          http_get::Function=HTTP.get)
    return _fetch_swpc_json(url;
        decode=_swpc_dst_rows,
        max_retries=max_retries,
        retry_delay_sec=retry_delay_sec,
        http_get=http_get,
    )
end

function _swpc_dst_rows(raw)
    # The Kyoto Dst product is served as an array of OBJECTS with ISO-8601 timestamps,
    #   [{"time_tag":"2026-06-14T05:00:00","dst":-15}, ...],
    # NOT the header + array-of-arrays format the plasma/mag feeds use. Parse the object
    # form, while tolerating a legacy array-of-arrays form (with or without a header row)
    # and both the ISO `T` and space timestamp separators.
    times = DateTime[]
    dst = Float64[]
    for r in raw
        tt = nothing; dv = nothing
        if r isa AbstractVector
            length(r) < 2 && continue
            String(string(r[1])) == "time_tag" && continue   # skip a header row if present
            tt = r[1]; dv = r[2]
        elseif r isa AbstractDict
            tt = get(r, :time_tag, get(r, "time_tag", nothing))
            dv = get(r, :dst, get(r, "dst", nothing))
        end
        tt === nothing && continue
        t = _parse_swpc_time(String(string(tt)))
        t === nothing && continue
        v = _parse_swpc_float(dv)
        # Reject null / numeric fill sentinels (e.g. 9999) so a feed outage cannot
        # anchor the monitor at a nonphysical Dst; real Dst |x| ≪ DST_SENTINEL_ABS.
        (isfinite(v) && abs(v) <= DST_SENTINEL_ABS) || continue
        push!(times, t)
        push!(dst, v)
    end
    isempty(times) && error("Kyoto Dst feed returned no valid measurements")
    return times, dst
end

"""
    _parse_swpc_time(s) -> Union{DateTime,Nothing}

Parse an SWPC/Kyoto timestamp, tolerating the ISO-8601 `T` separator
(`2026-06-14T05:00:00`), the space separator (`2026-06-14 05:00:00`), and an
optional fractional-second suffix and `Z`. Returns `nothing` if unparseable.
DateTime stores milliseconds, so longer fractions are truncated to that precision.
Explicit UTC offsets are rejected rather than silently relabelled as UTC.
"""
function _parse_swpc_time(s::AbstractString)
    str = strip(String(s))
    m = match(r"^(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})(?:\.(\d+))?Z?$", str)
    m === nothing && return nothing
    base = m.captures[1]
    parsed = nothing
    for fmt in (dateformat"yyyy-mm-ddTHH:MM:SS", dateformat"yyyy-mm-dd HH:MM:SS")
        parsed = tryparse(DateTime, base, fmt)
        parsed !== nothing && break
    end
    parsed === nothing && return nothing
    fraction = m.captures[2]
    fraction === nothing && return parsed
    digits = first(fraction, min(length(fraction), 3))
    return parsed + Millisecond(parse(Int, rpad(digits, 3, '0')))
end

"""
    _hourly_dst_lookup(dst_times, dst_vals)

Build a Dict mapping each observed Dst timestamp (floored to the hour) to its
value. Non-finite entries are dropped, and out-of-range fill sentinels
(`|Dst| > DST_SENTINEL_ABS`, e.g. 9999) are rejected with a warning so a
data-quality event cannot inject a nonphysical anchor into the forecast bins.
"""
function _hourly_dst_lookup(dst_times, dst_vals)
    length(dst_times) == length(dst_vals) || throw(DimensionMismatch(
        "Dst timestamp count $(length(dst_times)) does not match value count $(length(dst_vals))"
    ))
    lookup = Dict{DateTime,Float64}()
    n_rejected = 0
    for (t, v) in zip(dst_times, dst_vals)
        dt = t isa DateTime ? t : DateTime(String(t))
        val = Float64(v)
        if !isfinite(val)
            continue                       # legitimately missing hour
        elseif abs(val) > DST_SENTINEL_ABS
            n_rejected += 1                # numeric fill sentinel (e.g. 9999)
            continue
        end
        lookup[DateTime(year(dt), month(dt), day(dt), hour(dt))] = val
    end
    n_rejected > 0 &&
        @warn "dropped $n_rejected out-of-range Dst sentinel value(s) (|Dst| > $DST_SENTINEL_ABS)" maxlog=1
    return lookup
end

# Aggregate two driver columns in one pass through a feed. `out_x` and `out_y`
# arrive filled with NaN; the first finite sample seeds each bin so IEEE values
# such as signed zero retain the same behavior as `mean` on a sliced vector.
function _hourly_means!(out_x::Vector{Float64}, out_y::Vector{Float64},
                        times, x, y, t_start::DateTime, min_samples::Int)
    n_bins = length(out_x)
    length(out_y) == n_bins || throw(DimensionMismatch("hourly output lengths differ"))
    min_samples >= 1 || throw(ArgumentError("min_samples must be at least 1"))
    count_x = zeros(Int, n_bins)
    count_y = zeros(Int, n_bins)

    for j in eachindex(times, x, y)
        t = times[j]
        t < t_start && continue
        i = div(t - t_start, Hour(1)) + 1
        1 <= i <= n_bins || continue

        xj = x[j]
        if isfinite(xj)
            count_x[i] += 1
            out_x[i] = count_x[i] == 1 ? xj : out_x[i] + xj
        end
        yj = y[j]
        if isfinite(yj)
            count_y[i] += 1
            out_y[i] = count_y[i] == 1 ? yj : out_y[i] + yj
        end
    end

    for i in 1:n_bins
        out_x[i] = count_x[i] >= min_samples ? out_x[i] / count_x[i] : NaN
        out_y[i] = count_y[i] >= min_samples ? out_y[i] / count_y[i] : NaN
    end
    return nothing
end

function _latest_covered_common_time(plasma::DataFrame, mag::DataFrame,
                                     t_start::DateTime, t_end::DateTime,
                                     min_samples::Int)
    # A DataFrame does not encode column element types in its own type.  Cross a
    # function barrier once so the minute-cadence loops below specialize on the
    # concrete column vectors instead of dynamically dispatching and boxing on
    # every row.
    return _latest_covered_common_time(
        plasma.time_tag, plasma.speed, mag.time_tag, mag.bz_gsm,
        t_start, t_end, min_samples,
    )
end

function _latest_covered_common_time(plasma_times::AbstractVector{<:DateTime},
                                     plasma_speed::AbstractVector{<:Real},
                                     mag_times::AbstractVector{<:DateTime},
                                     mag_bz::AbstractVector{<:Real},
                                     t_start::DateTime, t_end::DateTime,
                                     min_samples::Int)
    eachindex(plasma_times) == eachindex(plasma_speed) || throw(DimensionMismatch(
        "plasma timestamps and speeds must have equal lengths",
    ))
    eachindex(mag_times) == eachindex(mag_bz) || throw(DimensionMismatch(
        "magnetic-field timestamps and Bz values must have equal lengths",
    ))
    n_hours = div(t_end - t_start, Hour(1)) + 1
    speed_counts = zeros(Int, n_hours)
    bz_counts = zeros(Int, n_hours)
    latest_speed = fill(t_start, n_hours)
    latest_bz = fill(t_start, n_hours)
    for index in eachindex(plasma_times, plasma_speed)
        time = plasma_times[index]
        t_start <= time <= t_end && isfinite(plasma_speed[index]) || continue
        hour_index = div(time - t_start, Hour(1)) + 1
        speed_counts[hour_index] += 1
        latest_speed[hour_index] = max(latest_speed[hour_index], time)
    end
    for index in eachindex(mag_times, mag_bz)
        time = mag_times[index]
        t_start <= time <= t_end && isfinite(mag_bz[index]) || continue
        hour_index = div(time - t_start, Hour(1)) + 1
        bz_counts[hour_index] += 1
        latest_bz[hour_index] = max(latest_bz[hour_index], time)
    end
    newest = nothing
    for hour_index in 1:n_hours
        speed_counts[hour_index] >= min_samples &&
            bz_counts[hour_index] >= min_samples || continue
        candidate = min(latest_speed[hour_index], latest_bz[hour_index])
        newest = newest === nothing ? candidate : max(newest, candidate)
    end
    newest === nothing && throw(ArgumentError(
        "no common solar-wind hour meets the minimum sample coverage",
    ))
    return newest::DateTime
end

# Raw L1 measurement time of the sample(s) whose propagated arrival time equals
# `t_arrival`. `_latest_covered_common_time` returns the minimum of a plasma and a
# magnetic-field arrival time of finite samples, so at least one sample matches
# exactly; arrival and raw vectors share row order (`_l1_earth_arrival_times`).
function _measured_time_of_arrival(t_arrival::DateTime,
                                   plasma_arrival::AbstractVector{<:DateTime},
                                   plasma_speed::AbstractVector{<:Real},
                                   plasma_raw::AbstractVector{<:DateTime},
                                   mag_arrival::AbstractVector{<:DateTime},
                                   mag_bz::AbstractVector{<:Real},
                                   mag_raw::AbstractVector{<:DateTime})
    measured = nothing
    for (arrival, value, raw) in ((plasma_arrival, plasma_speed, plasma_raw),
                                  (mag_arrival, mag_bz, mag_raw))
        for i in eachindex(arrival, value, raw)
            arrival[i] == t_arrival && isfinite(value[i]) || continue
            measured = measured === nothing ? raw[i] : max(measured, raw[i])
        end
    end
    measured === nothing && throw(ArgumentError(
        "freshness stamp does not correspond to any finite propagated sample",
    ))
    return measured::DateTime
end

"""
    fetch_realtime_solar_wind(; hours=168, min_hourly_samples=MIN_HOURLY_DRIVER_SAMPLES)

Fetch and merge real-time solar wind data from SWPC, averaged to hourly cadence.
Returns SolarWindData struct ready for forecasting.

Data covers the last `hours` hours (default 7 days). An hour bin is treated as a
measured hourly average only when it holds at least `min_hourly_samples` finite
1-min samples with distinct measurement times for that driver. Conflicting duplicates
are omitted before propagation. Sparser bins are left as gaps (NaN) so a
feed-brownout hour is interpolated or refused rather than served as a one-minute
"average". Pass `min_hourly_samples=1` to reproduce the pre-gate averaging (used
by fixtures that inject coarse synthetic series).

Set `propagate_l1_to_earth=true` to ballistically shift each L1 measurement to its
expected Earth-arrival time (`t + L1_DIST_KM/V`) before hourly binning, so the
driver bins share the time base of the OMNI2 hourly data the model was fit on and
of the Earth-UT Kyoto Dst anchor. The operational monitor uses this; it defaults
to `false` so callers that inject their own coarse time base (fixtures) keep raw
L1-time binning.

Returns `(swd, t_hr, t_fresh, t_measured)`: `t_fresh` is the newest covered common
sample time on the binning time base (Earth-arrival when propagated), and
`t_measured` is the same stamp on the raw L1 measurement time base, which is what
data-age/staleness must be measured from.
"""
function fetch_realtime_solar_wind(; hours::Int=168,
                                    plasma::Union{Nothing,DataFrame}=nothing,
                                    mag::Union{Nothing,DataFrame}=nothing,
                                    dst::Union{Nothing,Tuple}=nothing,
                                    min_hourly_samples::Int=MIN_HOURLY_DRIVER_SAMPLES,
                                    propagate_l1_to_earth::Bool=false,
                                    max_retries::Int=DEFAULT_SWPC_MAX_RETRIES,
                                    retry_delay_sec::Real=DEFAULT_SWPC_RETRY_DELAY_SEC,
                                    http_get::Function=HTTP.get)
    hours >= 1 || throw(ArgumentError("hours must be at least 1"))
    min_hourly_samples >= 1 ||
        throw(ArgumentError("min_hourly_samples must be at least 1"))
    max_retries >= 1 || throw(ArgumentError("max_retries must be at least 1"))
    isfinite(retry_delay_sec) && retry_delay_sec >= 0 ||
        throw(ArgumentError("retry_delay_sec must be finite and nonnegative"))
    plasma_data = plasma === nothing ? fetch_swpc_plasma(;
        max_retries=max_retries,
        retry_delay_sec=retry_delay_sec,
        http_get=http_get,
    ) : plasma
    mag_data = mag === nothing ? fetch_swpc_mag(;
        max_retries=max_retries,
        retry_delay_sec=retry_delay_sec,
        http_get=http_get,
    ) : mag
    required_plasma = (:time_tag, :speed, :density)
    required_mag = (:time_tag, :bz_gsm, :by_gsm)
    all(col -> col in propertynames(plasma_data), required_plasma) ||
        throw(ArgumentError("plasma data is missing required columns"))
    all(col -> col in propertynames(mag_data), required_mag) ||
        throw(ArgumentError("magnetic-field data is missing required columns"))
    # Callers can inject newest-first tables. The nearest-plasma walk
    # needs both raw time axes in ascending order.
    plasma === nothing || (plasma_data = _ordered_measurements(plasma_data))
    mag === nothing || (mag_data = _ordered_measurements(mag_data))
    nrow(plasma_data) >= 1 || throw(ArgumentError("plasma data is empty"))
    nrow(mag_data) >= 1 || throw(ArgumentError("magnetic-field data is empty"))
    # Observed Dst lookup for anchoring (hour-keyed). When absent, the
    # forecaster runs unanchored (Dst* stays NaN) — but the monitor supplies it.
    dst_lookup = dst === nothing ? Dict{DateTime,Float64}() :
        _hourly_dst_lookup(dst[1], dst[2])

    # Timestamps used for the hourly binning grid. When requested, they are the
    # ballistically propagated Earth-arrival times (matching the OMNI training
    # convention and the Earth-UT Dst anchor); otherwise the raw L1 measurement
    # times. Values (speed/density, Bz/By) are unchanged — only the time base moves.
    plasma_times, mag_times = propagate_l1_to_earth ?
        _l1_earth_arrival_times(plasma_data, mag_data) :
        (plasma_data.time_tag, mag_data.time_tag)

    # Determine common time range
    t_start = max(minimum(plasma_times), minimum(mag_times))
    t_end = min(maximum(plasma_times), maximum(mag_times))

    # Truncate to requested hours
    t_start = max(t_start, t_end - Hour(hours))

    # Floor the binning grid to the hour so bin starts (t_edges[i], used as the
    # Dst lookup key below) coincide with the hour-floored keys produced by
    # _hourly_dst_lookup. Live SWPC feeds are 1-min cadence, so the earliest
    # t_start is generically not on :00; without this floor the [t0,t1) bins
    # straddle hour boundaries and the observed-Dst anchor never matches.
    t_start = floor(t_start, Hour(1))

    # Create hourly bins
    t_edges = collect(t_start:Hour(1):t_end)
    n_bins = length(t_edges) - 1
    n_bins < 1 && error("Insufficient data: only $(t_end - t_start) available")

    # Hourly averages
    V_hr = fill(NaN, n_bins)
    n_hr = fill(NaN, n_bins)
    Bz_hr = fill(NaN, n_bins)
    By_hr = fill(NaN, n_bins)
    Dst_hr = fill(NaN, n_bins)
    t_hr = Vector{DateTime}(undef, n_bins)

    # Aggregate each feed once. The former per-bin Boolean masks scanned and
    # copied the complete minute-cadence feed for every hour (quadratic work and
    # allocation as the requested window grew).
    _hourly_means!(V_hr, n_hr, plasma_times, plasma_data.speed,
                   plasma_data.density, t_start, min_hourly_samples)
    _hourly_means!(Bz_hr, By_hr, mag_times, mag_data.bz_gsm,
                   mag_data.by_gsm, t_start, min_hourly_samples)
    t_fresh = _latest_covered_common_time(
        plasma_times, plasma_data.speed, mag_times, mag_data.bz_gsm,
        t_start, t_end, min_hourly_samples,
    )
    # Data-age/staleness must be measured in MEASUREMENT time. With propagation,
    # t_fresh is an Earth-arrival time (measurement + L1 transit, ~1 h), i.e. in
    # the future relative to the newest sample. Report the raw L1 measurement time
    # of the very sample that defines t_fresh. Mapping the already coverage-gated
    # stamp back (instead of re-gating on raw L1 hours) cannot fail when the
    # Earth-binned coverage passed: propagation can merge two sparse raw hours into
    # one covered arrival hour.
    t_measured = propagate_l1_to_earth ?
        _measured_time_of_arrival(t_fresh,
                                  plasma_times, plasma_data.speed, plasma_data.time_tag,
                                  mag_times, mag_data.bz_gsm, mag_data.time_tag) :
        t_fresh

    for i in 1:n_bins
        t0 = t_edges[i]
        t_hr[i] = t0

        # Observed Dst for this hour bin (anchoring)
        haskey(dst_lookup, t0) && (Dst_hr[i] = dst_lookup[t0])
    end

    # Fill short gaps (≤3 hours) in measured quantities first.
    for arr in [V_hr, n_hr, Bz_hr, By_hr]
        _interp_short_gaps!(arr, 3)
    end

    # Dynamic pressure recomputed proton-only from interpolated n, V so it keeps
    # the n*V^2 identity (do not interpolate Pdyn independently).
    Pdyn_hr = [dynamic_pressure(n_hr[i], V_hr[i]) for i in 1:n_bins]

    # Pressure-corrected Dst*. When Pdyn is missing (plasma outage) use a
    # physically-defensible pressure — carry the last known Pdyn forward over a
    # short outage, else the climatological quiet-time default — instead of the
    # old +11-only fallback (which implied Pdyn=0 and served outage-hour anchors
    # ~10 nT too shallow). NaN Dst bins leave the forecaster unanchored.
    Dst_star_hr = Vector{Float64}(undef, n_bins)
    last_pdyn = NaN
    last_pdyn_age = PDYN_CARRY_MAX_AGE_H + 1
    for i in 1:n_bins
        if isfinite(Pdyn_hr[i])
            last_pdyn = Pdyn_hr[i]
            last_pdyn_age = 0
        else
            last_pdyn_age = min(last_pdyn_age + 1, PDYN_CARRY_MAX_AGE_H + 1)
        end
        Dst_star_hr[i] = isnan(Dst_hr[i]) ? NaN :
            dst_to_dst_star(Dst_hr[i], resolve_pdyn(Pdyn_hr[i], last_pdyn, last_pdyn_age))
    end

    # Convert to hours from first timestamp
    t_hours = Float64[(t_hr[i] - t_hr[1]) / Hour(1) for i in 1:n_bins]

    # Third return is the newest actual common sample time in an hour meeting the
    # configured coverage floor. A lone recent brownout sample cannot make an old
    # usable driver bin look fresh. The floored t_hr remains the Dst-anchor key.
    # Fourth return is the same freshness stamp in raw measurement time (equal to
    # t_fresh unless propagate_l1_to_earth=true); use it for data-age/staleness.
    return SolarWindData(t_hours, V_hr, Bz_hr, By_hr, n_hr, Pdyn_hr,
                         Dst_hr, Dst_star_hr), t_hr, t_fresh, t_measured
end

# ---------------------------------------------------------------------------
# Operational resilience helpers (testable offline; never hot-applied to the
# running daemon — adoption is left to the user's maintenance window).
# ---------------------------------------------------------------------------

"""
    recover_shadow_state(load_fn, bootstrap_fn)

Resilient persistent-state load. Return `load_fn()`; if it returns `nothing`
(state file absent) or throws (torn/corrupt file), warn and fall back to
`bootstrap_fn()`. Pure: callers inject the two thunks, so the recovery decision
is unit-testable without any filesystem or filter state.
"""
function recover_shadow_state(load_fn, bootstrap_fn)
    st = try
        load_fn()
    catch e
        e isa InterruptException && rethrow()
        @warn "state load failed; re-bootstrapping from history (live drift discarded)" exception=e
        nothing
    end
    return st === nothing ? bootstrap_fn() : st
end

"Default sustained-feed-failure threshold: consecutive failed fetch cycles before tripping."
const DEFAULT_FEED_DEADMAN_THRESHOLD = 6

"""
    feed_deadman_tripped(consecutive_failures; threshold=DEFAULT_FEED_DEADMAN_THRESHOLD)

Sustained-feed-failure dead-man's switch. Returns `true` once `consecutive_failures`
upstream fetch cycles reach `threshold`, signalling the forecaster should stop
issuing fresh forecasts rather than extrapolate on stale inputs. Pure predicate.
"""
function feed_deadman_tripped(consecutive_failures::Integer;
                              threshold::Integer=DEFAULT_FEED_DEADMAN_THRESHOLD)
    threshold >= 1 || throw(ArgumentError("threshold must be >= 1"))
    consecutive_failures >= 0 || throw(ArgumentError("consecutive_failures must be >= 0"))
    return consecutive_failures >= threshold
end
