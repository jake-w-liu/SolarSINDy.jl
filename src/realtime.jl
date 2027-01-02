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

# Keep the verification filter independent of forecast support.
const DST_SENTINEL_ABS = 9000.0

# WDC Kyoto reserves 9999 for a missing hourly index
# (https://wdc.kugi.kyoto-u.ac.jp/dstae/format/dstformat.html).
# A provider can reserve other codes. Here -999 is inside the forecast
# history's supported range. DstNow has a separate input contract.
function _usable_dst_anchor(v)
    lo, hi = StormForecaster.VALID_RANGE[end]
    return v isa Real && !(v isa Bool) && isfinite(v) && v != 9999 && lo <= v <= hi
end

# Minimum finite 1-min samples for an hour bin to count as a measured hourly
# average. The RTSW feed is 1-min cadence (≈60 samples/hour), so 10 is ≈17%
# coverage: it rejects feed-brownout hours where 1–9 noisy minutes would
# otherwise masquerade as the whole hour's average (the model was trained on
# ≈60-min OMNI hourly means) while still admitting legitimately partial boundary
# hours (a live sample showed ≥13 samples in every real hour).
const MIN_HOURLY_DRIVER_SAMPLES = 10
const RTSW_SPEED_RANGE = (50.0, 5.0e3)
const RTSW_DENSITY_RANGE = (0.0, 1.0e3)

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
    return _l1_earth_arrival_times(plasma.time_tag, plasma.speed, mag.time_tag)
end

# Specialize on the columns once. Reading numbers by way of an
# untyped table inside the minute loop boxes every transit time.
function _l1_earth_arrival_times(ptimes, pspeed, mtimes)
    p_earth = Vector{DateTime}(undef, length(ptimes))
    for j in eachindex(ptimes, pspeed)
        speed = isfinite(pspeed[j]) ? pspeed[j] : 400.0
        p_earth[j] = ptimes[j] + Millisecond(_l1_transit_ms(speed))
    end
    m_earth = Vector{DateTime}(undef, length(mtimes))
    if isempty(ptimes)
        # No plasma speeds to propagate the field; leave mag times unshifted.
        copyto!(m_earth, mtimes)
        return p_earth, m_earth
    end
    _field_arrivals!(m_earth, mtimes, ptimes, pspeed)
    return p_earth, m_earth
end

# Walk the two sorted time axes once. A missing speed may accompany
# a valid density, but cannot determine when a field sample arrives.
function _field_arrivals!(out, mtimes, ptimes, pspeed)
    k = findfirst(isfinite, pspeed)
    if isnothing(k)
        lag = Millisecond(_l1_transit_ms(400.0))
        for j in eachindex(out, mtimes)
            out[j] = mtimes[j] + lag
        end
        return out
    end
    later = findnext(isfinite, pspeed, k + 1)
    for j in eachindex(out, mtimes)
        t = mtimes[j]
        # Retain the later observation on an exact tie.
        while !isnothing(later) && abs(ptimes[later] - t) <= abs(ptimes[k] - t)
            k = later
            later = findnext(isfinite, pspeed, k + 1)
        end
        out[j] = t + Millisecond(_l1_transit_ms(pspeed[k]))
    end
    return out
end

const SWPC_RESPONSE_LIMIT = 16 * 1024 * 1024

# A retry counts one request. A redirect would silently spend another
# request and could bypass the selected primary or fallback feed. Bound
# the transfer time, plain response and decompressed response separately.
function _get_swpc(http_get,url,buffer::Vector{UInt8})
    resize!(buffer,SWPC_RESPONSE_LIMIT)
    return http_get(url;connect_timeout=15,read_idle_timeout=30,request_timeout=60,
                    retries=0,redirect=false,cookies=false,response_stream=buffer,
                    max_decompressed_size=SWPC_RESPONSE_LIMIT)
end

# NOAA sometimes adds NUL bytes after the end of a file, 406 of them in one of 478 files that were
# kept in December 2026. Everything before them is complete.
without_padding(text::AbstractString) = String(rstrip(text, '\0'))

function _swpc_json_body(data)
    n = if data isa AbstractString
        ncodeunits(data)
    elseif data isa AbstractVector{UInt8}
        length(data)
    else
        throw(ArgumentError("expected a text or byte response from SWPC"))
    end
    n<=SWPC_RESPONSE_LIMIT || throw(ArgumentError("oversize SWPC response"))
    # Injected transports can return storage they intend to reuse.
    # Never take ownership of that storage through String(::Vector).
    raw = data isa AbstractString ? data : String(copy(data))
    isvalid(raw) || throw(ArgumentError("SWPC response is not valid UTF-8"))
    return without_padding(raw)
end

function _fetch_swpc_json(url::String;
                          max_retries::Int=DEFAULT_SWPC_MAX_RETRIES,
                          retry_delay_sec::Real=DEFAULT_SWPC_RETRY_DELAY_SEC,
                          http_get::Function=HTTP.get,
                          decode::Function=identity,
                          utc_clock::Union{Nothing,Function}=nothing,
                          fallback_url::Union{Nothing,String}=nothing)
    max_retries >= 1 || throw(ArgumentError("max_retries must be >= 1"))
    isfinite(retry_delay_sec) && retry_delay_sec >= 0 ||
        throw(ArgumentError("retry_delay_sec must be finite and nonnegative"))

    # Opt-in secondary vendor: only when fallback_url is supplied do we try a second
    # source after the primary exhausts its retries. Default nothing => unchanged behavior.
    urls = fallback_url === nothing ? (url,) : (url, fallback_url)
    last_error = nothing
    buffer = UInt8[]
    for (ui, u) in enumerate(urls)
        for attempt in 1:max_retries
            try
                resp = _get_swpc(http_get,u,buffer)
                received = isnothing(utc_clock) ? nothing : (utc_clock()::DateTime)
                status = getproperty(resp, :status)
                status == 200 || error("HTTP status $status")
                # NOAA RTSW occasionally emits bare NaN tokens for missing measurements.
                # `allownan` reads this non-standard form, and the physical bounds of the fields
                # below still reject every non-finite driver before it reaches a model.
                body = _swpc_json_body(getproperty(resp, :body))
                raw = JSON.parse(body; allownan=true, duplicate_keys=:error)
                raw isa AbstractVector && length(raw) >= 2 || error("response has no data rows")
                # An HTTP 200 can be an outage, e.g. every row is a fill
                # value. Validate before consuming the retry/fallback budget.
                return isnothing(received) ? decode(raw) : decode(raw;received)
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

# A forecast must not use a record from after its receipt. Such records do
# occur: the clock of the computer can be slow by minutes, and one record can
# carry a wrong time. They are left out, and the others stay in use. When many
# of them lie far ahead, the clock itself is wrong and every forecast would be
# made for a wrong hour, so the page is rejected. Check each usable time before
# removing duplicate rows or truncating the original fraction to a DateTime.
const FUTURE_RECORD_LIMIT = Minute(15)
const FUTURE_RECORDS_REJECTED = 10
mutable struct FutureRecords
    product::String
    count::Int
    far::Int
end
FutureRecords(product) = FutureRecords(product, 0, 0)
function _follows_receipt!(ahead::FutureRecords, t, tag, received)
    isnothing(received) && return false
    t > received || (t == received && occursin(r"\.\d{3}\d*[1-9]", string(tag))) || return false
    ahead.count += 1
    ahead.far += t > received + FUTURE_RECORD_LIMIT
    return true
end
function _check_future_records(ahead::FutureRecords, remaining::Int)
    ahead.count == 0 && return nothing
    remaining == 0 && throw(ArgumentError("$(ahead.product) timestamp follows receipt"))
    ahead.far >= FUTURE_RECORDS_REJECTED && throw(ArgumentError(
        "$(ahead.far) $(ahead.product) records lie more than $(Dates.value(FUTURE_RECORD_LIMIT)) minutes ahead of the computer's clock"))
    _notice_due(ahead.product) && @warn "$(ahead.product) records from after the receipt were left out" records=ahead.count
    return nothing
end
# A clock that is slow stays slow. The monitor polls every few minutes, so it repeats such a notice once an hour.
const LAST_NOTICE = Dict{String,Float64}()
const LAST_NOTICE_LOCK = ReentrantLock()
function _notice_due(key; every=3600.0)
    lock(LAST_NOTICE_LOCK) do
        t = time()
        0 <= t - get(LAST_NOTICE, key, -Inf) < every && return false
        LAST_NOTICE[key] = t
        return true
    end
end

# RTSW publishes one record per UTC minute. Equal retransmissions
# keep their earliest original tag, even if the clock jittered.
# A disagreement within a minute removes the entire slot. Supplied
# tables can have other cadences and retain exact timestamp handling.
function _ordered_measurements(data::DataFrame; rtsw::Bool=false)
    rows = issorted(data.time_tag) ? data : sort(data, :time_tag)
    times = rows.time_tag
    slot(t) = rtsw ? floor(t,Minute) : t
    all(i -> slot(times[i]) != slot(times[i-1]), 2:length(times)) && return rows
    keep = trues(length(times))
    columns = filter(!=(:time_tag), propertynames(rows))
    first = 1
    copied = false
    for i in 2:length(times)
        if slot(times[i]) == slot(times[first])
            keep[i] = false
            keep[first] || continue
            for c in columns
                x, y = rows[first,c], rows[i,c]
                isequal(x,y) && continue
                if x isa Real && y isa Real && iszero(x) && iszero(y)
                    # A rounded zero can be signed on the wire. Resolve
                    # it deterministically without changing caller data.
                    if !copied
                        rows = copy(rows)
                        copied = true
                    end
                    rows[first,c] = zero(x)
                else
                    keep[first] = false
                    break
                end
            end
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
                             utc_clock::Union{Nothing,Function}=nothing,
                             max_retries::Int=DEFAULT_SWPC_MAX_RETRIES,
                             retry_delay_sec::Real=DEFAULT_SWPC_RETRY_DELAY_SEC,
                             http_get::Function=HTTP.get,
                             fallback_url::Union{Nothing,String}=nothing)
    return _fetch_swpc_json(url;
        decode=_swpc_plasma_rows, utc_clock=utc_clock,
        max_retries=max_retries,
        retry_delay_sec=retry_delay_sec,
        http_get=http_get,
        fallback_url=fallback_url,
    )
end

function _swpc_plasma_rows(raw; received=nothing)
    time_tag = DateTime[]; density = Float64[]; speed = Float64[]; temperature = Float64[]
    ahead = FutureRecords("plasma")
    for obj in raw
        _rtsw_usable(obj) || continue
        t = _rtsw_time(obj); t === nothing && continue
        V = _rtsw_num(obj, :proton_speed; lo=first(RTSW_SPEED_RANGE), hi=last(RTSW_SPEED_RANGE))
        n = _rtsw_num(obj, :proton_density; lo=first(RTSW_DENSITY_RANGE), hi=last(RTSW_DENSITY_RANGE))
        (isfinite(V) && isfinite(n)) || continue        # need both for Pdyn = k n V^2
        _follows_receipt!(ahead,t,obj[:time_tag],received) && continue
        push!(time_tag, t); push!(speed, V); push!(density, n)
        push!(temperature, _rtsw_num(obj, :proton_temperature; lo=0.0, hi=1.0e9))
    end
    _check_future_records(ahead,length(time_tag))
    df = _ordered_measurements(DataFrame(; time_tag, density, speed, temperature); rtsw=true)
    isempty(df) && error("RTSW wind feed returned no active physically-valid rows")
    return df
end

"""
    fetch_swpc_mag(; url=SWPC_MAG_URL, max_retries=3)

Fetch real-time IMF (Bx, By, Bz, Bt) from the NOAA SWPC RTSW magnetometer product
(`rtsw_mag_1m.json`, an array of named-key objects). Keeps only the currently-active L1
source and rows whose known GSM components fit within the 500 nT field limit and, when
present, the reported Bt with a 5% plus 1 nT allowance. Invalid magnitudes and malformed
components exclude a reading. A missing optional component is stored as
NaN (downstream driver averaging tolerates it). Returns a chronologically sorted DataFrame with
columns: time_tag, bx_gsm, by_gsm, bz_gsm, bt.
"""
function fetch_swpc_mag(; url::String=SWPC_MAG_URL,
                          utc_clock::Union{Nothing,Function}=nothing,
                          max_retries::Int=DEFAULT_SWPC_MAX_RETRIES,
                          retry_delay_sec::Real=DEFAULT_SWPC_RETRY_DELAY_SEC,
                          http_get::Function=HTTP.get,
                          fallback_url::Union{Nothing,String}=nothing)
    return _fetch_swpc_json(url;
        decode=_swpc_mag_rows, utc_clock=utc_clock,
        max_retries=max_retries,
        retry_delay_sec=retry_delay_sec,
        http_get=http_get,
        fallback_url=fallback_url,
    )
end

# Missing components carry no constraint. An out-of-range component
# is evidence that the vector is invalid, even when Bz alone looks
# plausible. Distinguish these cases before applying the norm bound.
function _rtsw_field(obj,key,bounds)
    x = get(obj,key,nothing)
    (x === nothing || (x isa AbstractFloat && isnan(x))) && return NaN
    x isa AbstractString && lowercase(strip(x)) in ("","nan","null") && return NaN
    v = _parse_swpc_float(x)
    return first(bounds) <= v <= last(bounds) ? v : nothing
end

function _swpc_mag_rows(raw; received=nothing)
    time_tag = DateTime[]; bx_gsm = Float64[]; by_gsm = Float64[]; bz_gsm = Float64[]; bt = Float64[]
    ahead = FutureRecords("field")
    for obj in raw
        _rtsw_usable(obj) || continue
        t = _rtsw_time(obj); t === nothing && continue
        bounds = StormForecaster.VALID_RANGE
        bz = _rtsw_num(obj, :bz_gsm; lo=first(bounds[3]), hi=last(bounds[3]))
        isfinite(bz) || continue
        bx = _rtsw_field(obj,:bx_gsm,bounds[1])
        by = _rtsw_field(obj,:by_gsm,bounds[2])
        b = _rtsw_field(obj,:bt,bounds[4])
        (isnothing(bx) || isnothing(by) || isnothing(b)) && continue
        # The known components alone give a lower bound on the vector
        # length. If Bt is missing, only the instrument range applies.
        StormForecaster.field_vector_ok(isfinite(bx) ? bx : 0., isfinite(by) ? by : 0.,
                                        bz, isfinite(b) ? b : Inf) || continue
        _follows_receipt!(ahead,t,obj[:time_tag],received) && continue
        push!(time_tag, t); push!(bz_gsm, bz)
        push!(bx_gsm, bx); push!(by_gsm, by); push!(bt, b)
    end
    _check_future_records(ahead,length(time_tag))
    df = _ordered_measurements(DataFrame(; time_tag, bx_gsm, by_gsm, bz_gsm, bt); rtsw=true)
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
                          utc_clock::Union{Nothing,Function}=nothing,
                          max_retries::Int=DEFAULT_SWPC_MAX_RETRIES,
                          retry_delay_sec::Real=DEFAULT_SWPC_RETRY_DELAY_SEC,
                          http_get::Function=HTTP.get)
    return _fetch_swpc_json(url;
        decode=_swpc_dst_rows, utc_clock=utc_clock,
        max_retries=max_retries,
        retry_delay_sec=retry_delay_sec,
        http_get=http_get,
    )
end

_dst_value(r,key,name) = get(r,key,get(r,name,nothing))
_dst_value(r::AbstractDict{String},key,name) = get(r,name,nothing)
function _swpc_dst_rows(raw; require_hour_starts::Bool=false, received=nothing)
    # The Kyoto Dst product is served as an array of OBJECTS with ISO-8601 timestamps,
    #   [{"time_tag":"2026-06-14T05:00:00","dst":-15}, ...],
    # NOT the header + array-of-arrays format the plasma/mag feeds use. Parse the object
    # form, while tolerating a legacy array-of-arrays form (with or without a header row)
    # and both the ISO `T` and space timestamp separators.
    times = DateTime[]
    dst = Float64[]
    observed = Dict{DateTime,Float64}()
    ambiguous = Set{DateTime}()
    ahead = FutureRecords("Dst")
    time_column, dst_column, width = 1, 2, 2
    for (i,r) in enumerate(raw)
        tt = nothing; dv = nothing
        if r isa AbstractVector
            # A legacy table without a header has exactly two columns.
            # A declared header can place Dst elsewhere, for example
            # after a quality code that is itself a plausible Dst value.
            if i==1 && !isempty(r) && all(x->x isa AbstractString,r) &&
               isnothing(_parse_swpc_time(first(r))) &&
               (length(r)<2 || !isfinite(_parse_swpc_float(r[2])))
                labels = lowercase.(strip.(r))
                time_column = findfirst(==("time_tag"),labels)
                dst_column = findfirst(==("dst"),labels)
                !isnothing(time_column) && !isnothing(dst_column) && allunique(labels) ||
                    throw(ArgumentError("expected unique time_tag and dst columns"))
                width = length(labels)
                continue
            end
            any(x->x isa AbstractString && lowercase(strip(x))=="time_tag",r) &&
                throw(ArgumentError("unexpected Dst header"))
            length(r)<2 && continue
            length(r)==width || throw(ArgumentError("unexpected Dst row width"))
            tt = r[time_column]; dv = r[dst_column]
        elseif r isa AbstractDict
            tt = _dst_value(r,:time_tag,"time_tag")
            dv = _dst_value(r,:dst,"dst")
        end
        tt === nothing && continue
        t = _parse_swpc_time(String(string(tt)))
        t === nothing && continue
        v = _parse_swpc_float(dv)
        _usable_dst_anchor(v) || continue
        _follows_receipt!(ahead,t,tt,received) && continue
        h = floor(t,Hour)
        # Check each usable tag before collapsing equal copies. A nonzero
        # fraction smaller than one millisecond is lost in DateTime.
        if require_hour_starts && (t != h || occursin(r"\.0*[1-9]",string(tt)))
            throw(ArgumentError("expected Dst hour starts"))
        end
        # A single response does not provide a revision order, so the order of
        # the rows cannot settle a conflict. It costs only its own hour. A page
        # that is kept as evidence must have none.
        if haskey(observed,h)
            observed[h] == v && continue
            require_hour_starts && throw(ArgumentError("conflicting Kyoto Dst values for $h"))
            push!(ambiguous,h)
            continue
        end
        observed[h] = v
        push!(times, t)
        push!(dst, v)
    end
    if !isempty(ambiguous)
        _notice_due("Dst conflict") && @warn "Kyoto Dst hours with two different values were left out" hours=sort!(collect(ambiguous))
        keep = map(t -> !(floor(t,Hour) in ambiguous), times)
        times, dst = times[keep], dst[keep]
    end
    _check_future_records(ahead,length(times))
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
    isascii(str) || return nothing
    m = match(r"\A(\d{4}-\d\d-\d\d[T ](?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d)(?:\.(\d+))?Z?\z", str)
    m === nothing && return nothing
    base = m.captures[1]
    parsed = if codeunit(base,11) == UInt8('T')
        tryparse(DateTime, base, dateformat"yyyy-mm-ddTHH:MM:SS")
    else
        tryparse(DateTime, base, dateformat"yyyy-mm-dd HH:MM:SS")
    end
    (parsed === nothing || year(parsed)==0) && return nothing
    fraction = m.captures[2]
    fraction === nothing && return parsed
    digits = first(fraction, min(length(fraction), 3))
    return parsed + Millisecond(parse(Int, rpad(digits, 3, '0')))
end

if Base.generating_output()
    precompile(_parse_swpc_time, (String,))
    for T in (Int,Float64,String)
        precompile(_parse_swpc_float, (T,))
    end
end

"""
    _hourly_dst_lookup(dst_times, dst_vals)

Build a Dict mapping each observed Dst timestamp (floored to the hour) to its
value. Conflicting copies of one hour exclude that hour.
Non-finite entries are dropped. Values outside forecast support are
rejected with a warning.
"""
function _hourly_dst_lookup(dst_times, dst_vals)
    length(dst_times) == length(dst_vals) || throw(DimensionMismatch(
        "Dst timestamp count $(length(dst_times)) does not match value count $(length(dst_vals))"
    ))
    lookup = Dict{DateTime,Float64}()
    n_rejected = 0
    ambiguous = Set{DateTime}()
    for (t, v) in zip(dst_times, dst_vals)
        dt = t isa DateTime ? t : DateTime(String(t))
        v isa Real && !(v isa Bool) && isfinite(v) || continue
        val = Float64(v)
        if !_usable_dst_anchor(val)
            n_rejected += 1
            continue
        end
        h = floor(dt,Hour)
        h in ambiguous && continue
        if haskey(lookup,h) && lookup[h] != val
            delete!(lookup,h)
            push!(ambiguous,h)
        else
            lookup[h] = val
        end
    end
    isempty(ambiguous) ||
        @warn "dropped $(length(ambiguous)) ambiguous Dst hour(s)" maxlog=1
    n_rejected > 0 &&
        @warn "dropped $n_rejected Dst value(s) outside forecast support" maxlog=1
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

# Follow each product's latest eligible arrival in the covered hour
# back to L1. A faster parcel can arrive with an older measurement
# from the other stream. Only the older of the two raw timestamps
# certifies common freshness. Never re-gate coverage on raw hours.
function _measured_time_of_arrival(t_arrival::DateTime,
                                   plasma_arrival::AbstractVector{<:DateTime},
                                   plasma_speed::AbstractVector{<:Real},
                                   plasma_raw::AbstractVector{<:DateTime},
                                   mag_arrival::AbstractVector{<:DateTime},
                                   mag_bz::AbstractVector{<:Real},
                                   mag_raw::AbstractVector{<:DateTime})
    stop = floor(t_arrival,Hour) + Hour(1)
    t_end = min(maximum(plasma_arrival), maximum(mag_arrival))
    function latest(arrival,value,raw)
        best = nothing
        for i in eachindex(arrival,value,raw)
            t_arrival <= arrival[i] < stop && arrival[i] <= t_end && isfinite(value[i]) || continue
            candidate = (arrival[i],raw[i])
            (best === nothing || candidate > best) && (best = candidate)
        end
        best === nothing && throw(ArgumentError("missing product in the covered arrival hour"))
        return best
    end
    p, tp = latest(plasma_arrival,plasma_speed,plasma_raw)
    m, tm = latest(mag_arrival,mag_bz,mag_raw)
    min(p,m) == t_arrival || throw(ArgumentError("inconsistent common arrival time"))
    return min(tp,tm)
end

# Normalize only supplied channels. A nullable Julia column can contain
# valid measurements even if its element type includes Missing. Preserve
# the original numeric precision when comparing retransmissions.
function _supplied_driver(values, bounds)
    lo, hi = bounds
    valid(x) = x isa Real && !(x isa Bool) && lo <= x <= hi
    if eltype(values) <: Real && all(v -> valid(v) || isnan(v), values)
        return values
    end
    T = Base.nonmissingtype(eltype(values))
    U = T <: Real ? Union{T,Float64} : Real
    out = Vector{U}(undef,length(values))
    for i in eachindex(values)
        x = values[i]
        x isa Union{Real,Missing,Nothing} ||
            throw(ArgumentError("expected numeric solar wind readings or missing values"))
        out[i] = valid(x) ? x : NaN
    end
    return out
end

# These are the two components used by this forecast. Their combined
# magnitude is a lower bound even when the third component is unknown.
function _check_supplied_field(data, by, bz)
    function inconsistent(i)
        yi, zi = by[i], bz[i]
        isfinite(yi) && isfinite(zi) &&
            !StormForecaster.field_vector_ok(0.,Float64(yi),Float64(zi),Inf)
    end
    inds = eachindex(by,bz)
    any(inconsistent,inds) || return data
    rows = copy(data; copycols=false)
    y = Vector{Union{Float64,eltype(by)}}(by)
    z = Vector{Union{Float64,eltype(bz)}}(bz)
    for i in inds
        if inconsistent(i)
            y[i] = z[i] = NaN
        end
    end
    rows[!,:by_gsm] = y
    rows[!,:bz_gsm] = z
    return rows
end

function _supplied_measurements(data, channels, product, received)
    hasproperty(data,:time_tag) && all(c -> hasproperty(data,first(c)),channels) ||
        throw(ArgumentError("$product data is missing required columns"))
    times = data.time_tag
    eltype(times) <: DateTime || all(t -> t isa DateTime,times) ||
        throw(ArgumentError("$product timestamps must be DateTime values"))
    # Before sorting or discarding conflicts, check every original
    # timestamp against the clock captured on entry.
    if !isnothing(received) && any(t -> t > received,times)
        throw(ArgumentError("$product timestamp follows receipt"))
    end
    rows = data
    if !(eltype(times) <: DateTime)
        rows = copy(data; copycols=false)
        rows[!,:time_tag] = Vector{DateTime}(times)
    end
    for (name, bounds) in channels
        original = data[!,name]
        checked = _supplied_driver(original,bounds)
        if checked !== original
            rows === data && (rows = copy(data; copycols=false))
            rows[!,name] = checked
        end
    end
    return _ordered_measurements(rows)
end

"""
    fetch_realtime_solar_wind(; hours=168, min_hourly_samples=MIN_HOURLY_DRIVER_SAMPLES, utc_clock=nothing)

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
driver bins share the time base of the OMNI2 training data and the Kyoto Dst
anchor. The field uses the nearest finite plasma speed, taking the later
measurement in a tie. A plasma sample without a speed uses 400 km/s
for its own transit. The operational monitor enables propagation. The default
`false` keeps the supplied timestamps.

Returns `(swd, t_hr, t_fresh, t_measured)`: `t_fresh` is the newest covered common
sample time on the binning time base (Earth-arrival when propagated), and
`t_measured` is the earlier raw L1 timestamp of the two products' latest eligible
arrivals in that hour. Use it to check the age of the common measurements.
Supply a UTC callback `utc_clock` returning a `DateTime` to check each
download against its own completion time. Records from after that time are left
out before duplicate removal, including fractions below a millisecond. The
response fails when nothing remains or when ten or more of them lie over 15
minutes ahead, because then the clock of the computer is wrong.
Supplied tables require `DateTime` timestamps and numeric driver columns.
A `missing`, `nothing`, Boolean, nonfinite or out-of-range reading is a gap
in that channel. The ranges are 50–5000 km/s for speed, 0–1000 cm⁻³ for
density and −500 to 500 nT for each field component. If the combined
magnitude of By and Bz exceeds 500 nT, both are unusable. Every supplied
timestamp must already be available on entry. The live monitor supplies
its clock. Replay may provide a historical clock or omit the check for
pre-censored inputs.
"""
function fetch_realtime_solar_wind(; hours::Int=168,
                                    plasma::Union{Nothing,DataFrame}=nothing,
                                    mag::Union{Nothing,DataFrame}=nothing,
                                    dst::Union{Nothing,Tuple}=nothing,
                                    min_hourly_samples::Int=MIN_HOURLY_DRIVER_SAMPLES,
                                    propagate_l1_to_earth::Bool=false,
                                    max_retries::Int=DEFAULT_SWPC_MAX_RETRIES,
                                    retry_delay_sec::Real=DEFAULT_SWPC_RETRY_DELAY_SEC,
                                    http_get::Function=HTTP.get,
                                    utc_clock::Union{Nothing,Function}=nothing)
    hours >= 1 || throw(ArgumentError("hours must be at least 1"))
    min_hourly_samples >= 1 ||
        throw(ArgumentError("min_hourly_samples must be at least 1"))
    max_retries >= 1 || throw(ArgumentError("max_retries must be at least 1"))
    isfinite(retry_delay_sec) && retry_delay_sec >= 0 ||
        throw(ArgumentError("retry_delay_sec must be finite and nonnegative"))
    # Supplied tables are already present when the call starts. Their
    # cutoff cannot advance during a transfer of another product.
    supplied = !isnothing(plasma) || !isnothing(mag) || !isnothing(dst)
    received = supplied && !isnothing(utc_clock) ? (utc_clock()::DateTime) : nothing
    if plasma !== nothing
        plasma = _supplied_measurements(plasma, ((:speed,RTSW_SPEED_RANGE),
            (:density,RTSW_DENSITY_RANGE)), "plasma", received)
        nrow(plasma) >= 1 || throw(ArgumentError("plasma data is empty"))
    end
    if mag !== nothing
        bounds = StormForecaster.FIELD_COMPONENT_RANGE
        mag = _supplied_measurements(mag, ((:bz_gsm,bounds),(:by_gsm,bounds)),
                                     "magnetic-field", received)
        mag = _check_supplied_field(mag,mag.by_gsm,mag.bz_gsm)
        nrow(mag) >= 1 || throw(ArgumentError("magnetic-field data is empty"))
    end
    if !isnothing(received) && dst !== nothing
        for time in dst[1]
            t = time isa DateTime ? time : DateTime(String(time))
            t <= received || throw(ArgumentError("Dst timestamp follows receipt"))
        end
    end
    plasma_data = plasma === nothing ? fetch_swpc_plasma(;
        utc_clock=utc_clock,
        max_retries=max_retries,
        retry_delay_sec=retry_delay_sec,
        http_get=http_get,
    ) : plasma
    mag_data = mag === nothing ? fetch_swpc_mag(;
        utc_clock=utc_clock,
        max_retries=max_retries,
        retry_delay_sec=retry_delay_sec,
        http_get=http_get,
    ) : mag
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
    # The later raw measurement cannot make the other product fresh.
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
    # The fourth return bounds freshness on both raw measurement clocks.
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
