# Minute series are aligned to the start of a UTC minute. Retain the newest
# finite revision received by issue and reject incompatible simultaneous copies.
function station_pages(pages, origin, issue, parameters)
    n = minutes(issue, origin)
    readings = Dict{String,Vector{Float64}}()
    updated = Dict{String,Vector{DateTime}}()
    for (receipt, i) in receipts(pages, origin, issue)
        page = pages[i]
        name = item(page,:station)
        name isa AbstractString || throw(ArgumentError("invalid observatory"))
        name = uppercase(strip(name))
        name == "DST4" || name in parameters.stations || throw(ArgumentError("unrecognized observatory"))
        start = utc(item(page,:first))
        floor(start,Minute) == start || throw(ArgumentError("observations must start on a minute"))
        offset = minutes(start,origin)
        values = column(page,:values)
        stop = min(length(values), minutes(receipt,origin) - offset)
        first = max(1,1-offset)
        first > stop && continue
        x = get!(() -> fill(NaN,n), readings, name)
        seen = get!(() -> fill(typemin(DateTime),n), updated, name)
        for k in first:stop
            value = D.reading(values[k])
            isfinite(value) || continue
            j = offset + k
            seen[j] == receipt && x[j] != value &&
                throw(ArgumentError("conflicting $name minute values in one receipt"))
            x[j] = value
            seen[j] = receipt
        end
    end
    return readings, pop!(readings, "DST4", nothing)
end

# This record can be retained by a caller. It must never be backdated
# when a page arrives late, even if it refers to the same Dst hour.
struct StationStart
    received::DateTime
    hour::DateTime
    value::Float64
    sd::Float64
    bins::Vector{Float64}
    stations::Vector{String}
    parameters_sha256::String
    content_sha256::String
    function StationStart(received,hour,value,sd,bins,stations,digest)
        data = convert(Vector{Float64},bins)
        names = convert(Vector{String},stations)
        new(received,hour,value,sd,data,names,digest,cache_digest(data,names))
    end
end

function station_start(config, pages, origin, issue, store)
    par = config.parameters
    isnothing(par) && return nothing, "disabled", ()
    observations, dst4 = station_pages(pages, origin, issue, par)
    isempty(observations) && return nothing, "no stations", ()
    # Regression caches hold mutable weights. Isolate each request,
    # sharing only the checked coefficients across requests.
    local_par = D.Parameters(par.stations,par.core,par.glat,par.lon,par.scalar,
                             par.array,Dict{Any,Any}(),ReentrantLock())
    estimate, refused = D.checked_nowcast(local_par, issue, origin, observations, store; dst4)
    estimate.status == "ok" || return nothing, estimate.status, refused
    level, sd = estimate.last.value, estimate.last.sd
    isfinite(level) && S.VALID_RANGE[end][1] <= level <= S.VALID_RANGE[end][2] &&
        isfinite(sd) && sd >= 0 || return nothing, "invalid station estimate", ()
    hour = floor(issue, Hour) - Hour(1)
    # Match the five-minute station means in start_values.jl. Keep the
    # current partial hour, with at least two readings per full bin.
    begin_at = minutes(hour, origin)
    stop_at = minutes(issue, origin) - S.STEP_MINUTES
    bins = fill(NaN, fld(stop_at - begin_at, S.STEP_MINUTES))
    length(estimate.minutes) == length(estimate.index_dst) || error("station clock mismatch")
    for k in eachindex(bins)
        start = begin_at + S.STEP_MINUTES * (k-1)
        total = 0.
        n = 0
        for t in start:start+S.STEP_MINUTES-1
            t in estimate.minutes || continue
            x = estimate.index_dst[t - first(estimate.minutes) + 1]
            isfinite(x) || continue
            total += x
            n += 1
        end
        n >= 2 && (bins[k] = total/n)
    end
    return StationStart(issue,hour,level,sd,bins,copy(estimate.stations),config.parameters_sha256), "ok", refused
end

function ground_history(config, store, origin, issue, known, start, previous; refused=())
    n = minutes(issue, origin)
    index = fill(NaN, n ÷ S.STEP_MINUTES)
    dst = fill(NaN, n ÷ 60)
    for (t, (value, seen)) in store.values
        t + Hour(1) <= issue && minutes(seen,t) >= D.MATURE_MIN || continue
        k = minutes(t,origin) ÷ 60
        dst[k+1] = value
    end
    # As in DstNow, apply the stuck-feed check to mature values only.
    # A repeated timestamped fill cannot refresh the six-hour gate or
    # supersede a valid station estimate.
    D.drop_stuck!(dst,D.VALUE_SAME)
    # Apply the station screen in the same order as DstNow, after
    # checking for a stuck page. A previous station estimate may
    # supply the hour until a reliable revision arrives.
    for position in refused
        dst[position] = NaN
    end
    mature = isfinite.(dst)
    last = something(findlast(mature), S.NO_HOUR+1)-1
    estimated = nothing
    # Repeated issues within one hour refine the previous hour. Use the
    # latest available snapshot. Never overwrite a mature hourly reading.
    bytime = Dict{DateTime,StationStart}()
    function accept(x)
        x isa StationStart || throw(ArgumentError("expected a station estimate"))
        origin <= x.hour && x.received <= issue || return
        verify_start(x)
        x.parameters_sha256 == config.parameters_sha256 || throw(ArgumentError("station parameters changed"))
        floor(x.received,Minute(S.STEP_MINUTES)) == x.received &&
            floor(x.received,Hour) - Hour(1) == x.hour &&
            allunique(x.stations) && all(in(config.parameters.stations),x.stations) &&
            all(b -> isnan(b) || isfinite(S.valid_value(b,S.VALID_RANGE[9])),x.bins) &&
            length(x.bins) == fld(minutes(x.received,x.hour),S.STEP_MINUTES)-1 &&
            isfinite(x.value) && S.VALID_RANGE[end][1] <= x.value <= S.VALID_RANGE[end][2] &&
            isfinite(x.sd) && x.sd >= 0 || throw(ArgumentError("invalid station history"))
        old = get(bytime,x.received,nothing)
        if old !== nothing && !(old.value == x.value && old.sd == x.sd &&
                                isequal(old.bins,x.bins) && old.stations == x.stations)
            throw(ArgumentError("conflicting station estimates"))
        end
        bytime[x.received] = x
    end
    foreach(accept, previous)
    isnothing(start) || accept(start)
    ordered = sort!(collect(values(bytime)); by=x -> x.received)
    for x in ordered
        k = minutes(x.hour,origin) ÷ 60
        i = S.STEPS_PER_HOUR*k
        copyto!(index,i+1,x.bins,1,length(x.bins))
        if !mature[k+1]
            dst[k+1] = x.value
            if k >= last
                last, estimated = k, x
            end
        end
    end
    return index, dst, estimated, ordered
end

# A later estimate can replace some or all of an earlier estimate's bins.
# Recover the author of the last valid bin from the same order as copyto!.
function station_for_bin(ordered, origin, bin)
    bin == S.NO_DATA && return nothing
    for x in Iterators.reverse(ordered)
        position = bin - minutes(x.hour,origin) ÷ S.STEP_MINUTES
        1 <= position <= length(x.bins) && return x
    end
    error("station index has no source")
end
