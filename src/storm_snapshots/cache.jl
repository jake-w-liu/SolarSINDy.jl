# Freeze a history prefix by receipt, not by measurement time. A later
# delivery may revise any minute, including one from a preceding day.
struct WindCache{W,R<:AbstractDict{String,S.SensorRecords}}
    origin::DateTime
    through::DateTime
    capacity::Int
    receipt_prefix::Union{Nothing,String}
    records::R
    positions::Vector{Position}
    prefix::W
    state::S.SnapshotState
    accepted::Int
    skipped::Int
    content_sha256::String
    function WindCache(origin,through,capacity,receipt_prefix,records,positions,prefix,state,accepted,skipped)
        digest = wind_digest(records,positions,prefix,state)
        new{typeof(prefix),typeof(records)}(origin,through,capacity,receipt_prefix,records,
                                           positions,prefix,state,accepted,skipped,digest)
    end
end

"""
    prepare_wind_cache(day::Date, pages; through=day-Day(1), ace_positions=())

Reuse wind pages on one UTC forecast day. Pass all pages received through
midnight at the start of `through`. For each subsequent request, pass the
remaining pages received after that boundary, including revisions. An
overlap of receipt times is an error. Measurements may overlap freely.
The default works even at 00:00 UTC. Setting `through=day` works from
00:05 onward. The cache can be shared by independent calls and is never
updated in place. Rebuild it on a new forecast day. Optional
`ace_positions` use the same receipt boundary as the wind pages.
"""
function prepare_wind_cache(day::Date, pages; through::Date=day-Day(1), ace_positions=())
    1 <= year(day) <= 9999 && 1 <= year(through) <= 9999 ||
        throw(ArgumentError("invalid wind cache dates"))
    origin = DateTime(day) - Day(HISTORY_DAYS)
    boundary = DateTime(through)
    1 <= year(origin) && origin < boundary <= DateTime(day) ||
        throw(ArgumentError("cache boundary outside the forecast history"))
    pages isa Union{Tuple,AbstractVector} || throw(ArgumentError("expected a list of wind pages"))
    pages isa AbstractVector && Base.require_one_based_indexing(pages)
    all(p -> utc(item(p,:received)) <= boundary, pages) ||
        throw(ArgumentError("a cached receipt is later than the cache boundary"))
    capacity = (HISTORY_DAYS+1)*1440
    known = S.known_at(minutes(boundary,origin); wind_delay=0)
    records, counts = wind_records(pages,origin,boundary,known; capacity)
    positions = read_positions(ace_positions,origin,boundary; caching=true)
    ace_latitude = latitudes(position_track(positions,origin,known.field))
    prefix, state = S.completed_wind(records,origin,boundary; ace_latitude)
    return WindCache(origin,boundary,capacity,wind_cache_id(pages),records,positions,
                     prefix,state,counts.accepted,counts.skipped)
end

wind_cache_id(pages) = nothing

# Exact equality matters here. A small revision to an accepted minute
# can affect a later sensor check, including one with an explicit cutoff.
function same_prefix(a, b, n, offset)
    keys(a) == keys(b) || return false
    for (name,r) in a, k in fieldnames(S.SensorRecords)
        x = getfield(r,k)
        y = getfield(b[name],k)
        isequal(view(x,offset+1:offset+n),view(y,1:n)) || return false
    end
    return true
end

function suffix_records(records, n, stop)
    part(r) = S.SensorRecords((getfield(r,k)[n+1:stop] for k in fieldnames(S.SensorRecords))...)
    return Dict{String,S.SensorRecords}(name => part(r) for (name,r) in records)
end

# Start a private working copy at the first minute any visible page can
# touch. A late receipt can reach back across the boundary by many days.
# Reuse the feed parser so offsets and fractional seconds agree exactly.
function earliest_time(rows,origin,first)
    for row in rows
        row isa Union{AbstractDict,NamedTuple} || continue
        tag = S.feed_value(row,:time_tag,"time_tag")
        time = S.feed_time(tag)
        isnothing(time) && continue
        origin <= time < first && (first = floor(time,Minute))
    end
    return first
end

function working_origin(pages,cache,issue)
    # Retain a closed bin so a receipt just after the boundary follows
    # the same validation path as it does in a full reconstruction.
    first = cache.state.origin-Minute(S.STEP_MINUTES)
    for page in pages
        received = utc(item(page,:received))
        cache.origin <= received <= issue || continue
        received > cache.through ||
            throw(ArgumentError("wind receipt overlaps the cached pages"))
        first = earliest_time(column(page,:mag;optional=true),cache.origin,first)
        first = earliest_time(column(page,:plasma;optional=true),cache.origin,first)
    end
    bins = fld(minutes(first,cache.origin),S.STEP_MINUTES)
    return cache.origin + Minute(S.STEP_MINUTES*bins)
end

# If a correction changed the prefix or introduced a spacecraft, restore
# the earlier minutes and rerun the sensor filters on the entire history.
function restore_prefix(records,previous,offset)
    for (name,r) in records
        pre = haskey(previous,name) ? previous[name] : S.SensorRecords(offset)
        field(k) = vcat(view(getfield(pre,k),1:offset),getfield(r,k))
        records[name] = S.SensorRecords((field(k) for k in fieldnames(S.SensorRecords))...)
    end
    return records
end

function merged_wind(pages, origin, issue, known, ::Nothing, ace_latitude=nothing)
    records, counts = wind_records(pages,origin,issue,known)
    return S.snapshot_wind(records,origin,issue; known,ace_latitude), counts
end

function merged_wind(pages, origin, issue, known, cache::WindCache, ace_latitude=nothing)
    cache.origin == origin || throw(ArgumentError("wind cache belongs to a different UTC day"))
    # The filters restart on a whole UTC day. Raw receipt data may
    # extend into that day, up to the measurement cutoff.
    n = minutes(cache.state.origin,origin)
    bins = n ÷ S.STEP_MINUTES
    min(known.field,known.plasma)*S.STEP_MINUTES >= minutes(cache.through,origin) ||
        throw(ArgumentError("wind cache extends beyond the measurement cutoff"))
    # The copy includes only the overlap with cached data and subsequent
    # minutes through issue. Nothing in the shared cache is modified.
    first = working_origin(pages,cache,issue)
    offset = minutes(first,origin)
    stop = minutes(issue,origin)
    saved = suffix_records(cache.records,offset,stop)
    skip = offset ÷ S.STEP_MINUTES
    recent = S.KnownUntil(known.field-skip,known.plasma-skip,0,0)
    records, extra = wind_records(pages,first,issue,recent; after=cache.through,records=saved)
    counts = (accepted=cache.accepted+extra.accepted, skipped=cache.skipped+extra.skipped)
    if !same_prefix(cache.records,records,n-offset,offset)
        joined = restore_prefix(records,cache.records,offset)
        return S.snapshot_wind(joined,origin,issue; known,ace_latitude), counts
    end
    open = suffix_records(records,n-offset,stop-offset)
    limits = S.KnownUntil(known.field-bins,known.plasma-bins,0,0)
    suffix = isnothing(ace_latitude) ? nothing : view(ace_latitude,n÷60+1:length(ace_latitude))
    latest = S.snapshot_wind(open,cache.state.origin,issue; known=limits,state=cache.state,ace_latitude=suffix)
    return join_wind(cache.prefix,latest), counts
end

function join_wind(previous,latest)
    latest.names == previous.names || error("wind source order changed")
    # Keep the numeric columns and integer source IDs distinct through
    # the join. The same wind layout is used with and without the cache.
    fields = (S.SNAPSHOT_WIND_COLUMNS..., S.SNAPSHOT_WIND_SOURCES..., :p)
    columns = ntuple(Val(length(fields))) do i
        k = fields[i]
        vcat(previous[k],latest[k])
    end
    return NamedTuple{(fields...,:names)}((columns...,latest.names))
end
