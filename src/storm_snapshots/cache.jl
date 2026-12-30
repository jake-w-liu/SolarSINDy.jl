# Freeze a history prefix by receipt, not by measurement time. A later
# delivery may revise any minute, including one from a preceding day.
struct WindCache{W}
    origin::DateTime
    through::DateTime
    capacity::Int
    records::Dict{String,S.SensorRecords}
    positions::Vector{Position}
    prefix::W
    state::S.SnapshotState
    accepted::Int
    skipped::Int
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
    prefix = S.snapshot_wind(records,origin,boundary; known, ace_latitude)
    state = S.snapshot_state(records,origin,boundary; ace_latitude)
    return WindCache(origin,boundary,capacity,records,positions,prefix,state,counts.accepted,counts.skipped)
end

# Exact equality matters here. A small revision to an accepted minute
# can affect a later sensor check, including one with an explicit cutoff.
function same_prefix(a, b, n)
    keys(a) == keys(b) || return false
    for (name,r) in a, k in fieldnames(S.SensorRecords)
        x = getfield(r,k)
        y = getfield(b[name],k)
        isequal(view(x,1:n),view(y,1:n)) || return false
    end
    return true
end

function suffix_records(records, n, stop)
    part(r) = S.SensorRecords((getfield(r,k)[n+1:stop] for k in fieldnames(S.SensorRecords))...)
    return Dict{String,S.SensorRecords}(name => part(r) for (name,r) in records)
end

function merged_wind(pages, origin, issue, known, ::Nothing, ace_latitude=nothing)
    records, counts = wind_records(pages,origin,issue,known)
    return S.snapshot_wind(records,origin,issue; known,ace_latitude), counts
end

function merged_wind(pages, origin, issue, known, cache::WindCache, ace_latitude=nothing)
    cache.origin == origin || throw(ArgumentError("wind cache belongs to a different UTC day"))
    n = minutes(cache.through,origin)
    bins = n ÷ S.STEP_MINUTES
    min(known.field, known.plasma) >= bins ||
        throw(ArgumentError("wind cache extends beyond the measurement cutoff"))
    # Start each issue from the same records to keep concurrent forecasts
    # isolated. The independent cold call is authoritative on any revision.
    records, extra = wind_records(pages,origin,issue,known; after=cache.through,
        records=deepcopy(cache.records), capacity=cache.capacity)
    counts = (accepted=cache.accepted+extra.accepted, skipped=cache.skipped+extra.skipped)
    if !same_prefix(cache.records,records,n)
        return S.snapshot_wind(records,origin,issue; known,ace_latitude), counts
    end
    open = suffix_records(records,n,minutes(issue,origin))
    limits = S.KnownUntil(known.field-bins,known.plasma-bins,0,0)
    suffix = isnothing(ace_latitude) ? nothing : view(ace_latitude,n÷60+1:length(ace_latitude))
    latest = S.snapshot_wind(open,cache.through,issue; known=limits,state=cache.state,ace_latitude=suffix)
    previous = cache.prefix
    latest.names == previous.names || error("wind source order changed")
    combine(k) = vcat(previous[k],latest[k])
    fields = (S.SNAPSHOT_WIND_COLUMNS..., S.SNAPSHOT_WIND_SOURCES..., :p)
    return merge(NamedTuple{fields}(map(combine,fields)),(names=latest.names,)), counts
end
