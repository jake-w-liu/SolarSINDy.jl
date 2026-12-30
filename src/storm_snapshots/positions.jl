# Use positions known at the start of a field hour. A page received
# later can inform subsequent hours, but cannot rotate earlier data.
const Orbit = S.ACEOrbit
const LOOKBACK = Day(2 * Orbit.ORBIT_DAYS)

struct Position
    hour::DateTime
    received::DateTime
    latitude::Float64
end

function read_positions(rows, origin, issued; after=nothing,caching=false)
    rows isa Union{Tuple,AbstractVector} || throw(ArgumentError("expected a list of ACE positions"))
    rows isa AbstractVector && Base.require_one_based_indexing(rows)
    result = Position[]
    for row in rows
        t = utc(item(row,:received))
        if t>issued
            caching && throw(ArgumentError("a cached ACE position is later than the cache boundary"))
            continue
        end
        isnothing(after) || t>after || throw(ArgumentError("position receipt overlaps the cache"))
        h = utc(item(row,:hour))
        floor(h,Hour)==h || throw(ArgumentError("ACE positions require UTC hour starts"))
        origin-LOOKBACK <= h < origin+Day(HISTORY_DAYS+1) || continue
        x = item(row,:latitude_deg)
        x isa Real && !(x isa Bool) && -Orbit.ORBIT_MAX_DEG <= x <= Orbit.ORBIT_MAX_DEG ||
            throw(ArgumentError("invalid ACE orbital latitude"))
        push!(result,Position(h,t,Float64(x)))
    end
    return result
end

# Reconstruct at most 46 days and today's partial day. A prediction may
# need a 200-day window ending at an anchor up to 200 days before origin.
# Revisions enter at the first whole hour on or after their receipt.
function position_track(rows::Vector{Position}, origin, bins)
    count = cld(bins,S.STEPS_PER_HOUR)
    (isempty(rows) || count<=0) && return nothing
    base = origin-LOOKBACK
    slot(t) = 1+fld(Dates.value(t-base),3_600_000)
    start = slot(origin)
    stop = start+count-1
    v, y = fill(NaN,stop), fill(NaN,stop)
    source = zeros(Int,stop)
    known = Int[]
    timestamps = fill(DateTime(0),stop)
    receipts = similar(timestamps)
    function emit(lo,hi)
        lo>hi && return
        Orbit.fill_span!(y,source,v,known,length(known),lo,hi)
        for i in lo:hi
            j = source[i]
            iszero(j) || (receipts[i]=timestamps[j])
        end
    end
    due(r) = max(r.hour,ceil(r.received,Hour))
    lo = start
    for i in sortperm(rows; by=r->(due(r),r.received,r.hour))
        r = rows[i]
        release = slot(due(r))
        release>stop && break
        if release>lo
            emit(lo,release-1)
            lo = release
        end
        j = slot(r.hour)
        if !isfinite(v[j])
            insert!(known,searchsortedfirst(known,j),j)
        elseif timestamps[j]==r.received
            v[j]==r.latitude || throw(ArgumentError("conflicting simultaneous ACE positions"))
            continue
        end
        v[j] = r.latitude
        timestamps[j] = r.received
    end
    emit(lo,stop)
    # Preserve the exact Float32 conversion used for the training columns.
    return (;latitude=Float32.(view(y,start:stop)),source=source[start:stop],
             received=receipts[start:stop],base)
end

latitudes(track) = isnothing(track) ? nothing : track.latitude

const Rotation = @NamedTuple{hour::String, source_hour::String, received::String,
                             latitude_deg::Float64, mode::String}
function rotation(track,origin,bin)
    (isnothing(track) || bin==S.NO_DATA) && return nothing
    i = cld(bin,S.STEPS_PER_HOUR)
    j = track.source[i]
    iszero(j) && return nothing
    field = origin+Hour(i-1)
    at = track.base+Hour(j-1)
    mode = at==field ? "hourly" : at+Hour(48)>=field ? "held" : "extrapolated"
    return Rotation((stamp(field),stamp(at),stamp(track.received[i]),track.latitude[i],mode))
end
