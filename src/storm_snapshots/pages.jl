# Input dates are UTC. A JSON receipt is an instant, never a rounded minute.
const ZULU = r"\A\d{4}-\d\d-\d\dT(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d(?:\.\d{1,3})?Z\z"

function utc(x)
    if x isa AbstractString && isascii(x) && occursin(ZULU, x)
        x = tryparse(DateTime, chop(x))
    end
    x isa DateTime && 1 <= year(x) <= 9999 || throw(ArgumentError("expected a UTC timestamp"))
    return x
end
stamp(t::DateTime) = string(t) * "Z"
minutes(t, origin) = fld(Dates.value(t - origin), 60_000)

function item(row, key; optional=false)
    row isa Union{NamedTuple,AbstractDict} || throw(ArgumentError("expected a record containing $key"))
    if row isa NamedTuple
        hasproperty(row, key) && return getproperty(row, key)
    elseif haskey(row, String(key))
        !(keytype(row) <: AbstractString) && haskey(row,key) &&
            throw(ArgumentError("duplicate snapshot field $key"))
        return row[String(key)]
    elseif haskey(row, key)
        return row[key]
    end
    optional && return ()
    throw(ArgumentError("missing $key"))
end

function column(page, key; optional=false)
    a = item(page, key; optional)
    a isa Union{Tuple,AbstractVector} || throw(ArgumentError("expected a list for $key"))
    a isa AbstractVector && Base.require_one_based_indexing(a)
    return a
end

# Never inspect the payload of a page after the issue time. Group simultaneous
# receipts before resolving conflicts. Order within a group carries no meaning.
function receipts(pages, origin, issue)
    seen = Tuple{DateTime,Int}[]
    for i in eachindex(pages)
        t = utc(item(pages[i], :received))
        origin <= t <= issue && push!(seen, (t,i))
    end
    sort!(seen)
    return seen
end

function each_receipt(f, pages, origin, issue)
    seen = receipts(pages, origin, issue)
    i = 1
    while i <= length(seen)
        t = first(seen[i])
        j = i+1
        while j <= length(seen) && first(seen[j]) == t
            j += 1
        end
        f(t, (pages[last(seen[k])] for k in i:j-1))
        i = j
    end
end

# A minute stamp denotes the start of an accumulation. Neither an
# incomplete minute at receipt nor a reading inside the specified
# latency can enter any sensor filter, even one with a centered window.
function wind_records(pages, origin, issue, known; after=nothing,
                      records=Dict{String,S.SensorRecords}(), capacity=minutes(issue,origin))
    batch = S.feed_receipts(origin,capacity; sources=S.FIELD_ORDER,records)
    accepted = skipped = 0
    each_receipt(pages, origin, issue) do receipt, group
        after === nothing || receipt > after ||
            throw(ArgumentError("wind receipt overlaps the cached pages"))
        limit(k) = S.STEP_MINUTES*k
        rows(name) = Iterators.flatten(column(page,name;optional=true) for page in group)
        used, dropped = S.read_noaa_receipt!(batch,rows(:mag),rows(:plasma);
            field_minutes=limit(known.field),plasma_minutes=limit(known.plasma),received=receipt)
        accepted += used
        skipped += dropped
    end
    return S.received_records(batch), (; accepted, skipped)
end

function quicklook(pages, origin, issue)
    store = D.QuickLookStore()
    each_receipt(pages, origin, issue) do receipt, group
        hours = DateTime[]
        values = Float64[]
        for page in group
            h = column(page,:hours)
            v = column(page,:values)
            length(h) == length(v) || throw(DimensionMismatch("Dst hours and values differ in length"))
            for k in eachindex(h)
                hour = utc(h[k])
                floor(hour, Hour) == hour || throw(ArgumentError("Dst requires hour starts"))
                origin <= hour <= receipt && D.plausible(v[k]) || continue
                push!(hours, hour)
                push!(values, v[k])
            end
        end
        D.update!(store, receipt, hours, values)
    end
    return store
end
