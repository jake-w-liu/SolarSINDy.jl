# A later response can revise any minute, even on a previous day. Retain
# the records that enter the sensor filters, including quality flags.
struct DailyCounts
    accepted::Vector{Int}
    delivered::Vector{Int}
end
DailyCounts() = DailyCounts(zeros(Int,HISTORY_DAYS+1),zeros(Int,HISTORY_DAYS+1))

# A wind response received in the last five minutes can be consulted
# three times: to locate its earliest revision, to issue with the current
# cutoff and to admit later minutes at the next issue. Keep only a
# bounded set of those responses. All eligibility checks run again.
struct RecentWind
    file::ReceiptPage
    rows::Vector{Any}
    bytes::Int
end
const WindPage = Union{ReceiptPage,RecentWind}
const RETAIN_BYTES = 2 * 1024 * 1024
const RETAIN_PAGES = 16

item(page::RecentWind,key; optional=false) = item(page.file,key;optional)
function column(page::RecentWind,key; optional=false)
    key===page.file.product && return page.rows
    optional && return ()
    throw(ArgumentError("missing receipt column $key"))
end

function remember_wind(file,remaining)
    file.product in (:mag,:plasma) || throw(ArgumentError("expected a wind receipt"))
    remaining>0 && filesize(file.path)<=remaining || return file
    body = verified_body(file)
    n = ncodeunits(body)
    n<=remaining || return file
    return RecentWind(file,receipt_rows(file.product,body),n)
end

struct ReceiptCache{W}
    issued::DateTime
    inventory::String
    wind::W
    dst::D.QuickLookStore
    daily::DailyCounts
    files::Dict{String,ReceiptPage}
    pending::Dict{String,RecentWind}
    content_sha256::String
    function ReceiptCache(issued,inventory,wind,dst,daily,files,pending)
        digest = receipt_digest(dst,daily,files,pending)
        new{typeof(wind)}(issued,inventory,wind,dst,daily,files,pending,digest)
    end
end

function dst_columns(page::ReceiptPage)
    page.product===:dst || throw(ArgumentError("expected a Dst response"))
    data = receipt_rows(page)
    return data.hours,data.values
end

function continuing_cache(cache,origin,issue,names,pages; adaptive=false)
    isnothing(cache) && return nothing
    issue>=cache.issued || throw(ArgumentError("cannot replay backwards with a later cache"))
    (adaptive ? cache.issued : cache.wind.through)>=origin || return nothing
    # Old files can expire as the origin moves forward. New files can
    # arrive after the last issue. Compare all names in the overlap.
    same_day = cache.wind.origin==origin
    expected = same_day ? length(cache.files) : count(p->p.received>=origin,values(cache.files))
    matched = 0
    same_source = true
    for j in eachindex(names,pages)
        pages[j].received<=cache.issued || continue
        previous = get(cache.files,names[j],nothing)
        isnothing(previous) && break
        same_source &= previous.path==pages[j].path
        matched += 1
    end
    actual = count(p->p.received<=cache.issued,pages)
    if matched!=expected || matched!=actual
        adaptive && throw(ArgumentError("previous receipt set changed, rebuild the range replay"))
        same_day && throw(ArgumentError("previous receipt set changed, replay from the beginning of the day"))
        return nothing
    end
    # An identical filename in another archive does not verify its bytes.
    return same_source && cache.wind.through>=origin ? cache : nothing
end

# Every eligible minute ends by receipt. No measurement still in the
# window can have arrived in a discarded file. The converse need not
# hold: a retained file may also contain older minutes. Count accepted
# readings by measurement day, total rows by delivery day.
function advance_counts(cache,origin)
    daily = DailyCounts()
    if !isnothing(cache)
        days = minutes(origin,cache.wind.origin) ÷ 1440
        n = length(daily.accepted)-days
        copyto!(daily.accepted,1,cache.daily.accepted,days+1,n)
        copyto!(daily.delivered,1,cache.daily.delivered,days+1,n)
    end
    return daily
end

function advance_records(previous,origin)
    offset = minutes(origin,previous.origin)
    records = Dict{String,S.SensorRecords}()
    n = previous.capacity-offset
    for (source,old) in previous.records
        # A magnetic or plasma row, including a conflicting one,
        # sets plasma_sent. Remove spacecraft with no retained rows.
        any(view(old.plasma_sent,offset+1:previous.capacity)) || continue
        record = S.SensorRecords(previous.capacity)
        for key in fieldnames(S.SensorRecords)
            copyto!(getfield(record,key),1,getfield(old,key),offset+1,n)
        end
        records[source] = record
    end
    return records
end

function advance_dst(cache,origin)
    isnothing(cache) && return D.QuickLookStore()
    store = D.QuickLookStore(copy(cache.dst.values),copy(cache.dst.received))
    if origin!=cache.wind.origin
        # A removed older hour cannot be the newest on a page that
        # contributed a retained value, so its maturity is unchanged.
        filter!(p->first(p)>=origin,store.values)
        filter!(p->first(p)>=origin,store.received)
    end
    return store
end

# Keep one unmodified history and a private copy of the most recent
# days. A new update always replaces that copy. No reference to a
# previous tail is retained. Older revisions rebuild the dense history.
const RecordMap = Dict{String,S.SensorRecords}
struct RecentRecords <: AbstractDict{String,S.SensorRecords}
    prefix::RecordMap
    tail::RecordMap
    split::Int
end
Base.length(a::RecentRecords) = length(a.tail)
Base.keys(a::RecentRecords) = keys(a.tail)
Base.haskey(a::RecentRecords,name) = haskey(a.tail,name)

function Base.getindex(a::RecentRecords, name)
    r = a.tail[name]
    b = a.prefix[name]
    field(k) = vcat(view(getfield(b,k),1:a.split),getfield(r,k))
    return S.SensorRecords((field(k) for k in fieldnames(S.SensorRecords))...)
end
function Base.iterate(a::RecentRecords, state...)
    it = iterate(keys(a),state...)
    isnothing(it) && return nothing
    name, next = it
    return name => a[name], next
end

# A shared cache is immutable from the caller's perspective. These
# accessors return copies even when the requested span fits in the tail.
function suffix_records(a::RecentRecords, n, stop)
    if n>=a.split
        return suffix_records(a.tail,n-a.split,stop-a.split)
    end
    return suffix_records(RecordMap(a),n,stop)
end
function same_prefix(a::RecentRecords, b, n, offset)
    offset>=a.split && return same_prefix(a.tail,b,n,offset-a.split)
    return same_prefix(RecordMap(a),b,n,offset)
end

# Responses normally cover the last 24 hours. Test their actual
# timestamps before narrowing the working set. Never assume the
# delivery date limits the age of a correction.
function recent_update(previous,pages,cutoff,daily)
    start = floor(cutoff,Day)
    previous.state.origin<=start<=previous.state.origin+Day(1) || return nothing
    split = (HISTORY_DAYS-1)*1440
    from = previous.origin + Minute(split)
    all(p->p isa RecentWind && earliest_time(p.rows,previous.origin,from)>=from,pages) ||
        return nothing
    capacity = previous.capacity-split
    known = S.known_at(minutes(cutoff,from);wind_delay=0)
    old = previous.records
    local_records = suffix_records(old,split,previous.capacity)
    days = capacity÷1440
    counts = DailyCounts(zeros(Int,days),zeros(Int,days))
    tail, _ = wind_records(pages,from,cutoff,known;after=previous.through,
                           records=local_records,capacity,daily=counts)
    for k in 1:days
        daily.accepted[split÷1440+k] += counts.accepted[k]
        daily.delivered[split÷1440+k] += counts.delivered[k]
    end
    # At 00:05 the cutoff reaches midnight for the first time.
    # Tail updates may still revise yesterday, whose bins have not
    # yet been added to the state. Compare only the sealed days.
    n = minutes(previous.state.origin,from)
    n>=0 || error("wind state precedes the retained tail")
    if same_prefix(old,tail,n,split)
        base = old isa RecentRecords ? old.prefix : old
        return RecentRecords(base,tail,split)
    end
    # A revision changed the overnight prefix or brought a new source.
    # Materialize all rows so the sensor filters start from the origin.
    return restore_prefix(tail,old,split)
end

copy_records(a::RecentRecords) = RecordMap(a)
copy_records(a::RecordMap) = deepcopy(a)

# Through the wind cutoff every completed minute was eligible at receipt.
# Later pages may also contain minutes which will become eligible only at
# a future issue. Read those pages separately for this issue and retain
# none of their data in the wind prefix.
function receipt_wind(origin,cutoff,previous,pages,prefix,daily)
    capacity = (HISTORY_DAYS+1)*1440
    incremental = nothing
    if isnothing(previous)
        records = RecordMap()
        after = nothing
    else
        after = previous.through
        cutoff>=after || throw(ArgumentError("wind receipts must advance in time"))
        if origin==previous.origin && !isempty(pages)
            incremental = recent_update(previous,pages,cutoff,daily)
        end
        records = if !isnothing(incremental)
            incremental
        elseif origin!=previous.origin
            advance_records(previous,origin)
        elseif isempty(pages)
            previous.records
        else
            copy_records(previous.records)
        end
    end
    if !isempty(pages) && isnothing(incremental)
        limit = S.known_at(minutes(cutoff,origin);wind_delay=0)
        records, _ = wind_records(pages,origin,cutoff,limit;after,records,capacity,daily)
    end
    accepted = sum(daily.accepted)
    skipped = sum(daily.delivered)-accepted
    skipped>=0 || error("inconsistent wind receipt counts")
    # The sensor filters can resume at midnight only when all earlier
    # samples, quality flags and spacecraft identities are unchanged.
    start = floor(cutoff,Day)
    n = minutes(start,origin)
    sealed = !isnothing(previous) && origin==previous.origin &&
        (records===previous.records || records isa RecentRecords ||
         (isnothing(incremental) && same_prefix(previous.records,records,minutes(previous.state.origin,origin),0)))
    if sealed && start==previous.state.origin
        base, state = previous.prefix, previous.state
    elseif sealed && start==previous.state.origin+Day(1)
        # The lagged cutoff just closed the preceding day. Finish
        # that day from its initial checks, including any revisions.
        day = previous.state.origin
        completed = suffix_records(records,minutes(day,origin),n)
        added, state = S.completed_wind(completed,day,start;state=previous.state)
        base = join_wind(previous.prefix,added)
    else
        base, state = S.completed_wind(records,origin,start)
    end
    return WindCache(origin,cutoff,capacity,prefix,records,Position[],base,state,accepted,skipped)
end

"""
    forecast_receipts(config, dir, issued; cache=nothing, expected_sha256=nothing)

Forecast from the saved wind and hourly Dst responses. Return `(;result,cache)`.
For a sequence of increasing UTC issues, pass the preceding cache to the next
call. At a UTC day boundary, expired records leave the history and the
sensor filters restart on the retained minutes. A changed list of previously
seen receipts within the day raises an error. Across days it forces a fresh
read. Matching receipts in a different directory are verified again.
A later response may freely revise an older measurement.

Treat the directory as append-only and the cache as read-only. Cached values
come from the bytes verified when first read. Omit the cache to check all
files again. Supply a previous `result.receipts.sha256` to require the same
file set for an issue. No file is written and no network request is made.
"""
function forecast_receipts(config::SnapshotModel,dir,issued;
                           cache::Union{Nothing,ReceiptCache}=nothing, expected_sha256=nothing)
    step = receipt_snapshot(config,dir,issued,cache,expected_sha256)
    result = merge(forecast_snapshot(config,step.snapshot),(receipts=step.receipts,))
    return (;result, cache=step.cache)
end

function receipt_snapshot(config,dir,issued,cache,expected_sha256; adaptive=false)
    isnothing(cache) || verify_receipt_cache(cache)
    previous_files = isnothing(cache) ? nothing : cache.files
    (;origin,issue,names,pages,receipts) = receipt_index(dir,issued,expected_sha256; previous=previous_files)
    cache = continuing_cache(cache,origin,issue,names,pages; adaptive)
    # The clock of each product stays separate. Dst uses a page-dependent
    # maturity check. The wind uses the lagged five-minute measurement gate.
    known = S.known_at(minutes(issue,origin))
    cutoff = origin+Minute(S.STEP_MINUTES*min(known.field,known.plasma))
    previous = isnothing(cache) ? nothing : cache.wind
    frozen = ReceiptPage[]
    updates, recent, ground = WindPage[], WindPage[], ReceiptPage[]
    pending = Dict{String,RecentWind}()
    remaining = RETAIN_BYTES
    for j in eachindex(pages)
        page = pages[j]
        if page.product===:dst
            (isnothing(cache) || page.received>cache.issued) && push!(ground,page)
        elseif page.received<=cutoff
            push!(frozen,page)
            if isnothing(previous) || page.received>previous.through
                saved = isnothing(cache) ? page : get(cache.pending,names[j],page)
                push!(updates,saved)
            end
        else
            saved = isnothing(cache) ? nothing : get(cache.pending,names[j],nothing)
            if isnothing(saved)
                saved = length(pending)<RETAIN_PAGES ? remember_wind(page,remaining) : page
            end
            if saved isa RecentWind
                pending[names[j]] = saved
                remaining -= saved.bytes
            end
            push!(recent,saved)
        end
    end
    daily = advance_counts(cache,origin)
    wind = receipt_wind(origin,cutoff,previous,updates,wind_cache_id(frozen),daily)
    dst = advance_dst(cache,origin)
    append_quicklook!(dst,ground,origin,issue)
    snapshot = assemble_snapshot(config,(wind=recent,),origin,issue,dst,(),wind)
    files = Dict{String,ReceiptPage}(zip(names,pages))
    return (;snapshot,receipts,cache=ReceiptCache(issue,receipts.sha256,wind,dst,daily,files,pending))
end
