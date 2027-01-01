# A checkpoint carries the controller and the unanswered targets, never
# model code, cached sensor records or receipt paths. All integers and
# IEEE floats use little endian. Times count milliseconds since year one.
# A digest kept separately by the caller pins the complete byte string.
const CHECKPOINT_TAG = "STORMCP1"
const CHECKPOINT_LIMIT = 512 * 1024
# The oldest unresolved issue may straddle the left edge by six hours.
const PENDING_LIMIT = 24(HISTORY_DAYS+1) + S.FORECAST_HOURS - 1
const CHECKPOINT_EPOCH = DateTime(1)
const CHECKPOINT_END = Dates.value(DateTime(10000)-CHECKPOINT_EPOCH)

checkpoint_file(hash) = "range-$hash.state"
checkpoint_error() = throw(ArgumentError("invalid storm replay checkpoint"))
checkpoint_time(t) = t==typemin(DateTime) ? Int64(-1) : Dates.value(t-CHECKPOINT_EPOCH)

function read_checkpoint_time(io; empty=false)
    x = ltoh(read(io,Int64))
    empty && x == -1 && return typemin(DateTime)
    0<=x<CHECKPOINT_END && iszero(x%300000) || checkpoint_error()
    return CHECKPOINT_EPOCH+Millisecond(x)
end

function check_pending(row,issued,prior,quiet)
    prior<row.issue<=issued && floor(row.issue,Hour)==row.issue || checkpoint_error()
    origin = floor(issued,Day)-Day(HISTORY_DAYS)
    row.issue+Hour(S.FORECAST_HOURS-1)>=origin || checkpoint_error()
    iszero(row.learned & row.expired) && (row.learned | row.expired)<ALL_HOURS || checkpoint_error()
    for h in 1:S.FORECAST_HOURS
        bit = UInt8(1)<<(h-1)
        hour = row.issue+Hour(h-1)
        if !iszero(row.learned & bit)
            hour+Minute(D.MATURE_MIN)<=issued || checkpoint_error()
        else
            (hour<origin) == !iszero(row.expired & bit) || checkpoint_error()
        end
    end
    for k in 1:S.TARGET_COUNT
        S.LOWEST_DST_NT<=row.low[k]<=row.high[k]<=S.HIGHEST_DST_NT || checkpoint_error()
    end
    row.low[end]==minimum(row.low) && row.high[end]==minimum(row.high) || checkpoint_error()
    (iszero(row.learned) ? row.lowest==Inf : isfinite(row.lowest)) || checkpoint_error()
    if quiet
        !isnothing(row.raw) && all(isfinite,row.raw) || checkpoint_error()
    else
        isnothing(row.raw) || checkpoint_error()
    end
    return nothing
end

function check_quiet_history(q,issued,learned)
    q.latest_late<=q.through<=issued || checkpoint_error()
    valid_time = q.through!=typemin(DateTime)
    valid_time==any(>(0),learned) || checkpoint_error()
    size(q.hours)==size(q.totals)==(S.FORECAST_HOURS,S.QUIET_DAYS) || checkpoint_error()
    length(q.days)==S.QUIET_DAYS || checkpoint_error()
    counts = zeros(Int,S.FORECAST_HOURS)
    for j in eachindex(q.days)
        d = q.days[j]
        populated = any(!iszero,view(q.hours,:,j))
        if populated
            valid_time && 1<=d<=Dates.value(Date(q.through)) &&
                mod1(d,S.QUIET_DAYS)==j || checkpoint_error()
        else
            d==typemin(Int) || checkpoint_error()
        end
        for h in 1:S.FORECAST_HOURS
            mask = q.hours[h,j]
            mask<0x01000000 || checkpoint_error()
            n = count_ones(mask)
            counts[h] += n
            if n>0
                latest = 31-leading_zeros(mask)
                issue = CHECKPOINT_EPOCH+Day(d-1)+Hour(latest)
                issue+Hour(h-1)+Minute(D.MATURE_MIN)<=q.through || checkpoint_error()
            end
            bound = n*18sqrt(h)
            abs(q.totals[h,j])<=bound*(1+32eps()) || checkpoint_error()
        end
    end
    any(>(0),counts)==valid_time || checkpoint_error()
    all(h->counts[h]<=learned[h],eachindex(counts)) || checkpoint_error()
end

function check_controller(issued,width,learned,expired,pending,quiet)
    all(x->S.RANGE_LIMITS[1]<=x<=S.RANGE_LIMITS[2],width) || checkpoint_error()
    length(pending)<=PENDING_LIMIT || checkpoint_error()
    max_count = div(checkpoint_time(issued),3600000)+1
    for counts in (learned,expired)
        all(x->0<=x<=max_count,counts) || checkpoint_error()
    end
    issued_count = learned[end]+expired[end]+length(pending)
    issued_count<=max_count || checkpoint_error()
    # Every full-hour issue has exactly one target at each lead. Its
    # minimum is still pending if and only if some hour has no score.
    prior = typemin(DateTime)
    for row in pending
        check_pending(row,issued,prior,!isnothing(quiet))
        prior = row.issue
    end
    # Subtract hours already resolved in each open row. In the closed
    # rows every scored minimum had seven observations. Each expired
    # minimum lost one or more distinct hours, at most one per lead.
    lost_hours = 0
    for h in 1:S.FORECAST_HOURS
        bit = UInt8(1)<<(h-1)
        seen = learned[h]-count(r->!iszero(r.learned & bit),pending)
        lost = expired[h]-count(r->!iszero(r.expired & bit),pending)
        seen>=learned[end] && 0<=lost<=expired[end] &&
            seen+lost==learned[end]+expired[end] || checkpoint_error()
        lost_hours += lost
    end
    lost_hours>=expired[end] || checkpoint_error()
    isnothing(quiet) || check_quiet_history(quiet,issued,learned)
    return nothing
end

# Same canonical encoding for the in-memory check and the tail of
# STORMCP1 checkpoints. The file format and public replay hashes stay fixed.
function history_bytes(pending,quiet)
    length(pending)<=PENDING_LIMIT || checkpoint_error()
    if !isnothing(quiet)
        length(quiet.days)==S.QUIET_DAYS || checkpoint_error()
        size(quiet.hours)==size(quiet.totals)==(S.FORECAST_HOURS,S.QUIET_DAYS) || checkpoint_error()
        for t in (quiet.through,quiet.latest_late)
            t==typemin(DateTime) || t>=CHECKPOINT_EPOCH || checkpoint_error()
        end
    end
    io = IOBuffer()
    write(io,htol(Int32(length(pending))))
    for row in pending
        write(io,htol(checkpoint_time(row.issue)),row.learned,row.expired,htol(row.lowest))
        for values in (row.low,row.high,something(row.raw,())), x in values
            write(io,htol(x))
        end
    end
    if !isnothing(quiet)
        write(io,htol(checkpoint_time(quiet.through)),htol(checkpoint_time(quiet.latest_late)))
        for d in quiet.days
            write(io,htol(d==typemin(Int) ? typemin(Int64) : Int64(d)))
        end
        for values in (quiet.totals,quiet.hours), x in values
            write(io,htol(x))
        end
    end
    return take!(io)
end

function checkpoint_body(replay)
    (;config,cache) = replay
    (;log_width,learned,expired,pending,quiet) = verified_feedback(replay)
    isnothing(cache) && throw(ArgumentError("checkpoint requires an issue"))
    verify_receipt_cache(cache)
    check_controller(cache.issued,log_width,learned,expired,pending,quiet)
    seed = RangeReplay(config;quiet_bias=!isnothing(quiet)).sha256
    io = IOBuffer()
    write(io,CHECKPOINT_TAG,htol(checkpoint_time(cache.issued)))
    for hash in (seed,cache.inventory,replay.previous_sha256,replay.sha256)
        ncodeunits(hash)==64 || checkpoint_error()
        write(io,hex2bytes(hash))
    end
    for value in log_width
        write(io,htol(value))
    end
    for counts in (learned,expired), n in counts
        write(io,htol(Int64(n)))
    end
    write(io,history_bytes(pending,quiet))
    data = take!(io)
    length(data)<=CHECKPOINT_LIMIT || checkpoint_error()
    return String(data)
end

"""
    save_replay_checkpoint(replay, directory)

Save an issued or withheld step of a chronological [`RangeReplay`](@ref).
Return `file`, `sha256` and `bytes`. Keep the digest in the same durable
record as the forecast. A repeat of the same state reuses its file.
The local directory must already exist and support hard links.
"""
function save_replay_checkpoint(replay::RangeReplay,directory)
    root = receipt_folder(directory)
    body = checkpoint_body(replay)
    hash = bytes2hex(sha256(body))
    file = checkpoint_file(hash)
    publish_receipt_file(root,file,body;limit=CHECKPOINT_LIMIT,kind="checkpoint")
    return (;file,sha256=hash,bytes=ncodeunits(body))
end

function read_controller(io,seed)
    String(read(io,ncodeunits(CHECKPOINT_TAG)))==CHECKPOINT_TAG || checkpoint_error()
    issued = read_checkpoint_time(io)
    digest() = bytes2hex(read!(io,Vector{UInt8}(undef,32)))
    digest()==seed.sha256 || throw(ArgumentError("checkpoint model or feedback mode changed"))
    inventory,previous,hash = digest(),digest(),digest()
    values(n) = ntuple(_->ltoh(read(io,Float64)),n)
    counts() = ntuple(_->Int(ltoh(read(io,Int64))),S.TARGET_COUNT)
    width,learned,expired = values(S.TARGET_COUNT),counts(),counts()
    n = ltoh(read(io,Int32))
    0<=n<=PENDING_LIMIT || checkpoint_error()
    quiet = isnothing(seed.quiet) ? nothing : S.QuietHistory()
    pending = PendingRange[]
    for _ in 1:n
        t = read_checkpoint_time(io)
        seen,lost,lowest = read(io,UInt8),read(io,UInt8),ltoh(read(io,Float64))
        low,high = values(S.TARGET_COUNT),values(S.TARGET_COUNT)
        raw = isnothing(quiet) ? nothing : values(S.FORECAST_HOURS)
        push!(pending,PendingRange(t,low,high,seen,lost,lowest,raw))
    end
    if !isnothing(quiet)
        quiet.through = read_checkpoint_time(io;empty=true)
        quiet.latest_late = read_checkpoint_time(io;empty=true)
        for j in eachindex(quiet.days)
            x = ltoh(read(io,Int64))
            quiet.days[j] = x==typemin(Int64) ? typemin(Int) : Int(x)
        end
        for a in (quiet.totals,quiet.hours), j in eachindex(a)
            a[j] = ltoh(read(io,eltype(a)))
        end
    end
    eof(io) || checkpoint_error()
    check_controller(issued,width,learned,expired,pending,quiet)
    return (;issued,inventory,previous,hash,width,learned,expired,pending,quiet)
end

"""
    restore_replay(config, receipts, directory, digest; quiet_bias=false)

Recover a [`RangeReplay`](@ref) from a [`save_replay_checkpoint`](@ref)
digest you retained. Supply the original model, feedback options and
receipt archive. The last issue is rebuilt and checked before the
controller can advance. This checks the active history. Replay the full
sequence to audit responses that have already aged out of that history.
"""
function restore_replay(config::SnapshotModel,receipts,directory,digest;quiet_bias::Bool=false)
    digest isa AbstractString && occursin(r"\A[0-9a-f]{64}\z",digest) ||
        throw(ArgumentError("expected a checkpoint SHA-256"))
    path = joinpath(receipt_folder(directory),checkpoint_file(digest))
    body = stored_response(path,CHECKPOINT_LIMIT,"checkpoint")
    bytes2hex(sha256(body))==digest || throw(ArgumentError("checkpoint checksum mismatch"))
    seed = RangeReplay(config;quiet_bias)
    record = try
        read_controller(IOBuffer(body),seed)
    catch e
        e isa EOFError || e isa InexactError || rethrow()
        checkpoint_error()
    end
    (;issued,inventory,previous,hash,width,learned,expired,pending,quiet) = record
    step = receipt_snapshot(config,receipts,issued,nothing,inventory;adaptive=true)
    replay = RangeReplay(config,step.cache,width,learned,expired,pending,quiet,previous,hash)
    return forecast_receipts(replay,receipts,issued;expected_sha256=inventory,
                             expected_replay_sha256=hash).replay
end
