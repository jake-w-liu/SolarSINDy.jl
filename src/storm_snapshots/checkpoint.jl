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
checkpoint_time(t) = Dates.value(t-CHECKPOINT_EPOCH)

function read_checkpoint_time(io)
    x = ltoh(read(io,Int64))
    0<=x<CHECKPOINT_END && iszero(x%300000) || checkpoint_error()
    return CHECKPOINT_EPOCH+Millisecond(x)
end

function check_pending(row,issued,prior)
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
    return nothing
end

function check_controller(issued,width,learned,expired,pending)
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
        check_pending(row,issued,prior)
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
    return nothing
end

# Same canonical encoding for the in-memory check and the tail of
# STORMCP1 checkpoints. The file format and public replay hashes stay fixed.
function history_bytes(pending)
    length(pending)<=PENDING_LIMIT || checkpoint_error()
    io = IOBuffer()
    write(io,htol(Int32(length(pending))))
    for row in pending
        write(io,htol(checkpoint_time(row.issue)),row.learned,row.expired,htol(row.lowest))
        for values in (row.low,row.high), x in values
            write(io,htol(x))
        end
    end
    return take!(io)
end

function checkpoint_body(replay)
    (;config,cache) = replay
    (;log_width,learned,expired,pending) = verified_feedback(replay)
    isnothing(cache) && throw(ArgumentError("checkpoint requires an issue"))
    verify_receipt_cache(cache)
    check_controller(cache.issued,log_width,learned,expired,pending)
    seed = RangeReplay(config).sha256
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
    write(io,history_bytes(pending))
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
    digest()==seed.sha256 || throw(ArgumentError("checkpoint model or output mode changed"))
    inventory,previous,hash = digest(),digest(),digest()
    values(n) = ntuple(_->ltoh(read(io,Float64)),n)
    counts() = ntuple(_->Int(ltoh(read(io,Int64))),S.TARGET_COUNT)
    width,learned,expired = values(S.TARGET_COUNT),counts(),counts()
    n = ltoh(read(io,Int32))
    0<=n<=PENDING_LIMIT || checkpoint_error()
    pending = PendingRange[]
    for _ in 1:n
        t = read_checkpoint_time(io)
        seen,lost,lowest = read(io,UInt8),read(io,UInt8),ltoh(read(io,Float64))
        low,high = values(S.TARGET_COUNT),values(S.TARGET_COUNT)
        push!(pending,PendingRange(t,low,high,seen,lost,lowest))
    end
    eof(io) || checkpoint_error()
    check_controller(issued,width,learned,expired,pending)
    return (;issued,inventory,previous,hash,width,learned,expired,pending)
end

"""
    restore_replay(config, receipts, directory, digest)

Recover a [`RangeReplay`](@ref) from a [`save_replay_checkpoint`](@ref)
digest you retained. Supply the original model, output options and
receipt archive. The last issue is rebuilt and checked before the
controller can advance. This checks the active history. Replay the full
sequence to audit responses that have already aged out of that history.
"""
function restore_replay(config::SnapshotModel,receipts,directory,digest)
    digest isa AbstractString && occursin(r"\A[0-9a-f]{64}\z",digest) ||
        throw(ArgumentError("expected a checkpoint SHA-256"))
    path = joinpath(receipt_folder(directory),checkpoint_file(digest))
    body = stored_response(path,CHECKPOINT_LIMIT,"checkpoint")
    bytes2hex(sha256(body))==digest || throw(ArgumentError("checkpoint checksum mismatch"))
    seed = RangeReplay(config)
    record = try
        read_controller(IOBuffer(body),seed)
    catch e
        e isa EOFError || e isa InexactError || rethrow()
        checkpoint_error()
    end
    (;issued,inventory,previous,hash,width,learned,expired,pending) = record
    step = receipt_snapshot(config,receipts,issued,nothing,inventory;adaptive=true)
    replay = RangeReplay(config,step.cache,width,learned,expired,pending,previous,hash)
    return forecast_receipts(replay,receipts,issued;expected_sha256=inventory,
                             expected_replay_sha256=hash).replay
end
