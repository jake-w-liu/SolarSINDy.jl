# Raw data for one response, stamped when the complete body arrived.
# Replay reads the magnetic and plasma bodies one page at a time.
import HTTP
import ..SolarSINDy: SWPC_MAG_URL, SWPC_PLASMA_URL, KYOTO_DST_JSON_URL, _swpc_dst_rows, SWPC_RESPONSE_LIMIT, _get_swpc, without_padding

const RECEIPT_PRODUCTS = (mag=SWPC_MAG_URL, plasma=SWPC_PLASMA_URL, dst=KYOTO_DST_JSON_URL)
const RECEIPT_LIMIT = SWPC_RESPONSE_LIMIT
const RECEIPT_PATTERN = r"\Aswpc-(\d{8}T\d{6}\.\d{3})Z-(mag|plasma|dst)-([a-f0-9]{64})\.swpc\z"
const RECEIPT_FORMAT = dateformat"yyyymmddTHHMMSS.sss"

struct ReceiptPage
    path::String
    product::Symbol
    received::DateTime
    digest::String
end

# Feed the sorted inventory to SHA without building a string the size of
# the archive. Delimit entries only, including when an entry is empty.
function ordered_receipt_id(entries, separator)
    state = SHA.SHA256_CTX()
    delimiter = codeunits(string(separator))
    between = false
    for entry in entries
        between && SHA.update!(state,delimiter)
        SHA.update!(state,codeunits(entry))
        between = true
    end
    return bytes2hex(SHA.digest!(state))
end

function receipt_id(names,separator="\n")
    ordered = names isa AbstractVector{String} && issorted(names) ? names : sort!(collect(String,names))
    return ordered_receipt_id(ordered,separator)
end

# Public inventories are portable. Reuse verified wind only from the
# same directory. Paths can contain newlines but cannot contain NUL.
function wind_cache_id(pages::AbstractVector{ReceiptPage})
    paths = (p.path for p in pages)
    return issorted(pages;by=p->p.path) ? ordered_receipt_id(paths,"\0") : receipt_id(paths,"\0")
end

function receipt_key(product, received, body)
    # Include the product and receipt in the digest. Renaming a page
    # to make a revision available earlier must invalidate the file.
    id = join(("SolarSINDy.receipt.v1",product,stamp(received),bytes2hex(sha256(body))),"\n")
    return bytes2hex(sha256(id))
end

# A nonempty basename makes joinpath apply its platform-specific drive
# and separator rules even at a Windows share root.
receipt_directory_prefix(root) = chop(joinpath(root,"_"))
receipt_file(root,name) = indexed_receipt(receipt_directory_prefix(root),name)
function indexed_receipt(prefix,name)
    m = match(RECEIPT_PATTERN,name)
    isnothing(m) && throw(ArgumentError("unrecognized receipt file $name"))
    # The pattern fixes each field width. DateTime validates the date
    # and time but accepts 24:00 as midnight on the following day.
    # Receipt names use only the canonical ASCII spelling of that day.
    raw = m[1]
    t = tryparse(DateTime,raw,RECEIPT_FORMAT)
    !isnothing(t) && year(t)>0 && isascii(raw) && SubString(raw,10,11)!="24" ||
        throw(ArgumentError("invalid receipt timestamp in $name"))
    return ReceiptPage(string(prefix,name),Symbol(m[2]),t,String(m[3]))
end

# A regular wind page contains thousands of flat JSON objects. With
# :overwrite each key occurs once in the decoded object. Count the
# member separators outside strings in the original bytes. Every decoded
# key in a top-level row accounts for one such separator. A repeated key
# or a nested member leaves at least one extra. Defer escaped strings and
# all uncertain cases to the strict JSON parser.
function same_member_count(page, body::String)
    members = 0
    quoted = false
    for b in codeunits(body)
        b == UInt8('\\') && return false
        quoted = xor(quoted, b == UInt8('"'))
        members += !quoted && b == UInt8(':')
    end
    quoted && return false
    for row in page
        row isa AbstractDict || return false
        members -= length(row)::Int
    end
    return iszero(members)
end

function unique_page(body)
    body = without_padding(body)
    if body isa String && sizeof(body)>=8192
        page = JSON.parse(body; duplicate_keys=:overwrite, allownan=true)
        page isa AbstractVector && same_member_count(page,body) && return page
    end
    return JSON.parse(body; duplicate_keys=:error, allownan=true)
end

function receipt_rows(product, body)
    isvalid(body) || throw(ArgumentError("response is not valid UTF-8"))
    page = unique_page(body)
    page isa AbstractVector && !isempty(page) || throw(ArgumentError("expected a nonempty page"))
    # Preserve heterogeneous rows. Fix the container type before the
    # parsers for wind and hourly Dst use their separate layouts.
    raw = page isa Vector{Any} ? page : Vector{Any}(page)::Vector{Any}
    if product===:dst
        hours, values = _swpc_dst_rows(raw; require_hour_starts=true)
        return (;hours, values)
    end
    # Keep bad-quality observations. The same minute may have to replace
    # a good one when an instrument flag changes in a later response.
    key = product===:mag ? "bz_gsm" : "proton_speed"
    supported = any(raw) do row
        row isa AbstractDict && haskey(row,key) && haskey(row,"overall_quality") &&
            get(row,"source",nothing) isa AbstractString &&
            !isnothing(S.feed_time(get(row,"time_tag",nothing)))
    end
    supported || throw(ArgumentError("unexpected $product response schema"))
    return raw
end

receipt_body(path) = stored_response(path,RECEIPT_LIMIT,"receipt")

function stored_response(path,limit,kind)
    isfile(path) && !islink(path) || throw(ArgumentError("expected a regular $kind file"))
    return open(path,"r") do io
        # read(io, n) allocates n bytes even for an empty regular file.
        # Size the buffer from this open handle. The digest is still
        # checked on the bytes read, including when a file is replaced.
        n = filesize(io)
        0 <= n <= limit || throw(ArgumentError("oversize $kind"))
        data = read(io,n)
        length(data)==n && eof(io) || throw(ArgumentError("$kind size changed while reading"))
        return String(data)
    end
end

function verified_body(page::ReceiptPage)
    body = receipt_body(page.path)
    receipt_key(page.product,page.received,body)==page.digest ||
        throw(ArgumentError("receipt checksum mismatch in $(basename(page.path))"))
    return body
end
receipt_rows(page::ReceiptPage) = receipt_rows(page.product,verified_body(page))

function item(page::ReceiptPage,key; optional=false)
    key===:received && return page.received
    throw(ArgumentError("expected a receipt timestamp"))
end

function column(page::ReceiptPage,key; optional=false)
    key===page.product && return receipt_rows(page)
    optional && return ()
    throw(ArgumentError("missing receipt column $key"))
end

function receipt_folder(dir)
    dir isa AbstractString && !isempty(strip(dir)) || throw(ArgumentError("expected a receipt directory"))
    root = abspath(dir)
    # A trailing separator makes lstat follow a directory symlink.
    isempty(basename(root)) && (root = dirname(root))
    isdir(root) && !islink(root) || throw(ArgumentError("expected a local receipt directory"))
    return realpath(root)
end

function flush_receipt(io)
    flush(io)
    rc = Sys.iswindows() ? ccall(:_commit,Cint,(Cint,),fd(io)) : ccall(:fsync,Cint,(Cint,),fd(io))
    systemerror("flush receipt",rc!=0)
end

# Both receipts and replay checkpoints have immutable local filenames.
# Publish only a complete, flushed file. Concurrent identical writers
# can both succeed. Never overwrite a file with different contents.
function publish_receipt_file(root,name,body;limit=RECEIPT_LIMIT,kind="receipt")
    target = joinpath(root,name)
    mktemp(root) do temp, io
        write(io,body)==ncodeunits(body) || error("incomplete $kind write")
        flush_receipt(io)
        close(io)
        try
            hardlink(temp,target)
        catch e
            e isa Base.IOError && e.code==Base.UV_EEXIST || rethrow()
            stored_response(target,limit,kind)==body || error("$kind already exists with other contents")
        end
    end
    if !Sys.iswindows()
        open(flush_receipt,root,"r")
    end
    return nothing
end

function save_receipt(root, product, received, body)
    digest = receipt_key(product,received,body)
    name = "swpc-$(Dates.format(received,RECEIPT_FORMAT))Z-$product-$digest.swpc"
    publish_receipt_file(root,name,body)
    return (;product, received=stamp(received), file=name, digest, bytes=ncodeunits(body))
end

# Dates.now(UTC) truncates floating point seconds to milliseconds. Keep
# the system clock's integer microseconds until the issue check below.
capture_instant(t) = (utc(t),0)
function capture_instant(t::Libc.TimeVal)
    0 <= t.usec < 1_000_000 || throw(ArgumentError("invalid clock fraction"))
    ms, us = divrem(t.usec,1000)
    elapsed = Base.checked_add(Base.checked_mul(t.sec,1000),ms)
    return utc(DateTime(1970)+Millisecond(elapsed)), us
end

# Called only for a validated tag in (0,1] ms past the minute. Compare
# all digits, including any nonzero remainder below a microsecond.
function after_microsecond(tag,us)
    digits = match(r"\.(\d+)",tag)[1]
    bound = string(us,pad=6)
    for (j,c) in enumerate(digits)
        d = j<=6 ? bound[j] : '0'
        c==d || return c>d
    end
    return false
end

function receipt_stamp(finish,product,rows)
    t, us = finish
    (us==0 || t!=floor(t,Minute(S.STEP_MINUTES))) && return t
    later = t+Millisecond(1)
    product===:dst && return later
    # A v1 file uses a single timestamp for publication and completion.
    # Moving it forward by 1 ms must not certify an unfinished minute.
    last = t-Minute(1)
    for row in rows
        row isa AbstractDict || continue
        tag = get(row,"time_tag",nothing)
        S.feed_time(tag)==last && S.tag_milliseconds(tag)==1 && after_microsecond(tag,us) || continue
        # Keep the same spacecraft policy and historical clock masks as replay.
        feed = S.feed_receipts(last,2;sources=S.FIELD_ORDER)
        mag, plasma = product===:mag ? ((row,),()) : ((),(row,))
        used, _ = S.read_noaa_receipt!(feed,mag,plasma;received=later)
        iszero(used) || throw(ArgumentError("incomplete wind minute at receipt precision"))
    end
    return later
end

"""
    capture_receipt(dir, product)

Fetch one NOAA response for `:mag`, `:plasma` or `:dst` and save its body
in an existing local directory. The response must finish before its UTC
receipt time is recorded. Use a synchronized clock. A checksum covers
the timestamp, product and bytes. A repeated receipt with exactly the
same contents is idempotent. The default makes one bounded HTTP request.
A transfer, parsing or publication failure raises an exception.
The default clock samples UTC in microseconds, subject to system clock
resolution. Files store milliseconds. A response completed in the first
fractional millisecond after an issue is stamped one millisecond after
that issue. Distinct readings within the same clock tick cannot be
ordered. Simultaneous files use the existing conflict checks.
If the timing adjustment would admit an incomplete wind minute the whole
response is rejected, preserving the original response bytes. Supplied
UTC timestamps and previously recorded file times are used as given.
"""
function capture_receipt(dir,product::Symbol; http_get=HTTP.get, clock=Libc.TimeVal)
    root = receipt_folder(dir)
    haskey(RECEIPT_PRODUCTS,product) || throw(ArgumentError("unknown solar wind or Dst product"))
    url = RECEIPT_PRODUCTS[product]
    buffer = Vector{UInt8}(undef,RECEIPT_LIMIT)
    start = capture_instant(clock())
    response = _get_swpc(http_get,url,buffer)
    finish = capture_instant(clock())
    finish>=start || error("UTC clock went backwards during capture")
    response.status==200 || error("HTTP status $(response.status) for $product")
    data = response.body
    data isa AbstractVector{UInt8} && length(data)<=RECEIPT_LIMIT ||
        throw(ArgumentError("invalid or oversize response body"))
    # String can take the storage of a Vector{UInt8}. Only the response
    # buffer allocated here belongs to the collector.
    body = String(data === buffer ? data : copy(data))
    rows = receipt_rows(product,body)
    received = receipt_stamp(finish,product,rows)
    return save_receipt(root,product,received,body)
end

# A request indexed with a cache omits the frozen wind pages. Keep the
# boundary and the checked prefix with that request so that preparation
# cannot silently use a different history.
function receipt_wind_binding(cache)
    isnothing(cache) && return nothing
    cache isa WindCache || throw(ArgumentError("expected a receipt wind cache"))
    # Auxiliary positions can rotate the cached magnetic field without
    # changing a single NOAA receipt. They belong in snapshot packets.
    isempty(cache.positions) || throw(ArgumentError("use a snapshot packet for ACE positions"))
    return (cache.origin,cache.through,cache.receipt_prefix)
end

function receipt_index(dir,issued,expected_sha256; previous=nothing)
    root = receipt_folder(dir)
    issue = utc(issued)
    origin = floor(issue,Day)-Day(HISTORY_DAYS)
    minute(issue)%S.STEP_MINUTES==0 && floor(issue,Minute)==issue &&
        year(origin)>=1 && year(issue+Hour(S.FORECAST_HOURS))<=9999 ||
        throw(ArgumentError("expected a five-minute issue in the forecast window"))
    # Use a trailing path separator once for the entire scan. Check the
    # complete path of each reused entry, including its directory.
    prefix = receipt_directory_prefix(root)
    names = String[]
    pages = ReceiptPage[]
    for name in readdir(root)
        endswith(name,".swpc") || continue
        file = isnothing(previous) ? nothing : get(previous,name,nothing)
        if isnothing(file) || ncodeunits(file.path)!=ncodeunits(prefix)+ncodeunits(name) ||
           !startswith(file.path,prefix) || !endswith(file.path,name)
            file = indexed_receipt(prefix,name)
        end
        origin<=file.received<=issue || continue
        push!(names,name)
        push!(pages,file)
    end
    receipts = (count=length(names),sha256=receipt_id(names))
    isnothing(expected_sha256) || expected_sha256==receipts.sha256 ||
        throw(ArgumentError("receipt set differs from the expected archive"))
    return (;origin,issue,names,pages,receipts)
end

"""
    receipt_request(dir, issued; wind_cache=nothing, expected_sha256=nothing)

Index the NOAA responses available by a five-minute UTC issue time.
Pass the result to [`prepare_snapshot`](@ref) or [`forecast_snapshot`](@ref).
Wind pages are read and checked one response at a time during preparation.
Keep the files in place until preparation finishes. The optional wind
cache must cover the same directory and prefix. Pass it to both functions.
Preparation checks that the cache boundary and prefix match this request.
The result contains no station data or ACE orbital positions.
Keep `request.receipts.sha256` to detect missing or additional files
when repeating the same issue with `expected_sha256`.
"""
function receipt_request(dir,issued; wind_cache=nothing, expected_sha256=nothing)
    (;origin,issue,pages,receipts) = receipt_index(dir,issued,expected_sha256)
    if !isnothing(wind_cache)
        wind_cache isa WindCache && wind_cache.origin==origin ||
            throw(ArgumentError("expected a wind cache for this UTC day"))
    end
    wind = ReceiptPage[]
    dst = NamedTuple{(:received,:hours,:values),Tuple{DateTime,Vector{DateTime},Vector{Float64}}}[]
    frozen = ReceiptPage[]
    for file in pages
        t = file.received
        if file.product===:dst
            push!(dst,(;received=t,receipt_rows(file)...))
        elseif isnothing(wind_cache) || t>wind_cache.through
            push!(wind,file)
        else
            push!(frozen,file)
        end
    end
    if !isnothing(wind_cache)
        wind_cache.receipt_prefix==wind_cache_id(frozen) ||
            throw(ArgumentError("wind receipt set differs from the cached prefix"))
    end
    return (;schema=SCHEMA,issued=stamp(issue),wind,dst,receipts,
            receipt_wind_cache=receipt_wind_binding(wind_cache))
end
