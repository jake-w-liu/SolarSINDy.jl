# Reader for the real-time solar wind of NOAA (json/rtsw/rtsw_mag_1m.json and rtsw_wind_1m.json). Each file holds the
# one-minute records of the last 24 hours from every spacecraft that is received.

"""
Orders in which the spacecraft are used for the field and for the plasma when they agree (see [`order_of_use`](@ref)). In October and November 2026 the speeds of SOLAR1, IMAP and ACE
differed equally from the archive (12 km/s). ACE comes after IMAP because strong radiation storms blind its plasma sensor.
"""
const FIELD_ORDER = ("SOLAR1", "DSCOVR", "IMAP", "ACE")
const PLASMA_ORDER = ("SOLAR1", "IMAP", "ACE", "DSCOVR")

# Hourly density against the archive in October and November 2026: IMAP 1.03 times the archive (two thirds of 433 hours
# between 0.89 and 1.22), ACE 0.58 (0.44 to 0.74, 569 hours), SOLAR1 0.58 (0.31 to 0.91, 565 hours) and falling.
"Median particle flux (see [`flux_medians`](@ref)) that a sensor usually shows, for the time before enough of its own data are known."
const USUAL_MEDIAN_FLUX = Dict("IMAP" => 5.5, "ACE" => 3.5, "SOLAR1" => 2.5)

"Temperature that a sensor shows in units of the one of ACE in the same half hour. October to December 2026: SOLAR1 1.4 (half between 1.2 and 1.6), IMAP 1.0."
const TEMPERATURE_SCALE = Dict("SOLAR1" => 1.4)

"Factor that brings the speed of a sensor to that of the archive. Hourly means of June to November 2026: SOLAR1 0.974 of the archive, IMAP 0.976, ACE 1.004, in every month and at all speeds from 250 to 800 km/s within 0.01."
const SPEED_SCALE = Dict("SOLAR1" => 1.025, "IMAP" => 1.025)

"""
Status of a record in the daily files of ACE with which the live feed passes it on as good, for the field and for the plasma. In October to December 2026 the feed held 97% of the plasma records with the
status 0 and with the status 1, 64% of those with 6, and none with 3 or 4.
"""
const ACE_GOOD_STATUS = (field=(0, 2), plasma=(0, 1, 6))

@inline json_number(x::Float64) = iszero(x) ? 0.0 : x
@inline json_number(x::Int) = Float64(x)
function json_number(x)::Float64
    x isa Real && !(x isa Bool) || return NaN
    value = Float64(x)
    # Compare retransmissions with isequal so that paired NaNs agree.
    # A sign on a rounded zero is not a conflicting measurement.
    return iszero(value) ? 0.0 : value
end
feed_value(row::NamedTuple, key::Symbol) = get(row, key, nothing)
feed_value(row::AbstractDict, key::Symbol) =
    haskey(row, key) ? row[key] : get(row, String(key), nothing)

"UTC minute of a NOAA time tag. A missing zone means UTC. Reject malformed suffixes."
function record_time(text)
    text isa AbstractString && isascii(text) || return nothing
    tag = match(r"\A(\d{4}-\d\d-\d\dT(?:[01]\d|2[0-3]):[0-5]\d)(?::[0-5]\d(?:\.\d+)?)?(?:Z|([+-])(\d\d):([0-5]\d))?\z", text)
    isnothing(tag) && return nothing
    stamp = tryparse(DateTime, tag[1], dateformat"yyyy-mm-ddTHH:MM")
    isnothing(stamp) && return nothing
    year(stamp) > 0 || return nothing
    isnothing(tag[2]) && return stamp
    offset = 60 * parse(Int, tag[3]) + parse(Int, tag[4])
    offset <= 14*60 || return nothing
    utc = stamp - Minute(tag[2] == "+" ? offset : -offset)
    return 1 <= year(utc) <= 9999 ? utc : nothing
end

# The frequent unzoned and Z forms have fixed ASCII positions. All
# other forms, including numeric offsets, use the full parser above.
@inline function two_digits(s::String,j)
    a = Int(codeunit(s,j)) - 48
    b = Int(codeunit(s,j+1)) - 48
    return 0 <= a <= 9 && 0 <= b <= 9 ? 10a+b : -1
end

feed_time(text) = record_time(text)
feed_time(t::DateTime) = 1 <= year(t) <= 9999 ? floor(t,Minute) : nothing
function feed_time(s::String)
    n = ncodeunits(s)
    n >= 16 || return nothing
    codeunit(s,n) == UInt8('Z') && (n -= 1)
    n in (16,19,23) || return record_time(s)
    codeunit(s,5) == codeunit(s,8) == UInt8('-') && codeunit(s,11) == UInt8('T') &&
        codeunit(s,14) == UInt8(':') || return nothing
    if n >= 19
        codeunit(s,17) == UInt8(':') && 0 <= two_digits(s,18) < 60 || return nothing
    end
    if n == 23
        codeunit(s,20) == UInt8('.') && two_digits(s,21) >= 0 &&
            UInt8('0') <= codeunit(s,23) <= UInt8('9') || return nothing
    end
    century, year = two_digits(s,1), two_digits(s,3)
    month, day = two_digits(s,6), two_digits(s,9)
    hour, minute = two_digits(s,12), two_digits(s,15)
    century >= 0 && year >= 0 && 1 <= month <= 12 && 0 <= hour < 24 && 0 <= minute < 60 || return nothing
    y = 100century + year
    y > 0 || return nothing
    day >= 1 && (day <= 28 || day <= daysinmonth(Date(y,month,1))) || return nothing
    return DateTime(y,month,day,hour,minute)
end

# String-keyed JSON objects and symbol-keyed dictionaries can read
# the matching key directly. Mixed dictionaries still prefer symbols.
@inline feed_value(row, key::Symbol, name::String) = feed_value(row,key)
@inline feed_value(row::AbstractDict{String}, key::Symbol, name::String) = get(row,name,nothing)
@inline feed_value(row::AbstractDict{Symbol}, key::Symbol, name::String) = get(row,key,nothing)

# Stage updates per sensor until both inputs have been read. Each
# product has a byte per minute: unseen, unique, or conflicting.
mutable struct FeedSensor
    records::SensorRecords
    field::Vector{UInt8}
    plasma::Vector{UInt8}
end
mutable struct FeedBatch
    first_minute::Int64
    minutes::Int
    allowed::Union{Nothing,Set{String}}
    previous::Dict{String,SensorRecords}
    current::Dict{String,FeedSensor}
end

feed_sensor(batch,source) = source isa AbstractString ? feed_sensor(batch,String(source)) : nothing
function feed_sensor(batch,source::String)
    page = get(batch.current,source,nothing)
    isnothing(page) || return page
    isempty(strip(source)) && return nothing
    name = spacecraft_name(source)
    isnothing(batch.allowed) || name in batch.allowed || return nothing
    return get!(batch.current,name) do
        r = haskey(batch.previous,name) ? deepcopy(batch.previous[name]) : SensorRecords(batch.minutes)
        FeedSensor(r,zeros(UInt8,batch.minutes),zeros(UInt8,batch.minutes))
    end
end

function store_reading!(status, flags, columns::NTuple{N,Vector{Float64}}, m, good, values, touched) where N
    if iszero(status[m])
        isnothing(touched) || push!(touched,(status,m))
        status[m] = 1
        flags[m] = good
        for i in 1:N; columns[i][m] = values[i]; end
        return 1
    elseif status[m] == 1
        same = flags[m] == good
        for i in 1:N; same &= isequal(columns[i][m],values[i]); end
        same && return 0
        status[m] = 2
        flags[m] = false
        for i in 1:N; columns[i][m] = NaN; end
        return -1
    end
    return 0
end

# Sensor slots are whole minutes, but eligibility is tested against the
# full tag. For a one-minute accumulation tagged at 00:04:10 the first
# possible use is 00:05:10, even though it occupies the 00:04 slot.
# Call after feed_time has validated the UTC tag. Round a nonzero
# sub-millisecond remainder up so no sample is admitted early.
tag_milliseconds(t::DateTime) = 1000*second(t) + millisecond(t)
function tag_milliseconds(text::AbstractString)
    s = String(text)
    n = ncodeunits(s)
    n >= 19 && codeunit(s,17) == UInt8(':') || return 0
    ms = 1000 * two_digits(s,18)
    n >= 21 && codeunit(s,20) == UInt8('.') || return ms
    factor = 100
    for j in 21:n
        digit = Int(codeunit(s,j))-48
        0 <= digit <= 9 || break
        if factor == 0
            digit > 0 && return ms+1
        else
            ms += digit*factor
            factor ÷= 10
        end
    end
    return ms
end

# The archival reader assigns a complete file to slots. For an as-of
# request, the earlier of receipt and the product cutoff closes the last
# usable interval. In either case no later slot may enter the buffer.
feed_stop(batch, minutes, ::Nothing) = (Int(minutes), 60_000)
function feed_stop(batch, minutes, received::DateTime)
    elapsed = Int128(Dates.value(received)) - Int128(batch.first_minute)*60_000
    elapsed <= 0 && return (0,0)
    slots, tail = divrem(elapsed,60_000)
    return slots < minutes ? (Int(slots),Int(tail)) : (Int(minutes),0)
end

# Specialize once per row type, including JSON arrays with eltype Any.
function read_feed_row!(batch, row, stop, ::Val{field}, touched) where field
    limit, tail = stop
    limit > 0 && row isa Union{AbstractDict,NamedTuple} || return 0
    if tail < 60_000 && row isa AbstractDict && !(keytype(row) <: AbstractString) && !(keytype(row) <: Symbol)
        for name in keys(row)
            name isa Symbol && haskey(row,String(name)) &&
                throw(ArgumentError("duplicate wind field $name"))
        end
    end
    tag = feed_value(row,:time_tag,"time_tag")
    time = feed_time(tag)
    isnothing(time) && return 0
    # The difference of two DateTime values can overflow before division.
    m = Dates.value(time) ÷ 60_000 - batch.first_minute + 1
    1 <= m <= limit || return 0
    m == limit && tail < 60_000 && tag_milliseconds(tag) > tail && return 0
    source = feed_value(row,:source,"source")
    if ACE_CLOCK_START <= time < ACE_CLOCK_END && source isa AbstractString &&
       !isempty(strip(source)) && spacecraft_name(source)=="ACE"
        return 0
    end
    page = feed_sensor(batch,source)
    isnothing(page) && return 0
    r = page.records
    if field && !r.plasma_sent[m]
        # This field-only minute now counts as a failed plasma report.
        # Never revive stale values from an absent plasma record.
        r.v[m] = r.n[m] = r.t[m] = NaN
        r.plasma_good[m] = false
    end
    r.plasma_sent[m] = true
    good = json_number(feed_value(row,:overall_quality,"overall_quality")) == 0
    if field
        v = (json_number(feed_value(row,:bx_gsm,"bx_gsm")),
             json_number(feed_value(row,:by_gsm,"by_gsm")),
             json_number(feed_value(row,:bz_gsm,"bz_gsm")),
             json_number(feed_value(row,:bt,"bt")))
        return store_reading!(page.field,r.field_good,(r.bx,r.by,r.bz,r.b),m,good,v,touched)
    end
    v = (json_number(feed_value(row,:proton_speed,"proton_speed")),
         json_number(feed_value(row,:proton_density,"proton_density")),
         json_number(feed_value(row,:proton_temperature,"proton_temperature")))
    return store_reading!(page.plasma,r.plasma_good,(r.v,r.n,r.t),m,good,v,touched)
end

function feed_sources(sources)
    isnothing(sources) && return nothing
    !(sources isa AbstractString) && applicable(iterate,sources) ||
        throw(ArgumentError("expected a collection of spacecraft names"))
    ids = Set{String}()
    for source in sources
        source isa Union{Symbol,AbstractString} || throw(ArgumentError("expected a collection of spacecraft names"))
        id = spacecraft_name(source)
        id in ids && throw(ArgumentError("repeated spacecraft in sources"))
        push!(ids,id)
    end
    return ids
end

function check_product_cutoffs(minutes,field_minutes,plasma_minutes)
    0 <= field_minutes <= minutes && 0 <= plasma_minutes <= minutes ||
        throw(ArgumentError("product cutoffs must be inside the input interval"))
end

function feed_batch(records,origin,minutes,sources,field_minutes=minutes,plasma_minutes=minutes)
    second(origin) == millisecond(origin) == 0 || throw(ArgumentError("feed origin must begin a minute"))
    0 <= minutes <= typemax(Int) || throw(ArgumentError("invalid feed length"))
    check_product_cutoffs(minutes,field_minutes,plasma_minutes)
    allowed = feed_sources(sources)

    # Reject ambiguous state before modifying any measurement. A replay
    # must resolve to the same instrument even if the spelling changed.
    existing = Dict{String,SensorRecords}()
    columns = IdSet{Vector}()
    for (name, r) in records
        check_sensor_shape(r, minutes)
        # A shared column would let an update to one instrument
        # overwrite another and manufacture agreement.
        for i in 1:fieldcount(SensorRecords)
            column = getfield(r, i)
            column in columns && throw(ArgumentError("sensor columns must use separate vectors"))
            push!(columns, column)
        end
        id = spacecraft_name(name)
        haskey(existing, id) && throw(ArgumentError("repeated spacecraft in existing records"))
        existing[id] = r
    end
    return FeedBatch(Dates.value(origin) ÷ 60_000,Int(minutes),allowed,existing,Dict{String,FeedSensor}())
end

# Keep one receipt for all simultaneous pages, while specializing the
# inner loop on each page's own array type. A mixed list of instruments
# must not box every minute of a long history.
struct FeedPages{I}
    columns::I
end

function read_product!(batch,rows,stop,product,touched)
    total = used = 0
    for row in rows
        total += 1
        used += read_feed_row!(batch,row,stop,product,touched)::Int
    end
    return used, total-used
end

function read_product!(batch,pages::FeedPages,stop,product,touched)
    used = dropped = 0
    for rows in pages.columns
        n,m = read_product!(batch,rows,stop,product,touched)::Tuple{Int,Int}
        used += n
        dropped += m
    end
    return used,dropped
end

function read_feed_pages!(batch,mag,wind,field_minutes,plasma_minutes,touched,received=nothing)
    field = feed_stop(batch,field_minutes,received)
    plasma = feed_stop(batch,plasma_minutes,received)
    a,b = read_product!(batch,mag,field,Val(true),touched)
    c,d = read_product!(batch,wind,plasma,Val(false),touched)
    return a+c,b+d
end

"""
    read_noaa_records!(records, mag, wind, origin, minutes; field_minutes=minutes, plasma_minutes=minutes, sources=nothing)

Adds the records of the two NOAA files (parsed JSON arrays) to `records`, a dictionary from the name of the
spacecraft to its [`SensorRecords`](@ref). Element 1 begins at the UTC minute `origin`. The rows may
be named tuples or dictionaries with string or symbol keys. A record
with an unknown form is skipped. ACE records with known early time tags
from 12 May 2006 at 13:00 UTC until 13 May at 13:00 UTC are skipped.
Returns the numbers of records that were used and skipped.
New keys use uppercase spacecraft names without surrounding whitespace. Existing unambiguous
keys are preserved. Each column needs independent writable storage.
Within one call, identical records for a spacecraft, UTC minute and product count once. If the
measurements or quality disagree, all copies count as skipped and the product at that minute
is marked missing. A later call can replace that minute with a corrected reading.

`field_minutes` and `plasma_minutes` limit each product to the first
that many completed minutes after `origin`. Both lie between zero and
`minutes`, inclusive. To admit only particular spacecraft, supply a
collection of distinct names in `sources`. Excluded records count as
skipped and do not create or update a spacecraft.

The feed leaves out most plasma records that failed the checks of the provider. A minute with magnetic-field
data but without plasma data therefore counts as a flagged plasma record.
"""
function read_noaa_records!(records::AbstractDict{String,SensorRecords}, mag, wind, origin::DateTime, minutes::Integer;
                            field_minutes::Integer=minutes, plasma_minutes::Integer=minutes, sources=nothing)
    batch = feed_batch(records,origin,minutes,sources,field_minutes,plasma_minutes)
    counts = read_feed_pages!(batch,mag,wind,field_minutes,plasma_minutes,nothing)
    for (name,page) in batch.current
        if haskey(batch.previous,name)
            r = batch.previous[name]
            for i in 1:fieldcount(SensorRecords)
                copyto!(getfield(r,i),getfield(page.records,i))
            end
        else
            records[name] = page.records
        end
    end
    return counts
end

# A snapshot owns its records. Across many small receipts, keep one
# set of flags and reset just the sensor, product and minute slots
# touched by the current receipt.
mutable struct FeedReceipts{R}
    batch::FeedBatch
    records::R
    touched::Vector{Tuple{Vector{UInt8},Int}}
    ready::Bool
    untimed::Bool
    last_receipt::Union{Nothing,DateTime}
end

"""
    feed_receipts(origin, minutes; sources=nothing, records=Dict{String,SensorRecords}())

Start a private set of NOAA receipts. The caller transfers ownership
of the supplied records and their columns. Copy shared records first.
Do not resize or modify those arrays while feeding the snapshot.
"""
function feed_receipts(origin::DateTime, minutes::Integer; sources=nothing,
                       records::AbstractDict{String,SensorRecords}=Dict{String,SensorRecords}())
    batch = feed_batch(records,origin,minutes,sources)
    for (name,r) in batch.previous
        isnothing(batch.allowed) || name in batch.allowed || continue
        batch.current[name] = FeedSensor(r,zeros(UInt8,batch.minutes),zeros(UInt8,batch.minutes))
    end
    return FeedReceipts(batch,records,Tuple{Vector{UInt8},Int}[],true,false,nothing)
end

"""
    read_noaa_receipt!(receipts, mag, wind; field_minutes, plasma_minutes, received=nothing)

Supply one group of pages per receipt instant in strictly increasing
time order. Flatten simultaneous pages into one iterator for each
product. For an archive with no receipt clock, omit `received` on every
call and supply the pages in archival order. The limits and counts
are as in `read_noaa_records!`. Later receipts can revise an earlier
reading. With a UTC receipt, the full one-minute interval starting at the
record time must have ended by receipt and by the product cutoff. On
any failure discard this private snapshot and its records. When supplied,
`accepted_days` accumulates unique accepted readings by 1,440-minute
block from the origin. Conflicting copies do not contribute.
"""
function read_noaa_receipt!(receipts::FeedReceipts, mag, wind;
                            field_minutes::Integer=receipts.batch.minutes,
                            plasma_minutes::Integer=receipts.batch.minutes,
                            received::Union{Nothing,DateTime}=nothing,
                            accepted_days::Union{Nothing,Vector{Int}}=nothing)
    isnothing(accepted_days) || length(accepted_days)==cld(receipts.batch.minutes,1440) ||
        throw(DimensionMismatch("one count per day of wind data is required"))
    receipts.ready || throw(ArgumentError("cannot reuse an incomplete wind receipt"))
    receipts.ready = false
    previous = receipts.last_receipt
    if isnothing(received)
        isnothing(previous) || throw(ArgumentError("missing time after a timed wind receipt"))
        receipts.untimed = true
    else
        receipts.untimed && throw(ArgumentError("cannot mix timed and untimed wind receipts"))
        isnothing(previous) || received > previous ||
            throw(ArgumentError("group simultaneous wind receipts and supply them in time order"))
        receipts.last_receipt = received
    end
    check_product_cutoffs(receipts.batch.minutes,field_minutes,plasma_minutes)
    counts = read_feed_pages!(receipts.batch,mag,wind,field_minutes,plasma_minutes,receipts.touched,received)
    for (status,m) in receipts.touched
        if !isnothing(accepted_days) && status[m]==1
            accepted_days[cld(m,1440)] += 1
        end
        status[m] = 0
    end
    empty!(receipts.touched)
    receipts.ready = true
    return counts
end

"Return the private records so far. Later receipts can change the returned arrays."
function received_records(receipts::FeedReceipts)
    receipts.ready || throw(ArgumentError("cannot use an incomplete wind receipt"))
    for (name,page) in receipts.batch.current
        haskey(receipts.batch.previous,name) || (receipts.records[name] = page.records)
    end
    return receipts.records
end
