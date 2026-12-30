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

function json_number(x)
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
    (isnothing(stamp) || isnothing(tag[2])) && return stamp
    offset = 60 * parse(Int, tag[3]) + parse(Int, tag[4])
    offset <= 14*60 || return nothing
    return stamp - Minute(tag[2] == "+" ? offset : -offset)
end

# One feed snapshot can contain retransmissions. Keep conflicts marked
# through the end of the batch, even if the first value reappears later.
function _noaa_minutes(rows, fields::NTuple{N,Symbol}, origin, minutes) where N
    samples = Dict{Tuple{String,Int},Union{Nothing,Tuple{NTuple{N,Float64},Bool}}}()
    count = 0
    for row in rows
        count += 1
        row isa Union{AbstractDict,NamedTuple} || continue
        time = record_time(feed_value(row, :time_tag))
        source = feed_value(row, :source)
        (time === nothing || !(source isa AbstractString) || isempty(strip(source))) && continue
        m = Dates.value(time - origin) ÷ 60_000 + 1
        1 <= m <= minutes || continue
        key = (spacecraft_name(source), m)
        values = map(k -> json_number(feed_value(row, k)), fields)
        sample = (values, json_number(feed_value(row, :overall_quality)) == 0)
        prior = get!(samples, key, sample)
        isequal(prior, sample) || (samples[key] = nothing)
    end
    return samples, count
end

"""
    read_noaa_records!(records, mag, wind, origin, minutes)

Adds the records of the two NOAA files (parsed JSON arrays) to `records`, a dictionary from the name of the
spacecraft to its [`SensorRecords`](@ref). Element 1 begins at the UTC minute `origin`. The rows may
be named tuples or dictionaries with string or symbol keys. A record
with an unknown form is skipped. Returns the numbers of records that were used and skipped.
New keys use uppercase spacecraft names without surrounding whitespace. Existing unambiguous
keys are preserved. Each column needs independent writable storage.
Within one call, identical records for a spacecraft, UTC minute and product count once. If the
measurements or quality disagree, all copies count as skipped and the product at that minute
is marked missing. A later call can replace that minute with a corrected reading.

The feed leaves out most plasma records that failed the checks of the provider. A minute with magnetic-field
data but without plasma data therefore counts as a flagged plasma record.
"""
function read_noaa_records!(records::AbstractDict{String,SensorRecords}, mag, wind, origin::DateTime, minutes::Integer)
    second(origin) == millisecond(origin) == 0 || throw(ArgumentError("feed origin must begin a minute"))
    minutes >= 0 || throw(ArgumentError("negative feed length"))
    # Reject ambiguous state before modifying any measurement. A replay
    # must resolve to the same instrument even if the spelling changed.
    existing = Dict{String,String}()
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
        existing[id] = name
    end
    field, nfield = _noaa_minutes(mag, (:bx_gsm, :by_gsm, :bz_gsm, :bt), origin, minutes)
    plasma, nplasma = _noaa_minutes(wind, (:proton_speed, :proton_density, :proton_temperature), origin, minutes)
    used = 0
    for ((source, m), sample) in field
        r = get!(() -> SensorRecords(minutes), records, get(existing, source, source))
        data, good = something(sample, ((NaN, NaN, NaN, NaN), false))
        r.bx[m], r.by[m], r.bz[m], r.b[m] = data
        r.field_good[m] = good
        r.plasma_sent[m] = true
        used += !isnothing(sample)
    end
    for ((source, m), sample) in plasma
        r = get!(() -> SensorRecords(minutes), records, get(existing, source, source))
        data, good = something(sample, ((NaN, NaN, NaN), false))
        r.v[m], r.n[m], r.t[m] = data
        r.plasma_sent[m] = true
        r.plasma_good[m] = good
        used += !isnothing(sample)
    end
    return used, nfield + nplasma - used
end
