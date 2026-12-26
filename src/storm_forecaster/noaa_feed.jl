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

json_number(x) = x isa Real && !(x isa Bool) ? Float64(x) : NaN
"Start of the minute of a record such as `2026-12-22T19:58:00`; `nothing` when the text is not a time."
function record_time(text)
    text isa AbstractString && length(text) >= 16 || return nothing
    return tryparse(DateTime, String(first(text, 16)), dateformat"yyyy-mm-ddTHH:MM")
end

"""
    read_noaa_records!(records, mag, wind, origin)

Adds the records of the two NOAA files (parsed JSON arrays) to `records`, a dictionary from the name of the
spacecraft to its [`SensorRecords`](@ref). Element `m` of the records covers minute `m` after `origin`. A record
with an unknown form is skipped. Returns the numbers of records that were used and skipped.

The feed leaves out most plasma records that failed the checks of the provider. A minute with magnetic-field
data but without plasma data therefore counts as a flagged plasma record.
"""
function read_noaa_records!(records::AbstractDict{String,SensorRecords}, mag, wind, origin::DateTime, minutes::Integer)
    used = 0; skipped = 0
    place(row) = begin
        row isa Union{AbstractDict,NamedTuple} || return nothing
        time = record_time(get(row, :time_tag, nothing)); source = get(row, :source, nothing)
        (time === nothing || !(source isa AbstractString) || isempty(source)) && return nothing
        m = Dates.value(time - origin) ÷ 60_000 + 1
        return 1 <= m <= minutes ? (get!(() -> SensorRecords(minutes), records, String(source)), m) : nothing
    end
    good(row) = json_number(get(row, :overall_quality, nothing)) == 0
    for row in mag
        at = place(row); if at === nothing; skipped += 1; continue; end
        r, m = at; used += 1
        r.bx[m] = json_number(get(row, :bx_gsm, nothing)); r.by[m] = json_number(get(row, :by_gsm, nothing)); r.bz[m] = json_number(get(row, :bz_gsm, nothing))
        r.b[m] = json_number(get(row, :bt, nothing)); r.field_good[m] = good(row)
        r.plasma_sent[m] = true
    end
    for row in wind
        at = place(row); if at === nothing; skipped += 1; continue; end
        r, m = at; used += 1
        r.v[m] = json_number(get(row, :proton_speed, nothing)); r.n[m] = json_number(get(row, :proton_density, nothing)); r.t[m] = json_number(get(row, :proton_temperature, nothing))
        r.plasma_sent[m] = true; r.plasma_good[m] = good(row)
    end
    return used, skipped
end
