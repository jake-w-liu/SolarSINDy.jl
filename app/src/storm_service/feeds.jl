# The sources of the storm forecast and how their answers are read.
#
#   NOAA SWPC       one-minute solar wind of every spacecraft at L1 (last 24 hours), quick-look Dst (last seven days)
#   NOAA SWPC       daily files of ACE, only to fill the store after a start or a long pause
#   WDC Kyoto       monthly table of the quick-look Dst, only while the copy at NOAA is silent
#   USGS            minute values of four stations and the index Dst4
#   INTERMAGNET     minute values of three stations, from the node at the British Geological Survey

const NOAA = "https://services.swpc.noaa.gov"
const ACE_DAILY = "https://sohoftp.nascom.nasa.gov/sdb/goes/ace/daily"
const USGS = "https://geomag.usgs.gov/ws/data/"
const KYOTO = "https://wdc.kugi.kyoto-u.ac.jp/dst_realtime"
const INTERMAGNET = "https://imag-data.bgs.ac.uk/GIN_V1/GINServices"

# The two-week quiet level uses the slow response to twenty days of wind.
# Selecting the spacecraft for those days needs another twenty days of readings.
# Allow for the earlier starts, the leading partial day and missing measurements.
const HISTORY_DAYS = 62                       # days of wind and positions, including today
const ACE_BACKFILL_DAYS = 26                  # completed daily files to request at most on startup
const WIND_FIELDS = 10                        # bx by bz b v n t, field good, plasma good, kind of the record
# Kinds of a wind record: from the live feed without and with plasma data, and from a daily file without and with plasma data.
const LIVE_RECORD, DAILY_RECORD = (0, 1), (2, 3)
const EARTH_RADIUS_KM = 6371.2
const USGS_STATIONS = ("HON", "SJG", "GUA", "TUC")
# The stations from INTERMAGNET with the kind of the data for which the start-value module was fitted, and another kind that takes its place when an
# observatory changes over (Güímar did on 14 December 2026). The two kinds have different base values, there 229 nT apart, so they are separate series.
const INTERMAGNET_KINDS = Dict("KAK" => ("adjusted", "reported"), "GUI" => ("reported", "adjusted"), "HYB" => ("reported", "adjusted"))
const STATIONS = (USGS_STATIONS..., "KAK", "GUI", "HYB")
second_kind(name) = "$name-$(INTERMAGNET_KINDS[name][2])"
const SECOND_KINDS = Dict(second_kind(name) => name for name in keys(INTERMAGNET_KINDS))        # name of the series => station

parse_json(text) = JSON.parse(text; allownan=true)
iso(time::DateTime) = Dates.format(time, dateformat"yyyy-mm-ddTHH:MM:SS") * "Z"
"A time such as 2026-12-22T21:46:00.000Z; `nothing` when the text is not a time."
utc_time(text) = text isa AbstractString && length(text) >= 16 ? tryparse(DateTime, String(replace(first(text, 16), ' ' => 'T')), dateformat"yyyy-mm-ddTHH:MM") : nothing
usable_number(x) = x isa Real && !(x isa Bool) && isfinite(x)
spacecraft_name(x) = x isa AbstractString && occursin(r"^[a-zA-Z0-9][a-zA-Z0-9_ .-]{0,79}$", x)

# ---- solar wind ----------------------------------------------------------------------------------------------------------
"Read the two answers independently. A broken answer, or one without any records, must not cost the other stream."
function wind_rows(text)
    text isa Exception && return text
    try
        rows = parse_json(text)
        rows isa AbstractVector || return SourceError("expected a list of solar-wind records")
        valid = [row for row in rows if row isa AbstractDict && spacecraft_name(get(row, :source, nothing)) && SF.record_time(get(row, :time_tag, nothing)) !== nothing]
        return isempty(valid) ? SourceError("no solar-wind records") : valid
    catch e
        e isa InterruptException && rethrow()
        return SourceError("unreadable solar-wind records")
    end
end
"""
Puts the records of the two NOAA files into the store. `field` and `plasma` are texts, or exceptions when a file could not be read; one of the two is
enough. Returns the time of the newest good field value and what was wrong.
"""
function store_wind!(wind::DayStore, field, plasma, now::DateTime)
    field, plasma = wind_rows(field), wind_rows(plasma)
    field isa Exception && plasma isa Exception && throw(field)
    origin = DateTime(Date(now) - Day(1)); records = Dict{String,SF.SensorRecords}(); rows(x) = x isa Exception ? () : x
    used, _ = SF.read_noaa_records!(records, rows(field), rows(plasma), origin, 2880)
    used > 0 || throw(SourceError("no usable solar-wind records"))
    newest = maximum(store_records!(wind, name, r, origin, now; plasma=!(plasma isa Exception)) for (name, r) in records)
    return newest, join(("no $name: $(sprint(showerror, x))" for (name, x) in (("magnetic field", field), ("plasma", plasma)) if x isa Exception), "; ")
end
"""
Numbers that no sensor can have measured are missing values, also in a record that is marked as good. The daily files of ACE, for example, hold the speed -9999.9 in 3,000 good
records a year.
"""
possible(x, low, high) = low < x <= high ? x : NaN
"""
Stores the records of one spacecraft. A value that is already known stays when the answer has none for its minute. `kinds` tells where the records come from; a minute that came
with the live feed keeps this mark. Without `plasma` the answer with the plasma data is missing, and the kind stays open.
"""
function store_records!(wind::DayStore, name, r::SF.SensorRecords, origin::DateTime, now::DateTime; plasma::Bool=true, kinds=LIVE_RECORD)
    newest = NEVER
    for m in eachindex(r.bz)
        time = origin + Minute(m - 1)
        (time <= now + Minute(2) && (r.plasma_sent[m] || isfinite(r.bz[m]))) || continue
        x = step_values(wind, name, time); bz, speed = possible(r.bz[m], -500, 500), possible(r.v[m], 100, 4000)
        if isfinite(bz); x[1:4] .= (possible(r.bx[m], -500, 500), possible(r.by[m], -500, 500), bz, possible(r.b[m], 0, 500)); x[8] = r.field_good[m]; r.field_good[m] && (newest = time); end
        if isfinite(speed); x[5:7] .= (speed, possible(r.n[m], 0, 500), possible(r.t[m], 0, 1e9)); x[9] = r.plasma_good[m]; end
        plasma && (x[10] = (x[10] in LIVE_RECORD ? LIVE_RECORD : kinds)[(r.plasma_sent[m] || with_plasma(x[10])) ? 2 : 1])
        store!(wind, name, time, x)
    end
    return newest
end
"""
Takes over the hourly positions of the spacecraft: the distance from the Earth along the Sun line [Earth radii] and the latitude above the ecliptic as seen from the Earth [degrees].
The answer reaches back over a month. Returns the time of the newest position.
"""
function store_positions!(positions::DayStore, text::AbstractString, now::DateTime)
    newest = NEVER
    for row in parse_json(text)
        row isa AbstractDict || continue
        time = utc_time(get(row, :time_tag, nothing)); name = get(row, :source, nothing); at = [get(row, k, nothing) for k in (:x_gse, :y_gse, :z_gse)]
        time !== nothing && time <= now && spacecraft_name(name) && all(usable_number, at) || continue
        x, y, z = at ./ EARTH_RADIUS_KM; 150 <= x <= 300 && hypot(y, z) <= 150 || continue
        store!(positions, name, floor(time, Hour), (x, atand(z, hypot(x, y)))); newest = max(newest, time)
    end
    newest == NEVER && throw(SourceError("the answer holds no positions"))
    return newest
end
"Newest known distance from the Earth along the Sun line for each spacecraft [Earth radii]."
distances(positions::DayStore) = Dict(name => step_values(positions, name, newest_time(positions, name))[1] for name in names_of(positions) if newest_time(positions, name) != NEVER)
"Latitude of a spacecraft for each five-minute bin from the beginning of `first` on; hours without a position take the one before them, the first hours the first one that is known."
function latitudes(positions::DayStore, name, first::Date, days::Integer)
    hourly = series(positions, name, 2, first, days); known = findfirst(isfinite, hourly); known === nothing && return fill(NaN, 288days)
    hourly[1:known-1] .= hourly[known]; for h in known+1:length(hourly); isfinite(hourly[h]) || (hourly[h] = hourly[h-1]); end
    return repeat(hourly; inner=12)
end

with_plasma(kind) = kind == LIVE_RECORD[2] || kind == DAILY_RECORD[2]
"The records of one spacecraft from the beginning of `first` on."
function sensor_records(wind::DayStore, name, first::Date, days::Integer)
    column(k) = series(wind, name, k, first, days); flag(k) = column(k) .== 1
    return SF.SensorRecords((column(k) for k in 1:7)..., flag(8), flag(9), with_plasma.(column(10)))
end

ace_url(day::Date, kind) = "$ACE_DAILY/$(Dates.format(day, dateformat"yyyymmdd"))_ace_$(kind)_1m.txt"
"Puts one day of ACE (texts of the magnetic-field and the plasma file) into the store."
function store_ace_day!(wind::DayStore, day::Date, field_text::AbstractString, plasma_text::AbstractString, now::DateTime)
    r = SF.SensorRecords(1440)
    for (text, columns, plasma) in ((field_text, (8, 9, 10, 11), false), (plasma_text, (8, 9, 10), true)), line in eachline(IOBuffer(text))
        (isempty(line) || line[1] in (':', '#')) && continue
        f = split(line); length(f) >= maximum(columns) || continue
        clock = tryparse(Int, f[4]); status = tryparse(Int, f[7]); (clock === nothing || status === nothing || status == 9) && continue
        m = 60 * (clock ÷ 100) + clock % 100 + 1; 1 <= m <= 1440 || continue
        x = map(c -> something(tryparse(Float64, f[c]), NaN), columns)
        if plasma; r.plasma_sent[m] = true; r.plasma_good[m] = status in SF.ACE_GOOD_STATUS.plasma; r.n[m], r.v[m], r.t[m] = x
        else; r.bx[m], r.by[m], r.bz[m], r.b[m] = x; r.field_good[m] = status in SF.ACE_GOOD_STATUS.field; end
    end
    return store_records!(wind, "ACE", r, DateTime(day), now; kinds=DAILY_RECORD)
end

# ---- ground stations -----------------------------------------------------------------------------------------------------
"Names of the stations and of the index Dst4 in the store of minute values."
const DST4 = "DST4"
usgs_url(name, from::DateTime, to::DateTime) = USGS * "?id=" * (name == DST4 ? "USGS&elements=Dst4" : "$name&elements=H") * "&type=variation&sampling_period=60&format=json&starttime=$(iso(from))&endtime=$(iso(to))"
"The first component of the answer is the horizontal intensity, as in the data of the fit."
function intermagnet_url(name, from::DateTime, to::DateTime)
    station = get(SECOND_KINDS, name, name); kind = INTERMAGNET_KINDS[station][station == name ? 1 : 2]
    return INTERMAGNET * "?Request=GetData&observatoryIagaCode=$station&samplesPerDay=minute&format=iaga2002&dataStartDate=$(Date(from))&dataDuration=$(Dates.value(Date(to) - Date(from)) + 1)&publicationState=$kind&orientation=HDZF"
end
station_url(name, from, to) = name in USGS_STATIONS || name == DST4 ? usgs_url(name, from, to) : intermagnet_url(name, from, to)

"Puts minute values of one station into the store. Returns the time of the newest one."
function store_minutes!(stations::DayStore, name, text::AbstractString, now::DateTime)
    newest = NEVER; rows = 0
    function take(time, value)
        time === nothing && return
        rows += 1; (usable_number(value) && abs(value) < 88_000 && time <= now) || return         # 88888 and 99999 stand for missing values
        store!(stations, name, time, (value,)); newest = max(newest, time)
    end
    if name in USGS_STATIONS || name == DST4
        answer = parse_json(text); values = get(answer, :values, nothing); times = get(answer, :times, nothing)
        (values === nothing || times === nothing || isempty(values)) && throw(SourceError("the answer holds no values"))
        length(times) == length(values[1][:values]) || throw(SourceError("the times and minute values have different lengths"))
        for (t, v) in zip(times, values[1][:values]); take(utc_time(t), v); end
    else
        for line in eachline(IOBuffer(text)); f = split(line); length(f) >= 4 && length(f[1]) == 10 && isdigit(f[1][1]) && take(utc_time(f[1] * ' ' * f[2]), tryparse(Float64, f[4])); end
    end
    rows > 0 || throw(SourceError("the answer holds no minutes"))
    return newest
end

# ---- quick-look Dst ------------------------------------------------------------------------------------------------------
"Takes over the quick-look values of the last days. Returns the beginning of the newest hour."
function store_quick_look!(quick::DstNow.QuickLookStore, text::AbstractString, received::DateTime)
    hours = DateTime[]; values = Float64[]
    for row in parse_json(text)
        row isa AbstractDict || continue
        time = utc_time(get(row, :time_tag, nothing)); value = get(row, :dst, nothing); value isa AbstractString && (value = tryparse(Float64, value))
        time !== nothing && time <= received && minute(time) == 0 && usable_number(value) && DstNow.plausible(value) && (push!(hours, time); push!(values, value))
    end
    isempty(hours) && throw(SourceError("the answer holds no values"))
    DstNow.update!(quick, received, hours, values)
    return maximum(hours)
end
kyoto_url(month::Date) = "$KYOTO/$(Dates.format(month, "yyyymm"))/dst$(Dates.format(month, "yymm")).for.request"
"The same from a monthly table of the data centre in Kyoto. Only the last seven days are taken, as in the list of NOAA."
function store_kyoto_month!(quick::DstNow.QuickLookStore, text::AbstractString, received::DateTime)
    month = LiveInputs.read_kyoto_month(text); new = findall(i -> received - Day(7) <= month.stamps[i] <= received && usable_number(month.values[i]) && DstNow.plausible(month.values[i]), eachindex(month.stamps))
    isempty(new) && throw(SourceError("the table holds no value of the last week"))
    DstNow.update!(quick, received, month.stamps[new], Float64.(month.values[new]))
    return maximum(month.stamps[new])
end
function save_quick_look(quick::DstNow.QuickLookStore, path, first::Date)
    filter!(((hour, _),) -> hour >= DateTime(first), quick.values)
    filter!(((hour, _),) -> haskey(quick.values, hour), quick.received)
    return replace_file(path) do io
        println(io, "hour,dst_nt,received,actual_received")
        for hour in sort!(collect(keys(quick.values)))
            v, seen = quick.values[hour]
            println(io, hour, ',', v, ',', seen, ',', receipt_time(quick, hour))
        end
    end
end
receipt_time(quick, hour) = DstNow.received_at(quick, hour)
function load_quick_look!(quick::DstNow.QuickLookStore, path)
    isfile(path) || return quick
    for line in Iterators.drop(eachline(path), 1)
        f = split(line, ','); length(f) in (3, 4) || continue
        hour, value, seen = tryparse(DateTime, f[1]), tryparse(Float64, f[2]), tryparse(DateTime, f[3])
        actual = length(f) == 4 ? tryparse(DateTime, f[4]) : seen
        any(isnothing, (hour, value, seen, actual)) && continue
        hour == floor(hour, Hour) && actual >= seen >= hour && DstNow.plausible(value) || continue
        quick.values[hour] = (value, seen)
        actual > seen ? (quick.received[hour] = actual) : delete!(quick.received, hour)
    end
    return quick
end
