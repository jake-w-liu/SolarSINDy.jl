"""
    LiveInputs

Reads the public sources that `CMEStormOdds` needs for a forecast of the present moment, or for a replay
from stored files. Include `CMEStormOdds.jl` first; this module needs the package JSON in addition.

| Input | Source |
|---|---|
| CME cone analyses, simulation runs | DONKI, NASA/CCMC (every version of every entry, with the time it was filed) |
| solar wind field and speed | NOAA/SWPC real-time solar wind, one-minute values of the active spacecraft (SOLAR-1 in December 2026; the fit used ACE) |
| ions 1060-1900 keV | NOAA/SWPC, EPAM instrument of ACE, five-minute values (field `p7`) |
| Dst of the last week | Kyoto quicklook Dst as passed on by NOAA/SWPC (stamp = start of the hour) |
| Dst of the last month | monthly real-time and provisional files of WDC Kyoto |
| mean field of the last year | hourly OMNI data of NASA/SPDF |

`fetch_catalogue` reads the catalogue and nothing else; `fetch_state` reads the state near the Earth and leaves
out every source for which the caller has own values. A source that does not answer, an entry that cannot be
read and an impossible value are named in `problems` and left out; none of them ends the program. All
addresses are asked at the same time and within one limit of time, which begins after Julia has compiled the program.
"""
module LiveInputs

using Dates, Downloads, JSON
using ..CMEStormOdds
import ..CMEStormOdds: PHYSICAL, is_fill, cleaned, merge_entries, simulations_down

export read_donki, read_state, read_kyoto_month, read_omni_year, fetch_catalogue, fetch_state

const DONKI = "https://ccmc.gsfc.nasa.gov/DONKI-API/get/"
const SWPC = "https://services.swpc.noaa.gov/"
const KYOTO = "https://wdc.kugi.kyoto-u.ac.jp/"
const OMNI = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/"
"Hours between the end of a simulation run and its public entry."
const RUN_DELAY = Hour(1)
"Folder for files that change rarely (monthly Dst, yearly OMNI), so that they are not asked for again at every forecast."
const CACHE = joinpath(tempdir(), "cme-storm-odds")

# ------------------------------------------------------------------------------------ parts of an answer

"UTC time such as 2026-12-22T12:35Z, 2026-12-22 12:35:10.000 or 2026-12-22T14:35:10+02:00; `nothing` if the text is no time."
function utc(s)
    s isa AbstractString || return nothing
    m = match(r"^\s*([0-9]{4}-[0-9]{2}-[0-9]{2})[T ]([0-9]{2}:[0-9]{2})(?:(:[0-9]{2})(?:\.([0-9]+))?)?\s*(?:Z|UTC|([+-])([0-9]{2}):?([0-9]{2}))?\s*$", s)
    m === nothing && return nothing
    t = tryparse(DateTime, m[1] * "T" * m[2] * something(m[3], ":00"))
    t === nothing && return nothing
    if m[4] !== nothing
        # DateTime has millisecond resolution. Never round a filing into an earlier issue.
        fraction = m[4]
        ms = parse(Int, rpad(first(fraction, 3), 3, '0'))
        t += Millisecond(ms + any(!=('0'), Iterators.drop(fraction, 3)))
    end
    m[5] === nothing && return t
    h, minute = parse(Int, m[6]), parse(Int, m[7])
    h <= 23 && minute <= 59 || return nothing
    shift = Hour(h) + Minute(minute)
    return m[5] == "+" ? t - shift : t + shift
end
"Finite number given as a number or as text, otherwise `NaN`."
function number(x)
    x isa AbstractString && (x = tryparse(Float64, strip(x)))
    return x isa Real && !(x isa Bool) && isfinite(x) ? Float64(x) : NaN
end
whole(x, default) = (v = number(x); abs(v) < 1e9 ? round(Int, v) : default)
yes(x) = x === true || x == "true"
entry(x, name) = get(x, name, nothing)
"First line of an error message."
reason(err) = first(first(split(sprint(showerror, err), '\n')), 200)

"""
Convert dictionaries and named tuples to records with symbol keys. A table whose first row holds the names of the columns is
turned into records; NOAA has changed between the two forms. An entry that cannot be read (a name with a NUL sign, a
broken escape sequence) is left out like one that is no record.
"""
function records(name, list, problems, broken=Set{String}())
    rows, heads, skipped = Dict{Symbol,Any}[], nothing, 0
    list === nothing && return rows
    if !(list isa Union{AbstractVector,Tuple})
        push!(problems, "$name: the answer is no list"); push!(broken, name)
        return rows
    end
    for k in eachindex(list)
        try
            r = list[k]
            if r isa Union{AbstractDict,NamedTuple}
                push!(rows, Dict{Symbol,Any}(Symbol(a) => b for (a, b) in pairs(r)))
            elseif k == 1 && r isa AbstractVector && all(h -> h isa AbstractString, r)
                heads = Symbol.(r)
            elseif heads !== nothing && r isa AbstractVector
                push!(rows, Dict{Symbol,Any}(zip(heads, r)))
            else
                skipped += 1
            end
        catch err
            err isa InterruptException && rethrow()
            skipped += 1
        end
    end
    skipped > 0 && (push!(problems, "$name: $skipped entries that cannot be read left out"); push!(broken, name))
    return rows
end

"""
Parsed list of an answer, or `nothing` if there is none; the reason goes to `problems`. An empty body is an empty list: DONKI answers so if nothing is on file.
The files of NOAA can hold a bare NaN for a missing value, and NUL bytes can follow their end. Neither costs the other entries.
"""
function parsed(name, answer, problems)
    answer isa Exception && (push!(problems, "$name: $(reason(answer))"); return nothing)
    answer = String(rstrip(answer, '\0'))
    isempty(strip(answer)) && return Any[]
    list = try JSON.parse(answer; allownan=true) catch err; err isa InterruptException ? rethrow() : nothing end
    list isa AbstractVector && return list
    push!(problems, "$name: the answer is no list of entries, it starts with $(repr(first(strip(answer), 60)))")
    return nothing
end

# ------------------------------------------------------------------------------------ catalogue

"""
First sight of a CME: the time in its name, or else the start time given in the entry. `t21`: time at 21.5 solar radii as given, `leg`:
usual time from the first sight to that distance, `known`: when the entry was on file. If the two times do not fit together,
one of them is mistyped. The one that lies closer before the filing counts, because CMEs are entered within hours or days.
"""
function first_sight(id, x, t21, leg, known, problems)
    t = something(utc(first(id, 19)), utc(entry(x, :associatedCMEstartTime)), utc(entry(x, :cmeStartTime)), Some(nothing))
    t === nothing && error("no start time")
    (t21 === nothing || t <= t21 <= t + Hour(30)) && return t
    age(s) = known - s >= -Hour(2) ? known - s : Millisecond(Day(100_000))
    age(t21) <= Day(9) && age(t21) < age(t) || return t
    push!(problems, "$id: the time in the name does not fit the time at 21.5 solar radii, which lies closer to the time of filing; the first sight is taken as $(t21 - leg)")
    return t21 - leg
end

known_speed(v) = isfinite(v) ? v : 600.0
"Name of an entry without blanks at its ends."
label(x, otherwise) = x isa AbstractString && !isempty(strip(x)) ? String(strip(x)) : otherwise

"Median distance that a CME travels between its first sight and 21.5 solar radii (14,700 analyses, 90 % between 13 and 26 solar radii), in km."
const FIRST_LEG = 18.0 * 695_700

"""
    read_donki(analyses, simulations; fetched=nothing) -> (; cmes, problems, unread, analyses, runs)

Turns the parsed answers of the DONKI services `CMEAnalysis` (with `version=ALL`) and
`WSAEnlilSimulations` into catalogue entries. The name of an entry carries the time of the first sight.
With `fetched` (time of the download) everything in the answer counts as known at that time at the latest.
Every entry is read on its own; what cannot be read is named in `problems`, and `unread` counts the CMEs and
runs of which nothing could be used, plus entries with no CME identifier. `analyses` and `runs` are the numbers of entries in the two lists.

Two times are checked because a wrong year would let the CME disappear from every window: the time at 21.5
solar radii must lie 0 to 30 hours after the first sight, a simulated arrival 5 to 124 hours after the launch of
the last CME of the run (from 2022-12 to 2026-11 all but one of 6641 complete analyses and all 934 arrivals do).
Outside these limits the speed of the CME alone gives the time, unless the time in the name is the wrong one (`first_sight`).
"""
function read_donki(analyses, simulations; fetched::Union{DateTime,Nothing}=nothing)
    cones, runs, starts = Dict{String,Vector{ConeFit}}(), Dict{String,Vector{Simulation}}(), Dict{String,DateTime}()
    problems, broken, incomplete, early, unnumbered = String[], Set{String}(), Ref(0), Ref(0), Ref(0)
    unnamed = Ref(0)
    seen_by(t) = fetched === nothing ? t : min(t, fetched)
    function attempt(job, name)
        try
            job()
        catch err
            err isa InterruptException && rethrow()
            push!(problems, "$name: $(reason(err)), entry skipped"); push!(broken, name)
        end
    end
    function add_cone!(x, id, known, analysis, version)
        raw = [entry(x, k) for k in (:speed, :latitude, :longitude, :halfAngle, :time21_5)]
        if any(isnothing, raw)                # mostly CMEs on the far side without a longitude; from 2022-12 to 2026-11 none of them was linked to a disturbance at the Earth
            incomplete[] += 1
            return
        end
        values, t21 = number.(raw[1:4]), utc(raw[5]); leg = Second(round(Int, FIRST_LEG / max(known_speed(values[1]), 50.0)))
        start = get(() -> first_sight(id, x, t21, leg, known, problems), starts, id)
        if values[1] >= 50 && !(t21 !== nothing && start <= t21 <= start + Hour(30))
            push!(problems, "$id: time at 21.5 solar radii ($(raw[5])) does not lie 0 to 30 hours after the first sight, the time expected from the speed is used")
            t21 = start + leg
        end
        fit = ConeFit(known, values..., something(t21, start); marked=yes(entry(x, :isMostAccurate)), shock_front=entry(x, :featureCode) == "SH", analysis, version)
        starts[id] = start   # Only a usable cone can establish the first sight.
        push!(get!(cones, id, ConeFit[]), fit)
    end
    function add_analysis!(a)
        id = label(entry(a, :associatedCMEID), nothing)
        id === nothing && (unnamed[] += 1; return)
        attempt(id) do
            filed, link = utc(entry(a, :submissionTime)), match(r"CMEAnalysis/(\d{1,9})(?!\d)", string(entry(a, :link)))
            filed === nothing && error("analysis without a usable filing time")
            link === nothing && (unnumbered[] += 1)           # then it counts as an analysis of its own, with a number above all numbers of the catalogue
            add_cone!(a, id, seen_by(filed), link === nothing ? 10^9 + unnumbered[] : parse(Int, link[1]), whole(entry(a, :versionId), 0))
        end
    end
    names = Set{String}()
    function add_run!(r)
        run_id = label(entry(r, :simulationID), nothing)
        run_id !== nothing && run_id in names && return
        name = something(run_id, "run without a name")
        attempt(name) do
            finished = utc(entry(r, :modelCompletionTime))
            finished === nothing && error("no usable completion time")
            finished < DateTime(2014, 5, 1) && (early[] += 1; return)      # filed in US Eastern time, which is not handled here
            fetched !== nothing && finished > fetched + Hour(2) && error("the run ends in the future ($finished)")
            inputs = records("inputs of $name", something(entry(r, :cmeInputs), ()), problems, broken)
            known = seen_by(finished + RUN_DELAY)
            ids = String[]
            for x in inputs
                id = label(entry(x, :CMEID), label(entry(x, :cmeid), nothing))
                id === nothing && (unnamed[] += 1; continue)
                attempt(id) do
                    add_cone!(x, id, known, 0, 0)
                    push!(ids, id)
                end
            end
            isempty(ids) && return
            launches = filter(!isnothing, [get(() -> utc(first(id, 19)), starts, id) for id in ids])
            given = entry(r, :estimatedShockArrivalTime)
            hit, arrival = occursin(r"\d", string(given)), utc(given)
            if hit && !isempty(launches) && !(arrival !== nothing && maximum(launches) + Hour(5) <= arrival <= maximum(launches) + Hour(124))
                push!(problems, "$name: simulated arrival ($given) does not lie 5 to 124 hours after the launch, the time expected from the speed is used")
                arrival = nothing
            end
            run = Simulation(known, arrival, yes(entry(r, :isEarthGB)), hit)
            for id in unique(ids)
                push!(get!(runs, id, Simulation[]), run)
            end
            run_id === nothing || push!(names, run_id)
        end
    end
    # Both analyses and simulation inputs can supply a first sight. An entry
    # filed later must not change this time in an earlier forecast.
    listed = records("CME analyses", analyses, problems, broken)
    computed = records("CME simulations", simulations, problems, broken)
    queue = Tuple{DateTime,Symbol,Dict{Symbol,Any}}[]
    for a in listed
        t = utc(entry(a, :submissionTime))
        push!(queue, (something(t, typemax(DateTime)), :analysis, a))
    end
    for r in computed
        t = utc(entry(r, :modelCompletionTime))
        push!(queue, (t === nothing ? typemax(DateTime) : t + RUN_DELAY, :run, r))
    end
    for (_, kind, x) in sort!(queue; by=first, alg=MergeSort)
        kind === :analysis ? add_analysis!(x) : add_run!(x)
    end
    unnamed[] > 0 && push!(problems, "$(unnamed[]) catalogue entries without a CME identifier skipped")
    incomplete[] > 0 && push!(problems, "$(incomplete[]) sets of cone values without speed, direction, width or time skipped")
    unnumbered[] > 0 && push!(problems, "$(unnumbered[]) analyses without a number, each is taken as an analysis of its own")
    early[] > 0 && push!(problems, "$(early[]) simulation runs with a completion time before May 2014 skipped")
    cmes = CME[CME(id, starts[id], c, get(runs, id, Simulation[])) for (id, c) in cones]
    return (; cmes=sort!(cmes; by=c -> (c.start, c.id)), problems=unique!(problems), unread=unnamed[] + length(setdiff(broken, keys(cones))), analyses=length(listed), runs=length(computed))
end

# ------------------------------------------------------------------------------------ state near the Earth

"""
    read_kyoto_month(text) -> (; stamps, values, problems)

Hourly Dst values (stamp = start of the hour) of a monthly file of WDC Kyoto in the format of the World Data
Centre. A number that cannot be read is left out and named; the rest of the month is used.
"""
function read_kyoto_month(text::AbstractString)
    stamps, values, problems, unreadable = DateTime[], Float64[], String[], 0
    for line in eachline(IOBuffer(text))
        startswith(line, "DST") || continue
        day = isascii(line) && length(line) >= 116 ? tryparse(DateTime, "$(line[15:16])$(line[4:5])-$(line[6:7])-$(line[9:10])", dateformat"yyyy-mm-dd") : nothing
        base = day === nothing ? nothing : tryparse(Int, isempty(strip(line[17:20])) ? "0" : strip(line[17:20]))
        if base === nothing
            unreadable += 24
            continue
        end
        for h in 0:23
            v = tryparse(Int, strip(line[(21+4h):(24+4h)]))
            v === nothing && (unreadable += 1; continue)
            abs(v) >= 9000 && continue                          # 9999 marks a missing hour
            push!(stamps, day + Hour(h)); push!(values, 100base + v)
        end
    end
    isempty(stamps) && push!(problems, "the file holds no Dst value, it starts with $(repr(first(strip(text), 40)))")
    unreadable > 0 && push!(problems, "$unreadable hours cannot be read and are left out")
    return (; stamps, values, problems)
end

"Hourly mean of the magnetic field magnitude (nT) of a yearly OMNI file: year, day of the year and hour in the columns 1 to 3, field in column 9, 999.9 = missing."
function read_omni_year(text::AbstractString; expected_year=nothing)
    stamps, values = DateTime[], Float64[]
    for line in eachline(IOBuffer(text))
        c = split(line; limit=10)
        length(c) >= 9 || continue
        year, day, hour, b = tryparse(Int, c[1]), tryparse(Int, c[2]), tryparse(Int, c[3]), tryparse(Float64, c[9])
        any(isnothing, (year, day, hour, b)) && continue
        expected_year === nothing || year == expected_year || continue
        1963 <= year <= 2100 && 1 <= day <= daysinyear(year) && 0 <= hour <= 23 && 0 <= b < 300 || continue
        push!(stamps, DateTime(year) + Day(day - 1) + Hour(hour))
        push!(values, b)
    end
    return HourlySeries(stamps, values)
end

"Flux of ions, particles per cm² s sr MeV, below which many equal values in a row are possible."
const ION_BACKGROUND = 10.0
"Number of equal values in a row that shows a hanging instrument."
const STUCK = 10
noaa_cadence(key) = key === :p7 ? Minute(5) : Minute(1)

"""
One quantity from the records of NOAA as (stamps, values), one spacecraft only. The active spacecraft comes first; if
it has less than a third of the valid values that another one has in the last four hours, that one stands in.
When building a state, a spacecraft with released hourly coverage takes precedence over one with none.
For each series, count each sampling interval once and omit conflicting measurements before testing for a stuck instrument.
A value that comes
$STUCK times in a row or more is left out, because the instrument hangs: in real measurements no value came more than three times in a row.
For the ions this holds above the background, $ION_BACKGROUND particles per cm² s sr MeV. A record whose southward or
northward field is larger than its total field is left out as well. With `parts`, for example `(:bx_gsm, :by_gsm, :bz_gsm)`, the
result holds these quantities of the chosen records in place of the first one, `(stamps, bx, by, bz)`.
"""
function noaa_series(name, answer, key, issue, problems, newest; flag=:overall_quality, parts=(), usable=nothing)
    stamps, values, craft, impossible, more = DateTime[], Float64[], String[], 0, NTuple{length(parts),Float64}[]
    lo, hi = PHYSICAL[key === :p7 ? :ion_flux : key === :proton_speed ? :wind_speed : key === :bt ? :field : :bz]
    seen = Dict{Tuple{String,DateTime},Int}()
    conflict = BitVector()
    for r in records(name, answer, problems)
        t, v = utc(entry(r, :time_tag)), number(entry(r, key))
        (t === nothing || !(issue - Day(9) <= t <= issue) || isnan(v) || (is_fill(v) && !(key === :proton_speed && v == 999)) || number(get(r, flag, 0)) != 0) && continue
        checked = key === :bt ? (:bx_gsm, :by_gsm, :bz_gsm) : (:bz_gsm,)
        contradictory = key in (:bt, :bz_gsm) && any(p -> abs(number(entry(r, p))) > number(entry(r, :bt)) + 1, checked)
        lo <= v <= hi && !contradictory || (impossible += 1; continue)
        # Active measurements form one series. Each alternate spacecraft
        # has a separate series and can still cover an ambiguous active time.
        s = get(r, :active, true) in (true, "true") ? "" : string(entry(r, :source))
        components = map(p -> number(entry(r, p)), parts)
        i = get!(seen, (s, floor(t, noaa_cadence(key))), length(stamps) + 1)
        if i <= length(stamps)
            stamps[i] = max(stamps[i], t)
            (isequal(values[i], v) && isequal(more[i], components)) || (conflict[i] = true)
            continue
        end
        push!(stamps, t); push!(values, v); push!(craft, s); push!(more, components)
        push!(conflict, false)
    end
    if any(conflict)
        times = count(conflict)
        unit = times == 1 ? "interval" : "intervals"
        push!(problems, "$name: conflicting measurements in $times sampling $unit left out")
    end
    impossible > 0 && push!(problems, "$name: $impossible impossible values left out (outside $lo to $hi$(key in (:bt, :bz_gsm) ? " or with a component larger than the total field" : ""))")
    # hanging instruments first, so that another spacecraft can stand in for them
    hanging = copy(conflict); remarks = Dict{String,Vector{String}}()
    for s in unique(craft)
        k = sort!(findall(i -> craft[i] == s && !conflict[i], eachindex(craft)); by=i -> stamps[i])
        first_equal = 1
        for j in eachindex(k)
            j < length(k) && values[k[j+1]] == values[k[j]] && continue
            if j - first_equal + 1 >= STUCK && (key !== :p7 || values[k[j]] > ION_BACKGROUND)
                push!(get!(remarks, s, String[]), "$name: the same value ($(values[k[j]])) $(j - first_equal + 1) times in a row from $(stamps[k[first_equal]]) on, left out")
                hanging[k[first_equal:j]] .= true
            end
            first_equal = j + 1
        end
    end
    fresh(s) = count(i -> craft[i] == s && !hanging[i] && stamps[i] > issue - Hour(4), eachindex(stamps))
    function choose(names)
        isempty(names) && return ""
        best = argmax(fresh, names)
        return "" in names && 3fresh("") >= fresh(best) ? "" : best
    end
    function samples(s)
        k = sort!(findall(i -> craft[i] == s && !hanging[i], eachindex(craft)); by=i -> stamps[i])
        isempty(k) && return nothing
        if !isempty(parts) && any(v -> all(isfinite, v), more[k])
            return (stamps[k], (getindex.(more[k], j) for j in eachindex(parts))...)
        end
        return stamps[k], values[k]
    end
    names = sort!(unique(craft))
    use = choose(names)
    x = samples(use)
    if usable !== nothing && length(names) > 1 && !usable(x)
        # Current minutes can outnumber a backup's observations before
        # the first complete hour from the active instrument is released.
        ready = filter(s -> s != use && usable(samples(s)), names)
        if !isempty(ready)
            use = choose(ready)
            x = samples(use)
        end
    end
    append!(problems, get(remarks, "", String[]))
    use == "" || append!(push!(problems, "$name: the spacecraft marked as active gives no or few usable values, those of $use are used"), get(remarks, use, String[]))
    if x === nothing
        push!(problems, "$name: no valid value, input treated as missing")
        return nothing
    end
    newest[name] = last(x[1])
    issue - newest[name] > Hour(3) && push!(problems, "$name: newest value is from $(newest[name]), older than three hours")
    if !isempty(parts) && length(x) == 2
        push!(problems, "$name: the records hold no components, the mean of the strengths of single minutes stands in, which is a little too large")
    end
    return x
end

"""
    read_state(issue; wind, field, ions, dst_week, dst_months, yearly_field, given) -> (; state, problems, newest)

Builds the `EarthState` from the parsed JSON answers of NOAA/SWPC (one-minute wind and field, five-minute ions,
Dst of the last week) and the texts of the monthly Dst files. Every argument may be `nothing`. `given`: series of
the caller, for example `(; field=(stamps, values))`, that take the place of a source; names and forms as in
`earth_state`. A mistake in one of them costs this input alone. `newest` holds the time of the newest value of every source.
"""
function read_state(issue::DateTime; wind=nothing, field=nothing, ions=nothing, dst_week=nothing, dst_months=String[], yearly_field=NaN, given::NamedTuple=(;))
    problems, newest = String[], Dict{String,DateTime}()
    function series(name, quantity, answer, key; options...)
        haskey(given, quantity) && return guarded(() -> cleaned(quantity, given[quantity], issue, problems), name, problems)
        answer === nothing && (push!(problems, "$name: source not available, input treated as missing"); return nothing)
        return guarded(name, problems) do
            cadence = noaa_cadence(key)
            function usable(x)
                h = cleaned(quantity, x, issue, String[]; cadence)
                if quantity === :bz
                    return count(isfinite, CMEStormOdds.complete_hours(h, issue, 3)) >= 2
                end
                return isfinite(CMEStormOdds.newest_mean(h, issue; back=quantity === :ion_flux ? 9 : 4))
            end
            x = noaa_series(name, answer, key, issue, problems, newest; usable, options...)
            cleaned(quantity, x, issue, problems; cadence)
        end
    end
    wind_speed, total = series("solar wind speed", :wind_speed, wind, :proton_speed), series("solar wind field", :field, field, :bt; parts=(:bx_gsm, :by_gsm, :bz_gsm))
    bz, ion_flux = series("southward field", :bz, field, :bz_gsm), series("ions", :ion_flux, ions, :p7; flag=:dsflag_p7)
    dst = guarded(() -> haskey(given, :dst) ? cleaned(:dst, given.dst, issue, problems) : dst_series(issue, dst_week, dst_months, problems, newest), "Dst", problems)
    state = earth_state(issue; dst, field=total, wind_speed, bz, ion_flux, yearly_field, notes=problems)
    return (; state, problems, newest)
end

"Hourly Dst of the monthly files and of the last week. The week comes last because its values are the newest."
function dst_series(issue, week, months, problems, newest)
    function add!(table, t, v)
        t === nothing && return
        issue - Day(400) <= t <= issue && t == floor(t, Hour) || return
        PHYSICAL.dst[1] <= v <= PHYSICAL.dst[2] && !is_fill(v) || return
        table[t] = get(table, t, v) == v ? v : NaN
    end
    function resolve!(table, name)
        conflicts = count(isnan, values(table))
        if conflicts > 0
            push!(problems, "$name: conflicting reports for $conflicts hours left out")
            filter!(pair -> !isnan(last(pair)), table)
        end
        isempty(table) && push!(problems, "$name: source not available")
    end
    monthly, weekly = Dict{DateTime,Float64}(), Dict{DateTime,Float64}()
    for text in months
        m = read_kyoto_month(text)
        append!(problems, "Dst of a month: " .* m.problems)
        for (t, v) in zip(m.stamps, m.values)
            add!(monthly, t, v)
        end
    end
    for r in records("Dst of the last week", week, problems)
        add!(weekly, utc(entry(r, :time_tag)), number(entry(r, :dst)))
    end
    resolve!(monthly, "Dst of the last month")
    resolve!(weekly, "Dst of the last week")
    # Only a valid, unambiguous weekly value can replace the monthly one.
    merge!(monthly, weekly)
    isempty(monthly) && return nothing
    stamps = sort!(collect(keys(monthly)))
    newest["Dst"] = last(stamps)
    return HourlySeries(stamps, [monthly[t] for t in stamps])
end

"Result of `job`, or `nothing` if it fails; the reason goes to `problems`."
function guarded(job, name, problems)
    try
        return job()
    catch err
        err isa InterruptException && rethrow()
        push!(problems, "$name: $(reason(err)), input treated as missing")
        return nothing
    end
end

# ------------------------------------------------------------------------------------ download

"""
Text of a public address. A server that does not answer or reports an error of its own is asked `tries` times at most
and never after the time `stop` (seconds, as given by `time()`). The error of the last try is thrown.
"""
function download_text(url::AbstractString; stop::Real=time() + 60, patience::Real=30, tries::Integer=4)
    pause = 1.0
    for k in 1:tries
        body = IOBuffer()
        answer = Downloads.request(url; output=body, headers=["User-Agent" => "space-weather-client/1.0"], timeout=clamp(stop - time(), 1, patience), throw=false)
        failed = answer isa Exception
        !failed && answer.status == 200 && return String(take!(body))
        refused = !failed && 400 <= answer.status < 500 && answer.status != 429
        (refused || k == tries || time() + pause >= stop) && throw(failed ? answer : ErrorException("$url answered with status $(answer.status)"))
        sleep(pause); pause *= 2
    end
end

"Results of `job` for all arguments, worked on at the same time. An error takes the place of a result."
together(job, arguments) = asyncmap(x -> try job(x) catch err; err isa InterruptException ? rethrow() : err end, arguments)

"Write a complete text atomically, even when two requests have the same destination. Other accounts can read it, unless the file that it replaces was closed to them."
function write_text(path, text)
    target = abspath(path)
    isdir(target) && error("$target is a directory")
    mktemp(mkpath(dirname(target))) do tmp, io
        write(io, text) == ncodeunits(text) || error("short write to $target")
        close(io)
        chmod(tmp, isfile(target) ? filemode(target) & 0o777 : 0o644)          # a temporary file belongs to its owner alone
        Base.Filesystem.rename(tmp, target)
    end
end

"Keeps a text in a folder (`nothing`: do not keep it), never half a file. A full disk must not cost the forecast."
function keep(folder, name, text, problems)
    (folder === nothing || !(text isa AbstractString)) && return
    try
        write_text(joinpath(folder, name), text)
    catch err
        err isa InterruptException && rethrow()
        push!(problems, "$name could not be kept: $(reason(err))")
    end
end

"""
Text of an address, kept in the folder `cache` for `hours_valid` hours. `text_of(url)` returns the text of an address. Only
texts that pass the test `good` are kept. If the address does not answer, or with a text that is not good, an older copy
is used and named; without one a damaged text is returned as it is, because parts of it may be readable.
"""
function cached_text(text_of, url, cache, name, hours_valid, problems; good)
    path = cache === nothing ? "" : joinpath(cache, name)
    old, modified = "", 0.
    if isfile(path)
        try
            old, modified = open(io -> (read(io, String), mtime(io)), path)
        catch err
            err isa InterruptException && rethrow()
            push!(problems, "$name: cached file unreadable ($(reason(err)))")
        end
    end
    age = time() - modified
    # A clock rollback invalidates the fallback too. The date must belong to
    # the bytes read, even if a concurrent refresh has already replaced them.
    usable = !isempty(old) && age > -60 && good(old)
    usable && hours_valid > 0 && age < 3600hours_valid && return old
    text = try text_of(url) catch err; err isa InterruptException ? rethrow() : err end
    if text isa AbstractString && good(text)
        keep(cache, name, text, problems)
        return text
    end
    usable || return text isa Exception ? throw(text) : text
    push!(problems, "$name: $(text isa Exception ? reason(text) : "the answer is damaged"); the copy of $(Dates.unix2datetime(round(modified))) is used")
    return old
end

"A function `f(url; stop)` that returns the text of an address. The program is compiled for this type once, whatever function it holds."
struct Loader
    f::Function
end
(l::Loader)(url; stop) = String(l.f(url; stop))

"""
    fetch_catalogue(issue; archive=nothing, seconds=60, download=download_text) -> (; cmes, problems, status, simulations, newest)

CMEs of the last nine days as on file now. It needs nothing but the DONKI catalogue. `archive`: folder that receives the
raw answers; keeping them is the only way to check later what was known at the time. `seconds`: limit for everything;
it begins when the program is ready to ask, see `prepare`.
`download(url; stop)`: function that returns the text of an address before the time `stop`, or throws an error.

`status` can be read by a program:

- `:ok`: both lists were read, and nothing speaks against them
- `:quiet`: no CME with cone values in nine days, and a second request for 60 days shows that the service works
- `:stale`: the catalogue is probably not kept up to date, and the odds may be too low. Either there is no CME in nine days
  after more than 60 in the 51 days before (the 53 pauses of nine days and more between 2010 and 2026 followed at most 49 CMEs), or
  the newest analysis is older than five days although at least four CMEs started in the four days before it. From 2022 to 2026 the
  newest analysis was never older than that; the longest pause, 4.96 days, was in September 2026
- `:partial`: the odds may be too low, because one of the two lists or every entry of at least one CME could not be read, or because one
  of the lists is empty although the other one shows that it should not be. An empty list is asked for a second time before
- `:unavailable`: no CME could be read, not even in the last 60 days. `cmes` is empty and the forecast knows nothing of
  CMEs under way

`simulations` is `false` if the list of simulations could not be read or is wrongly empty; pass it on to `outlook`. `newest` is the
time when the newest analysis was filed, `nothing` without one. A list that ended one to four days ago cannot be told from a
quiet Sun; `newest` is all that shows it.
"""
function fetch_catalogue(issue::DateTime; archive=nothing, seconds::Real=60, download=download_text)
    prepare()
    return read_catalogue(issue, archive, seconds, Loader(download))
end

function read_catalogue(issue::DateTime, archive, seconds::Real, download::Loader)
    begun = time()
    near = ask_donki(url -> download(url; stop=begun + seconds / 2), issue, 9, archive)
    isempty(near.cmes) || isempty(wrongly_empty(near, issue)) && return judged(near, issue)
    far = ask_donki(url -> download(url; stop=begun + seconds), issue, 60, archive)
    recent = filter(c -> c.start >= issue - Day(9), far.cmes)
    if !isempty(near.cmes) || !isempty(recent)
        # what one of the two answers lacks is taken from the other one
        more(a, b) = a === nothing ? b : b === nothing ? a : max(a, b)
        problems = vcat("CME catalogue: the first answer was empty, a second one was asked for", near.problems, far.problems)
        return judged((; cmes=merge_entries(vcat(near.cmes, recent)), problems, analyses=more(near.analyses, far.analyses), runs=more(near.runs, far.runs), unread=max(near.unread, far.unread)), issue)
    end
    before = length(far.cmes)
    status = isempty(far.cmes) ? :unavailable : !complete(far) ? :partial : before > BUSY ? :stale : :quiet
    note = isempty(far.cmes) ? "no CME could be read, not even in the last 60 days" :
           "no CME with cone values in the last nine days, $before in the 51 days before; the last one was seen at $(maximum(c -> c.start, far.cmes))"
    return (; cmes=recent, problems=unique!(vcat("CME catalogue: " * note, near.problems, far.problems)), status, simulations=far.runs !== nothing, newest=newest_analysis(far.cmes))
end

"Number of CMEs in 51 days after which nine days without a CME have never been seen."
const BUSY = 60
"Age of the newest analysis above which the catalogue is taken for not kept up to date, if it was busy before."
const OLD_CATALOGUE = Day(5)

"Time when the newest analysis was filed, `nothing` if only simulation runs or nothing at all are on file."
function newest_analysis(cmes)
    filed = [c.known for cme in cmes for c in cme.cones if c.analysis > 0]
    return isempty(filed) ? nothing : maximum(filed)
end

"True if both lists could be read and no CME was lost."
complete(r) = r.analyses !== nothing && r.runs !== nothing && r.unread == 0

"What speaks for it that a list is empty by mistake: one sentence for each of the two lists of which the other one shows that it should hold something."
function wrongly_empty(r, issue::DateTime)
    out = String[]
    r.analyses == 0 && !isempty(r.cmes) && push!(out, "CME analyses: the list is empty although simulation runs are on file")
    r.runs == 0 && simulations_down(r.cmes, issue) && push!(out, "CME simulations: the list is empty although there are CMEs that should have been simulated")
    return out
end

"The result of `fetch_catalogue` for lists `r` that hold CMEs of the last nine days: do the two lists fit together, and are they up to date?"
function judged(r, issue::DateTime)
    newest, empty = newest_analysis(r.cmes), wrongly_empty(r, issue); problems = vcat(r.problems, empty)
    old = newest !== nothing && issue - newest > OLD_CATALOGUE && count(c -> newest - Day(4) <= c.start <= newest, r.cmes) >= 4
    old && push!(problems, "CME catalogue: the newest analysis was filed at $newest, after a busy time; the catalogue is probably not kept up to date")
    simulations = r.runs !== nothing && !any(startswith("CME simulations"), empty)
    return (; r.cmes, problems=unique!(problems), status=!complete(r) || !isempty(empty) ? :partial : old ? :stale : :ok, simulations, newest)
end

"""
Both lists of DONKI for the last `days` days. `analyses`, `runs`: numbers of their entries, `nothing` for a list that could not be read.
`unread`: number of CMEs of which nothing could be read. CMEs of another time than the one asked for are left out.
"""
function ask_donki(text_of, issue, days, archive)
    problems, span = String[], "startDate=$(Date(issue) - Day(days))&endDate=$(Date(issue) + Day(1))"
    addresses = [DONKI * "CMEAnalysis?$span&mostAccurateOnly=false&completeEntryOnly=false&version=ALL", DONKI * "WSAEnlilSimulations?$span"]
    analyses, simulations = together(text_of, addresses)
    keep(archive, "donki_analyses_$(days)_days.json", analyses, problems); keep(archive, "donki_simulations_$(days)_days.json", simulations, problems)
    lists = parsed("CME analyses", analyses, problems), parsed("CME simulations", simulations, problems); entries(k, n) = lists[k] === nothing ? nothing : n
    r = read_donki(lists...; fetched=issue)
    cmes = filter(c -> issue - Day(days + 1) <= c.start <= issue + Hour(2), r.cmes); others = length(r.cmes) - length(cmes)
    others > 0 && push!(problems, "CME catalogue: $others CMEs of another time than the one asked for are left out")
    return (; cmes, problems=vcat(problems, r.problems), r.unread, analyses=entries(1, r.analyses), runs=entries(2, r.runs))
end

"Text of the Dst file of one month. Months become provisional after some time; the more probable place is tried first."
function dst_month(text_of, month::Date, issue, cache, problems)
    m, short = Dates.format(month, "yyyymm"), Dates.format(month, "yymm")
    places = ["dst_realtime", "dst_provisional"]
    month < Date(issue) - Day(75) && reverse!(places)
    matches(table) = !isempty(table.stamps) && all(t -> firstdayofmonth(Date(t)) == month, table.stamps)
    good(text) = (table = read_kyoto_month(text); matches(table) && isempty(table.problems))
    failures = String[]
    for place in places
        try
            text = cached_text(text_of, KYOTO * "$place/$m/dst$short.for.request", cache, "$place-$m.txt", place == "dst_provisional" ? 24 * 14 : 6, problems; good)
            table = read_kyoto_month(text)
            matches(table) && return text
            isempty(table.stamps) || push!(problems, "Dst of $m: wrong month in the answer from $place")
            push!(failures, "$place holds no table of Dst")
        catch err
            err isa InterruptException && rethrow()
            push!(failures, reason(err))
        end
    end
    push!(problems, "Dst of $m: $(join(failures, "; "))")
    return ""
end

"Mean field of the year that ends 45 days before the issue, from the yearly OMNI files; `NaN` if fewer than half of the hours can be read."
function yearly_field_now(text_of, issue, cache, problems)
    first_year, last_year = Dates.year(issue - Day(410)), Dates.year(issue - Day(45))
    files = together(first_year:last_year) do y
        rows(text) = read_omni_year(text; expected_year=y)
        usable(text) = count(isfinite, rows(text).values) > 100
        text = cached_text(text_of, OMNI * "omni2_$y.dat", cache, "omni2_$y.dat", 24 * 10, problems; good=usable)
        file = rows(text)
        isempty(file.values) && error("no usable rows for year $y")
        file
    end
    for (y, f) in zip(first_year:last_year, files)
        f isa Exception && push!(problems, "yearly field: OMNI file of $y: $(reason(f))")
    end
    parts = filter(f -> f isa HourlySeries && !isempty(f.values), files)
    isempty(parts) && return NaN
    stamps = reduce(vcat, [p.first .+ Hour.(0:length(p.values)-1) for p in parts])
    return yearly_mean_field(issue, HourlySeries(stamps, reduce(vcat, [p.values for p in parts])))
end

"""
    fetch_state(issue; wind_speed, field, bz, ion_flux, dst, yearly_field, cache, archive, seconds, dst_days, download) -> (; state, problems, newest)

State near the Earth from the live sources. Every quantity that the caller passes, in the forms that `earth_state`
accepts, is taken as it is, and its source is not asked; with own wind data only the ions, the Dst and the yearly field
are fetched. `cache`: folder for the files that change rarely. `archive`: folder that receives the raw answers.
`seconds`: limit for everything. `dst_days`: days of Dst before the issue; 181 for parameter files of version 1.
`seconds` and `download`: as in `fetch_catalogue`.
"""
function fetch_state(issue::DateTime; wind_speed=nothing, field=nothing, bz=nothing, ion_flux=nothing, dst=nothing, yearly_field::Real=NaN,
                     cache=CACHE, archive=nothing, seconds::Real=60, dst_days::Integer=32, download=download_text)
    prepare()
    return read_sources(issue, Loader(download); wind_speed, field, bz, ion_flux, dst, yearly_field, cache, archive, seconds, dst_days)
end

function read_sources(issue::DateTime, download::Loader; wind_speed=nothing, field=nothing, bz=nothing, ion_flux=nothing, dst=nothing, yearly_field::Real=NaN,
                      cache=nothing, archive=nothing, seconds::Real=60, dst_days::Integer=32)
    stop, problems = time() + seconds, String[]
    isinf(yearly_field) && (push!(problems, "yearly field: $yearly_field is no usable value, the source is asked"); yearly_field = NaN)
    text_of(url) = download(url; stop)
    given = (; (k => v for (k, v) in pairs((; wind_speed, field, bz, ion_flux, dst)) if v !== nothing)...)
    function noaa(name, path)
        text = text_of(SWPC * path)
        keep(archive, basename(path), text, problems)
        return parsed(name, text, problems)
    end
    months = [m for m in Date(issue - Day(dst_days)):Day(1):Date(issue) if day(m) == 1 || m == Date(issue - Day(dst_days))]
    function month(m)
        text = dst_month(text_of, firstdayofmonth(m), issue, cache, problems)
        keep(archive, "dst_$(Dates.format(m, "yyyymm")).txt", text, problems)
        return text
    end
    jobs = Pair{String,Function}[]
    wind_speed === nothing && push!(jobs, "solar wind speed" => () -> noaa("solar wind speed", "json/rtsw/rtsw_wind_1m.json"))
    (field === nothing || bz === nothing) && push!(jobs, "solar wind field" => () -> noaa("solar wind field", "json/rtsw/rtsw_mag_1m.json"))
    ion_flux === nothing && push!(jobs, "ions" => () -> noaa("ions", "json/ace/epam/ace_epam_5m.json"))
    dst === nothing && push!(jobs, "Dst of the last week" => () -> noaa("Dst of the last week", "products/kyoto-dst.json"))
    dst === nothing && push!(jobs, "Dst of the last month" => () -> filter(!isempty, together(month, months)))
    isnan(yearly_field) && push!(jobs, "yearly field" => () -> yearly_field_now(text_of, issue, cache, problems))
    results = together(j -> last(j)(), jobs)
    for ((name, _), a) in zip(jobs, results)
        a isa Exception && push!(problems, "$name: $(reason(a))")
    end
    answers = Dict(zip(first.(jobs), results))
    answer(name, default=nothing) = haskey(answers, name) && !(answers[name] isa Exception) ? answers[name] : default
    s = read_state(issue; wind=answer("solar wind speed"), field=answer("solar wind field"), ions=answer("ions"), dst_week=answer("Dst of the last week"),
                   dst_months=[t for t in answer("Dst of the last month", String[]) if t isa AbstractString], yearly_field=isnan(yearly_field) ? answer("yearly field", NaN) : yearly_field, given)
    return (; s.state, problems=unique!(vcat(problems, s.problems)), s.newest)
end

# ------------------------------------------------------------------------------------ first start

const PREPARED = Ref(false)
const PREPARING = ReentrantLock()

"""
    prepare()

Runs every step once with invented answers, so that Julia compiles the program before a limit of time begins. The first call in a
process takes from half a minute to some minutes on a busy computer, every later one no time. `fetch_catalogue` and
`fetch_state` call it.
"""
function prepare()
    lock(PREPARING) do
        PREPARED[] && return
        PREPARED[] = true                          # once only, also if a step fails: the real requests name what is wrong
        try
            issue, invented = DateTime(2026, 1, 10, 12), Loader(invented_answer)
            read_catalogue(issue, nothing, 60, invented); read_catalogue(issue + Day(40), nothing, 60, invented)
            read_sources(issue, invented)
            file, io = mktemp(); close(io)         # a request for a local file goes through the same functions as one for the network
            download_text("file://" * (Sys.iswindows() ? "/" * replace(file, '\\' => '/') : file); stop=time() + 5, tries=1)
        catch err
            err isa InterruptException && rethrow()
        end
        return
    end
end

"Small answers of all sources in the usual form, for `prepare`."
function invented_answer(url; stop=0.0)
    # Wind and field samples cover one minute, EPAM ions five minutes.
    # Give the parser one measurement per actual sampling interval.
    samples(key, form) = "[" * join([form(DateTime(2026, 1, 10, 9) + Minute(k), k)
        for k in 0:Dates.value(noaa_cadence(key)):179], ",") * "]"
    occursin("CMEAnalysis", url) && return """[{"associatedCMEID":"2026-01-09T10:00:00-CME-001","submissionTime":"2026-01-09T14:00Z","link":"https://x/CMEAnalysis/1/-1","versionId":1,"speed":900.0,"latitude":5.0,"longitude":3.0,"halfAngle":40.0,"time21_5":"2026-01-09T13:00Z","isMostAccurate":true,"featureCode":"LE"}]"""
    occursin("WSAEnlil", url) && return """[{"simulationID":"WSA-ENLIL/1/1","modelCompletionTime":"2026-01-09T15:00Z","estimatedShockArrivalTime":"2026-01-11T15:00Z","isEarthGB":false,"cmeInputs":[{"cmeid":"2026-01-09T10:00:00-CME-001","speed":900.0,"latitude":5.0,"longitude":3.0,"halfAngle":40.0,"time21_5":"2026-01-09T13:00Z"}]}]"""
    occursin("rtsw_wind", url) && return samples(:proton_speed, (t, k) -> """{"time_tag":"$t","active":true,"source":"SOLAR1","proton_speed":$(400 + k % 7),"overall_quality":0}""")
    occursin("rtsw_mag", url) && return samples(:bt, (t, k) -> """{"time_tag":"$t","active":true,"source":"SOLAR1","bt":$(5 + k % 7 / 10),"bx_gsm":4.0,"by_gsm":-2.0,"bz_gsm":$(k % 7 / 10 - 1),"overall_quality":0}""")
    occursin("epam", url) && return samples(:p7, (t, k) -> """{"time_tag":"$t","dsflag_p7":0,"p7":$(0.2 + k % 7 / 100)}""")
    occursin("kyoto-dst", url) && return "[" * join(["""{"time_tag":"$(DateTime(2026, 1, 9) + Hour(k))","dst":$(-10 - k % 5)}""" for k in 0:35], ",") * "]"
    if occursin("omni2", url)
        year = match(r"(\d{4})\.dat", url)[1]
        return join(["$year $d $h 0 0 0 0 0 5.$(h % 10) 0" for d in 1:365 for h in 0:23], "\n")
    end
    m = match(r"(\d{4})(\d\d)/dst", url)
    return m === nothing ? "" : join(["DST$(m[1][3:4])$(m[2])*$(lpad(d, 2, '0'))RRX020   0" * join(lpad(-10 - h % 5, 4) for h in 0:23) * " -12" for d in 1:28], "\n")
end

end # module
