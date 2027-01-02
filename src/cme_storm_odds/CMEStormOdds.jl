"""
    CMEStormOdds

Odds, size and arrival time of the geomagnetic storm that may follow a coronal mass ejection (CME).

The forecast is a probability distribution of the largest disturbance in a window of time. The size of
a disturbance is the depth, in nT, of the minimum of the one-minute index SYM-H (nearly the same as Dst):
"size 100" means that SYM-H falls to -100 nT.

Three kinds of independent causes are combined, and the deepest one counts:

1. other activity: high-speed streams and CMEs that nobody has reported;
2. the disturbance that is already in progress, decaying or fed by the present solar wind;
3. every CME of the last six days in the catalogue, each with its own chance to reach the Earth, its own
   chance to arrive inside the window, and its own distribution of sizes.

The strength of the causes 1 and 3 follows the mean magnetic field at L1 of one year, because the same CME
makes a weaker storm in a weak solar cycle. Everything is computed from what was on file at the time of
issue. Entries that became known later are ignored, so the same call can be used for live forecasts and
for replays of the past.

Only the standard libraries `Dates` and `TOML` are needed. Readers for the live sources are in `LiveInputs.jl`.
All times are UTC.
"""
module CMEStormOdds

using Dates, TOML

export ConeFit, Simulation, CME, HourlySeries, EarthState, StormModel, StormForecast, Arrival,
       load_model, hourly_means, vector_strength, yearly_mean_field, earth_state, missing_inputs, outside_fit,
       forecast, daily_outlook, outlook, storm_odds, storm_size, mean_storm_size,
       arrival, qualifies, event_window, merge_entries, simulations_down

# ------------------------------------------------------------------------------------ time and geometry

const EPOCH = DateTime(2000, 1, 1)
"Hours since 2000-01-01 00:00 UTC."
hours(t::DateTime) = Dates.value(t - EPOCH) / 3.6e6
"Inverse of `hours`, rounded to one millisecond."
datetime(h::Real) = EPOCH + Millisecond(round(Int64, h * 3.6e6))

"Heliographic latitude, in degrees, of the point of the Sun that faces the Earth (Meeus, Astronomical Algorithms, chapters 25 and 29)."
function sub_earth_latitude(t::DateTime)
    jd = hours(t) / 24 + 2451544.5
    c = (jd - 2451545) / 36525
    anomaly = deg2rad(357.52911 + 35999.05029c)
    centre = (1.914602 - 0.004817c) * sin(anomaly) + (0.019993 - 0.000101c) * sin(2anomaly) + 0.000289 * sin(3anomaly)
    longitude = 280.46646 + 36000.76983c + centre - 0.00569 - 0.00478 * sin(deg2rad(125.04 - 1934.136c))
    node = 73.6667 + 1.3958333 * (jd - 2396758) / 36525
    return rad2deg(asin(sin(deg2rad(longitude - node)) * sin(deg2rad(7.25))))
end

"Angle in degrees between a direction (heliographic latitude, longitude west of the Sun-Earth line) and the direction of the Earth at time `t`."
function earth_angle(latitude::Real, longitude::Real, t::DateTime)
    a, o, b = deg2rad(latitude), deg2rad(longitude), deg2rad(sub_earth_latitude(t))
    return rad2deg(acos(clamp(sin(a) * sin(b) + cos(a) * cos(b) * cos(o), -1.0, 1.0)))
end

# ------------------------------------------------------------------------------------ catalogue entries

"""
One set of cone values of a CME and the time from which it was on file.

`speed` in km/s, angles in degrees (latitude positive north, longitude positive west of the Sun-Earth
line), `time21` is the time at 21.5 solar radii. `marked`: marked as most accurate by the catalogue.
`shock_front`: measured on the shock and not on the leading edge. `analysis`: number of the catalogue
analysis, or 0 for the input values of a simulation run. `version`: version of that analysis.
"""
struct ConeFit
    known::DateTime
    speed::Float64
    latitude::Float64
    longitude::Float64
    half_angle::Float64
    time21::DateTime
    marked::Bool
    shock_front::Bool
    analysis::Int
    version::Int
    function ConeFit(known, speed, latitude, longitude, half_angle, time21; marked=true, shock_front=false, analysis=1, version=1)
        isfinite(speed) && 50 <= speed <= 6000 || throw(ArgumentError("CME speed must lie between 50 and 6000 km/s, got $speed"))       # the catalogue has held typing errors (9974) and placeholders (25)
        isfinite(latitude) && abs(latitude) <= 90 || throw(ArgumentError("latitude must lie between -90 and 90 degrees, got $latitude"))
        isfinite(longitude) && abs(longitude) <= 360 || throw(ArgumentError("longitude must lie between -360 and 360 degrees, got $longitude"))
        isfinite(half_angle) && 2 <= half_angle <= 180 || throw(ArgumentError("half angle must lie between 2 and 180 degrees, got $half_angle"))                      # the smallest of 11,642 widths of 2022 to 2026 is 5 degrees; less is a missing value or an angle in radians
        analysis >= 0 || throw(ArgumentError("the number of an analysis cannot be negative"))
        return new(known, speed, latitude, longitude, half_angle, time21, marked, shock_front, analysis, version)
    end
end

"Degrees by which the Earth lies inside (positive) or outside (negative) the cone."
margin(c::ConeFit) = c.half_angle - earth_angle(c.latitude, c.longitude, c.time21)

"""
One run of the heliospheric simulation (WSA-ENLIL+Cone) that contains the CME: the time from which it was
on file, the predicted arrival of the shock at the Earth, whether the run calls it a glancing blow, and
whether it predicts an arrival at all (`hit`). `arrival` is `nothing` if the run predicts none, or if it
predicts one whose time is not usable; the arrival is then expected from the speed alone.
"""
struct Simulation
    known::DateTime
    arrival::Union{DateTime,Nothing}
    glancing::Bool
    hit::Bool
end
Simulation(known::DateTime, arrival::Union{DateTime,Nothing}=nothing, glancing::Bool=false) = Simulation(known, arrival, glancing, arrival !== nothing)

"One CME of the catalogue: name, first sight in the coronagraph, all sets of cone values and all simulation runs."
struct CME
    id::String
    start::DateTime
    cones::Vector{ConeFit}
    runs::Vector{Simulation}
    CME(id, start, cones, runs=Simulation[]) = new(String(id), start, sort(cones; by=c -> (c.known, c.version), alg=MergeSort),
                                                   sort(runs; by=r -> r.known, alg=MergeSort))
end

"""
Entries with the same name count as one CME. With `issue`, only entries already on file
can supply the first sight, even when a later record has the same name.
"""
function merge_entries(cmes::AbstractVector; issue::Union{DateTime,Nothing}=nothing)
    place, merged = Dict{String,Int}(), CME[]
    for c in cmes
        if issue !== nothing
            c.start <= issue || continue
            any(x -> x.known <= issue, c.cones) || any(x -> x.known <= issue, c.runs) || continue
        end
        k = get!(place, c.id, length(merged) + 1)
        if k > length(merged)
            push!(merged, c)
        else
            o = merged[k]
            merged[k] = CME(c.id, min(o.start, c.start), union(o.cones, c.cones), union(o.runs, c.runs))
        end
    end
    return merged
end

"""
Cone values to use at time `t`, or `nothing` if none was on file. Of every analysis the newest complete version
counts: a version without speed, direction, width or time leaves the one before it in force. If one version is on file
for the leading edge and for the shock front, the leading edge counts. An analysis marked as most accurate comes first, then
the leading edge before the shock front, then the newest entry. The input values of a simulation run stand in while no analysis is on file.
"""
function cone_at(cme::CME, t::DateTime)
    latest, fallback = Dict{Int,ConeFit}(), nothing
    for c in cme.cones
        c.known <= t || break
        if c.analysis > 0
            old = get(latest, c.analysis, nothing)
            (old === nothing || (c.version, !c.shock_front) >= (old.version, !old.shock_front)) && (latest[c.analysis] = c)
        elseif fallback === nothing || c.known > fallback.known
            fallback = c
        end
    end
    isempty(latest) && return fallback
    return argmax(c -> (c.marked, !c.shock_front, c.known, c.analysis), collect(values(latest)))
end

"Last simulation run on file at time `t`, or `nothing`."
function simulation_at(cme::CME, t::DateTime)
    i = findlast(r -> r.known <= t, cme.runs)
    return i === nothing ? nothing : cme.runs[i]
end
predicts_hit(r::Union{Simulation,Nothing}) = r !== nothing && r.hit

# ------------------------------------------------------------------------------------ hourly series

"Hourly values; `first` is the start of the first hour, `NaN` marks a missing hour."
struct HourlySeries
    first::DateTime
    values::Vector{Float64}
end
HourlySeries() = HourlySeries(EPOCH, Float64[])
"Builds a series without gaps from pairs of (start of the hour, value). Later pairs replace earlier ones."
function HourlySeries(stamps::AbstractVector{DateTime}, values::AbstractVector{<:Real})
    length(stamps) == length(values) || throw(ArgumentError("stamps and values differ in length"))
    isempty(stamps) && return HourlySeries()
    h = floor.(stamps, Hour)
    start, stop = extrema(h)
    stop - start <= Day(4000) || throw(ArgumentError("the stamps cover more than eleven years, from $start to $stop"))
    x = fill(NaN, Dates.value(Hour(stop - start)) + 1)
    for (t, v) in zip(h, values)
        x[Dates.value(Hour(t - start)) + 1] = v
    end
    return HourlySeries(start, x)
end

"""
    hourly_means(stamps, values; covered=Minute(20), cadence=nothing) -> HourlySeries

Hourly means of values of any spacing up to one hour. Supply the nominal sample spacing
as `cadence` when gaps may be present, otherwise it is estimated from the stamps.
An hour counts if its valid values cover at least `covered` of it. Each stamp counts once.
With a known cadence, each interval of that length from the start of the hour counts once,
even when stamps differ slightly. Conflicting samples in the same interval are discarded.
"""
function hourly_means(stamps::AbstractVector{DateTime}, values::AbstractVector; covered::Period=Minute(20), cadence=nothing)
    length(stamps) == length(values) || throw(ArgumentError("stamps and values differ in length"))
    return aggregate_hours(stamps, values, unique_samples(stamps, (values,), cadence), covered, cadence)
end

# For a vector, a conflict in any component invalidates the whole sample.
function unique_samples(stamps, parts, cadence)
    spacing = cadence === nothing ? nothing : Millisecond(cadence)
    spacing === nothing || Millisecond(0) < spacing <= Hour(1) || throw(ArgumentError("cadence must be positive and at most one hour"))
    valid = falses(length(stamps))
    first_at = Dict{DateTime,Int}()
    for i in eachindex(stamps)
        all(p -> p[i] isa Real && !(p[i] isa Bool) && isfinite(p[i]), parts) || continue
        t = stamps[i]
        if spacing !== nothing
            h = floor(t, Hour)
            t = h + floor(t - h, spacing)
        end
        first = get!(first_at, t, i)
        if first == i
            valid[i] = true
        elseif any(p -> p[first] != p[i], parts)
            valid[first] = false
        end
    end
    return valid
end

function aggregate_hours(stamps, values, valid, covered, cadence)
    if cadence === nothing
        steps = sort!(diff(sort!(unique(stamps))))
        spacing = all(t -> t == floor(t, Hour), stamps) ? Millisecond(Hour(1)) : isempty(steps) ? Millisecond(Minute(1)) : min(steps[cld(end, 2)], Millisecond(Hour(1)))
    else
        spacing = Millisecond(cadence)
    end
    sums = Dict{DateTime,Tuple{Float64,Int}}()
    for i in eachindex(stamps)
        valid[i] || continue
        hour = floor(stamps[i], Hour)
        s, n = get(sums, hour, (0.0, 0))
        sums[hour] = (s + values[i], n + 1)
    end
    isempty(sums) && return HourlySeries()
    h = sort!(collect(keys(sums)))
    return HourlySeries(h, [(n = sums[k][2]; n * spacing >= covered ? sums[k][1] / n : NaN) for k in h])
end

"""
    vector_strength(stamps, bx, by, bz; cadence=nothing) -> HourlySeries

Strength of the mean magnetic field vector of every hour. The hourly data of the fit hold this quantity. The mean of the strengths of single
minutes is larger whenever the direction changes within the hour. A stamp counts only if all three components are valid.
"""
function vector_strength(stamps::AbstractVector{DateTime}, bx::AbstractVector, by::AbstractVector, bz::AbstractVector; cadence=nothing)
    parts = (bx, by, bz)
    all(p -> length(p) == length(stamps), parts) || throw(ArgumentError("stamps and components of the field differ in length"))
    valid = unique_samples(stamps, parts, cadence)
    x, y, z = [aggregate_hours(stamps, p, valid, Minute(20), cadence) for p in parts]
    return HourlySeries(x.first, hypot.(x.values, y.values, z.values))
end

"Value of the hour that starts `k` hours after the start of the series, `NaN` outside."
at(s::HourlySeries, k::Integer) = 0 <= k < length(s.values) ? s.values[k+1] : NaN
"Values of all hours whose start lies in [a, b), missing hours as `NaN`."
function between(s::HourlySeries, a::Real, b::Real)
    h0 = hours(s.first)
    return [at(s, k) for k in ceil(Int, a - h0 - 1e-9):(ceil(Int, b - h0 - 1e-9) - 1)]
end
"The `n` newest complete hours at time `t`. An hourly value counts as known six minutes after the end of its hour."
function complete_hours(s::HourlySeries, t::DateTime, n::Integer)
    j = floor(Int, hours(t) - 1.1 - hours(s.first))
    return [at(s, k) for k in (j - n + 1):j]
end
finite_mean(x; need=1) = (k = filter(isfinite, x); length(k) < need ? NaN : sum(k) / length(k))
"Mean of the newest `n` valid hours among the last `back` complete hours."
newest_mean(s::HourlySeries, t::DateTime; n=3, back=4) = (k = filter(isfinite, complete_hours(s, t, back)); finite_mean(k[max(1, end - n + 1):end]))

"""
    yearly_mean_field(issue, field::HourlySeries) -> Float64

Mean magnetic field at L1 (nT) of the 365 days that end 45 days before the issue, `NaN` if fewer than half of
the hours are valid. The 45 days are needed because the hourly OMNI data appear about a month late; the fit
uses the same rule, so that training and live use see the same number.
"""
yearly_mean_field(issue::DateTime, field::HourlySeries) = (t = hours(issue) - 45 * 24; finite_mean(between(field, t - 8760, t); need=4381))

"One rotation of the Sun as seen from the Earth, in hours."
const ROTATION = 27.27 * 24
"Mean Dst one solar rotation before the window [w0, w1], one day added on both sides; `NaN` if it was not known at time `t` or if fewer than six hours are valid."
function rotation_mean(s::HourlySeries, t::Real, w0::Real, w1::Real)
    a, b = w0 - ROTATION - 24, w1 - ROTATION + 24
    return b <= t - 2 ? finite_mean(between(s, a, b); need=6) : NaN
end

# ------------------------------------------------------------------------------------ state near the Earth

"Numbers such as 999, -999, 9999.9 or -99999 stand for a missing value in the files of many services."
is_fill(x::Real) = abs(x) >= 999 && any(d -> (y = log10(abs(x) + 10.0^-d); abs(y - round(y)) < 1e-9), 0:3)

"Physical range of the inputs: values of Dst, total field, field component and speed of the wind, ion flux. In the hourly data of 1999 to 2026 Dst lies between -422 and 77 nT, the field below 69 nT and the speed below 1190 km/s."
const PHYSICAL = (dst=(-2500, 200), field=(0, 300), bz=(-300, 300), wind_speed=(150, 3000), ion_flux=(0, 1e7))

"Possible yearly means of the field at L1, nT; the years 1999 to 2026 lie between 3.9 and 7.7."
const YEARLY = (2, 20)

"""
    EarthState(; dst, field, wind_speed, southward, ions, yearly_field, past_dst, storm_share)

State near the Earth at the time of issue. Every value may be missing (`NaN`, the default).

- `dst`: mean of the hourly Dst values, nT, of the hours that start between 5 and 2 hours before the issue
- `field`, `wind_speed`: strength of the hourly mean magnetic field vector (nT) and speed (km/s) of the solar wind at L1, mean of the newest three valid hours of the last four
- `southward`: mean southward field at L1 of the last three hours, nT, northward values counted as zero
- `ions`: mean of log10 of the hourly flux of 1060-1900 keV ions at L1 (particles per cm² s sr MeV), newest three valid hours of the last nine
- `yearly_field`: mean field at L1 of one year, nT, see `yearly_mean_field`; the value of the parameter file stands in while it is missing
- `past_dst`: hourly Dst (`HourlySeries`) from 29 days before the issue, for the disturbance one solar rotation earlier
- `storm_share`: share of the hours with Dst below -50 nT, from 180 days to 1 day before the issue; used by parameter files of version 1 only
"""
struct EarthState
    dst::Float64
    field::Float64
    wind_speed::Float64
    southward::Float64
    ions::Float64
    yearly_field::Float64
    storm_share::Float64
    past_dst::HourlySeries
    function EarthState(; dst=NaN, storm_share=NaN, field=NaN, wind_speed=NaN, southward=NaN, ions=NaN, yearly_field=NaN, past_dst=HourlySeries())
        check(name, x, (lo, hi)) = isnan(x) || lo <= x <= hi || throw(ArgumentError("$name = $x is outside the physical range $lo to $hi; use NaN for a missing value"))
        is_fill(dst) && throw(ArgumentError("dst = $dst is a mark for a missing value, use NaN"))      # the marks of the other quantities lie outside their ranges, and 999 km/s is a real speed
        check("dst", dst, PHYSICAL.dst); check("field", field, PHYSICAL.field); check("wind_speed", wind_speed, PHYSICAL.wind_speed); check("southward", southward, PHYSICAL.field)
        check("ions", ions, (-6, 8)); check("yearly_field", yearly_field, YEARLY); check("storm_share", storm_share, (0, 1))
        return new(dst, field, wind_speed, southward, ions, yearly_field, storm_share, past_dst)
    end
end
"The single numbers of an `EarthState`."
const STATE_NUMBERS = (:dst, :field, :wind_speed, :southward, :ions, :yearly_field, :storm_share)

"Hourly series of one input. Impossible values and fill values count as missing and are reported in `notes`. The field may come as `(stamps, bx, by, bz)`."
function cleaned(name::Symbol, x, issue::DateTime, notes; cadence=nothing)
    x === nothing && return HourlySeries()
    vector = name === :field && !(x isa HourlySeries) && length(x) == 4
    lo, hi = PHYSICAL[vector ? :bz : name]
    good(v) = v isa Real && !(v isa Bool) && lo <= v <= hi && (!is_fill(v) || (name === :wind_speed && v == 999))
    columns = x isa HourlySeries ? (x.values,) : vector ? (x[2], x[3], x[4]) : (x[2],)
    bad = sum(values -> count(v -> v isa Real && isfinite(v) && !good(v), values), columns)
    bad > 0 && push!(notes, "$name: $bad values outside the range $lo to $hi or used as a mark for missing data are left out")
    clean = [[good(v) ? Float64(v) : NaN for v in values] for values in columns]
    x isa HourlySeries && return HourlySeries(x.first, only(clean))
    stamps = x[1]
    all(values -> length(values) == length(stamps), clean) || throw(ArgumentError("$name: stamps and values differ in length"))
    strange = count(t -> !(t isa DateTime), stamps)
    strange > 0 && push!(notes, "$name: $strange stamps are no DateTime, their values are left out")
    recent = findall(t -> t isa DateTime && issue - Day(400) <= t <= issue, stamps)
    times = DateTime[stamps[k] for k in recent]
    if vector
        bad_vectors = 0
        for i in recent
            if hypot(clean[1][i], clean[2][i], clean[3][i]) > PHYSICAL.field[2]
                clean[1][i] = NaN
                bad_vectors += 1
            end
        end
        bad_vectors > 0 && push!(notes, "field: $bad_vectors impossible vector magnitudes left out")
        return vector_strength(times, (values[recent] for values in clean)...; cadence)
    end
    return hourly_means(times, only(clean)[recent]; cadence)
end

"""
    earth_state(issue; dst, field, wind_speed, bz, ion_flux, yearly_field, storm_share, notes) -> EarthState

Builds the `EarthState` with the rules used for the fit. Every series may come from any source: an
`HourlySeries`, or a pair `(stamps, values)` with a spacing of up to one hour (stamps at the start of the
interval), or `nothing`. Give the field with its components, `field=(stamps, bx, by, bz)`: the fit uses the strength of the hourly mean
vector, and the mean of the strengths of single minutes is larger. Units: nT, km/s, and particles per cm² s sr MeV for `ion_flux` (1060-1900 keV).
Stamps that are no `DateTime` and values that are no numbers are left out, so an empty list of any type will do.
Values after the issue are not used. `yearly_field` in nT is a number (`yearly_mean_field` computes it).
`storm_share` is needed by parameter files of version 1 only; without a given value it is taken from `dst` if
that series covers at least 60 of the last 180 days. `notes` (a vector of strings) receives one sentence for
every input that holds impossible values.
"""
function earth_state(issue::DateTime; dst=nothing, field=nothing, wind_speed=nothing, bz=nothing, ion_flux=nothing, yearly_field=NaN, storm_share=NaN, notes=String[])
    t = hours(issue)
    dst, field, wind_speed, bz, ion_flux = [cleaned(n, x, issue, notes) for (n, x) in pairs((; dst, field, wind_speed, bz, ion_flux))]
    if isnan(storm_share)
        x = filter(isfinite, between(dst, t - 180 * 24, t - 24))
        length(x) >= 60 * 24 && (storm_share = count(<(-50), x) / length(x))
    end
    if isfinite(yearly_field) && !(YEARLY[1] <= yearly_field <= YEARLY[2])
        push!(notes, "yearly_field: $yearly_field nT is no possible mean of a year and is left out")
        yearly_field = NaN
    end
    # The endpoints are inclusive. A tolerance in fractional hours admitted
    # the next Dst stamp up to three milliseconds before it was available.
    oldest = cld(Dates.value(issue - Hour(5) - dst.first), 3_600_000)
    latest = fld(Dates.value(issue - Hour(2) - dst.first), 3_600_000)
    mean_dst = finite_mean([at(dst, k) for k in oldest:latest])
    is_fill(mean_dst) && (mean_dst += 0.01)                   # a mean of exactly -999 nT comes from valid hours and is no mark for a missing value
    return EarthState(; dst=mean_dst, field=newest_mean(field, issue), wind_speed=newest_mean(wind_speed, issue),
                      southward=finite_mean([max(-b, 0.0) for b in complete_hours(bz, issue, 3) if isfinite(b)]; need=2),
                      ions=newest_mean(HourlySeries(ion_flux.first, log10.(max.(ion_flux.values, 1e-4))), issue; back=9),
                      yearly_field, storm_share, past_dst=dst)
end

"""
Deepest Dst of a window, as a positive size, if the present electric field of the wind fades away
(equation of Burton with the constants of O'Brien and McPherron 2000, without the pressure term).
`size0`: minus the present Dst (nT); `vbs`: speed times southward field (mV/m); `lead`: hours until the
window opens; `duration`: hours until it closes again.
"""
function decaying_storm(size0::Real, vbs::Real, lead::Real, duration::Real; fade=6.0, step=0.5)
    dst, t, deepest = -float(size0), 0.0, Inf
    for _ in 0:round(Int, (lead + duration) / step)
        t >= lead - 1e-9 && (deepest = min(deepest, dst))
        e = vbs * exp(-t / fade)
        source = e > 0.49 ? -4.4 * (e - 0.49) : 0.0
        previous = dst
        dst += step * (source - dst / (2.4 * exp(9.74 / (4.69 + e))))
        # Once the forcing has vanished and the floating-point update is
        # stationary, a distant opening cannot change the minimum.
        e == 0 && dst == previous && return -min(deepest, dst)
        t += step
    end
    return -deepest
end

# ------------------------------------------------------------------------------------ model file

"""
Distribution of the size y of one cause: P(size <= y) = 1 / (1 + exp(-shape * e)), e = ((y/m)^tail - 1)/tail, or
log(y/m) for tail = 0. The logarithm of the median m is `constant` plus the sum of weight times input.
"""
struct Cause
    constant::Float64
    weights::Vector{Pair{Symbol,Float64}}
    shape::Float64
    tail::Float64
end
log_median(c::Cause, inputs::NamedTuple) = isempty(c.weights) ? c.constant : c.constant + sum(w * inputs[name] for (name, w) in c.weights)

struct Spread
    centre::Float64
    low68::Float64
    high68::Float64
    low90::Float64
    high90::Float64
end
"Parameters of the forecast, read from a TOML file with `load_model`."
struct StormModel
    note::String
    other::Cause
    progress::Cause
    cme::Cause
    reach_offset::Float64
    reach::NTuple{7,Float64}           # constant, margin, margin above zero, predicted arrival, simulation without arrival, glancing blow, speed
    reach_waiting::NTuple{4,Float64}   # constant, margin, margin above zero, speed
    waiting_hours::Float64
    passage::NTuple{3,Float64}         # softness, shift at the opening, shift at the end of the window (hours)
    transit::NTuple{2,Float64}         # logarithm of the hours from 21.5 solar radii to the Earth at 600 km/s, exponent
    simulation_weight::Float64
    simulation_shift::Float64
    with_simulation::Spread
    without_simulation::Spread
    field_limits::NTuple{2,Float64}    # nT: the field counts as measured up to the first value and never reaches the second
    usual_field::Float64               # yearly field, nT, while its source does not answer
    fitted_range::Vector{Pair{Symbol,NTuple{2,Float64}}}      # range of every state input that holds 99.9 % of the windows of the fit
end

"Inputs that a parameter file may give a weight to. `storm_share` belongs to files of version 1."
const OTHER_INPUTS = (:yearly_field, :storm_share, :season, :state, :field, :wind_speed, :recurrence, :electric_field)
const CME_INPUTS = (:margin, :ions, :fresh, :fresh_speed, :yearly_field, :soon, :soon_field)

"""
    load_model(path) -> StormModel

Reads a parameter file and checks it. Format 1 is version 1 of the model, format 2 is version 2. The limit of the
field also holds for files of version 1, which were fitted without one.
"""
load_model(path::AbstractString) = checked_model(TOML.parsefile(path), path)

function checked_model(z, path)
    format = get(z, "format", 0)
    format isa Integer && !(format isa Bool) && format in (1, 2) || error("$path: unknown format of the parameter file")
    numeric(x) = x isa Real && !(x isa Bool) && isfinite(Float64(x))
    function number(section, key)
        x = z[section][key]
        numeric(x) || error("$path: $section.$key must be a finite number")
        return Float64(x)
    end
    function list(section, key, n)
        x = z[section][key]
        x isa AbstractVector && length(x) == n && all(numeric, x) || error("$path: $section.$key must hold $n finite numbers")
        return NTuple{n,Float64}(x)
    end
    function cause(section, allowed)
        names = sort!([Symbol(k) for k in keys(z[section]) if !(k in ("log_median", "log_shape", "tail"))])
        all(in(allowed), names) || error("$path: $section holds an unknown input: $(join(setdiff(names, allowed), ", "))")
        shape = exp(number(section, "log_shape"))
        0 < shape < Inf || error("$path: the shape in $section must be positive and finite")
        return Cause(number(section, "log_median"), [n => number(section, String(n)) for n in names], shape, number(section, "tail"))
    end
    spread(section) = (s = Spread(number(section, "centre"), list(section, "range68", 2)..., list(section, "range90", 2)...);
                       s.low90 <= s.low68 <= s.centre <= s.high68 <= s.high90 || error("$path: the ranges of $section are not nested"); s)
    limits = haskey(z, "limits") ? (number("limits", "field_knee"), number("limits", "field_limit")) : (20.0, 50.0)
    model = StormModel(String(z["note"]), cause("other_activity", OTHER_INPUTS), cause("storm_in_progress", (:expected_size,)), cause("cme_size", CME_INPUTS),
                       number("cme_reach", "offset"), list("cme_reach", "standard", 7), list("cme_reach", "waiting", 4), number("cme_reach", "waiting_hours"),
                       (number("cme_arrival", "softness"), number("cme_arrival", "opening_shift"), number("cme_arrival", "end_shift")), (number("cme_arrival", "log_transit_600"), number("cme_arrival", "transit_exponent")),
                       number("cme_arrival", "simulation_weight"), number("cme_arrival", "simulation_shift"), spread("arrival_with_simulation"), spread("arrival_without_simulation"),
                       limits, haskey(z, "fallback") ? number("fallback", "yearly_field") : 5.5, [Symbol(k) => list("range_of_fit", k, 2) for k in sort!(collect(keys(z["range_of_fit"])))])
    softness, opening_shift, end_shift = model.passage
    softness > 0 && end_shift - opening_shift <= 24 || error("$path: invalid arrival probabilities in a 24-hour window")
    0 <= model.simulation_weight <= 1 && model.waiting_hours >= 0 || error("$path: invalid simulation parameters")
    # Transit is monotone over the supported speeds. Even the largest time
    # shift must leave room for the UTC input dates and arrival ranges.
    short, long = extrema(transit_hours(model, speed) for speed in (50., 6000.))
    spread_hours = maximum(max(abs(s.low90), abs(s.high90)) for s in (model.with_simulation, model.without_simulation))
    room = hours(typemax(DateTime)) - hours(DateTime(9999, 12, 31)) - 48
    short > 0 && long + abs(model.simulation_shift) + spread_hours < room || error("$path: transit or arrival time is out of range")
    all(c -> c.tail >= 0, (model.other, model.progress, model.cme)) && 0 < limits[1] < limits[2] &&
        YEARLY[1] <= model.usual_field <= YEARLY[2] || error("$path: a parameter is outside its range")
    all(((k, (lo, hi)),) -> k in STATE_NUMBERS && lo <= hi, model.fitted_range) || error("$path: invalid range of fit")
    return model
end

"Names of the inputs that the model uses and that are missing in the state. The usual value stands in for each of them."
function missing_inputs(m::StormModel, state::EarthState)
    used = first.(m.other.weights)
    names = [k for k in STATE_NUMBERS if isnan(getfield(state, k)) && (!(k in (:yearly_field, :storm_share)) || k in used)]
    :recurrence in used && !any(isfinite, state.past_dst.values) && push!(names, :past_dst)
    return names
end

"""
    outside_fit(model, state) -> Vector{String}

Names the inputs that lie outside the range that holds 99.9 % of the windows of the fit. The odds are then an
extrapolation. In October 2026 a field of 30 nT at the time of issue led to odds of 89 % for a storm that did not come.
"""
outside_fit(m::StormModel, state::EarthState) =
    ["$name = $(round(getfield(state, name); sigdigits=3)) lies outside the range of the fit ($lo to $hi): the odds are an extrapolation" for (name, (lo, hi)) in m.fitted_range if isfinite(getfield(state, name)) && !(lo <= getfield(state, name) <= hi)]

"""
Field that enters the forecast: as measured up to `knee` nT, then bent smoothly towards `limit` nT. Fields above
35 nT are so rare that the fit cannot tell how the odds go on, and without a limit 48 nT alone led to a median of 533 nT.
"""
bent(field::Real, (knee, limit)) = field <= knee ? float(field) : knee + (limit - knee) * (1 - exp(-(field - knee) / (limit - knee)))

logistic(z) = 1 / (1 + exp(-clamp(z, -40.0, 40.0)))
"P(size <= y) for one cause; `u` is log(y)."
function below(c::Cause, log_median::Real, u::Real)
    d = u - log_median
    e = c.tail == 0 ? d : expm1(clamp(c.tail * d, -30.0, 30.0)) / c.tail
    return logistic(c.shape * e)
end
known(x, missing_value=0.0) = isfinite(x) ? x : missing_value

# ------------------------------------------------------------------------------------ arrival

"Hours from 21.5 solar radii to the Earth for a CME of the given speed (km/s), from the speed alone."
transit_hours(m::StormModel, speed::Real) = exp(m.transit[1]) * (speed / 600)^m.transit[2]

"Arrival (hours since 2000) expected from the speed and, if there is one, from the simulation."
function expected_arrival(m::StormModel, c::ConeFit, r::Union{Simulation,Nothing})
    from_speed = hours(c.time21) + transit_hours(m, c.speed)
    (r === nothing || r.arrival === nothing) && return from_speed
    return m.simulation_weight * (hours(r.arrival) + m.simulation_shift) + (1 - m.simulation_weight) * from_speed
end

"Chance that the CME causes any disturbance at the Earth, before the offset of the storm model (logit)."
function reach_logit(m::StormModel, cme::CME, c::ConeFit, r::Union{Simulation,Nothing}, issue::DateTime, simulations_running::Bool)
    a = clamp(margin(c), -40.0, 40.0) / 20
    waiting = r === nothing && (!simulations_running || hours(issue) - hours(cme.start) < m.waiting_hours)
    if waiting
        w = m.reach_waiting
        return w[1] + w[2] * a + w[3] * max(a, 0.0) + w[4] * log(max(c.speed, 50.0) / 600)
    end
    w, hit = m.reach, predicts_hit(r)
    return w[1] + w[2] * a + w[3] * max(a, 0.0) + w[4] * hit + w[5] * (r !== nothing && !hit) + w[6] * (hit && r.glancing) + w[7] * log(c.speed / 600)
end

"""
Expected arrival of the disturbance: `centre` with the ranges that hold 68 % and 90 % of the arrivals of the
development events, `reach` = chance that the CME disturbs the Earth at all, `simulated` = the time of a
simulated arrival is on file.
"""
struct Arrival
    centre::DateTime
    low68::DateTime
    high68::DateTime
    low90::DateTime
    high90::DateTime
    reach::Float64
    simulated::Bool
end

"Arrival window of a CME as known at the time of issue, or `nothing` while no cone values are on file."
function arrival(m::StormModel, cme::CME, issue::DateTime; simulations_running::Bool=true)
    c = cone_at(cme, issue)
    c === nothing && return nothing
    r = simulation_at(cme, issue)
    simulated = r !== nothing && r.arrival !== nothing
    a, s = expected_arrival(m, c, r), simulated ? m.with_simulation : m.without_simulation
    return Arrival(datetime(a + s.centre), datetime(a + s.low68), datetime(a + s.high68), datetime(a + s.low90), datetime(a + s.high90),
                   logistic(m.reach_offset + reach_logit(m, cme, c, r, issue, simulations_running)), simulated)
end

"True if the catalogue points to the Earth at the time of issue: the cone contains the Earth or the last simulation predicts an arrival."
function qualifies(cme::CME, issue::DateTime)
    c = cone_at(cme, issue)
    return c !== nothing && (margin(c) >= 0 || predicts_hit(simulation_at(cme, issue)))
end

"""
Window for the storm that belongs to one CME: from 12 hours before to 36 hours after the expected arrival.
The window never opens before the time of issue and is never shorter than 24 hours. `nothing` if no cone
values are on file or if the window is already over.
"""
function event_window(m::StormModel, cme::CME, issue::DateTime)
    c = cone_at(cme, issue)
    c === nothing && return nothing
    a = expected_arrival(m, c, simulation_at(cme, issue))
    a + 36 <= hours(issue) && return nothing
    first_hour = datetime(a - 12)
    opens = max(issue, first_hour)
    return opens, max(first_hour + Hour(48), opens + Hour(24))
end

"""
True if the simulation service or its list seems to be down. One of two signs is enough, both for CMEs with cone values that were
first seen one to four days ago:

- there are at least five of them, and no run came in during the last four days (from 2023 to 2026 no gap between runs
  with so many CMEs was longer than 3.2 days)
- one of them points to the Earth, and no run at all has come in since it was first seen (such CMEs are simulated within hours: from 2021
  to 2026 this was so in at most 0.6 % of the time)
"""
function simulations_down(cmes::AbstractVector, issue::DateTime)
    cmes = merge_entries(cmes; issue)
    newest = maximum((r.known for c in cmes for r in c.runs if r.known <= issue); init=typemin(DateTime))
    due = [(c.start, cone_at(c, issue)) for c in cmes if issue - Day(4) < c.start <= issue - Day(1)]
    filter!(((_, c),) -> c !== nothing, due)
    return any(((start, c),) -> margin(c) >= 0 && start > newest, due) || (length(due) >= 5 && newest <= issue - Day(4))
end

# ------------------------------------------------------------------------------------ forecast

"Part of one CME in a forecast: expected arrival, chance to reach the Earth, chance that the arrival falls into the window, logarithm of the median size."
struct CMEPart
    id::String
    expected::DateTime
    reach::Float64
    timing::Float64
    log_median::Float64
end

"Forecast for one window: use `storm_odds`, `storm_size` and `mean_storm_size` to read it."
struct StormForecast
    issue::DateTime
    opens::DateTime
    closes::DateTime
    other_log_median::Float64
    other_power::Float64
    progress_log_median::Float64
    cmes::Vector{CMEPart}
    model::StormModel
end

"""
    forecast(model, state, cmes, issue, opens, closes; about=nothing, simulations_running=true)

Distribution of the largest disturbance in the window from `opens` to `closes`, issued at `issue`.

`cmes` may hold any number of catalogue entries, also old ones and entries that became known after the
issue: only what was on file at the issue is used, and entries of the same name count once. `about` names
the CME the window was made for; it is always included if its cone passes within 40 degrees of the Earth or
a simulation predicts an arrival. Set `simulations_running=false` when the simulation service is down (see
`simulations_down`), so that a missing simulation is not read as "not aimed at the Earth".

The window must last 24 to 48 hours, the range of the fit. For three days ahead use `daily_outlook`: one
window of 72 hours was tried on 2010-2022 and states small odds too low (1.5 % where 4.1 % happened).
"""
function forecast(m::StormModel, state::EarthState, cmes::AbstractVector, issue::DateTime, opens::DateTime, closes::DateTime;
                  about::Union{AbstractString,Nothing}=nothing, simulations_running::Bool=true)
    opens >= issue || throw(ArgumentError("the window opens before the time of issue"))
    Hour(24) - Minute(1) <= closes - opens <= Hour(48) + Minute(1) || throw(ArgumentError("the window must last between 24 and 48 hours"))
    t, w0, w1 = hours(issue), hours(opens), hours(closes)
    lead, duration = w0 - t, w1 - w0
    memory = exp(-lead / 24)                                  # the measured state says less, the later the window opens
    vbs = known(state.wind_speed * state.southward * 1e-3)    # electric field of the southward field, mV/m
    yearly_field = log(known(state.yearly_field, m.usual_field) / 5.5)
    other = log_median(m.other, (; yearly_field, storm_share=log((known(state.storm_share, 0.03) + 0.005) / 0.03), season=cos(4pi * (dayofyear(datetime((w0 + w1) / 2)) - 81) / 365.25), state=memory,
                                 field=known((bent(state.field, m.field_limits) - 5) / 5) * memory, wind_speed=known((state.wind_speed - 420) / 100) * memory,
                                 recurrence=known(-rotation_mean(state.past_dst, t, w0, w1) / 20), electric_field=log1p(vbs / 0.5) * memory))
    progress = log_median(m.progress, (; expected_size=log(max(decaying_storm(known(-state.dst, 15.0), vbs, lead, duration), 10.0) / 25)))
    now = (; yearly_field, ions=clamp(known(state.ions + 0.6), -0.7, 4.0), soon=memory, soon_field=log(max(known(state.field, 5.0), 1.0) / 6) * memory)
    parts = Tuple{NTuple{3,Float64},CMEPart}[]
    for cme in merge_entries(cmes; issue)
        issue - Day(6) <= cme.start || continue
        c = cone_at(cme, issue)
        c === nothing && continue
        own = about !== nothing && cme.id == about
        part = cme_part(m, cme, c, now, issue, w0, w1; own, simulations_running)
        part === nothing || push!(parts, ((-Float64(own), -Float64(qualifies(cme, issue)), -c.speed), part))
    end
    sort!(parts; by=first, alg=MergeSort)
    return StormForecast(issue, opens, closes, other, duration / 36, progress, last.(parts), m)
end

"Part of one CME in the forecast for the window [w0, w1], or `nothing` if it passes the Earth far away or at another time. `now`: inputs that are the same for all CMEs."
function cme_part(m::StormModel, cme::CME, c::ConeFit, now::NamedTuple, issue::DateTime, w0::Real, w1::Real; own::Bool, simulations_running::Bool)
    r, a = simulation_at(cme, issue), margin(c)
    a >= -40 || predicts_hit(r) || return nothing
    selection = r === nothing || r.arrival === nothing ? hours(c.time21) + transit_hours(m, c.speed) : hours(r.arrival)
    own || w0 - 60 <= selection <= w1 + 48 || return nothing
    expected = expected_arrival(m, c, r)
    softness, opening_shift, end_shift = m.passage
    timing = max(0., logistic((w1 - expected - end_shift) / softness) - logistic((w0 - expected - opening_shift) / softness))
    reach = logistic(m.reach_offset + reach_logit(m, cme, c, r, issue, simulations_running))
    fresh = exp(-(hours(issue) - hours(cme.start)) / 24)
    size = log_median(m.cme, (; now..., margin=clamp(a, -20.0, 20.0) / 20, fresh, fresh_speed=log(c.speed / 600) * fresh))
    return CMEPart(cme.id, datetime(expected), reach, timing, size)
end

"Probability that the largest disturbance of the window is not deeper than `size` nT."
function below(f::StormForecast, size::Real)
    u, m = log(max(float(size), 1.0)), f.model
    p = below(m.other, f.other_log_median, u)^f.other_power * below(m.progress, f.progress_log_median, u)
    for c in f.cmes
        p *= 1 - c.reach * c.timing * (1 - below(m.cme, c.log_median, u))
    end
    return p
end

"Larger storms are counted as storms of this size (nT) in every number of the forecast: odds, median, mean and ranges. The deepest storm of the fit, that of May 2024, has 518 nT."
const LARGEST = 1000.0

"""
    storm_odds(f, size)

Probability that SYM-H falls below `-size` nT inside the window, for example `storm_odds(f, 100)`.
`size` must lie between 20 nT (smaller sizes are not distinguished in the fit) and 1000 nT.
"""
function storm_odds(f::StormForecast, size::Real)
    20 <= size <= LARGEST || throw(ArgumentError("the odds are defined for sizes of 20 to $LARGEST nT, got $size"))
    return 1 - below(f, size)
end

"Size (nT) that is not exceeded with probability `q`: `storm_size(f, 0.5)` is the median, `storm_size(f, 0.95)` is exceeded in one window of twenty. Sizes above 1000 nT are counted as 1000 nT."
function storm_size(f::StormForecast, q::Real)
    0 < q < 1 || throw(ArgumentError("the probability must lie between 0 and 1"))
    lo, hi = 0.0, log(LARGEST)
    for _ in 1:60
        mid = (lo + hi) / 2
        below(f, exp(mid)) < q ? (lo = mid) : (hi = mid)
    end
    return exp((lo + hi) / 2)
end

const SIZE_GRID = vcat(0.5, 1.0:99.0, 100.0:2.5:297.5, 300.0:10.0:LARGEST)
"Mean size (nT) of the largest disturbance; sizes above 1000 nT are counted as 1000 nT."
function mean_storm_size(f::StormForecast)
    x, g = SIZE_GRID, [1 - below(f, y) for y in SIZE_GRID]
    return x[1] + sum((g[i] + g[i+1]) / 2 * (x[i+1] - x[i]) for i in 1:(length(x) - 1))
end

"""
    daily_outlook(model, state, cmes, issue; days=3, simulations_running) -> Vector{StormForecast}

One forecast for each of the next days: 0-24, 24-48 and 48-72 hours after the issue.
"""
daily_outlook(m::StormModel, state::EarthState, cmes::AbstractVector, issue::DateTime; days::Integer=3, simulations_running::Bool=!simulations_down(cmes, issue)) =
    [forecast(m, state, cmes, issue, issue + Day(d - 1), issue + Day(d); simulations_running) for d in 1:days]

"Numbers of one forecast: odds of SYM-H below -50, -100, -200 and -300 nT, quantiles and mean of the size in nT."
numbers(f::StormForecast) = (opens=f.opens, closes=f.closes, odds=(below_50=storm_odds(f, 50), below_100=storm_odds(f, 100), below_200=storm_odds(f, 200), below_300=storm_odds(f, 300)),
    size=(q05=storm_size(f, 0.05), q16=storm_size(f, 0.16), q50=storm_size(f, 0.5), q84=storm_size(f, 0.84), q95=storm_size(f, 0.95), mean=mean_storm_size(f)))

"""
    outlook(model, state, cmes, issue; catalogue=:ok, simulations=true) -> NamedTuple

Everything a service needs, as plain numbers:

- `issue`; `catalogue`: status of the CME catalogue as given by the caller (`fetch_catalogue` returns it). With
  `:unavailable` the odds contain no CME under way and are too low if there is one
- `simulations_running`: `false` if a missing simulation is not read as a sign that a CME misses the Earth.
  Give `simulations=false` when the list of simulations could not be read
- `days`: one entry for each of the next three days with `opens`, `closes`, `odds` (`below_50`, `below_100`,
  `below_200`, `below_300`) and `size` (`q05`, `q16`, `q50`, `q84`, `q95`, `mean` in nT)
- `cmes`: one entry for every CME that points to the Earth and whose window is not over: `id`, `first_sight`, `speed`,
  `margin` (degrees by which the Earth lies inside the cone), `chance_to_reach`, `simulated`, `arrival` (`centre`,
  `low68`, `high68`, `low90`, `high90`) and `window` (same numbers as a day)
- `missing`: names of the inputs that are missing; `outside_fit`: inputs outside the range of the fit, as sentences
"""
function outlook(m::StormModel, state::EarthState, cmes::AbstractVector, issue::DateTime; catalogue::Symbol=:ok, simulations::Bool=true)
    cmes = merge_entries(cmes; issue)
    running = simulations && !simulations_down(cmes, issue)
    entries = NamedTuple[]
    for c in cmes
        issue - Day(6) <= c.start && qualifies(c, issue) || continue
        w = event_window(m, c, issue)
        w === nothing && continue
        fit, a = cone_at(c, issue), arrival(m, c, issue; simulations_running=running)
        f = forecast(m, state, cmes, issue, w...; about=c.id, simulations_running=running)
        push!(entries, (; id=c.id, first_sight=c.start, speed=fit.speed, margin=margin(fit), chance_to_reach=a.reach, simulated=a.simulated,
                        arrival=(centre=a.centre, low68=a.low68, high68=a.high68, low90=a.low90, high90=a.high90), window=numbers(f)))
    end
    return (; issue, catalogue, simulations_running=running, days=numbers.(daily_outlook(m, state, cmes, issue; simulations_running=running)), cmes=entries,
            missing=missing_inputs(m, state), outside_fit=outside_fit(m, state))
end

end # module
