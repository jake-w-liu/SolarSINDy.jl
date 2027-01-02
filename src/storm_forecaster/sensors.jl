# Checks of one-minute real-time records before they are used, and the choice between several spacecraft.
#
# During strong radiation storms the plasma sensor of ACE is blinded. It then reports speeds between about 240 and 312 km/s that jump
# from minute to minute. On 29 October 2003 it reported 280 km/s in a wind faster than 1500 km/s. The provider flags only a part of
# these records, and the live feed of 2026 passes on most of the flagged ones as good. The flags are therefore not used to find them.
# The false readings show a temperature that is far too high for a slow wind: 6.7 times the usual one in the median of 26,000 false readings
# of 2001 to 2026, against 1.2 times in 735,000 true ones. When more than half of the slow readings of an hour are too hot,
# the slow readings are not used. This finds 97% of the false ones and costs 0.4% of all true readings. A few false readings
# lie above 330 km/s; their temperature is more than 40 times the usual one, which none of 7 million true readings between 330 and 500 km/s reached.

const FLAG_WINDOW_MIN = 60
const SLOW_READING_KM_S = 330.0
const HOT_READING = 3.0
const IMPOSSIBLY_HOT_READING = 40.0
const LARGEST_FLAGGED_SHARE = 0.60
"Temperature [K] that is usual for a wind with the speed `v` [km/s] below 500 km/s."
usual_temperature(v) = 1000 * (0.031 * v - 5.1)^2
const SPEED_FALL = 0.72
const FALL_CONFIRMATIONS = 4
# A shock raises the speed and the field strength together. In the real-time data of 2001 to 2026 the speed rose 324 times
# by more than a quarter between two means. With a stronger field (ratio and difference below) 61 of 95 such rises were
# true, without it 14 of 229. Four of five false rises last for one mean only.
const SPEED_RISE = 1.25
const SHOCK_FIELD_RATIO = 1.15
const SHOCK_FIELD_DIFFERENCE_NT = 2.0
const RISE_CONFIRMATIONS = 3
const SPEED_LEVEL_MEMORY_BINS = 144
const REPEATED_VALUES = 15

"""
    SensorRecords

One-minute records of one spacecraft as they were received. Element `m` covers the minute `m` after the
origin of the history. Fields are in nT (GSM), speeds in km/s, densities in cm^-3, temperatures in K; missing
values are `NaN`. `field_good` and `plasma_good` hold the quality flags of the provider. `plasma_sent` marks the
minutes for which a plasma record arrived, good or not.
"""
struct SensorRecords
    bx::Vector{Float64}
    by::Vector{Float64}
    bz::Vector{Float64}
    b::Vector{Float64}
    v::Vector{Float64}
    n::Vector{Float64}
    t::Vector{Float64}
    field_good::Vector{Bool}
    plasma_good::Vector{Bool}
    plasma_sent::Vector{Bool}
    function SensorRecords(bx, by, bz, b, v, n, t, field_good, plasma_good, plasma_sent)
        all(x -> length(x) == length(bx), (by, bz, b, v, n, t, field_good, plasma_good, plasma_sent)) ||
            throw(DimensionMismatch("the one-minute series differ in length"))
        return new(bx, by, bz, b, v, n, t, field_good, plasma_good, plasma_sent)
    end
end
"Empty records for `minutes` minutes."
SensorRecords(minutes::Integer) = SensorRecords((fill(NaN, minutes) for _ in 1:7)..., (fill(false, minutes) for _ in 1:3)...)

# A caller can resize any column after construction. Catch this before
# accepting measurements or partly overwriting an existing minute.
function check_sensor_shape(r::SensorRecords, minutes::Integer=length(r.bx))
    all(i -> length(getfield(r, i)) == minutes, 1:fieldcount(SensorRecords)) ||
        throw(DimensionMismatch("the one-minute series differ in length"))
    return nothing
end

# The provider reported that these ACE times preceded acquisition.
# https://soho.nascom.nasa.gov/sdb/ace/daily/README (15 May 2006).
# Keep the interval half-open. The reported offset is approximate.
const ACE_CLOCK_START = DateTime(2006,5,12,13)
const ACE_CLOCK_END = DateTime(2006,5,13,13)

# Remove every trace of a withheld minute before repeated-value tests,
# temperature histories and speed or density confirmations. The origin
# dates the first minute after any retained prefix.
function omit_early_ace!(r::SensorRecords, origin::DateTime, prefix::Int=0)
    minute(t) = Dates.value(t) ÷ 60_000
    first = minute(ACE_CLOCK_START) - minute(origin) + prefix + 1
    last = minute(ACE_CLOCK_END) - minute(origin) + prefix
    if first <= length(r.bx) && last >= 1
        window = max(first,1):min(last,length(r.bx))
        for key in (:bx,:by,:bz,:b,:v,:n,:t)
            fill!(view(getfield(r,key),window),NaN)
        end
        for key in (:field_good,:plasma_good,:plasma_sent)
            fill!(view(getfield(r,key),window),false)
        end
    end
    return nothing
end

"Marks the values that have not changed at all for `REPEATED_VALUES` minutes or longer: the sensor or the feed hangs."
function repeated(a::Vector{Float64}, c::Vector{Float64}, present=nothing)
    out = falses(length(a)); run = 1
    for m in 2:length(a)
        # An absent reading can neither confirm a stuck sensor nor
        # extend its run into the first measurement after a gap.
        available = isnothing(present) || (present[m-1] && present[m])
        run = available && isfinite(a[m]) && a[m] == a[m-1] && c[m] == c[m-1] ? run + 1 : 1
        run >= REPEATED_VALUES && (out[m] = true)
    end
    return out
end

"Minutes whose magnetic field can be used."
function usable_field(r::SensorRecords)
    check_sensor_shape(r)
    hanging = repeated(r.bz, r.b)
    return [r.field_good[m] && !hanging[m] && first(FIELD_MAGNITUDE_RANGE) <= r.b[m] <= last(FIELD_MAGNITUDE_RANGE) &&
            field_vector_ok(r.bx[m],r.by[m],r.bz[m],r.b[m])
            for m in eachindex(r.bz)]
end

"""
    usable_plasma(records; temperature_scale=1.0)

Minutes whose plasma values can be used, from the flags, the possible values and the temperatures: that of the reading and those of the slow readings of the last hour.
`temperature_scale` is the temperature that the sensor usually shows in units of the one that ACE shows at the same time.
"""
function usable_plasma(r::SensorRecords; temperature_scale::Real=1.0)
    check_sensor_shape(r)
    isfinite(temperature_scale) && temperature_scale > 0 ||
        throw(ArgumentError("temperature_scale must be finite and positive"))
    out = falses(length(r.v)); hanging = repeated(r.v, r.n, r.plasma_sent); sent = 0; flagged = 0; slow = 0; hot = 0
    possible = [r.plasma_sent[m] && r.plasma_good[m] && !hanging[m] && 200 <= r.v[m] <= 4000 && 0 < r.n[m] <= 500 && 1e3 <= r.t[m] <= 1e9 for m in eachindex(r.v)]
    is_slow(m) = possible[m] && r.v[m] < SLOW_READING_KM_S
    hotter(m, times) = r.t[m] > times * temperature_scale * usual_temperature(r.v[m]); is_hot(m) = is_slow(m) && hotter(m, HOT_READING)
    # A missing or out-of-range speed cannot certify another report.
    failed(i) = !r.plasma_good[i] || !(200 <= r.v[i] <= 4000)
    for m in eachindex(r.v), (i, sign) in ((m - FLAG_WINDOW_MIN, -1), (m, 1))              # one minute leaves the hour, one enters it
        i >= 1 || continue
        sent += sign * r.plasma_sent[i]; flagged += sign * (r.plasma_sent[i] && failed(i)); slow += sign * is_slow(i); hot += sign * is_hot(i)
        i == m && (out[m] = possible[m] && flagged <= LARGEST_FLAGGED_SHARE * sent && !(2hot > slow && is_slow(m)) && !(r.v[m] < 500 && hotter(m, IMPOSSIBLY_HOT_READING)))
    end
    return out
end

"Five-minute means of `a` over the marked minutes."
function bin_means(a::Vector{Float64}, marked::AbstractVector{Bool})
    out = fill(NaN, length(a) ÷ STEP_MINUTES)
    for j in eachindex(out)
        total = 0.0; count = 0
        for m in STEP_MINUTES*(j-1)+1:STEP_MINUTES*j
            if marked[m]; total += a[m]; count += 1; end
        end
        count > 0 && (out[j] = total / count)
    end
    return out
end

# Only unconfirmed runs, the speed level and the accepted particle
# fluxes persist. Neither kind of held value is ever restored across
# chunks. The old local indices are therefore never dereferenced.
mutable struct SensorChecks
    level::Float64
    age::Int
    speeds::Vector{Tuple{Int,Int,Float64,Float64,Float64}}
    recent::Vector{Float64}
    densities::Vector{Tuple{Int,Float64}}
end
SensorChecks() = SensorChecks(NaN, SPEED_LEVEL_MEMORY_BINS + 1, Tuple{Int,Int,Float64,Float64,Float64}[], Float64[], Tuple{Int,Float64}[])
# Elements are numbers or tuples of numbers. A branch needs fresh vectors.
Base.copy(c::SensorChecks) = SensorChecks(c.level,c.age,copy(c.speeds),copy(c.recent),copy(c.densities))

"""
    checked_means(records; restore_confirmed=true, temperature_scale=1.0, speed_scale=1.0)

Five-minute means of the records that pass the checks, as a named tuple with `bx`, `by`, `bz`, `b`, `v`, `n`, `t`. The
density keeps the scale of the sensor; see [`calibrated_density`](@ref). For `temperature_scale` see [`usable_plasma`](@ref).
The speeds that passed the checks are multiplied by `speed_scale`.

A speed that falls by more than a quarter, or rises by more than a quarter while the field does not become stronger, is
held back until three means in a row, for a fall four, confirm it. The same holds for a particle flux that rises to more
than three times its level without a stronger field. A missing five-minute mean interrupts confirmation.
With `restore_confirmed` the values that were held back are used
once they are confirmed. Without it they stay missing, as they were for a forecast made at that time.
"""
function checked_means(r::SensorRecords; restore_confirmed::Bool=true, temperature_scale::Real=1.0, speed_scale::Real=1.0)
    return check_sensor_chunk(r,1,SensorChecks(),restore_confirmed,temperature_scale,speed_scale)
end

# Bins before first supply context for flag and shock checks. They have
# already passed through the speed and density checks and must not be
# counted again.
function check_sensor_chunk(r,first,checks,restore_confirmed,temperature_scale,speed_scale)
    restore_confirmed && first != 1 && throw(ArgumentError("cannot restore across wind chunks"))
    isfinite(speed_scale) && speed_scale > 0 ||
        throw(ArgumentError("speed_scale must be finite and positive"))
    field = usable_field(r); plasma = usable_plasma(r; temperature_scale); b = bin_means(r.b, field)
    v = bin_means(r.v, plasma); n = bin_means(r.n, plasma); t = bin_means(r.t, plasma)
    hold_back_speeds!(v, n, t, b, restore_confirmed, first, checks)
    hold_back_densities!(n, v, b, restore_confirmed, first, checks)
    measured = (bx=bin_means(r.bx, field), by=bin_means(r.by, field), bz=bin_means(r.bz, field), b=b, v=speed_scale .* v, n=n, t=t)
    return first == 1 ? measured : map(x->x[first:end],measured)
end

function hold_back_speeds!(v, n, t, b, restore::Bool, first=1, checks=SensorChecks())
    level, age, held = checks.level, checks.age, checks.speeds
    restore && !isempty(held) && throw(ArgumentError("cannot restore an earlier speed"))
    for j in first:length(v)
        age += 1
        if !isfinite(v[j])
            # Keep the pre-jump level and its age, but a confirmation
            # must be a run of consecutive five-minute means.
            empty!(held)
            continue
        end
        direction = sudden_change(v[j], level, age, b, j)
        if direction != 0
            isempty(held) || held[end][2] == direction || empty!(held)
            push!(held, (j, direction, v[j], n[j], t[j]))
            if length(held) < (direction < 0 ? FALL_CONFIRMATIONS : RISE_CONFIRMATIONS); v[j] = n[j] = t[j] = NaN; continue; end
            restore && for (i, _, x, y, z) in held; v[i] = x; n[i] = y; t[i] = z; end
        end
        empty!(held); level = direction != 0 || age > STEPS_PER_HOUR || !isfinite(level) ? v[j] : 0.7 * level + 0.3 * v[j]; age = 0
    end
    checks.level, checks.age = level, min(age,SPEED_LEVEL_MEMORY_BINS+1)
    return nothing
end

const FLUX_SPIKE_RATIO = 3.0
const FLUX_SPIKE_LEAST = 10.0       # [cm^-3 at 400 km/s]
const FLUX_LEVEL_VALUES = 12
function hold_back_densities!(n, v, b, restore::Bool, first=1, checks=SensorChecks())
    recent, held = checks.recent, checks.densities
    restore && !isempty(held) && throw(ArgumentError("cannot restore an earlier density"))
    for j in first:length(n)
        if !isfinite(n[j]) || !isfinite(v[j])
            empty!(held)
            continue
        end
        flux = n[j] * v[j] / 400
        if length(recent) >= 3 && flux > max(FLUX_SPIKE_RATIO * middle_value(recent), FLUX_SPIKE_LEAST) && !stronger_field(b, j)
            push!(held, (j, n[j]))
            if length(held) < RISE_CONFIRMATIONS; n[j] = NaN; continue; end
            restore && for (i, x) in held; n[i] = x; end
        end
        empty!(held); push!(recent, flux); length(recent) > FLUX_LEVEL_VALUES && popfirst!(recent)
    end
    return nothing
end

"Whether the field strength has just risen as it does at a shock."
function stronger_field(b::Vector{Float64}, j::Int)
    now = trailing_mean(b, 2, 0, 0.34, j); before = trailing_mean(b, 6, 0, 0.34, j - 3)
    return isfinite(now) && isfinite(before) && now >= max(SHOCK_FIELD_RATIO * before, before + SHOCK_FIELD_DIFFERENCE_NT)
end

"-1 for a sudden fall of the speed below its `level` of `age` bins ago, 1 for a sudden rise without a stronger field, else 0."
function sudden_change(v::Float64, level::Float64, age::Int, b::Vector{Float64}, j::Int)
    isfinite(level) || return 0
    age <= SPEED_LEVEL_MEMORY_BINS && v < SPEED_FALL * level && return -1
    return age <= STEPS_PER_HOUR && v > SPEED_RISE * level && !stronger_field(b, j) ? 1 : 0
end

# The density of the real-time sensors is right in dense wind and too low in thin wind. For ACE from 2004 to 2026 a particle
# flux of 0.6 was 3.5 in the archive, 1.4 was 3.6, 5.7 was 6.7, and from 15 on the two agree (units of cm^-3 at 400 km/s).
# Adding a floor in quadrature follows this curve. Its size comes from the median flux of the last ten days: the median
# of the archive changes little from month to month, so a low median shows how much of the thin wind the sensor misses.
const FLUX_TARGET = 4.5
const FLUX_LARGEST_MEDIAN = 9.0
const FLUX_MEMORY_DAYS = 10
const FLUX_LEAST_HOURS = 72

"""
    flux_medians(v, n; usual=NaN)

Median particle flux `n V / (400 km/s)` of the ten days before each five-minute bin's day; `usual` with less than three days of data.
"""
function flux_medians(v::Vector{Float64}, n::Vector{Float64}; least::Int=FLUX_LEAST_HOURS, usual::Real=NaN)
    out = fill(Float64(usual), length(v)); hours = length(v) ÷ STEPS_PER_HOUR
    flux = [trailing_mean(v, 12, 0, 0.34, 12h) * trailing_mean(n, 12, 0, 0.34, 12h) / 400 for h in 1:hours]
    for day in 0:(length(v)-1)÷288
        known = filter(isfinite, view(flux, max(24 * (day - FLUX_MEMORY_DAYS) + 1, 1):min(24 * day, hours)))
        length(known) >= least && (out[288*day+1:min(288 * (day + 1), end)] .= middle_value(known))
    end
    return out
end

"""
    calibrated_density(v, n, median_flux)

Density on the scale of the archive from the density `n` of a real-time sensor, the speed `v` and the median particle
flux of the sensor in the last days. Without a known median the density stays as it is.
"""
function calibrated_density(v::Float64, n::Float64, median_flux::Float64)
    isfinite(median_flux) && isfinite(v) && isfinite(n) || return n
    median_flux >= FLUX_TARGET && return n * min(1.0, FLUX_LARGEST_MEDIAN / median_flux)
    return sqrt((n * v / 400)^2 + FLUX_TARGET^2 - median_flux^2) * 400 / v
end

"How far the median flux of a sensor lies from that of the archive, as the logarithm of their ratio."
density_misfit(median_flux::Float64) = isfinite(median_flux) && median_flux > 0 ? abs(log(median_flux / 5.0)) : Inf

"Median of the values in `a`."
function middle_value(a)
    return middle_value!(copy(a))
end

function middle_value!(s)
    sort!(s)
    k = length(s)
    return isodd(k) ? s[(k+1)÷2] : (s[k÷2] + s[k÷2+1]) / 2
end

# A spinning spacecraft finds the direction of the field about its axis, which points to the Sun, from the phase of its spin. With a
# wrong phase the whole field is turned about this axis, and a southward field can look northward. In the real-time data of ACE the field was
# turned by 32 degrees from August 2001 to August 2004 and by up to 180 degrees for weeks in 2012, 2015, 2017 and 2025. The provider
# marked 97 and 99% of these minutes as good.
#
# A smaller error of the direction is always there in the real-time data of ACE, and it follows the orbit. From 2005 to 2026 the field was turned by 3 degrees plus about one degree for each
# degree that the spacecraft stood north of the ecliptic, with a scatter of 5 degrees from day to day. The cause is not known. With the field turned back by this angle, the hourly
# driving V*Bs came 17 to 28% nearer to the one from the definitive field of the same spacecraft.
const ACE_TURN_DEG = 3.0

"""
    ace_turn(latitude)

Angle [degrees] by which the real-time field of ACE is turned about the Sun-Earth line while the spacecraft stands `latitude` degrees north of the ecliptic, as seen from the
Earth. It has the sense of [`field_turns`](@ref): a field that points north is shown north and to dusk. Without a known latitude it is the mean angle.
"""
ace_turn(latitude::Real) = ACE_TURN_DEG + (isfinite(latitude) ? latitude : 0.0)

"Turns a field back about the Sun-Earth line, in bin `j` by `angles[j]` degrees."
function turn_back!(by, bz, angles)
    length(by) == length(bz) == length(angles) || throw(DimensionMismatch("the field and the angles differ in length"))
    for j in eachindex(by, bz, angles)
        y, z = by[j], bz[j]; s, c = sincosd(angles[j]); bz[j] = z * c + y * s; by[j] = y * c - z * s
    end
    return nothing
end

const TURN_WINDOW_BINS = 288         # one day
const TURN_LEAST_BINS = 72           # common values that are needed
const TURN_LEAST_COHERENCE = 0.7
const LARGEST_TURN_DEG = 30.0
const TURN_MEMORY_BINS = 2880        # ten days for which the last comparison counts when no new one is possible

"""
    field_turns(first, second)

Angle [degrees] by which the field of the second spacecraft is turned about the Sun-Earth line against that of the first, for each
five-minute bin over the day before it. It is positive when a field that points north at the first points north and to dusk at the
second. `NaN` where fewer than six hours of common values are known, or where the two fields change too differently to say.
"""
field_turns(first, second) = field_turns_since(first, second, 1)
function field_turns_since(first, second, since::Int)
    axes(first.bz) == axes(first.by) == axes(second.bz) == axes(second.by) ||
        throw(DimensionMismatch("the spacecraft fields differ in length"))
    out = fill(NaN, length(first.bz))
    product = 0.0im; size_a = 0.0; size_b = 0.0; count = 0
    nonzero_a = nonzero_b = 0
    for j in eachindex(out)
        for (i, sign) in ((j - TURN_WINDOW_BINS, -1), (j, 1))            # one bin enters the day, one leaves it
            i >= 1 || continue
            a = complex(first.bz[i], first.by[i])
            b = complex(second.bz[i], second.by[i])
            isfinite(a) && isfinite(b) || continue
            product += sign * b * conj(a); size_a += sign * abs2(a); size_b += sign * abs2(b); count += sign
            nonzero_a += sign * !iszero(a)
            nonzero_b += sign * !iszero(b)
            # Clear residuals when the last nonzero vector leaves,
            # before a weak new reading enters the same window.
            if sign < 0 && (nonzero_a == 0 || nonzero_b == 0)
                nonzero_a == 0 && (size_a = 0.0)
                nonzero_b == 0 && (size_b = 0.0)
                product = 0.0im
            end
        end
        # Squaring both sides can turn both into zero for weak fields.
        if j >= since && count >= TURN_LEAST_BINS && size_a > 0 && size_b > 0 &&
           abs(product) >= TURN_LEAST_COHERENCE * sqrt(size_a) * sqrt(size_b)
            out[j] = rad2deg(angle(product))
        end
    end
    return out
end

"""
    turned_fields(series, order=eachindex(series); settled=nothing)

Marks for each five-minute bin (row) the spacecraft (columns) whose field is turned against the others by more than `LARGEST_TURN_DEG`. The
one that disagrees with most others is left out first, and between two the later one in the `order` of preference. Resolve conflicts among established sensors first. Only those retained can disqualify a newcomer. When a comparison is no
longer possible, for example because the other spacecraft has fallen silent, the last one counts for ten days.
"""
turned_fields(series::AbstractVector, order=eachindex(series); settled=nothing) =
    turned_fields_since(series, order, 1; settled)
function turned_fields_since(series::AbstractVector, order, first_output::Int; settled=nothing)
    bins = length(series[1].bz); craft = length(series); out = falses(bins, craft); place = invperm(collect(order))
    pairs = [(a, b) for a in 1:craft for b in a+1:craft]; angles = [field_turns_since(series[a], series[b], first_output - TURN_MEMORY_BINS) for (a, b) in pairs]
    turned = falses(length(pairs)); age = zeros(Int, length(pairs))
    for j in 1:bins
        for (i, angle) in enumerate(angles)
            if isfinite(angle[j]); turned[i] = abs(angle[j]) > LARGEST_TURN_DEG; age[i] = 0
            elseif (age[i] += 1) > TURN_MEMORY_BINS; turned[i] = false; end
        end
        j >= first_output && any(turned) || continue
        conflicts = pairs[turned]
        # A field rejected by its established peers cannot veto the
        # backup that agrees with the remaining field.
        established(c) = isnothing(settled) || (settled[c[1]] && settled[c[2]])
        while !isempty(conflicts)
            resolve_peers = any(established, conflicts)
            function rank(k)
                disagreements = count(c -> k in c && (!resolve_peers || established(c)), conflicts)
                newcomer = disagreements > 0 && !isnothing(settled) && !settled[k]
                return (newcomer, disagreements, place[k])
            end
            k = argmax(rank, 1:craft)
            out[j, k] = true; filter!(c -> !(k in c), conflicts)
        end
    end
    return out
end

# A spacecraft can have a good magnetometer and a poor plasma sensor. From 2022 to 2026 the speed of DSCOVR was wrong by more than 20% in 5 to 12% of
# the time, that of ACE in 0.3%, while the direction of the field was more reliable at DSCOVR. The field and the plasma therefore have orders of their own.
#
# A spacecraft that delivers much less than the others is still being tested or is in trouble. From June 2019 to March 2020 DSCOVR sent
# data in less than a fifth of the time, and in four periods its field had a wrong direction. Such a spacecraft only fills the gaps of the others.
const SETTLED_BINS = 5760            # twenty days

"""
    settled(series; since=1)

Marks the spacecraft that have at least half as many values as the best one in the twenty days before the last day. `series` holds one five-minute series of each
spacecraft that ends with the day of the forecast. Bins before `since` do not count.
"""
function settled(series; since::Integer=1)
    number = [count(isfinite, view(x, max(length(x) - 288 - SETTLED_BINS + 1, since):length(x)-288)) for x in series]
    return 2 .* number .>= maximum(number)
end

"""
    order_of_use(names, preference, series; since=1)

Numbers of the spacecraft `names` in the order in which they are used. `preference` lists names, the best one first; others follow in the order of
their names. Those that are not [`settled`](@ref) come after all others.
"""
function order_of_use(names, preference, series; since::Integer=1)
    old = settled(series; since); place(name) = something(findfirst(==(name), preference), length(preference) + 1)
    return sort(collect(eachindex(names)); by=k -> (!old[k], place(names[k]), names[k]))
end
"The settled ones of `candidates`, whose mean is used. When there is none, the first candidate fills the gap."
for_the_mean(candidates, settled) = (known = filter(c -> settled[c], candidates); isempty(known) ? candidates[1:1] : known)

# Every spacecraft measures another part of the wind. From 2016 to 2026 the hourly driving V*Bs of ACE and of DSCOVR lay 0.203 and 0.233 mV/m (rms) from the wind that both share with
# the spacecraft Wind, the mean of the two 0.155. The southward parts are averaged by themselves: in the mean field opposite signs cancel, and its driving is 0.035 mV/m too small.
"Puts the mean field of the spacecraft `used` into bin `j` of `out`."
function mean_field!(out, series, used, j::Int)
    out.bx[j] = sum(c -> series[c].bx[j], used) / length(used)
    out.by[j] = sum(c -> series[c].by[j], used) / length(used)
    out.bz[j] = sum(c -> series[c].bz[j], used) / length(used)
    out.b[j] = sum(c -> series[c].b[j], used) / length(used)
    south = sum(c -> max(-series[c].bz[j], 0.0), used) / length(used); south > 0 && (out.bz[j] = -south)
    return nothing
end

const SENSOR_COMPARISON_BINS = 11

# A plasma sensor can be wrong for hours. From 2022 to 2026 DSCOVR often showed about 480 km/s while ACE measured 340. When ACE then fell silent, this wrong
# speed took its place. The last comparison tells what to expect: an hour after one that failed, 71% of DSCOVR's speeds were still wrong by more than 20%, after one that
# succeeded 0.7%. After a day it was 26% against 3%, but by then the last trusted speed is a worse guess than a doubtful one.
const SPEED_AGREEMENT = 0.15
const COMPARISON_MEMORY_BINS = 288
# The spacecraft see a shock one after the other, and the means of the last hour then differ for a while although both sensors are right. The newest 15 minutes decide in this case. From 2016 to
# 2026 this rule gave 103 more five-minute speeds than one without it, and 8% of them were wrong by more than 20%. Waiting for 90 minutes before a contradiction counts gave 727, but 63% were wrong.
const NEWEST_SPEED_BINS = 3

"""
Spacecraft whose speed contradicted the one in use when both were last known. `used` holds the mean speed over the last hour of the spacecraft that was last in use.
"""
mutable struct SpeedDoubts
    doubtful::Vector{Bool}
    compared::Vector{Int}         # bin of the last comparison
    used::Float64
end
SpeedDoubts(craft::Integer) = SpeedDoubts(fill(false, craft), fill(-COMPARISON_MEMORY_BINS - 1, craft), NaN)
# A new sensor may fill a gap. Its agreement with other newcomers
# cannot reject a measurement from an established sensor.
can_vote(settled, voter, candidate) = isnothing(settled) || !settled[candidate] || settled[voter]
same_speed(a, b) = abs(a - b) <= SPEED_AGREEMENT * (a + b) / 2

"""
Number of the spacecraft whose speed is used in bin `j`, 0 for none. `usable` says which ones have a value that passes the comparison of the present hour, `speeds` holds
the means around the bin and `newest` those over the last 15 minutes. When two disagree in both, the one that more others confirm is believed, and with equal numbers the preferred one.
The other one is in doubt until its speed is near the one in use, or for a day after the last comparison.
"""
function choose_speed!(d::SpeedDoubts, order, place, usable, speeds, newest, j::Int; settled=nothing)
    for c in eachindex(speeds); j - d.compared[c] > COMPARISON_MEMORY_BINS && (d.doubtful[c] = false); end
    eligible(c) = usable(c) && (!d.doubtful[c] || same_speed(speeds[c], d.used))
    k = findfirst(eligible, order)
    k === nothing && return 0
    preferred = order[k]
    isfinite(speeds[preferred]) || return preferred
    agree(a, b) = same_speed(speeds[a], speeds[b]) || same_speed(newest[a], newest[b])
    confirmed(c) = count(k -> k != c && can_vote(settled, k, c) && isfinite(speeds[k]) && agree(k, c), eachindex(speeds))
    # Two agreeing sensors can contradict the preferred speed at 15%
    # even if it passed the separate 20% outlier check. Decide which
    # speed to use before marking any of the others as doubtful.
    used = preferred
    if length(speeds) >= 3
        for c in order
            c == preferred && continue
            !isnothing(settled) && settled[preferred] && !settled[c] && continue
            isfinite(speeds[c]) && !agree(preferred,c) && eligible(c) || continue
            confirmed(c) > confirmed(used) && (used = c)
        end
    end
    d.doubtful[used] = false
    for c in eachindex(speeds)
        c != used && can_vote(settled, used, c) && isfinite(speeds[c]) || continue
        if agree(c, used); d.doubtful[c] = false
        elseif !d.doubtful[c]; d.doubtful[c] = (confirmed(used), place[c]) > (confirmed(c), place[used]); end
        d.compared[c] = j
    end
    d.used = speeds[used]; return used
end

# In October and November 2026 the density of IMAP was the best one: its root of the dynamic pressure differed from the archive by 0.19, that of ACE and SOLAR1 by 0.34 and 0.36
# (units of nPa^0.5). The errors of the others partly cancel. From 2016 to 2026 the geometric mean of ACE and DSCOVR had an error of 0.30 against 0.34 and 0.47 of the two.
const BEST_DENSITY = "IMAP"
const LARGEST_DENSITY_MISFIT = 0.5
"In `field_from` and `density_from`: the value is a mean of several spacecraft."
const SEVERAL_SPACECRAFT = 255

# Largest differences between the hour means of spacecraft that agree with each other
speed_difference(v) = 0.2 * v
field_difference(b) = max(0.4 * b, 5.0)
# Densities of sensors without a fault differ a lot, and two that agree can both be wrong. From October to December 2026 IMAP showed up to seven times as much as ACE and SOLAR1, on 24 June 2026 ACE
# showed a quarter of the density at DSCOVR and SOLAR1. With a limit of three times these values would be left out, and the error of the root of the pressure would grow from 0.6 to 0.8 and from 0.3 to
# 0.7 nPa^0.5. A factor of eight finds only gross faults. A smaller one changes the mean of three densities by a factor of two at most.
const LARGEST_DENSITY_RATIO = 8.0

"Whether the value of the spacecraft `c` lies more than `limit(median)` from the median of two or more others that agree with each other within this limit."
function outvoted(c::Int, values::Vector{Float64}, limit, others=Float64[], settled=nothing)
    length(values) >= 3 || return false
    own = values[c]; isfinite(own) || return false
    empty!(others)
    for k in eachindex(values)
        k != c && can_vote(settled, k, c) && isfinite(values[k]) && push!(others, values[k])
    end
    length(others) < 2 && return false
    m = middle_value!(others)
    return abs(own - m) > limit(m) && last(others) - first(others) < limit(m)
end

# A sensor can vote only once. Keep the supplied priority inside each
# group, even when the caller passes an unsorted order to merge_sensors.
function sensor_priority(order, trusted, n)
    length(trusted) == n || throw(DimensionMismatch("expected one status per spacecraft"))
    length(order) == n && isperm(order) || throw(ArgumentError("expected a permutation of the spacecraft"))
    priority = collect(Int, order)
    return issorted(priority; by=c -> !trusted[c]) ? priority : sort!(priority; by=c -> !trusted[c])
end

# sensor_priority puts all established sensors first. If none of them
# can contribute, keep only the first usable sensor for this bin.
function contributors!(chosen, order, trusted, usable)
    empty!(chosen)
    for k in order
        !trusted[k] && !isempty(chosen) && break
        usable(k) && push!(chosen, k)
    end
    return chosen
end

"""
    merge_sensors(series; field_order=eachindex(series), plasma_order=eachindex(series), field_settled=trues(length(series)), plasma_settled=trues(length(series)),
                  best_density=0, look_ahead=true)

One series from several spacecraft. `series` holds the results of [`checked_means`](@ref). In each five-minute bin a value is left out when its mean over the hour before
and the hour after, as far as it is known, disagrees with two or more others that have a value in the same bin and agree with each other. The limits are 20% for the speed, 40% of the field
strength, at least 5 nT, for the strength and for Bz, and a factor of eight for the density. A field that is turned against the others is left out too; see [`turned_fields`](@ref). That comparison needs hours of data to notice a new
fault, the one of Bz needs less than an hour while the field is strong.

The field is the mean over the spacecraft that remain. For speed, agreement with more instruments takes priority
over a conflicting reading earlier in `plasma_order`. A spacecraft whose speed contradicted the one in use steps in only
when they agree again, or after a day; see [`choose_speed!`](@ref). The density is that of the spacecraft number `best_density`; without it, the geometric mean over all others whose speed is
believed and agreed over the last hour. Spacecraft that are not marked in `field_settled` and `plasma_settled` only fill gaps and cannot outvote established sensors.
Without `look_ahead` the hour after a bin is not looked at, as at a time of issue right after it. `field_from`, `plasma_from` and `density_from` of the result
hold the numbers of the spacecraft that were used, 0 without a value and `SEVERAL_SPACECRAFT` for a mean, `turned` the marks of the turned fields, and
`doubtful` the spacecraft whose speed is in doubt at the end. `field_used` are the numbers of the spacecraft that gave the last field, and `contradiction` counts the bins in a row up to this one
in which their hour means of Bz contradicted each other. A gap between two fields ends such a row. Empty bins after the last field do not, because a live series ends with them. Two spacecraft cannot tell which of them is right. Their mean is still the best choice: it was nearer to the wind at a third spacecraft than either
of them or the more southward one.
"""
merge_sensors(series::AbstractVector; kwargs...) = merge_sensors_since(series, 1; kwargs...)

# An hour of mutually compatible speeds ends all earlier disputes.
# There is always at least one undoubted established sensor, if any
# are established. Only such a sensor can cast doubt on another one.
# When every sensor is available and all hour means agree, one of
# those undoubted sensors is chosen and clears every other doubt.
# With no doubts, neither the previous speed nor comparison times
# enter the next choice. If we find no such bin, replay from bin one.
function speed_replay_start(series, first_output)
    for j in first_output-1:-1:max(1,first_output-COMPARISON_MEMORY_BINS)
        lo, hi = Inf, -Inf
        for s in series
            mean = isfinite(s.v[j]) ? trailing_mean(s.v,SENSOR_COMPARISON_BINS+1,0,0.12,j) : NaN
            lo, hi = min(lo,mean), max(hi,mean)
        end
        0 < lo <= hi && hi-lo <= min(SPEED_AGREEMENT*lo,speed_difference(lo)) && return j+1
    end
    return 1
end

# Only speed doubts and field turns can affect a later bin. A daily
# snapshot can skip all other voting before its first output bin.
function merge_sensors_since(series::AbstractVector, first_output::Int; field_order=eachindex(series), plasma_order=eachindex(series), field_settled=trues(length(series)), plasma_settled=trues(length(series)),
                       best_density::Integer=0, look_ahead::Bool=true)
    isempty(series) && throw(ArgumentError("no spacecraft data to merge"))
    Base.require_one_based_indexing(series)
    n = length(series)
    n < SEVERAL_SPACECRAFT || throw(ArgumentError("a spacecraft number would collide with the shared source marker"))
    0 <= best_density <= n || throw(ArgumentError("unknown density sensor"))
    field_order = sensor_priority(field_order, field_settled, n)
    plasma_order = sensor_priority(plasma_order, plasma_settled, n)
    bins = length(series[1].bz)
    for s in series, key in (:bx, :by, :bz, :b, :v, :n, :t)
        a = getproperty(s, key)
        axes(a) == (Base.OneTo(bins),) || throw(DimensionMismatch("expected $bins bins for $key"))
    end
    out = NamedTuple{(:bx, :by, :bz, :b, :v, :n, :t)}(ntuple(_ -> fill(NaN, bins), 7))
    field_from = zeros(Int, bins); plasma_from = zeros(Int, bins); density_from = zeros(Int, bins)
    around(a, j) = (last = look_ahead ? min(j + SENSOR_COMPARISON_BINS, bins) : j; trailing_mean(a, last - j + SENSOR_COMPARISON_BINS + 1, 0, 0.12, last))
    turned = turned_fields_since(series, field_order, first_output; settled=field_settled); doubts = SpeedDoubts(n); place = invperm(plasma_order); field_used = Int[]; contradiction = field_bin = 0
    # Reuse work arrays across bins. The long replay repeats this
    # calculation for every overlapping three-week window.
    speeds, strengths, norths, densities, newest = ntuple(_ -> Vector{Float64}(undef, n), 5)
    scratch = sizehint!(Float64[], n)
    chosen = sizehint!(Int[], n)
    start = look_ahead ? 1 : speed_replay_start(series, first_output)
    for j in start:bins
        for k in 1:n
            s = series[k]
            # A spacecraft without a value in this bin has no vote. The mean of its last hour would speak for the time before its
            # silence, and two silent spacecraft would reject a shock that only the third one sees.
            speeds[k] = isfinite(s.v[j]) ? around(s.v, j) : NaN
            newest[k] = isfinite(s.v[j]) ? trailing_mean(s.v, NEWEST_SPEED_BINS, 0, 0.3, j) : NaN
        end
        speed_ok(k) = isfinite(series[k].v[j]) && !outvoted(k, speeds, speed_difference, scratch, plasma_settled)
        c = choose_speed!(doubts, plasma_order, place, speed_ok, speeds, newest, j; settled=plasma_settled)
        j >= first_output || continue
        for k in 1:n
            s = series[k]
            strengths[k] = isfinite(s.b[j]) ? around(s.b, j) : NaN
            norths[k] = isfinite(s.bz[j]) ? around(s.bz, j) : NaN
            densities[k] = isfinite(s.n[j]) ? log(around(s.n, j)) : NaN
        end
        if c > 0; plasma_from[j] = c; out.v[j] = series[c].v[j]; out.t[j] = series[c].t[j]; end
        empty!(scratch)
        # Use the same voters to set the scale for a Bz disagreement.
        for k in eachindex(strengths)
            field_settled[k] && isfinite(strengths[k]) && push!(scratch, strengths[k])
        end
        if isempty(scratch)
            for b in strengths
                isfinite(b) && push!(scratch, b)
            end
        end
        allowed = isempty(scratch) ? Inf : field_difference(middle_value!(scratch))
        field_ok(k) = isfinite(series[k].bz[j]) && !turned[j, k] &&
                      !outvoted(k, strengths, field_difference, scratch, field_settled) && !outvoted(k, norths, _ -> allowed, scratch, field_settled)
        contributors!(chosen, field_order, field_settled, field_ok)
        if !isempty(chosen)
            copy!(field_used, chosen)
            field_from[j] = length(field_used) == 1 ? field_used[1] : SEVERAL_SPACECRAFT; mean_field!(out, series, field_used, j)
            least, most = extrema(c -> isfinite(norths[c]) ? norths[c] : series[c].bz[j], field_used)
            contradiction = most - least <= allowed ? 0 : field_bin == j - 1 ? contradiction + 1 : 1
            field_bin = j
        end
        # The newest 15 minutes are enough for the speed to go on. For the mean density the last hour must agree: with the others the error of the root of the pressure rose from 0.30 to 0.40 nPa^0.5.
        apart(k) = plasma_from[j] > 0 && isfinite(speeds[k]) && isfinite(speeds[plasma_from[j]]) && !same_speed(speeds[k], speeds[plasma_from[j]])
        dense(k) = isfinite(series[k].n[j]) && !doubts.doubtful[k] && !apart(k) &&
                   speed_ok(k) && !outvoted(k, densities, _ -> log(LARGEST_DENSITY_RATIO), scratch, plasma_settled)
        # An otherwise preferred density sensor still needs the same
        # observing history. Until then it can only fill a gap.
        use_best = best_density > 0 && dense(best_density) &&
                   (plasma_settled[best_density] || !any(c -> plasma_settled[c] && dense(c), plasma_order))
        if use_best
            push!(empty!(chosen), Int(best_density))
        else
            contributors!(chosen, plasma_order, plasma_settled, dense)
        end
        isempty(chosen) && continue
        if length(chosen) == 1; density_from[j] = chosen[1]; out.n[j] = series[chosen[1]].n[j]
        else; density_from[j] = SEVERAL_SPACECRAFT; out.n[j] = exp(sum(c -> log(series[c].n[j]), chosen) / length(chosen)); end
    end
    return merge(out, (; field_from, plasma_from, density_from, turned, doubtful=copy(doubts.doubtful), field_used=collect(Int, field_used), contradiction))
end

function spacecraft_name(name)
    id = uppercase(strip(String(name)))
    isempty(id) && throw(ArgumentError("empty spacecraft name"))
    return id
end

"""
    merge_spacecraft(names, series; since=1, density_misfits=zeros(length(names)), look_ahead=true)

[`merge_sensors`](@ref) for the spacecraft `names` in the orders of preference `FIELD_ORDER` and `PLASMA_ORDER`. The series end with the
day of the forecast. Names must be unique after trimming whitespace and folding case.
See [`order_of_use`](@ref). The density of `BEST_DENSITY` is used alone while its [`density_misfit`](@ref) is small.
"""
merge_spacecraft(names, series::AbstractVector; kwargs...) = merge_spacecraft_since(names, series, 1; kwargs...)
function merge_spacecraft_since(names, series::AbstractVector, first_output::Int; since::Integer=1, density_misfits::AbstractVector{<:Real}=zeros(length(names)), look_ahead::Bool=true)
    !isempty(series) || throw(ArgumentError("no spacecraft data to merge"))
    length(series) == length(names) == length(density_misfits) ||
        throw(DimensionMismatch("expected one name and one density misfit per spacecraft"))
    since >= 1 || throw(ArgumentError("since must be a positive bin number"))
    names = spacecraft_name.(names)
    allunique(names) || throw(ArgumentError("each spacecraft must appear only once"))
    fields = [s.bz for s in series]; speeds = [s.v for s in series]; field_order = order_of_use(names, FIELD_ORDER, fields; since); plasma_order = order_of_use(names, PLASMA_ORDER, speeds; since)
    best = something(findfirst(==(BEST_DENSITY), names), 0); best > 0 && !(0 <= density_misfits[best] <= LARGEST_DENSITY_MISFIT) && (best = 0)
    return merge(merge_sensors_since(series, first_output; field_order, plasma_order, field_settled=settled(fields; since), plasma_settled=settled(speeds; since), best_density=best, look_ahead), (; field_order, plasma_order))
end

"""
    unconfirmed_direction(series, field_from)

Numbers of the spacecraft whose field is turned against the one that gave the newest field, when no other spacecraft confirms its direction.
`field_from` is that of [`merge_sensors`](@ref). Several that are used together confirm each other.
"""
function unconfirmed_direction(series, field_from)
    j = findlast(>(0), field_from); (j === nothing || field_from[j] == SEVERAL_SPACECRAFT) && return Int[]
    angles = [field_turns(series[field_from[j]], s)[j] for s in series]; angles[field_from[j]] = NaN
    return any(x -> abs(x) <= LARGEST_TURN_DEG, angles) ? Int[] : findall(x -> abs(x) > LARGEST_TURN_DEG, angles)
end

"Dynamic pressure [nPa] from the density [cm^-3] and the speed [km/s], as in the OMNI archive."
dynamic_pressure(n::Real, v::Real) = 2.0e-6 * n * v^2
