"""
Forecast of the largest one-minute rate of change of the horizontal ground field [nT/min] during the next
30 minutes at single observatories: upper limits at any probability level and probabilities of exceeding any rate.

Inputs are the last day of one-minute ground data of the network and the last day of one-minute solar-wind data
measured at L1 (measurement time, not shifted). Missing stations, minutes or a silent L1 feed are allowed, and false readings
of a plasma instrument that is blinded by a radiation storm are recognised.
"""
module GroundRate
using Dates, Statistics
include("features.jl")
include("trees.jl")
export Forecaster, Outlook, load_forecaster, outlooks, noisy_stations, limit, probability, alert_cutoff, shock_ahead, Corrector, record!, settle!, correction, save_corrector, load_corrector

"The fitted model: which inputs the trees use, centre and spread of log(1+rate), and the distribution of the scaled residual."
struct Forecaster
    inputs::Vector{Int}
    centre::Ensemble; spread::Ensemble
    levels::Vector{Float64}                                # probability levels of the residual table
    residual::Matrix{Float64}                              # one row per class, one column per level
    class_edges::Vector{Float64}                           # edges of the classes of the centre
    shock::NTuple{3,Float64}; shock_rows::NTuple{2,Int}    # a shock is ahead if field step [nT] and speed step [km/s] reach the first two values, or if the field step reaches the third while the speed is unknown
    rate::Float64                                          # step of the online correction
    note::String
end
const GROUP = Dict(name => k for (k, members) in enumerate(GROUPS) for name in members)

"Forecast distribution for one station: log(1+rate) = centre + spread * residual."
struct Outlook
    station::String; issue::DateTime; centre::Float64; spread::Float64; class::Int
    ground_age::Int; wind_age::Int                         # minutes from the issue back to the newest value used (-1 = none within a day)
end

"Read the fitted model from its text file. An error names what is wrong when the file belongs to another version or is damaged."
function load_forecaster(path)
    lines = readlines(path)
    length(lines)>=7 && lines[1]=="ground-rate-forecast 2" ||
        error("$path is not a complete model file of this version")
    note = lines[2]
    names = split(lines[3])
    !isempty(names) && allunique(names) || error("missing or duplicate model input in $path")
    all_names = feature_names()
    inputs = Int[]
    for n in names
        k = findfirst(==(n), all_names)
        k === nothing && error("model input $n is unknown to this code")
        push!(inputs, k)
    end
    rate = parse(Float64, lines[4])
    isfinite(rate) && rate>0 || error("invalid correction rate in $path")
    vector(i) = parse.(Float64, split(lines[i]))
    shock = Tuple(vector(5))
    length(shock)==3 && all(isfinite,shock) || error("invalid shock thresholds in $path")
    edges = vector(6)
    all(isfinite,edges) && issorted(edges) && allunique(edges) ||
        error("invalid class boundaries in $path")
    levels = vector(7)
    all(p->0<p<1,levels) && issorted(levels) && allunique(levels) ||
        error("invalid probability levels in $path")
    # Extrapolation needs two distinct levels in the upper tail.
    tail_start(levels)<length(levels) || error("incomplete residual tail in $path")
    n = 2length(GROUPS)*(length(edges)+1)
    length(lines)>=7+n || error("incomplete residual table in $path")
    rows = [vector(i) for i in 8:7+n]
    all(r->length(r)==length(levels) && all(isfinite,r) && issorted(r),rows) ||
        error("residual table of $path is broken")
    a, centre, at = read_ensemble(lines, 8+n, length(inputs))
    b, spread, at = read_ensemble(lines, at, length(inputs))
    (a, b)==("centre","spread") || error("unexpected ensembles in $path")
    all(s->isempty(strip(s)), view(lines,at:length(lines))) || error("extra model data in $path")
    return Forecaster(inputs, centre, spread, levels, permutedims(reduce(hcat, rows)), edges, shock,
        (findfirst(==("s_b"), all_names), findfirst(==("s_v"), all_names)), rate, note)
end

tail_start(levels) = searchsortedfirst(levels, 0.995 - 1e-9)
"Row of the residual table: shock ahead or not, station group, class of the centre. `x` is the full input vector."
function class_of(f::Forecaster, station, centre, x)
    n = length(f.class_edges) + 1; field, speed = x[f.shock_rows[1]], x[f.shock_rows[2]]                              # comparisons with NaN are false
    ahead = (field >= f.shock[1] && speed >= f.shock[2]) || (isnan(speed) && field >= f.shock[3])
    return (ahead*length(GROUPS) + GROUP[station] - 1)*n + searchsortedfirst(f.class_edges, centre)
end

"True when the L1 record shows a shock that will arrive during the forecast window or has just arrived."
shock_ahead(f::Forecaster, o::Outlook) = o.class > length(GROUPS)*(length(f.class_edges) + 1)

"Linear interpolation of the increasing table y(x), constant outside."
function interpolate(x, y, at)
    at <= x[1] && return float(y[1]); at >= x[end] && return float(y[end])
    k = searchsortedlast(x, at); return y[k] + (y[k+1] - y[k])*(at - x[k])/(x[k+1] - x[k])
end
"Scale of the exponential tail of the scaled residual beyond the last level of the table, from the levels 0.995 and last."
function tail_scale(f::Forecaster, class)
    j = tail_start(f.levels); r = view(f.residual, class, :)
    return max((r[end] - r[j])/log((1 - f.levels[j])/(1 - f.levels[end])), 1e-6)
end
function check_scale(o, shift)
    isfinite(o.centre) && isfinite(o.spread) && o.spread>0 && isfinite(shift) ||
        throw(ArgumentError("expected finite centre, positive finite spread and finite shift"))
end

"Quantile of the largest rate [nT/min] at probability `level`. `shift` is the online correction."
function limit(f::Forecaster, o::Outlook, level; shift=0.0)
    0<=level<=1 || throw(DomainError(level,"probability must be between zero and one"))
    check_scale(o,shift)
    r = view(f.residual, o.class, :)
    z = level <= f.levels[end] ? interpolate(f.levels, r, level) :
        r[end] + tail_scale(f, o.class)*log((1 - f.levels[end])/(1 - level))
    return max(expm1(o.centre + o.spread*(z + shift)), 0.0)
end

"Probability that the largest rate exceeds `rate` [nT/min]. Values below 1e-4 are rough: in the cross-validation such events were more frequent."
function probability(f::Forecaster, o::Outlook, rate; shift=0.0)
    isnan(rate) && throw(DomainError(rate,"undefined ground rate"))
    check_scale(o,shift)
    r = view(f.residual, o.class, :)
    rate<0 && return 1.0
    rate==Inf && return 0.0
    z = (log1p(rate) - o.centre)/o.spread - shift
    # The inverse of a flat stretch of quantiles has a jump. Strict
    # exceedance uses the last equal knot. Compare in rate units so
    # that the log1p round trip cannot move a query across a jump.
    knot(k) = expm1(o.centre + o.spread*(r[k] + shift))
    j = searchsortedlast(r,z)
    while j>0 && knot(j)>rate
        j -= 1
    end
    while j<length(r) && knot(j+1)<=rate
        j += 1
    end
    # Below the table retain its empirical cap on exceedance.
    j==0 && return 1 - first(f.levels)
    knot(j)==rate && return 1 - f.levels[j]
    if j==length(r)
        return (1 - f.levels[end])*exp(min(0.,r[end] - z)/tail_scale(f, o.class))
    end
    u = clamp(z,r[j],r[j+1])
    return 1 - (f.levels[j] + (f.levels[j+1]-f.levels[j])*(u-r[j])/(r[j+1]-r[j]))
end

"""
Probability from which on an alert for `threshold` (18, 42, 66 or 90 nT/min) is raised. `exceeded`: the threshold was exceeded during the last half
hour already. The values gave the best Heidke skill score in the cross-validation 2001-2020; they were fixed before the tests. A user for whom
a missed event costs more than a false alarm takes lower ones.
"""
alert_cutoff(station, threshold, exceeded::Bool) = (GROUP[station] == 1 ? ALERT_AURORAL : ALERT_ELSEWHERE)[threshold][exceeded ? 1 : 2]
const ALERT_AURORAL = Dict(18 => (0.44, 0.26), 42 => (0.40, 0.24), 66 => (0.34, 0.24), 90 => (0.32, 0.22))
const ALERT_ELSEWHERE = Dict(18 => (0.28, 0.16), 42 => (0.32, 0.22), 66 => (0.22, 0.20), 90 => (0.22, 0.20))

"One-minute rates [nT/min]; the rate of a minute is the change since the minute before."
minute_rates(x, y) = (d = fill(NaN32, length(x)); for k in 2:length(x); d[k] = hypot(x[k] - x[k-1], y[k] - y[k-1]); end; d)

"""
Field and rates `(x, y, rate)` of the network without isolated jumps (faults of a single station, see `isolated_jumps`) between the grid
minutes `first` and `last`: the rate of such a minute becomes missing, and the field before it is moved to the new level. The input is not changed.
"""
function without_jumps(ground, first::Int, last::Int)
    names = [s for s in STATIONS if haskey(ground, s)]; rate = Dict(s => minute_rates(ground[s]...) for s in names); clean = Dict{String,Tuple{Vector{Float64},Vector{Float64},Vector{Float32}}}()
    jumps = Dict(s => isolated_jumps(ground, rate, s, first, min(last, length(rate[s]))) for s in names)                 # all stations are judged before any is changed
    for s in names
        x, y = ground[s]; isempty(jumps[s]) || (x = copy(x); y = copy(y); remove_jumps!(x, y, rate[s], jumps[s])); clean[s] = (x, y, rate[s])
    end
    return clean
end
"""
Middle and low latitude stations with a noisy instrument: on a quiet day (largest median rate of the others at most 1 nT/min) their median
rate of the last 24 hours is more than twice the largest median of the others, for NEW, the most active one, more than three times. In 2001-2024
no window of any station went beyond these limits; the instrument of FRN did from 19 November 2026 on, with a field that wandered by 8000 nT.
Such a station should be left out until it is quiet again: its forecast is worthless, and it disturbs the network inputs of the others.
"""
function noisy_stations(ground, last::Int)
    middle = [s for s in STATIONS if haskey(ground, s) && GROUP[s] > 1]; medians = Dict{String,Float64}()
    for s in middle
        x, y = ground[s]; r = filter(isfinite, minute_rates(view(x, max(1, last-1440):last), view(y, max(1, last-1440):last))); length(r) >= 720 && (medians[s] = median(r))
    end
    noisy(s) = (others = [m for (o, m) in medians if o != s]; length(others) >= 3 && maximum(others) <= 1 && medians[s] > (s == "NEW" ? 3 : 2)*maximum(others))
    return [s for s in middle if haskey(medians, s) && noisy(s)]
end
"""
    station_inputs(ground, wind, start, issue; ground_delay=1, wind_delay=5)

All inputs for the stations in `ground`, one column per station with rows as in `feature_names()`, and the ages of the newest
values. `ground[station] = (x, y)` geographic components [nT] and `wind = (bx, by, bz, bt, v, n, t, x)` [nT GSM, km/s, 1/cm3, K, Re], all on
the same one-minute grid that begins at `start`; NaN = missing. Nothing after `issue - ground_delay` and `issue - wind_delay` is read.
Isolated jumps of single stations are taken out first.
"""
function station_inputs(ground, wind, start::DateTime, issue::DateTime; ground_delay::Int=1, wind_delay::Int=5)
    i = Dates.value(Minute(issue - start)) + 1; g = i - ground_delay; w = i - wind_delay
    names = [s for s in STATIONS if haskey(ground, s)]; index = Dict(s => j for (j, s) in enumerate(names)); buffer = Float64[]; fb = Float32[]
    ng = length(ground_names()); nn = length(network_names()); np = length(site_names()); nw = length(wind_names())
    X = zeros(Float32, ng + nn + np + nw, length(names)); G = zeros(Float32, ng, length(names)); age = fill(-1, length(names))
    clean = without_jumps(ground, g - 1440 - 4AFTER_JUMP, g)      # a series of jumps may have begun before the day of the inputs
    for (j, s) in enumerate(names)
        x, y, d = clean[s]; ground_features!(view(G, :, j), d, x, y, g, buffer)
        k = findlast(isfinite, view(d, 1:min(g, length(d)))); k === nothing || i - k > 1440 || (age[j] = i - k)
    end
    W = Wind(wind.bx, wind.by, wind.bz, wind.bt, wind.v, wind.n, wind.x, wind.t); F = zeros(Float32, nw); wind_features!(F, W, i, wind_delay)
    k = findlast(isfinite, view(wind.bz, 1:min(w, length(wind.bz)))); wind_age = k === nothing || i - k > 1440 ? -1 : i - k      # measured, not carried forward
    for (j, s) in enumerate(names)
        X[1:ng, j] .= view(G, :, j); network_features!(view(X, ng+1:ng+nn, j), G, index, j, fb)
        site_features!(view(X, ng+nn+1:ng+nn+np, j), s, dayofyear(issue), 60hour(issue) + minute(issue)); X[ng+nn+np+1:end, j] .= F
    end
    return names, X, age, wind_age
end
"""
    outlooks(f, ground, wind, start, issue; ground_delay=1, wind_delay=5)

Forecast distribution of every station that has data of its own within the last half hour. Arguments as in `station_inputs`.
"""
function outlooks(f::Forecaster, ground, wind, start::DateTime, issue::DateTime; keywords...)
    names, X, age, wind_age = station_inputs(ground, wind, start, issue; keywords...); own = findfirst(==("max30"), ground_names())
    return [outlook(f, s, issue, view(X, :, j), age[j], wind_age) for (j, s) in enumerate(names) if isfinite(X[own, j])]
end
"Forecast distribution from the full input vector of one station."
function outlook(f::Forecaster, station, issue, x, ground_age=0, wind_age=0)
    u = x[f.inputs]; c = f.centre(u); return Outlook(station, issue, c, exp(f.spread(u)), class_of(f, station, c, x), ground_age, wind_age)
end

# ---- online correction --------------------------------------------------------------------------------------------
const CORRECTED_LEVEL = 0.9
# Bounds of the learned shifts in units of the spread, chosen with the forecasts for 2023 and 2024 of a model trained on 2001 to 2022.
const LOWEST_SHIFT, HIGHEST_SHIFT = -0.1, 1.0
bounded(shift) = clamp(shift, LOWEST_SHIFT, HIGHEST_SHIFT)
"A station is called disturbed when the expected largest rate [nT/min] is above this value (auroral, middle, low latitude)."
const DISTURBED_RATE = (8.0, 2.0, 2.0)
isdisturbed(o::Outlook) = o.centre > log1p(DISTURBED_RATE[GROUP[o.station]])

"""
What finished forecasts teach about the limit at level 0.9. Every station has one shift for quiet and one for disturbed times, in
units of the spread. A finished forecast raises the shift of its state by `rate*0.9` if the limit was exceeded and lowers it by
`rate*0.1` if the limit held, so that the shift comes to rest where one limit in ten is exceeded.

The shift stays between -0.1 and 1. Without these bounds, weeks of quiet days or an instrument that stands still would lower the
limits so far that they fail when the field becomes restless again, and a noisy instrument would raise them until they say nothing.
"""
struct Corrector
    rate::Float64
    shift::Dict{Tuple{String,Bool},Float64}
    waiting::Dict{Tuple{String,DateTime},Tuple{Bool,Float64}}      # state and limit [nT/min] of the forecasts without an outcome yet
end
"Fresh corrector for a service that issues a forecast every `minutes` minutes: with fewer forecasts each one has to teach more."
function Corrector(f::Forecaster; minutes=1)
    rate = Float64(minutes*f.rate)
    isfinite(rate) && rate>0 || throw(ArgumentError("expected a positive finite correction step"))
    return Corrector(rate, Dict{Tuple{String,Bool},Float64}(),
                     Dict{Tuple{String,DateTime},Tuple{Bool,Float64}}())
end
"Shift for `limit` and `probability` of this forecast."
correction(c::Corrector, o::Outlook) = get(c.shift, (o.station, isdisturbed(o)), 0.0)
"Remember an issued forecast. Returns its corrected limit [nT/min] at level 0.9."
function record!(c::Corrector, f::Forecaster, o::Outlook)
    u = limit(f, o, CORRECTED_LEVEL; shift=correction(c, o))
    isfinite(u) || throw(ArgumentError("nonfinite ground-rate limit"))
    c.waiting[(o.station, o.issue)] = (isdisturbed(o), u)
    return u
end
"""
Learn from the outcome of the forecast of `station` issued at `issue`: the largest rate [nT/min] of the thirty minutes that followed,
or NaN when a minute is missing (then nothing is learned). Call it once the last minute has arrived, 31 minutes after the issue or later.
"""
function settle!(c::Corrector, station, issue::DateTime, largest_rate)
    forecast = (station, issue)
    entry = get(c.waiting, forecast, nothing)
    entry === nothing && return c
    largest_rate isa Real && !isinf(largest_rate) ||
        throw(ArgumentError("expected a finite ground rate or NaN for an incomplete window"))
    if !isnan(largest_rate)
        state, u = entry
        key = (String(station), state)
        delta = c.rate*((largest_rate > u) - (1 - CORRECTED_LEVEL))
        c.shift[key] = bounded(get(c.shift, key, 0.0) + delta)
    end
    delete!(c.waiting, forecast)
    return c
end
"Largest one-minute rate centred on issue+1 ... issue+30 from the rates on the grid that begins at `start`; NaN if one of them is missing."
function outcome(rates, start::DateTime, issue::DateTime)
    i = Dates.value(Minute(issue - start)) + 1; (i < 1 || i + 30 > length(rates)) && return NaN
    return Float64(maximum(view(rates, i+1:i+30)))
end
# Windows can briefly deny another process an open or a replacement
# during a rename. Retry only the filesystem operation, never parsing,
# serialization or an update to the in-memory correction.
function correction_io(operation)
    for attempt in 0:6
        try
            return operation()
        catch err
            Sys.iswindows() && attempt<6 || rethrow()
            transient = (err isa SystemError && err.errnum==Base.Libc.EACCES) ||
                (err isa Base.IOError && err.code in (Base.UV_EACCES,Base.UV_EPERM,Base.UV_EBUSY))
            transient || rethrow()
            sleep(0.001 * (1<<attempt))
        end
    end
end

"The learned shifts must survive a restart of the service; open forecasts are kept too."
function save_corrector(path, c::Corrector)
    # Keep the previous restart until the replacement can be read in
    # full. Each writer has its own temporary file on the same volume.
    mktemp(dirname(abspath(path))) do temp, io
        println(io, "ground-rate-corrector 1\n", c.rate)
        for ((s, d), v) in sort!(collect(c.shift); by=first)
            println(io, "shift ", s, ' ', Int(d), ' ', v)
        end
        for ((s, t), (d, u)) in sort!(collect(c.waiting); by=first)
            println(io, "open ", s, ' ', t, ' ', Int(d), ' ', u)
        end
        close(io)
        check = load_corrector(temp)
        check.rate==c.rate && check.shift==c.shift && check.waiting==c.waiting ||
            error("ground correction changed while saving $path")
        chmod(temp, isfile(path) ? filemode(path) & 0o777 : 0o644)      # a temporary file belongs to its owner alone
        correction_io(() -> Base.Filesystem.rename(temp, path))
    end
end
"Read what `save_corrector` has written: the learned shifts and the forecasts without an outcome yet."
function load_corrector(path)
    lines = correction_io(() -> readlines(path))
    length(lines) >= 2 && lines[1] == "ground-rate-corrector 1" || error("$path has an invalid ground correction header")
    rate = tryparse(Float64, lines[2])
    rate !== nothing && isfinite(rate) && rate > 0 || error("$path has an invalid correction rate")
    c = Corrector(rate, Dict{Tuple{String,Bool},Float64}(), Dict{Tuple{String,DateTime},Tuple{Bool,Float64}}())
    for i in 3:length(lines)
        fields = split(lines[i])
        invalid() = error("invalid ground correction record in $path at line $i")
        isempty(fields) && invalid()
        shift = fields[1] == "shift"
        (shift || fields[1] == "open") && length(fields) == (shift ? 4 : 5) || invalid()
        station = String(fields[2])
        station in STATIONS && fields[end-1] in ("0", "1") || invalid()
        disturbed = fields[end-1] == "1"
        value = tryparse(Float64, fields[end])
        value !== nothing && isfinite(value) || invalid()
        if shift
            key = (station, disturbed)
            haskey(c.shift, key) && invalid()
            c.shift[key] = bounded(value)  # older versions saved shifts without bounds
        else
            stamp = tryparse(DateTime, fields[3])
            stamp !== nothing && value >= 0 || invalid()
            key = (station, stamp)
            haskey(c.waiting, key) && invalid()
            c.waiting[key] = (disturbed, value)
        end
    end
    return c
end
end
