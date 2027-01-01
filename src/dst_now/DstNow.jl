"""
    DstNow

Present strength of the ring current in real time.  From station minutes, the Dst4 index of the USGS, the quick-look Dst values as they were
received, and the solar wind already measured at L1, the module estimates at any minute

* the hourly Dst value of the last finished hour, in the version (zero level) that Kyoto shows at this moment,
* the hourly Dst value of the running hour,
* a minute index in the level of Dst and one that stands in for SYM-H,

each with a standard deviation and a 90 % range.  The module fetches nothing.  It needs only the standard library.

Method: station disturbance = H - offset(UT hour), offsets are exponentially weighted means over the last 25 days of H - cos(latitude) * quick-look;
regression over the stations that are there at this minute; comparison with the newest quick-look values that no longer change; hand-over
between station sets; Dst4 as the most complete source with 15 to 25 minutes delay, weighted by its recent errors; linear forecast of the unseen
part of the running hour.

Five or more stations show by their majority which of them is wrong.  Up to four stations cannot: the one that differs from the others is either at
fault, or it alone sees the beginning of a storm.  Both explanations are then worked out and weighed by the evidence of the moment
(`explanations`, `evidence`).  Where the evidence does not decide, the estimate lies between them and the range covers both.
The stations of INTERMAGNET report about ten minutes later than those of the USGS.  The minutes since their last value are examined in the same way.

Inputs that cannot be right are left out, and the `notes` of the result say which: quick-look values that the stations contradict, histories that do
not belong together, a wind feed that is silent or stuck, minutes and values later than the time of issue.

Time inside the module: whole minutes since `t0` (00:00 UTC of a day at least 25 days before the issue); hour h covers minutes 60h ... 60h+59.
"""
module DstNow

using Dates, LinearAlgebra

export Parameters, load_parameters, QuickLookStore, update!, minute_grid, wind_arrivals, clean_station, clean_dst4, nowcast, Nowcast, quietest_days, zero_level

# ---- constants of the method -------------------------------------------------------------------------------------------------------------
const HISTORY_DAYS = 25
const MATURE_MIN, SEMI_MIN = 125.0, 91.0              # age of a quick-look value (minutes after the beginning of its hour): final for now, 90-minute update
const PULL, KAPPA = 1.5, 0.9                          # nT, share: use of a value that has only had its 90-minute update
const TAU_HAND, LOOK = 180.0, 360                     # minutes: decay of a known difference between sources, longest look back
const SCREEN_A, SCREEN_B, SCREEN_C = 70.0, 0.6, 0.6   # nT, share, share: station value against the median and the neighbours in longitude
const SCREEN_D = 1.0                                  # share: the limit grows with the largest deviation from the median among the other stations
const INNOV_A, INNOV_B = 6.0, 0.10                    # nT, share: sudden change of the comparison with the quick-look value
const INNOV_HOURS, INNOV_PLUS = 72, 50.0              # hours: median that a sudden change is measured from; nT added to the own value (see limit_innovation)
const INNOV_CAP, INNOV_FEW = 4.0, 3                   # largest factor of this limit for a weak station set; with fewer stations than this there is no limit
const DST4_A, DST4_B = 7.0, 0.2                       # nT, share: Dst4 against the station estimate, times the relative error of the station set
const JUMP_A, JUMP_B, JUMP_REF = 12.0, 0.1, 50.0      # nT, share, nT: Dst4 rests for a day after a jump of its hourly comparison with the quick-look value
const TRACK_HOURS, TRACK_CLIP = 24, 10.0              # hours, nT: Dst4 and the station estimate are weighted by their one-hour-ahead errors of the last day
const CONFLICT_RATE, CONFLICT_MAX = 0.5, 30.0         # nT^2 per nT^2, nT: variance added when recent quick-look values and stations contradict each other
const LAG_KNOWN = 15                                  # minutes: longest delay behind the weights of an unseen hour; longer delays widen its range
const DST4_GAP = 48                                   # hours: without a final quick-look value for longer than this Dst4 is not used
const LEVEL_RATE = 45.0 / 720.0                       # nT^2 per hour: the zero level of the quick-look version changes every month by 6.7 nT rms
const REST_HOURS, REST_MINUTES = 6, 15                # a station with 15 or more rejected minutes in the last 6 hours is not used
const STEP_NT, STEP_HOURS, STEP_COUNT, STEP_QUIET = 45.0, 8, 6, 50.0   # detection of a baseline step
const STALE_MIN = 45.0                                # no estimate when the newest usable minute is older than this
const LEVEL_MEAN, LEVEL_HOUR = 0.80, 0.58             # share of the estimated zero level that is used: daily mean, dependence on the UT hour
const FEED_LAG = 95                                   # minutes: the newest hour of a working quick-look feed is never older than this

# ---- checks of the inputs ----------------------------------------------------------------------------------------------------------------
const LOWEST, HIGHEST = -2000.0, 200.0                # nT: quick-look values outside are refused
const REFUSE_A, REFUSE_B = 35.0, 0.35                 # nT, share: a quick-look value that is farther from all stations and from the value before it is wrong
const AGREE = ((45.0, 1.0), (30.0, 0.3), (25.0, 0.2)) # nT, share: the same without a look at the value before it, when 2, 3, or 4 and more stations agree
const CONFIRM = 2                                     # so many stations within half of the last limit show that the value is right and a majority against it wrong
const SCATTER = 1.0                                   # share: a quick-look value refutes a station later when the others scatter widely, see `beyond_scatter`
const VALUE_SAME = 12                                 # hours: Dst has never kept one value for longer than nine hours; so many equal ones are a stuck feed
const LEVEL_SHARE, LEVEL_HOURS = 0.95, [240, 480]     # quantile of the quick-look values of 25 days that shows their level; numbers of values for these limits:
const LEVEL_LOW, LEVEL_HIGH = [-55.0, -35.0], 40.0    # nT: beyond them no level of Dst (24 years: -51 ... 36 nT in 240 values, -30 ... 33 nT in 480 values)
const REFUSED_SHARE = 0.25                            # share of refused values above which the others cannot be trusted either
const FIT_HOURS, FIT_RMS = 100, 8.0                   # hours, nT: least number of values and least movement for a comparison of the histories
const FIT_LAGS, FIT_GAIN = 36, 0.5                    # hours, share: largest shift that is tried; a fault must reduce the mean square to this share
const FIT_SLOPE, FIT_CLEAR = (0.4, 1.6), 0.4          # slopes of the stations against the values that nature does not reach; between them the share is
                                                      # reduced by this factor
const WRONG_A, WRONG_B = 45.0, 1.0                    # nT, share: a station hour that is farther from the final quick-look value is wrong
const STUCK_FINE, STUCK_COARSE = 30, 120              # minutes: a longer run of equal values is no measurement (data with decimals, data in whole nT)
const WIND_AGE, WIND_SAME = 15, 12                    # minutes: largest age of the wind at the newest station minute; number of equal pressures in a stuck feed
const WIND_MAX, PRESSURE_MAX = 60.0, 15.0             # mV/m, nPa^0.5: larger values are errors

# ---- few stations ------------------------------------------------------------------------------------------------------------------------
const FEW = 4                                         # with at most this many stations there is no majority against a single one
const MAJORITY_LOST = 30                              # minutes without a majority after which the stations count as few (INTERMAGNET arrives later than the USGS)
const MOVED, SURE = 15.0, 0.95                         # minutes after the last majority: the least movement (nT) that is examined, and the probability of a clear judgement
const FAULT = (rate=-10.4, size=1.43, quiet=0.58, storm=0.054, sharp=11.5, jump=126.0, tail=20.0)      # what speaks for a fault, see `evidence`
const FAULT_HOURS = 5                                # hours before the newest final quick-look value in which a fault may have begun that this value does not refute
const FIRST_A, FIRST_B = (9.0, 6.0, 4.0), (0.15, 0.10, 0.05)     # nT, share: errors of quick-look values younger than 60, 91 and 125 minutes
const FIRST_LIMIT = 2.5                               # factor of these errors: a first value farther from the estimate contradicts it
const WIND_DELAY = 15                                 # minutes: from the bow shock to the ring current
const TRUST_WIND, TRUST_STILL, TRUST_HOURS = 9.3, 18.5, 3.0      # relative variance of the expectation with and without wind; hours after which it grows
const TRUST_BELOW = 37.0                              # nT: half of the trust in the expectation is lost when the stations are so much lower
const DEPART_HOURS = 168                              # hours: median from which the newest comparisons of few stations with the quick-look values are measured
const FEW_LAST = (usual=0.59, away=0.134, still=0.067, slope=0.12, depart=0.016, between=0.9)     # range of the last finished hour, see `few_variance`
const FEW_RUN = (usual=0.77, away=0.049, still=0.049, slope=0.466, depart=0.029, between=2.08)    # the same for the running hour
const FEW_RHO = 5.0                                   # relative variance of a usual set of few stations
const SECTOR = (90.0, 190.0)                          # degrees east: with or without a station there the error has another course of the day, see `hour_factor`
const DST4_RANGE = (last=1.15, run=1.02)             # many stations with Dst4: factor of the standard deviation in place of the course of the day, see `hour_factor`
const DOUBT = 30.0                                    # factor: the range takes the less likely explanations for so much more probable
const WEAK = 8.0                                      # relative variance above which a station set is weak: one station, or Tucson with Honolulu or San Juan
const UNSAFE = (last=(12.0, 11.0), run=(13.0, 10.0))  # nT: computed half widths, usual and weak sets, above which an estimate cannot be called safe
const WIDE = 30.5                                     # nT: the half width that is stated for them at least, see `safe_half`
const APART = 30.0                                    # nT: so far apart, two of the sources contradict each other
const ALONE = 6                                       # hours without a final quick-look value after which nothing confirms a single station (two or three are usual)
const TOP = 45.0                                      # nT: Dst has been higher in only 78 hours of 24 years, see `unusual`
const SPREAD_A, SPREAD_B = 60.0, 0.7                  # nT, share of the storm level: larger differences between few stations are unusual
const RISE = 40.0                                     # nT: so fast, within one hour, Dst has risen in only 27 hours of 24 years

# ---- small tools -------------------------------------------------------------------------------------------------------------------------
function nanmedian(v, w=Vector{Float64}(undef,length(v)))
    resize!(w, length(v))
    n = 0
    for x in v
        isfinite(x) && (w[n += 1] = x)
    end
    n == 0 && return NaN
    resize!(w, n); k = n ÷ 2 + 1
    isodd(n) && return partialsort!(w, k)
    a = partialsort!(w, k-1:k); return (a[1] + a[2]) / 2
end

function nanmean(v)
    s, c = 0.0, 0
    for x in v
        isfinite(x) && (s += x; c += 1)
    end
    return c == 0 ? NaN : s / c
end

count_finite(v) = count(isfinite, v)

"linear interpolation, constant outside the knots"
function interp(x, xs, ys)
    x <= xs[1] && return float(ys[1])
    x >= xs[end] && return float(ys[end])
    i = searchsortedlast(xs, x)
    return ys[i] + (ys[i+1] - ys[i]) * (x - xs[i]) / (xs[i+1] - xs[i])
end

"linear interpolation over missing minutes; the first and last finite value are held at the ends, L stands for all when there is none"
function fill_gaps(w, L)
    k = findall(isfinite, w); isempty(k) && return fill(L, length(w))
    values = w[k]
    return [interp(i, k, values) for i in eachindex(w)]
end

"1, cos a, sin a, cos 2a, sin 2a of the UT hour"
harmonics(ut) = (a = 2pi * ut / 24; (1.0, cos(a), sin(a), cos(2a), sin(2a)))

# ---- parameters --------------------------------------------------------------------------------------------------------------------------
"Constants of the estimator as [`load_parameters`](@ref) reads them: the stations with their coordinates, and the fitted numbers and matrices by name."
struct Parameters
    stations::Vector{String}
    core::Vector{String}
    glat::Vector{Float64}
    lon::Vector{Float64}
    scalar::Dict{String,Float64}
    array::Dict{String,Matrix{Float64}}
    cache::Dict{Any,Any}
    guard::ReentrantLock             # the cache may be used by several tasks
end

"""
    load_parameters(path)

Read the parameter file: lines `stations ...`, `core ...`, `scalar NAME VALUE`, `matrix NAME ROWS COLUMNS` followed by the rows, and
`symmetric NAME N` followed by the rows of the upper triangle. Lines beginning with `#` are comments.
All entries must be unique and complete. The loader validates the station geometry, regression
moments, interpolation grids and uncertainty tables, including those for missing feeds.
"""
function load_parameters(path)
    stations, core = String[], String[]
    scalar, array = Dict{String,Float64}(), Dict{String,Matrix{Float64}}()
    problem(message) = throw(ArgumentError("parameter file $path: $message"))
    function count_field(token)
        n = tryparse(Int, token)
        n !== nothing && n > 0 || problem("expected a positive dimension, got $token")
        n
    end
    function number(token, name)
        x = tryparse(Float64, token)
        x !== nothing && isfinite(x) || problem("expected a finite value for $name")
        x
    end
    lines = [strip(l) for l in eachline(path)]
    filter!(l -> !isempty(l) && !startswith(l, '#'), lines)
    i = 1
    while i <= length(lines)
        w = split(lines[i])
        kind = w[1]
        if kind in ("stations", "core")
            list = kind == "stations" ? stations : core
            isempty(list) || problem("duplicate $kind list")
            append!(list, w[2:end])
            !isempty(list) && allunique(list) || problem("empty or repeated station in $kind")
            i += 1
            continue
        end
        kind in ("scalar", "matrix", "symmetric") || problem("unknown entry $kind")
        length(w) == (kind == "matrix" ? 4 : 3) || problem("malformed $kind header")
        name = w[2]
        (haskey(scalar, name) || haskey(array, name)) && problem("duplicate entry $name")
        if kind == "scalar"
            scalar[name] = number(w[3], name)
            i += 1
            continue
        end
        rows = count_field(w[3])
        triangular = kind == "symmetric"
        cols = triangular ? rows : count_field(w[4])
        # Check that the payload exists before allocating the declared matrix.
        rows <= length(lines) - i || problem("truncated matrix $name")
        data = [split(lines[i+a]) for a in 1:rows]
        for a in 1:rows
            length(data[a]) == (triangular ? cols - a + 1 : cols) ||
                problem("matrix $name has the wrong number of values in row $a")
        end
        M = Matrix{Float64}(undef, rows, cols)
        for a in 1:rows, (b, token) in pairs(data[a])
            j = triangular ? a + b - 1 : b
            M[a, j] = number(token, name)
            triangular && (M[j, a] = M[a, j])
        end
        array[name] = M
        i += rows + 1
    end
    !isempty(core) && issubset(core, stations) || problem("core stations missing from the station list")
    check_parameters(scalar, array, length(stations), problem)
    return Parameters(stations, core, vec(array["glat"]), vec(array["lon"]), scalar, array, Dict{Any,Any}(), ReentrantLock())
end

function check_station_moments(A, b, yy, ridge, target, problem)
    issymmetric(A) && yy > 0 && all(>(0), diag(A)) || problem("invalid moments for $target")
    # An impossible cross moment can give a negative fitted variance.
    # Permit roundoff in the text representation, including semidefinite fits.
    n = size(A,1)
    gram = Matrix{Float64}(undef,n+1,n+1)
    gram[1:n,1:n] = A
    gram[n+1,1:n] = b
    gram[1:n,n+1] = b
    gram[n+1,n+1] = yy
    scale = maximum(abs, gram)
    isposdef(Symmetric(gram / scale) + 1e-9I) || problem("inconsistent moments for $target")
    regular = A + ridge * Diagonal(diag(A)) + (ridge * 0.1 * tr(A) / size(A,1)) * I
    all(isfinite, regular) && isposdef(Symmetric(regular)) || problem("singular regression for $target")
    return nothing
end

# The station subsets, Dst4 outages and subhourly branches can be dormant
# when a fit is first loaded. Check their tables before serving any issue.
function check_parameters(scalar, array, n, problem)
    value(k) = haskey(scalar, k) ? scalar[k] : problem("missing scalar $k")
    function table(k, r=nothing, c=nothing)
        haskey(array, k) || problem("missing matrix $k")
        M = array[k]
        r === nothing || size(M) == (r, c) || problem("expected a $r by $c matrix for $k")
        M
    end
    function vector(k, length_needed=nothing)
        M = table(k)
        1 in size(M) || problem("expected a vector for $k")
        length_needed === nothing || length(M) == length_needed || problem("wrong length for $k")
        vec(M)
    end
    function knots(k)
        x = vector(k)
        first(x) > 0 && all(>(0), diff(x)) || problem("$k must be positive and strictly increasing")
        length(x)
    end
    for k in ("tau", "r0", "n_dst", "n_sym", "rho0_dst", "rho0_sym", "q90_sym")
        value(k) > 0 || problem("$k must be positive")
    end
    for k in ("ridge", "unit_dst", "unit_sym")
        value(k) >= 0 || problem("$k must be nonnegative")
    end
    value("sym_level")
    value("sym_beta")
    all(x -> -90 < x < 90, vector("glat", n)) || problem("invalid station latitude")
    vector("lon", n)
    for target in ("dst", "sym")
        A, b = table("A_$target", 5n, 5n), vector("b_$target", 5n)
        yy = value("yy_$target")
        check_station_moments(A, b, yy, value("ridge"), target, problem)
    end
    g, q = knots("innov_gap"), knots("q90_sd")
    for target in ("dst", "sym", "d4")
        table("innov_coef_$target", g, 4)
    end
    for mode in ("st", "d4")
        all(>=(0), vector("innov_rms_$mode", g)) || problem("invalid innovation error for $mode")
        table("run_wind_$mode", 12, 12)
        table("run_nowind_$mode", 12, 6)
        for (kind, rows) in (("last", 2), ("run", 12))
            table("var_$(kind)_$mode", rows, 7)
            all(>(0), table("q90_$(kind)_$mode", rows, q)) || problem("invalid $kind interval for $mode")
        end
    end
    vector("var_sym", 6)
    table("hour_sd", 10, 5)
    return nothing
end

"value from the cache, computed when it is not there yet"
cached(f, par, key) = lock(() -> get!(f, par.cache, key), par.guard)

latitude_factor(par, i) = cosd(par.glat[i])
index_set(S) = [5 * (s - 1) + h for s in S for h in 1:5]

"regression weights [station, harmonic] of the station set S (positions in the station list) for target :dst or :sym"
function weights(par::Parameters, S, target::Symbol=:dst)
    return cached(par, (:weights, Tuple(S), target)) do
        F, b = par.array["A_$target"], par.array["b_$target"]; ridge, unit = par.scalar["ridge"], par.scalar["unit_$target"]
        ix = index_set(S); m = length(ix); A = F[ix, ix]; r = b[ix]
        R = A + ridge * Diagonal(diag(A)) + (ridge * 0.1 * tr(A) / m) * I
        q = unit * tr(F) / size(F, 1); g = [latitude_factor(par, s) for s in S]
        for h in 1:5, a in eachindex(S), c in eachindex(S)
            R[5(a-1)+h, 5(c-1)+h] += q * g[a] * g[c]
        end
        for a in eachindex(S)
            r[5(a-1)+1] += q * g[a]
        end
        permutedims(reshape(R \ r, 5, length(S)))
    end::Matrix{Float64}
end

"residual variance of a station set relative to the core set"
function relative_variance(par::Parameters, S, target::Symbol=:dst)
    return cached(par, (:variance, Tuple(S), target)) do
        ix = index_set(S); w = vec(permutedims(weights(par, S, target)))
        A, b = par.array["A_$target"][ix, ix], par.array["b_$target"][ix]
        (par.scalar["yy_$target"] - 2 * dot(b, w) + dot(w, A, w)) / par.scalar["n_$target"] / par.scalar["rho0_$target"]
    end::Float64
end

"weights of the comparison with the quick-look values, by hours since the newest value that counts"
function innovation_weights(par, gap, key)
    g = log.(vec(par.array["innov_gap"])); c = par.array["innov_coef_$key"]
    return [interp(log(max(gap, 1.0)), g, @view c[:, j]) for j in 1:4]
end

"additional variance when the newest value that counts is older than two hours"
function outage_variance(par, mode, gap)
    g = log.(vec(par.array["innov_gap"])); r = vec(par.array["innov_rms_$mode"])
    return max(interp(log(max(gap, 2)), g, r)^2 - interp(log(2.0), g, r)^2, 0.0) + LEVEL_RATE * clamp(gap - 2, 0, 1440)
end

# ---- input ---------------------------------------------------------------------------------------------------------------------------------
"""
    QuickLookStore()

The quick-look values and the times used for their maturity. If the feed was stuck, remember when each response
really arrived as well. Its maturity can be capped without making it visible before reception.
"""
struct QuickLookStore
    values::Dict{DateTime,Tuple{Float64,DateTime}}
    received::Dict{DateTime,DateTime}
end
QuickLookStore(values) = QuickLookStore(values, Dict{DateTime,DateTime}())
QuickLookStore() = QuickLookStore(Dict{DateTime,Tuple{Float64,DateTime}}())
function received_at(store::QuickLookStore, hour::DateTime)
    # A direct replacement in values may be newer than the stored receipt.
    seen = store.values[hour][2]
    return max(seen, get(store.received, hour, seen))
end

"can this be a Dst value?  Fill numbers such as 999, -999 and 9999 and everything outside $(LOWEST) ... $(HIGHEST) nT are none"
plausible(v) = v isa Real && !(v isa Bool) && isfinite(v) && LOWEST <= v <= HIGHEST && v != -999

"""
    update!(store, received, hours, values)

Take over one response of the quick-look feed. `hours` are the beginnings of the hours (UTC). Impossible values
and hours after reception are left out. When the newest hour of the response is older than $(FEED_LAG) minutes,
its values are treated as received $(FEED_LAG) minutes after the beginning of the newest hour, so a first
value that was never updated is not mistaken for a final one. Conflicting values for one hour at the same
reception time reject the response before the store is changed. A later reception can revise an earlier one.
"""
function update!(store::QuickLookStore, received::DateTime, hours, values)
    page = Dict{DateTime,Float64}()
    newest = nothing
    for i in eachindex(hours, values)
        h, v = hours[i], values[i]
        h isa DateTime && floor(h, Hour) == h <= received && plausible(v) || continue
        newest = newest === nothing ? h : max(newest, h)
        old = get(store.values, h, nothing)
        if old !== nothing
            receipt = received_at(store, h)
            receipt > received && continue
            receipt == received && old[1] != Float64(v) &&
                throw(ArgumentError("conflicting Dst for $h at receipt $received"))
        end
        get!(page, h, Float64(v)) == Float64(v) ||
            throw(ArgumentError("conflicting Dst for $h in one response"))
    end
    isempty(page) && return store
    seen = min(received, newest + Minute(FEED_LAG))
    for (h, v) in page
        old = get(store.values, h, nothing)
        old === nothing || old[2] <= seen || continue
        store.values[h] = (v, seen)
        if seen < received
            store.received[h] = received
        else
            delete!(store.received, h)
        end
    end
    return store
end

# The common case is an ordered series. Filter non-times before ordering a mixed feed.
function time_order(times)
    if eltype(times) <: DateTime
        return issorted(times) ? eachindex(times) : sortperm(times)
    end
    return sort!([i for i in eachindex(times) if times[i] isa DateTime]; by=i -> times[i])
end
reading(x) = x isa Real && !(x isa Bool) && isfinite(x) ? Float64(x) : NaN

"""
    minute_grid(t0, now, times, values)

Keep the latest finite reading in each UTC minute from the minute boundary `t0` through `now`.
Missing minutes are NaN. Ignore later readings and reject conflicting values at an identical time.
"""
function minute_grid(t0::DateTime, now::DateTime, times, values)
    floor(t0, Minute) == t0 <= now || throw(ArgumentError("t0 must be a minute boundary at or before now"))
    eachindex(times, values)
    n = Dates.value(now - t0) ÷ 60000 + 1
    x = fill(NaN, n)
    previous = nothing
    for j in time_order(times)
        t = times[j]
        t0 <= t <= now || continue
        v = reading(values[j])
        isfinite(v) || continue
        i = Dates.value(t - t0) ÷ 60000 + 1
        t == previous && v != x[i] && throw(ArgumentError("conflicting readings at $t"))
        x[i], previous = v, t
    end
    return x
end

# A field sample and a plasma sample may arrive separately with the same measurement time.
function same_sample(old, x, lo, hi, stamp, name)
    v = reading(x)
    lo < v < hi || return old
    isnan(old) || old == v || throw(ArgumentError("conflicting $name at $stamp"))
    return v
end

"""
    wind_arrivals(t0, times, speed, density, bz; distance=1.4e6, asof=nothing)

Convert L1 measurements (km/s, protons per cubic centimetre, nT in GSM) to arrival minutes at the bow shock
(flat front, `distance` in km), V times southward Bz (mV/m) and the square root of dynamic pressure (nPa, 4 % helium).
Supply only rows received by issue. Set `asof` to discard measurement times after issue as well.
A speed can accompany field measurements up to $(WIND_AGE) minutes later. Pressure requires simultaneous speed
and density. Duplicate times contribute once. Conflicting measurements at that time throw an `ArgumentError`.
"""
function wind_arrivals(t0::DateTime, times, speed, density, bz; distance=1.4e6, asof::Union{Nothing,DateTime}=nothing)
    eachindex(times, speed, density, bz)
    d = reading(distance)
    isfinite(d) && d > 0 || throw(ArgumentError("distance must be finite and positive in km"))
    t, vb, sp = Float64[], Float64[], Float64[]
    order = time_order(times)
    v, last_speed = NaN, t0
    k = firstindex(order)
    while k <= lastindex(order)
        stamp = times[order[k]]
        asof !== nothing && stamp > asof && break
        measured, n, b = NaN, NaN, NaN
        while k <= lastindex(order) && times[order[k]] == stamp
            i = order[k]
            measured = same_sample(measured, speed[i], 200, 3000, stamp, "speed")
            n = same_sample(n, density[i], 0, 500, stamp, "density")
            b = same_sample(b, bz[i], -200, 200, stamp, "Bz")
            k += 1
        end
        if isfinite(measured)
            v, last_speed = measured, stamp
        end
        isfinite(v) && stamp <= last_speed + Minute(WIND_AGE) || continue
        push!(t, Dates.value(stamp - t0) / 60000 + d / v / 60)
        push!(vb, v * max(-b, 0.0) * 1e-3)
        push!(sp, sqrt(1.6726e-6 * 1.16 * n) * measured)
    end
    return (t, vb, sp)
end

# Keep the samples intact while judging adjacent minutes. Most readings
# are smooth. With five finite observations the median cannot be outside
# the interval spanned by any three of them.
function discard_spikes!(x::Vector{Float64}, limit)
    n = length(x)
    bad = Int[]
    sorted = Vector{Float64}(undef, 5)
    @inbounds for i in 1:n
        value = x[i]
        isnan(value) && continue
        if 3 <= i <= n - 2 && isfinite(value) &&
           isfinite(x[i-2]) && isfinite(x[i-1]) && isfinite(x[i+1]) && isfinite(x[i+2]) &&
           abs(value - x[i-1]) <= limit && abs(value - x[i+1]) <= limit
            continue
        end
        k = 0
        for j in max(1, i - 2):min(n, i + 2)
            y = x[j]
            isfinite(y) || continue
            p = k
            while p > 0 && sorted[p] > y
                sorted[p+1] = sorted[p]
                p -= 1
            end
            sorted[p+1] = y
            k += 1
        end
        k >= 3 || continue
        middle = k == 4 ? (sorted[2] + sorted[3]) / 2 : sorted[(k+1) ÷ 2]
        abs(value - middle) > limit && push!(bad, i)
    end
    for i in bad
        x[i] = NaN
    end
    return x
end

"""
    clean_station(h)

Station minutes from 00:00 UTC of the first day: values farther than 2000 nT from the median of the last three good daily medians, and single
spikes of more than 60 nT, become NaN.
"""
function clean_station(h; gross=2000.0, spike=60.0)
    x = Vector{Float64}(h); nd = cld(length(x), 1440); day(i) = 1440(i-1)+1:min(1440i, length(x))
    scratch = Vector{Float64}(undef, 1440)
    med = [nanmedian(view(x, day(i)), scratch) for i in 1:nd]
    good = Float64[]
    all_days = nanmedian(med, scratch)
    for i in 1:nd
        r = isempty(good) ? all_days : nanmedian(view(good, max(1, length(good) - 2):length(good)), scratch)
        isfinite(med[i]) && abs(med[i] - r) < gross && push!(good, med[i])
        for k in day(i)
            abs(x[k] - r) > gross && (x[k] = NaN)
        end
    end
    return discard_spikes!(x, spike)
end

"Dst4 minutes: values beyond 700 nT and single spikes of more than 40 nT become NaN"
function clean_dst4(h)
    x = Vector{Float64}(h); x[abs.(x) .> 700] .= NaN
    return discard_spikes!(x, 40)
end

# ---- station quality ---------------------------------------------------------------------------------------------------------------------
"""
Mark values of one moment that nothing supports: farther than L = $(SCREEN_A) nT + $(SCREEN_B)|median| + $(SCREEN_D) * (largest deviation from the
median among the other stations) from the median of all stations and farther than $(SCREEN_C) L from the next station with data to the east and to
the west.  The last term keeps good stations in storms with a strong difference between the day and the night side, or dawn and dusk; on ordinary
days it is small and a wrong baseline stands out.  `v` is the disturbance divided by cos(latitude).
"""
function unsupported(v, lon)
    n = length(v); bad = falses(n); m = nanmedian(v)
    isfinite(m) || return bad
    for i in 1:n
        isfinite(v[i]) || continue
        other = maximum((abs(v[j] - m) for j in 1:n if j != i && isfinite(v[j])); init=0.0); limit = SCREEN_A + SCREEN_B * abs(m) + SCREEN_D * other
        abs(v[i] - m) > limit || continue
        near, east, west = Inf, Inf, Inf; xe, xw = NaN, NaN
        for j in 1:n
            (j == i || !isfinite(v[j])) && continue
            d = mod(lon[j] - lon[i], 360)
            d < east && (east = d; xe = v[j])
            360 - d < west && (west = 360 - d; xw = v[j])
        end
        isfinite(xe) && (near = min(near, abs(v[i] - xe)))
        isfinite(xw) && (near = min(near, abs(v[i] - xw)))
        bad[i] = near > SCREEN_C * limit
    end
    return bad
end

"judgement of the majority, see [`unsupported`](@ref); nobody is rejected where at most $(FEW) stations have data"
judged(v, lon) = count_finite(v) > FEW ? unsupported(v, lon) : falses(length(v))

"""
Baseline steps.  `hh[source, hour]` hourly means (whole days), `ref` quick-look values, `g` latitude factors.  The change of H/g - ref against the
last value at the same UT hour, relative to the median of all sources (from three on), must lie beyond $(STEP_NT) nT in at least $(STEP_COUNT) of
$(STEP_HOURS) hours with little scatter.  When most of the sources step together and the others follow the quick-look values, the median is that of the
others, see [`refuted_majority`](@ref).  Returns for every source the hours (1-based) at which a step begins.
"""
function baseline_steps(hh, ref, g)
    ns, n = size(hh); nd = n ÷ 24; N = 24nd; q = fill(NaN, ns, N)
    for s in 1:ns
        last, age = fill(NaN, 24), zeros(24)
        for d in 0:nd-1, u in 1:24
            z = hh[s, 24d+u] / g[s] - ref[24d+u]; age[u] += 1
            age[u] <= 25 && (q[s, 24d+u] = z - last[u])
            isfinite(z) && (last[u] = z; age[u] = 0)
        end
    end
    for j in 1:N
        c = @view q[:, j]
        abs(ref[j]) < STEP_QUIET || (c .= NaN; continue)
        count_finite(c) >= 3 && (c .-= nanmedian(c[.!refuted_majority(c, ref[j])]))                      # with one or two sources the change itself is tested
    end
    out = [Int[] for _ in 1:ns]
    for s in 1:ns
        next = 1
        for j in 1:N
            (abs(q[s, j]) > 0.6STEP_NT && j >= next && j + STEP_HOURS - 1 <= N) || continue
            w = filter(isfinite, q[s, j:j+STEP_HOURS-1])
            length(w) < STEP_COUNT && continue
            m = nanmedian(w)
            if abs(m) > STEP_NT && nanmedian(abs.(w .- m)) < 0.2abs(m) && abs(q[s, j] - m) < 0.4abs(m)
                push!(out[s], j); next = j + 24
            end
        end
    end
    return out
end

"""
The comparison quick-look - own value (`inn`) without sudden changes: at most the median of the $(INNOV_HOURS) hours before +- f ($(INNOV_A) nT + $(INNOV_B) size),
size = the smaller one of |quick-look| and |own value| + $(INNOV_PLUS) nT.  Quick-look values have had faults of 15 to 35 nT that lasted up to a day; the
median and the limit keep most of such a fault out.  `f`: relative error of the station set, infinite (no limit) for one or two stations.  Hours before
`from` are returned as they are.
"""
function limit_innovation(inn, ref; f=1.0, from=1)
    out = copy(inn); isfinite(f) || return out
    for i in max(from, 1):length(inn)
        (isfinite(inn[i]) && isfinite(ref[i])) || continue
        w = @view inn[max(1, i - INNOV_HOURS):i-1]
        if count_finite(w) >= 6
            m = nanmedian(w); l = f * (INNOV_A + INNOV_B * min(abs(ref[i]), abs(ref[i] - inn[i] + m) + INNOV_PLUS)); out[i] = clamp(inn[i], m - l, m + l)
        end
    end
    return out
end

# ---- state of the estimator at one moment ------------------------------------------------------------------------------------------------
mutable struct State
    par::Parameters
    now::Float64
    set::Vector{Int}                 # stations with data (positions in the parameter list)
    X::Matrix{Float64}               # minutes; last row Dst4
    g::Vector{Float64}
    lon::Vector{Float64}
    lo::Int                          # first hour of the history (0-based)
    n::Int                           # number of hours including the running one
    ref::Vector{Float64}             # quick-look values that count
    known::Vector{Float64}           # the same, own values after the last of them
    newest::Int                      # position of the newest one (0: none)
    young::Vector{Tuple{Int,Float64,Float64}}   # position, value and age (minutes) of the values that may still change
    H::Matrix{Float64}               # hourly means
    O::Matrix{Float64}               # offset curves (hours 1 ... n+1)
    U::Matrix{Float64}               # hourly disturbances
    rejected::Matrix{Int}
    wrong::BitMatrix                 # station hours that lie far from the final quick-look value: they never enter the offsets
    out::BitMatrix                   # those of them that no healthy station can reach: the station is not used until a later value confirms it
    right::BitMatrix                 # station hours that a final quick-look value confirms, see `confirms`
    refused::Vector{Int}             # positions of the quick-look values that the stations contradict
    misfit::BitVector                # stations whose history does not belong to the quick-look values; all of them when these or the clock are at fault
    usable::Vector{Bool}
    rest::BitVector                  # stations that the newest final quick-look value refutes, see `resting`
    rest4::Bool                      # Dst4 has jumped in the last 24 hours and is not used
    late::Vector{Float64}            # probability of a fault since the last minute with a majority, see `late_faults!`
    steps::Dict{String,Vector{Int}}
    notes::Vector{String}            # what was left out, in words
    memo::Dict{UInt,Vector{Float64}}
end

function hourly(X, lo, n)
    H = fill(NaN, size(X, 1), n)
    for j in 1:n, i in axes(X, 1)
        w = @view X[i, 60(lo+j-1)+1:60(lo+j)]; count_finite(w) >= 45 && (H[i, j] = nanmean(w))
    end
    return H
end

"longer runs of one and the same value are no measurement: only the first value is kept"
function drop_stuck!(x, limit=any(v -> isfinite(v) && v != round(v), x) ? STUCK_FINE : STUCK_COARSE)
    from, number, value = 0, 0, NaN
    for i in eachindex(x)
        v = x[i]; isfinite(v) || continue
        if v != value
            from, number, value = i, 1, v
        elseif (number += 1) >= limit
            x[(number == limit ? from + 1 : i):i] .= NaN
        end
    end
    return x
end

function State(par::Parameters, now::Real, names, series, dst4, qhour, qvalue, qage; use=nothing, refusal_evidence=nothing)
    isfinite(now) && now >= 0 || throw(ArgumentError("the issue time must be finite and on or after t0"))
    hr = floor(Int, now / 60); lo = 24 * max(0, hr ÷ 24 - HISTORY_DAYS); n = hr + 1 - lo; notes = String[]
    seen = floor(Int, now) + 1
    pos = [s isa AbstractString ? findfirst(==(s), par.stations) : nothing for s in names]
    keep = Int[]
    for i in eachindex(names, series)
        pos[i] !== nothing && (use === nothing || names[i] in use) || continue
        x = series[i]
        any(isfinite, @view x[60lo+1:min(seen,end)]) || continue
        if any(j -> pos[j] == pos[i], keep)
            push!(notes, "a duplicate record of $(names[i]) was left out")
        else
            push!(keep, i)
        end
    end
    sort!(keep; by=i -> pos[i])
    # The clock may run for years. Retain only the same history as the hourly comparisons.
    X = fill(NaN, length(keep) + 1, 60n)
    for (r, x) in enumerate((series[keep]..., dst4 === nothing ? Float64[] : dst4))
        k = min(seen, length(x))
        k > 60lo && (X[r, 1:k-60lo] = @view x[60lo+1:k])
        drop_stuck!(@view X[r, :])
    end
    any(x -> any(isfinite, @view x[seen+1:end]), series) && push!(notes, "station minutes later than the time of issue were left out")
    set = Int[pos[i] for i in keep]; ns = length(set); g = [[latitude_factor(par, s) for s in set]; 1.0]
    # Use one visible revision per UTC hour. An earlier provisional estimate
    # cannot also count as a second observation after a mature revision arrives.
    ref = fill(NaN, n); young = Tuple{Int,Float64,Float64}[]
    ages = zeros(n)
    for i in eachindex(qhour, qvalue, qage)
        h, v, a = qhour[i], qvalue[i], qage[i]
        # Compare at the precision of the issue clock. Future values cannot affect the refusal rate.
        h isa Real && !(h isa Bool) && lo <= h <= hr && isinteger(h) || continue
        hour = Int(h)
        a isa Real && !(a isa Bool) && 0 < a <= now - 60hour + eps(Float64(now)) || continue
        v isa Real && !(v isa Bool) && isfinite(v) || continue
        k = hour - lo + 1
        if !plausible(v)
            iszero(ages[k]) && (ages[k] = -1.0)
        elseif Float64(a) > ages[k]
            ages[k], ref[k] = Float64(a), Float64(v)
        elseif Float64(a) == ages[k] && ref[k] != Float64(v)
            # A later valid revision can still supersede this tie in either input order.
            ref[k] = Inf
        end
    end
    numbers, invalid = 0, 0
    for k in eachindex(ages)
        a = ages[k]
        iszero(a) && continue
        numbers += 1
        a < 0 && (invalid += 1; continue)
        isfinite(ref[k]) || throw(ArgumentError("conflicting Dst at the latest receipt for hour $(lo + k - 1)"))
        if a < MATURE_MIN
            push!(young, (k, ref[k], a))
            ref[k] = NaN
        end
    end
    if invalid > REFUSED_SHARE * numbers
        fill!(ref, NaN); empty!(young); push!(notes, "all quick-look values refused: too many of them are impossible")
    end
    received = count_finite(ref); drop_stuck!(ref, VALUE_SAME); repeated = received - count_finite(ref)
    repeated > 0 && push!(notes, "$repeated quick-look values left out: one and the same for $VALUE_SAME hours or longer")
    newest = something(findlast(isfinite, ref), 0)
    st = State(par, now, set, X, g, par.lon[set], lo, n, ref, copy(ref), newest, sort!(young), hourly(X, 0, n), fill(NaN, ns + 1, n + 1),
        fill(NaN, ns + 1, n), zeros(Int, ns + 1, n), falses(ns, n), falses(ns, n), falses(ns, n), Int[], falses(ns), falses(ns), falses(ns), false, zeros(ns), Dict{String,Vector{Int}}(), notes,
        Dict{UInt,Vector{Float64}}())
    newest == 0 && return st
    refuse_values!(st, refusal_evidence); st.newest == 0 && return st
    forget_before_steps!(st); find_wrong_hours!(st); offset_curves!(st); reject_minutes!(st)
    for i in 1:ns
        day, late = max(1, n - 24):n-1, max(1, n - REST_HOURS):n-1
        fits = !st.rest[i] && count_finite(@view st.U[i, day]) >= 12 && sum(@view st.rejected[i, late]) < REST_MINUTES
        st.usable[i] = fits && !st.misfit[i]
        if !fits && any(isfinite, @view X[i, max(1, end - 119):end])
            short = count_finite(@view st.H[i, day]) < 12
            why = short ? "less than twelve hours of data in the last day" : "other stations or quick-look values have just refuted it"
            push!(notes, "$(source_name(st, i)) is not used: $why")
        end
    end
    return st
end

source_name(st, i) = i <= length(st.set) ? st.par.stations[st.set[i]] : "DST4"

# ---- quick-look values and stations against each other -----------------------------------------------------------------------------------
"station hours (H / g) - quick-look value, minus the median of this difference at the same UT hour of all days"
function deviations(st)
    ns = length(st.set); d = fill(NaN, ns, st.n)
    for s in 1:ns, u in 1:24
        J = u:24:st.newest; y = st.H[s, J] ./ st.g[s] .- st.ref[J]
        d[s, J] = y .- (count_finite(y) >= 5 ? nanmedian(y) : NaN)
    end
    return d
end

"""
Do the stations contradict the quick-look value q?  `d`: their distances from it, `before`: the last accepted value.  They do when all of them lie
farther than $(REFUSE_A) nT + $(REFUSE_B)|q| on the same side and q also differs that much from `before`: a storm that only this value shows does not
exist.  Two stations beyond $(AGREE[1][1]) nT + $(AGREE[1][2])|q| on the same side, three beyond $(AGREE[2][1]) nT + $(AGREE[2][2])|q|, or four and
more than half of all beyond $(AGREE[3][1]) nT + $(AGREE[3][2])|q| need no such second reason: in 24 years of hourly values this has happened to
fewer than one in 100,000 pairs or triples and to no larger group.  A value that $(CONFIRM) stations confirm is right, whatever the others say, see [`confirmed`](@ref).
"""
function contradicted(d, q, before)
    v = filter(isfinite, d); n = length(v); (n == 0 || confirmed(v, q)) && return false
    beyond(limit) = max(count(>(limit), v), count(<(-limit), v)); limit = REFUSE_A + REFUSE_B * abs(q)
    beyond(limit) == n && abs(q - before) > limit && return true
    a, b = AGREE[clamp(n - 1, 1, 3)]
    return n > 1 && beyond(a + b * abs(q)) >= clamp(n ÷ 2 + 1, min(n, 4), n)
end

"do a quick-look value q and a station at the distance x from it confirm each other?  They do within half of $(AGREE[3][1]) nT + $(AGREE[3][2])|q|"
confirms(x, q) = abs(x) <= (AGREE[3][1] + AGREE[3][2] * abs(q)) / 2

"""
Do at least $(CONFIRM) stations confirm the quick-look value q?  `d`: their distances from it, see [`confirms`](@ref).  A wrong value would not be confirmed by
independent stations.  One station is not enough: it can be at fault itself.
"""
confirmed(d, q) = count(x -> confirms(x, q), d) >= CONFIRM

"""
The stations of a majority that a confirmed quick-look value q refutes, or nobody.  `d`: the distances of all stations from q.  The majority lies beyond
$(AGREE[3][1]) nT + $(AGREE[3][2])|q| on the same side, also after the scatter of the others has been allowed for, see [`beyond_scatter`](@ref).  Stations that share a data service can
go wrong together.  With two confirming stations there are at least five.
"""
function refuted_majority(d, q)
    limit = AGREE[3][1] + AGREE[3][2] * abs(q); n = count_finite(d); far = count(>(limit), d) > count(<(-limit), d) ? d .> limit : d .< -limit
    2count(far) > n && confirmed(d, q) || return falses(length(d))
    far = beyond_scatter(d, far, limit); return 2count(far) > n ? far : falses(length(d))
end

"""
Those of the stations `far` that lie farther from a quick-look value than any healthy one: beyond `limit` + $(SCATTER) times the largest distance among the others.
In the first hours of a storm the ring current is much stronger on one side of the Earth.  All stations then scatter around Dst, and a single one can lie far away without a
fault.  A fault stands out while the others agree.
"""
function beyond_scatter(d, far, limit)
    while any(far)
        others = maximum((abs(d[s]) for s in eachindex(d) if !far[s] && isfinite(d[s])); init=0.0); left = far .& (abs.(d) .> limit + SCATTER * others)
        left == far && break
        far = left
    end
    return far
end

"""
Refuse quick-look values that cannot be right, see [`contradicted`](@ref).  Several wrong values in succession are refused one by one.  All values are
refused when the $(round(Int, 100LEVEL_SHARE)) % quantile of those that remain lies above $(LEVEL_HIGH) nT or below $(LEVEL_LOW[2]) nT ($(LEVEL_LOW[1]) nT when half of
them are missing), where the quiet level of the index has never been: the stations are measured by the index itself and cannot show that all of its
values are wrong by the same amount.
"""
function refuse_values!(st, evidence=nothing)
    d = deviations(st); x = d .+ st.ref'; shown = copy(st.ref); before = NaN
    for i in 1:st.newest
        q = st.ref[i]; isfinite(q) || continue
        if contradicted(@view(d[:, i]), q, before)
            isnothing(evidence) || push!(evidence, (i, q, d[:, i]))
            push!(st.refused, i); st.ref[i] = st.known[i] = NaN
        else
            before = q; x[refuted_majority(@view(d[:, i]), q), i] .= NaN       # these hours say nothing about the clock or the unit
        end
    end
    isempty(st.refused) || push!(st.notes, "$(length(st.refused)) quick-look values refused: the stations contradict them")
    known = sort!(filter(isfinite, st.ref)); n = length(known)
    if n >= LEVEL_HOURS[1] && !(interp(n, LEVEL_HOURS, LEVEL_LOW) <= known[ceil(Int, LEVEL_SHARE * n)] <= LEVEL_HIGH)
        fill!(st.ref, NaN); fill!(st.known, NaN); push!(st.notes, "all quick-look values refused: their level is impossible")
    end
    st.newest = something(findlast(isfinite, st.ref), 0)
    st.newest == 0 || compare_histories!(st, x, shown)
end

"""
Do the stations and the quick-look values belong together?  `x`: disturbances of the stations, `shown`: all quick-look values, the refused ones
included.  Their histories must follow each other better than after a shift by up to $(FIT_LAGS) hours, a change of sign or another scale.  This shows
arrays that are shifted against the clock, wrong labels of the hours, exchanged signs and wrong units, as soon as the values or the station have moved
by more than $(FIT_RMS) nT (root mean square) in the last weeks.  Stations that all have the same fault refuse just the values that would show it; the
refused values are therefore looked at in a second comparison, which needs a clearer result.  When most of the stations fail, or more than a quarter
of the values had to be refused, the quick-look values or the clock are at fault and no station can be used.
"""
function compare_histories!(st, x, shown)
    fails(y) = misfit(y, st.ref) || !isempty(st.refused) && misfit(y, shown; gain=FIT_GAIN / 2, weak=false)
    for s in eachindex(st.misfit)
        st.misfit[s] = fails(@view x[s, :])
    end
    rest = findall(!, st.misfit); names = [source_name(st, s) for s in findall(st.misfit)]
    if length(st.refused) > REFUSED_SHARE * count_finite(shown) || 2length(names) > length(st.misfit) || fails([nanmedian(@view x[rest, i]) for i in 1:st.n])
        fill!(st.misfit, true); names = ["all stations"]
    end
    isempty(names) || push!(st.notes, "the history does not fit the quick-look values (shifted in time, wrong sign or unit): " * join(names, ", "))
end

"""
Do the disturbances x and the quick-look values q of the same hours fit together much better after a shift, with the other sign or another scale, so
that the mean square of their difference falls below the share `gain`?  Scales between $(FIT_SLOPE[1]) and $(FIT_SLOPE[2]) need a clearer result, because the slope
of the stations has gone down to 0.5 in some months.  `weak`: a station that shows less than $(FIT_SLOPE[1]) of the storms of q is such a case.
"""
function misfit(x, q; gain=FIT_GAIN, weak=true)
    n = length(x); a, b = ifelse.(isfinite.(x), x, 0.0), ifelse.(isfinite.(q), q, 0.0); wa, wb = Float64.(isfinite.(x)), Float64.(isfinite.(q))
    function better(L, f, share)                             # x (L hours later) - f q against x - q over the same hours, each without its mean
        c, y1, y2, z1, z2 = 0.0, 0.0, 0.0, 0.0, 0.0
        @inbounds @simd for j in max(1, 1 - L):min(n, n - L)
            w = wa[j] * wa[j+L] * wb[j]; y = w * (a[j+L] - f * b[j]); z = w * (a[j] - b[j])
            c += w; y1 += y; y2 += y * y; z1 += z; z2 += z * z
        end
        return c >= FIT_HOURS && y2 / c - (y1 / c)^2 < share * (z2 / c - (z1 / c)^2)
    end
    moved(z) = (w = filter(isfinite, z); sum(abs2, w .- nanmean(w)) > FIT_RMS^2 * length(w)); both = findall(isfinite.(x) .& isfinite.(q))
    (isempty(both) || !moved(q) && !moved(x)) && return false
    dx, dq = x[both] .- nanmean(x[both]), q[both] .- nanmean(q[both]); k = dot(dx, dq) / (dot(dq, dq) + 1e-9)          # slope of x against q
    share = k > FIT_SLOPE[2] || weak && k < FIT_SLOPE[1] ? gain : k > FIT_SLOPE[1] ? FIT_CLEAR * gain : 0.0
    return better(0, k, share) || better(0, -1.0, gain) || any(L -> L != 0 && better(L, 1.0, gain), -FIT_LAGS:FIT_LAGS)
end

"""
Station hours that lie farther from their final quick-look value than $(WRONG_A) nT + $(WRONG_B)|value| (that far, single stations differ from
Dst in fewer than one of 10,000 hours).  They never enter the offsets.  With at most $(FEW) stations their minutes are not used either.  With more stations this holds only beyond the
scatter of the others, see [`beyond_scatter`](@ref), and the majority judges the rest.
When a majority itself is far from the value, it stays a contradiction for [`conflict`](@ref), unless the other stations confirm the value: then it is
wrong, see [`refuted_majority`](@ref).  The stations that the value confirms are marked as well.
"""
function find_wrong_hours!(st)
    d = deviations(st)
    for i in 1:st.newest
        isfinite(st.ref[i]) || continue
        far = abs.(@view d[:, i]) .> WRONG_A + WRONG_B * abs(st.ref[i]); n = count_finite(@view d[:, i]); majority = refuted_majority(@view(d[:, i]), st.ref[i])
        any(majority) ? (far .|= majority) : n > FEW && 2count(far) > n && continue
        st.right[:, i] = confirms.(@view(d[:, i]), st.ref[i])
        st.wrong[:, i] = far; st.out[:, i] = n > FEW ? beyond_scatter(@view(d[:, i]), far, WRONG_A + WRONG_B * abs(st.ref[i])) .| majority : far
    end
end

"stations that the quick-look value of hour i, or the newest one before it, refutes while it leaves others: they are not used, and nobody is judged by them"
function out_of_use(st, i)
    k = something(findlast(isfinite, @view st.ref[1:min(i, st.newest)]), 0); k == 0 && return falses(size(st.out, 1))
    far = st.out[:, k]; return any(s -> !far[s] && !st.misfit[s] && isfinite(st.H[s, k]), eachindex(far)) ? far : falses(length(far))
end

"baseline steps found: the hours before the last one of a source are left out"
function forget_before_steps!(st)
    N = 24 * cld(st.n, 24); P = fill(NaN, size(st.H, 1), N); r = fill(NaN, N)
    P[:, 1:st.n-1] = @view st.H[:, 1:st.n-1]; r[1:st.n-1] = @view st.ref[1:st.n-1]
    for (i, ev) in enumerate(baseline_steps(P, r, st.g))
        isempty(ev) && continue
        st.H[i, 1:min(ev[end] - 1, st.n)] .= NaN; st.steps[source_name(st, i)] = ev
    end
end

# ---- offsets, station estimate -----------------------------------------------------------------------------------------------------------
"""
Did the comparison of Dst4 with the quick-look value leave the median of the 24 hours before by more than $(JUMP_A) nT + $(JUMP_B)|value| in one of the
last 24 hours with |value| < $(JUMP_REF) nT, and that with the stations (`dif`) by more than half of it?  When only the first one jumped, the quick-look
value is at fault.  Dst4 has level steps of 14 to 52 nT, a few per year, that last from hours to more than a week.
"""
function jumped(inn, ref, newest, dif)
    before(x, i) = (w = @view x[max(1, i - 24):i-1]; count_finite(w) >= 6 ? nanmedian(w) : NaN)
    for i in max(1, newest - 23):newest
        (isfinite(inn[i]) && isfinite(ref[i]) && abs(ref[i]) < JUMP_REF) || continue
        limit = JUMP_A + JUMP_B * abs(ref[i]); m = before(inn, i)
        (isfinite(m) && abs(inn[i] - m) > limit) || continue
        q = dif[i] - before(dif, i)
        (!isfinite(q) || abs(q) > limit / 2) && return true
    end
    return false
end

"station value - Dst4 of the last 48 hours with a quick-look value, neither of them compared with it"
function against_dst4(st)
    r = length(st.set) + 1; q = fill(NaN, st.n)
    for i in max(1, st.newest - 47):st.newest
        S = [s for s in 1:r-1 if isfinite(st.U[s, i])]
        isempty(S) || (q[i] = combine(weights(st.par, st.set[S]), @view(st.U[S, i]), ut_hour(st, i)) - st.U[r, i])
    end
    return q
end

"factor of the limit of sudden changes for the stations S (positions in st.set); `few`: for one or two stations"
limit_factor(st, S; few=Inf) = length(S) < INNOV_FEW ? few : min(sqrt(max(relative_variance(st.par, st.set[S]), 1.0)), INNOV_CAP)

"largest accepted difference between Dst4 and the station estimate x of the station set S"
dst4_limit(st, S, x) = (DST4_A + DST4_B * abs(x)) * sqrt(relative_variance(st.par, st.set[S]))

"""
Stations that rest after the newest final quick-look value until a later value confirms them: it refutes them and confirms another one.  `v`: disturbances
of that hour.  Several stations with the same fault support each other, so that the majority alone would not find them.  When the value refutes all stations,
it is a contradiction, see [`conflict`](@ref).
"""
function resting(st, v)
    there = isfinite.(v) .& .!st.misfit; far = st.out[:, st.newest]
    return any(there .& .!far) ? far : falses(length(far))
end

"offset curves, hourly disturbances and own values; an offset needs days with data whose weights exp(-age/5 days) add up to more than one"
function offset_curves!(st)
    n, ns = st.n, length(st.set); decay = exp(-1 / st.par.scalar["tau"]); r0 = st.par.scalar["r0"]
    first_ = st.newest - max(48 + INNOV_HOURS, ns <= FEW ? 3 + DEPART_HOURS : 0)
    for i in max(25, min(n - 30, first_)):n+1                    # the comparisons of the last 48 hours are limited, each by the hours before it
        i == st.newest + 1 && (st.rest4 = jumped(st.ref .- @view(st.U[ns+1, :]), st.ref, st.newest, against_dst4(st)))
        for s in 1:ns+1
            a, w, days, f = 0.0, 0.0, 0.0, 1.0                       # `days` is not reduced in disturbed times, `w` is
            for j in i-24:-24:1
                f *= decay
                x = st.H[s, j] - st.g[s] * st.known[j]
                isfinite(x) && !(s <= ns && st.wrong[s, j]) || continue
                c = f / (1 + (st.known[j] / r0)^2); a += c * x; w += c; days += f
            end
            days > 1 && (st.O[s, i] = a / w)
        end
        i == n + 1 && break
        for s in 1:ns+1
            st.U[s, i] = st.H[s, i] - st.O[s, i]
        end
        v = st.U[1:ns, i] ./ @view(st.g[1:ns])
        i == st.newest && (st.rest = resting(st, v))
        if count_finite(v) > FEW
            out = out_of_use(st, i); bad = out .| judged(ifelse.(out, NaN, v), st.lon)
        else
            bad = i > st.newest ? st.rest : st.wrong[:, i]
        end
        st.U[findall(bad), i] .= NaN
        st.newest < i < n || continue                                 # quick-look value missing: the own value stands in for the offsets
        st.known[i] = own_hour(st, i)
        st.wrong[:, i] = abs.(v .- st.known[i]) .> WRONG_A + WRONG_B * abs(st.known[i])        # after the newest value this counts for the offsets only
    end
end

"offset of source s at minute t: linear between the hour centres"
function offset_at(st, s, t)
    # Subtract the discarded whole days in integer minutes. Dividing first
    # lets the timestamp of an unused prefix perturb the interpolation.
    p = (t - 60st.lo + 0.5) / 60 - 0.5; i = clamp(floor(Int, p), 0, st.n - 1); f = clamp(p - i, 0, 1)
    a, b = st.O[s, i+1], st.O[s, i+2]; isfinite(a) || (a = b); isfinite(b) || (b = a)
    return a * (1 - f) + b * f
end

"""
Hourly means of the last 30 hours without the rejected minutes.  A station whose minutes were rejected rests for some hours, but not for an hour that a
quick-look value refuted when a later value has confirmed the station: at the sudden beginning of a storm a healthy station can differ that much.
"""
function reject_minutes!(st)
    ns = length(st.set); u, v = zeros(ns, 60), zeros(ns)
    for i in max(25, st.n - 29):st.n
        lost, out = zeros(Int, ns), out_of_use(st, i); gone = copy(out); confirmed_since = [any(@view st.right[s, i+1:st.newest]) for s in 1:ns]
        for k in 1:60
            t = 60(st.lo + i - 1) + k - 1
            for s in 1:ns
                u[s, k] = st.X[s, t-60st.lo+1] - offset_at(st, s, t); v[s] = u[s, k] / st.g[s]
            end
            many = count_finite(v) > FEW
            for s in findall(out)
                many && isfinite(v[s]) && !confirmed_since[s] && (lost[s] += 1)
                u[s, k] = v[s] = NaN
            end
            bad = judged(v, st.lon); few = count_finite(v) <= FEW && i <= st.newest
            for s in 1:ns
                bad[s] && (lost[s] += 1)
                (bad[s] || few && st.wrong[s, i]) && (u[s, k] = NaN; gone[s] = true)
            end
        end
        for s in 1:ns
            st.rejected[s, i] = lost[s]
            gone[s] && (st.U[s, i] = count_finite(@view u[s, :]) >= 45 ? nanmean(@view u[s, :]) : NaN)
        end
    end
end

"station regression at UT hour ut; u = disturbances of the stations S (positions in st.set)"
function combine(W, u, ut)
    c = harmonics(ut); y = 0.0
    for s in eachindex(u)
        y += u[s] * (W[s, 1] * c[1] + W[s, 2] * c[2] + W[s, 3] * c[3] + W[s, 4] * c[4] + W[s, 5] * c[5])
    end
    return y
end

ut_hour(st, i) = mod(i - 1, 24) + 0.5

"weighted comparison with the newest quick-look values that count (those up to hour `hm`); `none` when there is no comparison in the last seven hours"
function correction(st, inn, gap, key; hm=st.newest, none=0.0)
    c = innovation_weights(st.par, gap, key)
    pick(i) = (for j in i:-1:max(1, i - 6)
        isfinite(inn[j]) && return inn[j]
    end; NaN)
    a = pick(hm); isfinite(a) || return none
    b, d = pick(hm - 1), pick(hm - 2); isfinite(b) || (b = a); isfinite(d) || (d = a)
    w = @view inn[max(1, hm - 23):hm]; m = count_finite(w) >= 6 ? nanmean(w) : a
    return c[1] * a + c[2] * b + c[3] * d + c[4] * m
end

"quick-look - own value of the stations S for the hours 1 ... i1, without a limit"
own_distance(st, S, i1) = (W = weights(st.par, st.set[S]); [st.ref[i] - combine(W, @view(st.U[S, i]), ut_hour(st, i)) for i in 1:i1])
innovation(st, S, i1) = limit_innovation(own_distance(st, S, i1), st.ref[1:i1]; f=limit_factor(st, S), from=st.newest - 47)

"""
Largest part of the comparison of the newest three hours that lies beyond the limit of a sudden change, at most $(CONFLICT_MAX) nT; as much when one of the
newest three values has been refused.
"""
function conflict(st)
    S = stations_in_use(st); isempty(S) && return 0.0
    !isempty(st.refused) && st.refused[end] > st.newest - 3 && return CONFLICT_MAX
    raw = own_distance(st, S, st.newest); d = abs.(raw .- limit_innovation(raw, st.ref[1:st.newest]; f=limit_factor(st, S; few=INNOV_CAP), from=st.newest - 2))
    return min(maximum((x for x in d[max(1, end - 2):end] if isfinite(x)); init=0.0), CONFLICT_MAX)
end

"""
Largest distance (nT) of the newest three comparisons of the stations S with the quick-look values from the median of the $(DEPART_HOURS) hours before.  One
or two stations follow every quick-look value, and a wrong one shows only here.
"""
function departure(st, S)
    isempty(S) && return 0.0
    d = own_distance(st, S, st.newest); from = max(1, st.newest - 2); m = nanmedian(@view d[max(1, from - DEPART_HOURS):from-1])
    return maximum((abs(x - m) for x in @view(d[from:end]) if isfinite(x - m)); init=0.0)
end

"own value of a past hour without quick-look value"
function own_hour(st, i)
    ns = length(st.set); S = [s for s in 1:ns if isfinite(st.U[s, i])]; v = NaN
    isempty(S) || (v = combine(weights(st.par, st.set[S]), st.U[S, i], ut_hour(st, i)) + correction(st, innovation(st, S, i), i - st.newest, "dst"))
    u4 = st.U[ns+1, i]
    if isfinite(u4) && !st.rest4 && i - st.newest <= DST4_GAP
        x = u4 + correction(st, limit_innovation(st.ref[1:i] .- st.U[ns+1, 1:i], st.ref[1:i]; from=st.newest - 47), i - st.newest, "d4")
        (!isfinite(v) || abs(x - v) < dst4_limit(st, S, v)) && return x
    end
    return v
end

"""
Disturbances (station - offset) from minute a - $(LOOK) to b-1, missing where a station is not used.  Returns the first minute, the disturbances, the last
minute with a majority and whom it rejected.
"""
function disturbances(st, a, b)
    ns = length(st.set); t0 = max(60st.lo + 1440, a - LOOK); u = fill(NaN, ns, b - t0); v = zeros(ns); last, rejected = t0 - 1, falses(ns); hour, use = 0, falses(ns)
    for k in 1:b-t0
        t = t0 + k - 1; i = t ÷ 60 - st.lo + 1; i == hour || ((hour, use) = (i, st.usable .& .!out_of_use(st, i)))
        for s in 1:ns
            u[s, k] = use[s] ? st.X[s, t-60st.lo+1] - offset_at(st, s, t) : NaN; v[s] = u[s, k] / st.g[s]
        end
        bad = judged(v, st.lon); few = count_finite(v) <= FEW; few || ((last, rejected) = (t, bad))
        for s in 1:ns
            (bad[s] || few && i <= st.newest && st.wrong[s, i]) && (u[s, k] = NaN)
        end
    end
    # The late stations can end before the others. As long as `picture` still counts on their majority, those whom it rejected stay out.
    final = findlast(k -> any(isfinite, @view u[:, k]), 1:b-t0)
    final !== nothing && 0 < t0 + final - last <= MAJORITY_LOST && (u[rejected, last-t0+2:end] .= NaN)
    return t0, u, last, rejected
end

"""
Station estimate at the minutes from t0 on, from the disturbances u.  A minute with a reduced station set is tied to the last minutes with a larger one; the known
difference decays with $(TAU_HAND) minutes.  Returns the estimate and the station set of every minute.
"""
function station_estimate(st, t0, u, target)
    ns, nt = size(u)
    code = [reduce(|, (isfinite(u[s, k]) ? UInt(1) << (s - 1) : UInt(0) for s in 1:ns); init=UInt(0)) for k in 1:nt]
    function value(q, ks)
        S = [s for s in 1:ns if (q >> (s - 1)) & 1 == 1]
        inn = get!(() -> innovation(st, S, st.n), st.memo, q); W = weights(st.par, st.set[S], target); cor = Dict{Int,Float64}()
        return map(ks) do k
            t = t0 + k - 1; h = t ÷ 60
            combine(W, @view(u[S, k]), mod((t - 60st.lo + 0.5) / 60, 24)) + get!(() -> correction(st, inn, h - st.lo + 1 - st.newest, String(target)), cor, h)
        end
    end
    out = fill(NaN, nt); k0 = 1; sets = [Int[] for _ in 1:nt]
    while k0 <= nt
        q = code[k0]; k1 = k0
        while k1 < nt && code[k1+1] == q
            k1 += 1
        end
        if q != 0
            y = value(q, k0:k1); m = findlast(c -> c & q == q && c != q, @view code[1:k0-1])
            if m !== nothing
                z = [k for k in max(1, m - 4):m if code[k] == code[m]]
                d = sum(out[z] .- value(q, z)) / length(z); tz = sum(z) / length(z)
                y = [y[i] + exp(-(k - tz) / TAU_HAND) * d for (i, k) in enumerate(k0:k1)]
            end
            out[k0:k1] = y; S = [s for s in 1:ns if (q >> (s - 1)) & 1 == 1]
            for k in k0:k1
                sets[k] = S
            end
        end
        k0 = k1 + 1
    end
    return out, sets
end

# ---- the wind and what it lets expect ----------------------------------------------------------------------------------------------------
"""
The wind without impossible values, or nothing when it is of no use at the minute `e`, the first one without a station value: the feed has been silent
for so long that the wind of the last $(WIND_AGE) minutes is not known, it repeats the same pressure, or a quarter of its newest values is impossible.
"""
function checked_wind(wind, now, e)
    wind === nothing && return nothing
    t, vb, sp = wind; near = [i for i in eachindex(t, vb, sp) if isfinite(t[i]) && e - 180 <= t[i] <= now + 180]
    good(i) = (vb[i] <= WIND_MAX || isnan(vb[i])) && (sp[i] <= PRESSURE_MAX || isnan(sp[i])) && !(vb[i] < 0) && !(sp[i] <= 0)
    use = filter(good, near); 4length(use) >= 3length(near) || return nothing
    # A later arrival beyond the forecast window cannot make an old sample fresh.
    known(x) = any(i -> abs(t[i] - e) <= WIND_AGE && isfinite(x[i]), use)
    known(vb) && known(sp) || return nothing
    p = [sp[i] for i in sort(use; by=i -> t[i]) if isfinite(sp[i])]
    length(p) >= WIND_SAME && allequal(@view p[end-WIND_SAME+1:end]) && return nothing
    ok = [i for i in eachindex(t) if isfinite(t[i]) && t[i] <= now + 180 && good(i)]
    return t[ok], vb[ok], sp[ok]
end

"driver on the minutes a ... b-1: means by minute, gaps held for 60 minutes, the last value held to the end"
function wind_series(wind, a, b)
    t, vb, sp = wind
    return map((vb, sp)) do x
        s, c = zeros(b - a), zeros(Int, b - a); final = 0
        for i in eachindex(t)
            (isfinite(x[i]) && isfinite(t[i]) && a <= t[i] < b) || continue
            j = floor(Int, t[i] - a) + 1; s[j] += x[i]; c[j] += 1; final = max(final, j)
        end
        y = fill(NaN, b - a); last, age = NaN, 0
        for j in 1:b-a
            if c[j] > 0
                y[j] = last = s[j] / c[j]; age = 0
            else
                age += 1; (age <= 60 || j > final) && (y[j] = last)
            end
        end
        y
    end
end

"""
Dst at the minutes from t0 to b-1 as the newest final quick-look value and the wind that has arrived since then let expect it: the equation of O'Brien
and McPherron (J. Geophys. Res. 105, 7707, 2000), minute by minute from the centre of that hour on, the driver $(WIND_DELAY) minutes after its arrival at
the bow shock.  Without wind the value only decays.  Before that hour the quick-look values stand themselves.
"""
function expected(st, wind, t0, b)
    centre(i) = 60(st.lo + i - 1) + 30; m = centre(st.newest); K = [i for i in max(1, st.newest - 12):st.newest if isfinite(st.ref[i])]
    knots, values = Float64.(centre.(K)), st.ref[K]; out = [t <= m ? interp(t, knots, values) : NaN for t in t0:b-1]
    # At t=m+1 the ring current responds to the driver at m+1−WIND_DELAY, not to the driver at m.
    start = m - WIND_DELAY
    vb, sp = wind === nothing ? (fill(NaN, b - start), fill(NaN, b - start)) : wind_series(wind, start, b)
    i = findfirst(isfinite, @view sp[WIND_DELAY+1:end]); p = i === nothing ? 1.5 : sp[WIND_DELAY+i]; x = st.ref[st.newest] - 7.26p + 11      # Dst without the current of the magnetopause
    for t in m+1:b-1
        k = t - start + 1; w = vb[k - WIND_DELAY]; isfinite(w) || (w = 0.0); isfinite(sp[k]) && (p = sp[k])
        x += ((w > 0.49 ? -4.4(w - 0.49) : 0.0) - x / (2.40exp(9.74 / (4.69 + w)))) / 60
        t >= t0 && (out[t-t0+1] = x + 7.26p - 11)
    end
    return out
end

# ---- few stations: is one of them at fault, or is it the only one that sees a storm? ------------------------------------------------------
"""
One explanation of what up to $(FEW) stations show: station `s` (position in st.set) has been wrong since minute `from`, or all of them are right (s = 0).
`odds`: its probability relative to "all are right"; `x`: the index that follows from it; `sets`: the stations behind each minute.
"""
struct Case
    s::Int
    from::Int
    odds::Float64
    x::Vector{Float64}
    sets::Vector{Vector{Int}}
end

"position from `first` on at which d falls best into two levels (least squares), of which the second can be a single value; 0 when d is too short"
function split_point(d, first)
    n = length(d); total = sum(d); a, best, at = 0.0, 0.0, 0
    for i in 2:n
        a += d[i-1]; c = (a / (i - 1) - (total - a) / (n - i + 1))^2 * (i - 1) * (n - i + 1)
        i >= max(first, 4) && c > best && ((best, at) = (c, i))
    end
    return at
end

"the index x without gaps: its last difference from the expectation e decays with $(TAU_HAND) minutes"
function bridged(x, e)
    y = copy(x); d, age = 0.0, 0.0
    for k in eachindex(x)
        isfinite(x[k]) ? (d = x[k] - e[k]; age = 0.0) : (age += 1; y[k] = e[k] + exp(-age / TAU_HAND) * d)
    end
    return y
end

"logarithm of the probability density of a difference d of the scale s, without its constant; large differences are more frequent than in a normal distribution"
log_density(d, s) = -2.5log1p((d / s)^2 / 4)

"""
Logarithm of the odds that a station is at fault, against being right with all the others.  Everything is measured by what stations do in nature:
* rate: how rare faults are, compared with natural changes of the usual size;
* size: the largest change of its difference from the others, `peak`, against the usual size of such changes, which grows with the storm level `storm`;
* sharp: the part of it that happens within three minutes, `jump` - instruments step, storms grow.  A shock moves all stations in the same minutes, but not equally
  far.  Only what goes beyond the step of the others counts;
* the witnesses: Dst as wind and quick-look values let expect it, and quick-look values that have come in since.  Each is a tuple of its value, the
  estimate with the station, the estimate without it, and the error of the comparison.
"""
function evidence(peak, jump, storm, witnesses)
    f = FAULT; o = f.rate + f.size * log(max(abs(peak) / (f.quiet + f.storm * storm), 0.05)) + f.sharp * log1p(abs(jump) / f.jump)
    for (v, with, without, s) in witnesses
        all(isfinite, (v, with, without)) && (o += log_density(without - v, s) - log_density(with - v, s))
    end
    return clamp(o, -30.0, 30.0)
end

"error of a quick-look value v of the age `a` minutes, which may still change"
first_error(v, a) = (k = a < 60 ? 1 : a < SEMI_MIN ? 2 : 3; FIRST_A[k] + FIRST_B[k] * abs(v))

"""
The explanations for the minutes from t0 on; `u`: disturbances, `x`, `sets`: the estimate with all stations, `e`: the expectation of the wind, `judged`:
the last minute that a majority has judged.
"""
function explanations(st, t0, u, x, sets, e, judged)
    since = max(1, 60(st.lo + st.newest - 1 - FAULT_HOURS) - t0 + 1, judged - t0 + 2)             # position of the first minute at which a fault can have begun
    faults = [at_fault(st, t0, u, x, e, s, since) for s in axes(u, 1)]
    return [Case(0, t0 + length(x), 1.0, x, sets); filter(!isnothing, faults)]
end

"""
The explanation that station s is at fault, nothing when it has delivered no minute since then or none in the last hour.  A single minute is enough:
whatever counts in the estimate must also be examined, otherwise the other stations are suspected in its place.  Large faults are refuted by the final quick-look values.
Smaller ones may have begun up to $(FAULT_HOURS) hours before the newest of them: at the minute that divides the difference between the station and the others
best into two levels.  The final values since then are witnesses.  Doubted are the minutes from there on that lie nearer to the second level.  Without them the other stations carry the estimate, tied
to the time before; without other stations the expectation does.  A station that has no good minutes before (refuted for hours, or silent) is measured by
its offset.
"""
function at_fault(st, t0, u, x0, e, s, since)
    nt = size(u, 2); average(z, K) = nanmean([z[k] for k in K])
    earlier = [k for k in 1:since-1 if isfinite(u[s, k])]; earlier = earlier[max(1, end - 59):end]; later = [k for k in since:nt if isfinite(u[s, k])]
    !isempty(later) && later[end] > nt - 60 || return nothing
    v = copy(u); v[s, :] .= NaN; others = bridged(station_estimate(st, t0, v, :dst)[1], e)
    K = [earlier; later]; d = [u[s, k] / st.g[s] - others[k] for k in K]
    isempty(earlier) && (K = [fill(since - 1, 3); K]; d = [zeros(3); d])
    i = split_point(d, max(length(earlier), 3) + 1); i == 0 && return nothing
    usual = nanmean(@view d[max(1, i - 60):i-1]); peak = 0.0                        # level before, largest change of a five-minute mean after it
    for j in min(i + 4, length(d)):length(d)
        z = nanmean(@view d[max(i, j - 4):j]) - usual; abs(z) > abs(peak) && (peak = z)
    end
    step(z, i) = nanmedian(@view z[i:min(i + 2, end)]) - nanmedian(@view z[max(1, i - 3):i-1])
    shock = K[i] > 1 ? abs(step(others, K[i])) : 0.0; jump = max(abs(step(d, i)) - shock, 0.0)       # what all stations do in the same minutes is no fault of one
    doubted = [K[j] for j in i:length(d) if abs(d[j] - usual) > abs(peak) / 2]; isempty(doubted) && return nothing
    copyto!(v, u); v[s, doubted] .= NaN; z, sets = station_estimate(st, t0, v, :dst)
    full = bridged(z, e); x = [isfinite(x0[k]) && !isfinite(z[k]) ? full[k] : z[k] for k in 1:nt]
    # what speaks for the fault and against it
    near = @view doubted[max(1, end - 59):end]; expect, with, rest = average(e, near), average(x0, near), average(x, near)
    storm = maximum(abs, (st.ref[st.newest], expect, rest))
    alone = 2count(k -> isfinite(z[k]), doubted) < length(doubted)                  # no other station: the expectation is the comparison itself, not a witness
    witnesses = alone ? NTuple{4,Float64}[] : [(expect, with, rest, FAULT.tail)]
    values = [[(h, st.ref[h], MATURE_MIN) for h in max(1, st.newest - FAULT_HOURS):st.newest if isfinite(st.ref[h]) && 60(st.lo + h) - t0 > doubted[1]]; st.young]
    for (h, y, a) in values
        H = 60(st.lo + h - 1)-t0+1:min(60(st.lo + h) - t0, nt)
        (h > st.newest || a == MATURE_MIN) && first(H) >= 1 && count(k -> isfinite(x0[k]), H) >= 20 || continue
        push!(witnesses, (y, average(x0, H), average(x, H), hypot(first_error(y, a), FAULT.tail)))
    end
    return Case(s, t0 + doubted[1] - 1, exp(evidence(peak, jump, storm, witnesses)), x, sets)
end

"whether the values v of a station must be examined after the position `last`: it has moved by at least $(round(Int, MOVED)) nT or has come back"
function moved(v, last)
    any(isfinite, @view v[last+1:end]) || return false
    isfinite(v[last]) || return true
    low, high = extrema(filter(isfinite, @view v[max(1, last - 9):end]))
    return high - low >= MOVED
end

"""
In live use the stations of INTERMAGNET end about ten minutes before those of the USGS.  The minutes after the last one with a majority (`judged`) are
examined here by the rule for few stations.  A station that is more probably at fault than right stays out from the last majority on, because a fault that
grows is wrong before it stands out, and until a majority can judge it again.  Then the others are examined once more.  Changes `u` and `rejected`.  Returns the
estimate, its station sets, the first minute without the faulty stations, and whether every judgement was clear.

Nothing is examined as long as no station has [`moved`](@ref) since then: a fault needs a movement of 31 nT at least, even when everything
else speaks for it, see [`evidence`](@ref).
"""
function late_faults!(st, t0, u, rejected, x, sets, e, judged)
    last = max(1, judged - t0 + 1); from, clear = typemax(Int), true
    any(s -> moved(@view(u[s, :]), last), axes(u, 1)) || return x, sets, from, clear
    for _ in axes(u, 1)
        cases = explanations(st, t0, u, x, sets, e, judged); p = [c.odds for c in cases]; p ./= sum(p); i = argmax(p); s = cases[i].s
        clear &= p[i] >= SURE
        s == 0 && break
        u[s, last+1:end] .= NaN; rejected[s] = true; st.late[s] = p[i]; from = judged + 1
        x, sets = station_estimate(st, t0, u, :dst)
    end
    return x, sets, from, clear
end

"""
With few stations the expectation is worth as much as a further station.  Its share at the minute t: relative variance `rho` of the station set against
that of the expectation, which grows from $(round(Int, TRUST_HOURS)) hours after the newest final quick-look value on.  A strong storm is stronger than
expected more often than weaker: the share falls with the distance `below` by which the stations are lower.
"""
function expected_share(st, t, rho, with_wind, below)
    v = (with_wind ? TRUST_WIND : TRUST_STILL) * max(((t - 60st.lo) / 60 - (st.newest - 0.5)) / TRUST_HOURS, 1.0)
    return rho / (rho + v) / (1 + (max(below, 0.0) / TRUST_BELOW)^2)
end

"0 on quiet days, 1 in a storm, from -20 to -50 nT in between"
stormy(level) = clamp((-level - 20) / 30, 0, 1)

"""
Variance of an estimate from few stations for which the minutes i ... j-1 of the [`Picture`](@ref) stand.  `usual`: the variance that the tables of the
regression give; `away`: distance from the expectation, which says less when there was no wind to form it.  The change within ten minutes, the
[`departure`](@ref) and what the explanations say add to it.  Faults are rare, and with their true frequency the ranges would be too narrow whenever there
is one: for the range every explanation but the likeliest is taken for $(round(Int, DOUBT)) times as probable.  The factors `c` have been fitted so that 90 %
of the errors of all sets of two, three and four USGS stations are held, in quiet times and in storms, with and without faults.
"""
function few_variance(c, usual, pic, away, i, j)
    weak = (pic.rho / FEW_RHO)^(stormy(pic.level) / 2); trust = pic.wind === nothing ? c.still : c.away; between = 0.0         # weak sets lose more in storms
    v = [mean_at(e.x, pic.t0, i, j) for e in pic.cases]; q = min.(DOUBT .* pic.p, maximum(pic.p)); q ./= sum(q)
    all(isfinite, v) && (between = dot(q, abs2.(v .- dot(q, v))))
    return c.usual * usual * weak + trust * away^2 + c.slope * slope(pic, 10)^2 + c.depart * pic.depart^2 + c.between * between
end

"""
A state that nature hardly ever shows, in words, or nothing.  None of these signs proves a fault, but errors of more than 60 nT that no other check has
noticed have come with one of them: an index above $(TOP) nT; a quick-look value within the last day that the stations contradict; and with few stations a
difference between them that is too large for the level of the storm, a jump of the newest quick-look value, a rise by $(RISE) nT within one of the last six
hours, or a weak set without such a value for more than a day.
"""
function unusual(st, few, level, spread, rho)
    level > TOP && return "the index is above $(round(Int, TOP)) nT"
    day = max(1, st.newest - 23):st.newest
    refuted(i) = (S = [s for s in eachindex(st.set) if isfinite(st.H[s, i]) && !st.misfit[s]]; !isempty(S) && all(@view st.wrong[S, i]))
    (any(>=(day[1]), st.refused) || any(refuted, day)) && return "stations and quick-look values contradicted each other within the last day"
    few || return nothing
    any(>(TOP), @view st.ref[max(1, st.newest-2):st.newest]) && return "a recent quick-look value is above $(round(Int, TOP)) nT"
    spread > SPREAD_A + SPREAD_B * max(-level, 0.0) && return "the stations differ by $(round(Int, spread)) nT"
    moves = diff(filter(isfinite, @view st.ref[max(1, st.newest - 6):st.newest]))
    !isempty(moves) && (abs(moves[end]) >= APART || maximum(moves) >= RISE) && return "a quick-look value differs very much from the one before it"
    return rho > WEAK && st.n - st.newest > 24 ? "a weak station set, and no quick-look value for more than a day" : nothing
end

"""
Half width as it is stated.  Nearly all errors of more than 60 nT have happened where the computed half width lay between the limit `unsafe` and 30 nT: such a
width says that something is going on that the stations do not resolve.  It is stated as $(WIDE) nT, so that nobody takes the estimate for a safe one.  The
same holds (`warned`) when stations, quick-look values and expectation contradict each other by $(APART) nT or more, when the index has just moved by so much,
and in an [`unusual`](@ref) state.
"""
safe_half(half, unsafe, warned) = half < WIDE && (warned || half > unsafe) ? WIDE : half

"The standard deviation that belongs to a stated half width: errors behind a widened one are taken for normally distributed."
safe_sd(sd, half, stated) = stated > half ? max(sd, stated / 1.645) : sd
unsafe(kind, rho) = (kind == "last" ? UNSAFE.last : UNSAFE.run)[rho > WEAK ? 2 : 1]

# ---- all sources together ----------------------------------------------------------------------------------------------------------------
"stations in use: usable and with an hourly value among the last three finished hours"
stations_in_use(st) = [s for s in 1:length(st.set) if st.usable[s] && any(isfinite, @view st.U[s, max(1, st.n - 3):st.n-1])]

"""
Share of Dst4 against the station estimate: vs^2 / (vs^2 + v4^2) with the mean squared errors of both, each formed one hour ahead, over the last
$(TRACK_HOURS) hours with a final quick-look value.  (Both errors contain the errors of the quick-look values and are therefore correlated; the best
share then leans more to the better source than vs / (vs + v4).)  One half when fewer than six hours can be compared, one when there is no station.
"""
function dst4_share(st)
    S = stations_in_use(st); isempty(S) && return 1.0
    r = length(st.set) + 1; a, b = st.ref .- @view(st.U[r, :]), own_distance(st, S, st.n)
    la, lb = limit_innovation(a, st.ref; from=st.newest - 47), limit_innovation(b, st.ref; f=limit_factor(st, S), from=st.newest - 47)
    v4, vs, c = 0.0, 0.0, 0
    for h in max(2, st.newest - TRACK_HOURS + 1):st.newest
        x, y = a[h] - correction(st, la, 1, "d4"; hm=h - 1, none=NaN), b[h] - correction(st, lb, 1, "dst"; hm=h - 1, none=NaN)
        isfinite(x) && isfinite(y) || continue
        v4 += clamp(x, -TRACK_CLIP, TRACK_CLIP)^2; vs += clamp(y, -TRACK_CLIP, TRACK_CLIP)^2; c += 1
    end
    return c < 6 || vs + v4 == 0 ? 0.5 : vs^2 / (vs^2 + v4^2)
end

"""
Dst4 and the station estimate are averaged with [`dst4_share`](@ref) at the minutes where Dst4 is there; later minutes keep the known change, which
decays with $(TAU_HAND) minutes.  Returns the index, what Dst4 changed, and the newest minute with Dst4 (nothing when there is none).  Dst4 is made of
Honolulu, San Juan, Kakioka and Hermanus, and a fault of one of them is in it too: from the minute `until` on, when a station is probably at fault, it is not used.
"""
function tie_dst4(st, t0, x, sets, until)
    (st.rest4 || st.n - 1 - st.newest > DST4_GAP) && return copy(x), zeros(length(x)), nothing
    r = length(st.set) + 1; nt = length(x); inn = limit_innovation(st.ref .- st.U[r, :], st.ref; from=st.newest - 47); cor = Dict{Int,Float64}()
    out, dif, ok, d = copy(x), zeros(nt), falses(nt), fill(NaN, nt)
    enough = count_finite(@view st.U[r, max(1, st.n - 24):st.n-1]) >= 12
    last, mean, share = 0, NaN, NaN
    for i in 1:nt
        t = t0 + i - 1; h = t ÷ 60
        y = st.X[r, t-60st.lo+1] - offset_at(st, r, t) + get!(() -> correction(st, inn, h - st.lo + 1 - st.newest, "d4"), cor, h)
        if isfinite(y) && enough && t < until && (!isfinite(x[i]) || abs(y - x[i]) < dst4_limit(st, sets[i], x[i]))
            isnan(share) && (share = dst4_share(st))
            ok[i] = true; d[i] = share * (y - x[i]); out[i] = isfinite(x[i]) ? x[i] + d[i] : y; dif[i] = isfinite(d[i]) ? d[i] : 0.0; last, mean = i, NaN
        elseif last > 0 && i - last <= LOOK
            if !isfinite(mean)
                w = [d[k] for k in max(1, last - 9):last if ok[k] && isfinite(d[k])]; mean = isempty(w) ? 0.0 : sum(w) / length(w)
            end
            dif[i] = exp(-(i - last + 4.5) / TAU_HAND) * mean; out[i] = x[i] + dif[i]
        end
    end
    return out, dif, last > 0 ? t0 + last - 1 : nothing
end

"minutes i ... j-1 of the series z that begins at the minute t0"
span(z, t0, i, j) = (n = length(z); @view z[clamp(i - t0, 0, n)+1:clamp(j - t0, 0, n)])
"their mean, missing when there are fewer than three values"
mean_at(z, t0, i, j) = (w = span(z, t0, i, j); count_finite(w) >= 3 ? nanmean(w) : NaN)

"what the minutes up to the time of issue show, from all sources"
struct Picture
    t0::Int                          # first minute of the series
    stop::Int                        # first minute without a value
    x::Vector{Float64}               # index in the level of Dst
    y::Vector{Float64}               # index that stands in for SYM-H
    expect::Vector{Float64}          # Dst as wind and quick-look values alone let expect it, to the end of the running hour
    wind::Union{Nothing,NTuple{3,Vector{Float64}}}
    few::Bool                        # at most FEW stations carry the estimate
    sector::Bool                     # one of them stands between SECTOR[1] and SECTOR[2] degrees east
    cases::Vector{Case}              # explanations of what the stations show
    p::Vector{Float64}               # their probabilities
    rho::Float64                     # relative variance of the stations
    level::Float64                   # nT: newest value
    spread::Float64                  # nT: from the lowest to the highest station that is believed
    age4::Float64                    # minutes since the newest value of Dst4 (NaN: it is not used)
    lost4::Float64                   # 0: Dst4 is there, 1: it has been gone for long
    doubt::Float64                   # nT: contradiction between quick-look values and stations, see `conflict` and `first_values!`
    depart::Float64                  # nT: see `departure`
    odd::Bool                        # see `unusual`
end

"change of the index within the last d minutes"
slope(pic, d) = (before = mean_at(pic.x, pic.t0, pic.stop - 5 - d, pic.stop - d); isfinite(before) ? pic.level - before : 0.0)

"the picture at the hour `hr`, nothing when the newest value is too old"
function picture(st, wind, hr)
    # the stations, and what the wind lets expect
    t0, u, judged_last, rejected = disturbances(st, 60hr - 250, floor(Int, st.now) + 1)
    xs, sets = station_estimate(st, t0, u, :dst); seen = t0 + something(findlast(isfinite, xs), length(xs)); checked = checked_wind(wind, st.now, seen); e = expected(st, checked, t0, 60hr + 60)
    wind !== nothing && checked === nothing && push!(st.notes, "wind not used: silent, stuck or impossible")
    # without a majority: every explanation with the share of the expectation, then their mean
    few = seen - judged_last > MAJORITY_LOST; since, clear = typemax(Int), true
    few || ((xs, sets, since, clear) = late_faults!(st, t0, u, rejected, xs, sets, e, judged_last)); y, _ = station_estimate(st, t0, u, :sym)
    cases = few ? explanations(st, t0, u, xs, sets, e, judged_last) : [Case(0, typemax(Int), 1.0, xs, sets)]
    p = [c.odds for c in cases]; p ./= sum(p); likely = cases[argmax(p)]
    full = stations_in_use(st); few || (full = [s for s in full if !rejected[s]])
    rhos = [(S = setdiff(full, c.s); isempty(S) ? 9.0 : relative_variance(st.par, st.set[S])) for c in cases]; rho = dot(p, rhos)
    if few
        for (c, r) in zip(cases, rhos), k in eachindex(c.x)
            isfinite(c.x[k]) && (c.x[k] += expected_share(st, t0 + k - 1, r, checked !== nothing, e[k] - c.x[k]) * (e[k] - c.x[k]))
        end
    end
    xm = sum(q .* c.x for (q, c) in zip(p, cases)); x, dif, last4 = tie_dst4(st, t0, xm, likely.sets, likely.s > 0 ? likely.from : since)
    y .+= xm .- xs .+ st.par.scalar["sym_level"] .+ st.par.scalar["sym_beta"] .* dif
    final = findlast(isfinite, x); (final === nothing || t0 + final - 1 < st.now - STALE_MIN) && return nothing
    # what the range needs to know
    doubt = max(conflict(st), first_values!(x, st, t0, hr)); stop = t0 + final; level = mean_at(x, t0, stop - 5, stop); isfinite(level) || (level = x[final])
    age4 = last4 === nothing ? NaN : st.now - last4; lost4 = last4 === nothing ? 1.0 : 1 - exp(-2max(age4 - 30, 0) / TAU_HAND)
    here = filter(isfinite, [nanmean(span(@view(u[s, :]), t0, stop - 5, stop)) / st.g[s] for s in axes(u, 1) if s != likely.s])
    spread = isempty(here) ? 0.0 : maximum(here) - minimum(here); believed = setdiff(full, likely.s); few |= length(full) <= FEW
    sector = any(s -> SECTOR[1] < st.lon[s] < SECTOR[2], believed); odd = unusual(st, few, level, spread, rho)
    clear || (odd = "it is not clear whether a station has been wrong for some minutes")
    # A confident fault diagnosis can leave no station to check a decaying estimate.
    isempty(believed) && (odd = "no independent station remains")
    length(believed) == 1 && st.n - st.newest >= ALONE && (odd = "a single station, and no quick-look value for $(st.n - st.newest) hours that could confirm it")
    # A large spread with a majority can be real. If the newest level also contradicts the expectation,
    # the fault may already affect the finished hour, even when its average looks unremarkable.
    spread > SPREAD_A + SPREAD_B * max(-level, 0.0) &&
        abs(level - nanmean(span(e, t0, stop - 5, stop))) >= APART && (odd = "the stations disagree with one another and with the expected level")
    odd === nothing || push!(st.notes, "range widened: $odd")
    return Picture(t0, stop, x, y, e, checked, few, sector, cases, p, rho, level, spread, age4, lost4, doubt, departure(st, believed), odd !== nothing)
end

"""
The first values of the last finished hours: those that have had their 90-minute update shift the index by at most $(PULL) nT.  Returns the contradiction (nT)
when one of them is farther from the index than $(FIRST_LIMIT) times the error that values of its age have.
"""
function first_values!(x, st, t0, hr)
    shift = zeros(length(x)); doubt = 0.0
    for (i, v, a) in st.young
        h = st.lo + i - 1; own = span(x, t0, 60h, 60h + 60)
        (i > st.newest && hr - 2 <= h < hr && count_finite(own) >= 45) || continue
        q = v - nanmean(own); abs(q) > FIRST_LIMIT * first_error(v, a) && (doubt = max(doubt, min(abs(q), CONFLICT_MAX)))
        a >= SEMI_MIN || continue
        for k in eachindex(x)
            hk = (t0 + k - 1) ÷ 60; hk >= h && (shift[k] = clamp(q, -PULL, PULL) * KAPPA^(hk - h))
        end
    end
    x .+= shift
    return doubt
end

# ---- result ------------------------------------------------------------------------------------------------------------------------------
struct Range
    value::Float64
    sd::Float64
    half90::Float64
end
lower(r::Range) = r.value - r.half90
upper(r::Range) = r.value + r.half90

"""
Result for one moment of issue.  `status` is "ok", "no quick-look value" or "no stations"; the numbers are NaN unless it is "ok".
`minutes` are the minutes (since t0) of `index_dst` and `index_sym`; `sd_sym`, `half90_sym` belong to the newest minutes of `index_sym`.
"""
struct Nowcast
    status::String
    hour::Int                         # running hour (0-based, since t0)
    last::Range                       # last finished hour
    running::Range                    # running hour
    minutes::UnitRange{Int}
    index_dst::Vector{Float64}
    index_sym::Vector{Float64}
    sd_sym::Float64
    half90_sym::Float64
    newest_minute::Int
    stations::Vector{String}          # stations that were used within the last hours
    dst4_age::Float64                 # minutes since the newest Dst4 value in use (NaN: none)
    quicklook_gap::Int                # hours between the last finished hour and the newest quick-look value that counts
    conflict::Float64                 # nT: part of the sudden change between quick-look values and stations (newest three hours) that was not believed
    wind::Bool                        # the driver at L1 was used for the running hour
    steps::Dict{String,Vector{Int}}   # baseline steps found, hour in the history
    faulty::Dict{String,Float64}      # probability that a station is at fault now: few stations, where it is above one percent; 1 when a value or the majority has refuted it.  With
                                      # more stations: a fault since the last minute with a majority
    expected::Float64                 # nT: Dst at the newest minute as wind and quick-look values alone let expect it
    notes::Vector{String}             # what the reader of the result should know, in words
end
const NOTHING_KNOWN = Range(NaN, NaN, NaN)
failed(status, hour, notes) = Nowcast(status, hour, NOTHING_KNOWN, NOTHING_KNOWN, 1:0, Float64[], Float64[], NaN, NaN, -1, String[], NaN, -1, NaN, false,
    Dict{String,Vector{Int}}(), Dict{String,Float64}(), NaN, notes)

"row of a table by number of seen five-minute steps, linear in between"
function table_row(M, k)
    j = floor(Int, k); f = k - j
    return M[j+1, :] .* (1 - f) .+ M[min(j + 1, 11)+1, :] .* f
end

"""
Factor of the standard deviation at the UT hour that begins at minute h0.  With seven stations the last finished hour is about 1.5 times more uncertain at
9 to 12 UT than at 21 to 24 UT.  With few stations the course of the day depends on the part of the globe that they leave open, most of all in storms:
sets with and without a station in the `sector` of $(SECTOR[1]) to $(SECTOR[2]) degrees east have their own curves, on quiet days and in storms.  Rows of the
table, each for the finished and the running hour: many stations; few on quiet days, with one in the sector, with none there; few in storms, the same.
With many stations and Dst4 the error has no course of the day.  A constant, `DST4_RANGE`, stands in for the curve as far as Dst4 is not `lost` (0: it is
there, 1: it has been gone for long).
"""
function hour_factor(par, kind, few, sector, level, h0, lost)
    row = (kind == "last" ? 1 : 2) + (few ? sector ? 2 : 4 : 0); curve(i) = dot(@view(par.array["hour_sd"][i, :]), harmonics(mod(h0 / 60, 24) + 0.5))
    few || return exp(lost * curve(row) + (1 - lost) * log(DST4_RANGE[Symbol(kind)]))
    s = stormy(level); return exp((1 - s) * curve(row) + s * curve(row + 4))
end

"""
Value and range of the hour that begins at minute h0.  `kind`: "last" for a finished hour, "run" for one of which `k` steps of five minutes have been
seen; `gap`: hours since the newest quick-look value; `ahead`: mean driver in the part that has not been seen; `widen`, `more`: factor and additional share
for what the tables do not know.
"""
function range_of(st, pic, value, kind, h0, k, gap; ahead=0.0, widen=1.0, more=0.0)
    par, L, r = st.par, pic.level, pic.rho; i, j = kind == "last" ? (h0, h0 + 60) : (pic.stop - 5, pic.stop)              # minutes that stand for the hour
    off = abs((kind == "last" ? value : L) - nanmean(span(pic.expect, pic.t0, i, j)))                                   # distance from the expectation
    if pic.few
        t = kind == "last" ? h0 + 30 : pic.stop; r *= 1 - expected_share(st, t, r, pic.wind !== nothing, pic.expect[clamp(t - pic.t0 + 1, 1, end)] - value)
    end
    z = [r, r * min(L, 0)^2 / 2500, r * pic.spread^2 / 1600, slope(pic, 30)^2 / 100, ahead^2 / 25, 1.0, r * max(-L - 20, 0) / 30]
    v, f, knots, row = 0.0, 0.0, log.(vec(par.array["q90_sd"])), gap >= 2 ? 1 : 2
    for (mode, share) in (("d4", 1 - pic.lost4), ("st", pic.lost4))
        T, Q = par.array["var_$(kind)_$mode"], par.array["q90_$(kind)_$mode"]; a, q = kind == "last" ? (T[row, :], Q[row, :]) : (table_row(T, k), table_row(Q, k))
        part = max(dot(a, z), 0.1) * (1 + more) + outage_variance(par, mode, gap) + CONFLICT_RATE * pic.doubt^2
        v += share * part; f += share * interp(log(max(sqrt(part), 0.1)), knots, q)
    end
    c = kind == "last" ? FEW_LAST : FEW_RUN
    pic.few && (v = few_variance(c, v, pic, off, i, j))
    sd = widen * sqrt(v) * hour_factor(par, kind, pic.few, pic.sector, L, h0, pic.lost4); apart = max(off, pic.doubt, pic.depart, abs(L - value))
    stated = safe_half(f * sd, unsafe(kind, pic.rho), pic.odd || apart >= APART)
    return Range(value, safe_sd(sd, f * sd, stated), stated)
end

"the hour that begins at minute h0 and has been seen in part: seen minutes and linear forecast of the rest; second result: was the wind used?"
function coming_hour(st, pic, h0, gap)
    par, L, e = st.par, pic.level, pic.stop; seen = fill_gaps(span(pic.x, pic.t0, h0, max(e, h0)), L); n = length(seen); k = min(n / 5, 11.0)
    F = [1.0, L, slope(pic, 10), slope(pic, 30), slope(pic, 60), slope(pic, 120)]; ahead, driven = 0.0, false
    if pic.wind !== nothing && e < h0 + 60
        c = e - 185; vb, sp = wind_series(pic.wind, c, h0 + 60); average(z, i, j) = nanmean(@view z[i-c+1:j-c])
        coming, now = average(vb, e, h0 + 60), average(sp, e - 10, e)
        G = [F; average(vb, e - 30, e); average(vb, e - 120, e); coming; now; average(sp, e, h0 + 60) - now; now - average(sp, e - 70, e - 10)]
        driven = all(isfinite, G); driven && (F = G; ahead = coming)
    end
    key = driven ? "run_wind" : "run_nowind"; W = (1 - pic.lost4) .* table_row(par.array["$(key)_d4"], k) .+ pic.lost4 .* table_row(par.array["$(key)_st"], k)
    value = (sum(seen; init=0.0) + (60 - n) * L) / 60 + (1 - n / 60) * dot(W, F)
    widen, more = driven || pic.few ? 1.0 : 1.15 - 0.15k / 11, max(h0 - e - LAG_KNOWN, 0) / 60
    return range_of(st, pic, value, "run", h0, k, gap; ahead, widen, more), driven
end

"the finished hour that begins at minute h0"
function finished_hour(st, pic, h0, gap)
    L, e = pic.level, pic.stop; hour = span(pic.x, pic.t0, h0, h0 + 60); c = count_finite(hour)
    c < 45 && e <= h0 + 45 && return coming_hour(st, pic, h0, gap)[1]           # all sources are late: it has only been seen in part
    if c >= 45
        value = (sum(v for v in hour if isfinite(v)) + (60 - c) * (e <= h0 + 60 ? L : nanmean(hour))) / 60
        return range_of(st, pic, value, "last", h0, 0, gap)
    end                                                                         # a gap inside: linear, with the spread of an unseen hour for the missing share
    value = sum(@view fill_gaps(span(pic.x, pic.t0, h0 - 60, max(e, h0 + 60)), L)[61:120]) / 60; seen = range_of(st, pic, value, "last", h0, 0, gap)
    sd = hypot(seen.sd, (1 - c / 60) * range_of(st, pic, value, "run", h0, 0, gap).sd)
    return Range(value, sd, sd * seen.half90 / seen.sd)
end

"standard deviation and half width of the newest minutes of the index that stands in for SYM-H"
function sym_range(st, pic)
    par, L, e = st.par, pic.level, pic.stop; S = stations_in_use(st); r = isempty(S) ? 9.0 : relative_variance(par, st.set[S], :sym)
    Y = mean_at(pic.y, pic.t0, e - 5, e) - par.scalar["sym_level"]; isfinite(Y) || (Y = L)
    v = dot(vec(par.array["var_sym"]), [r, r * min(Y, 0)^2 / 2500, r * pic.spread^2 / 1600, slope(pic, 30)^2 / 100, 1.0, r * max(-Y - 20, 0) / 30])
    v = max(v + CONFLICT_RATE * pic.doubt^2, 0.1); off = abs(L - nanmean(span(pic.expect, pic.t0, e - 5, e)))
    pic.few && (v = few_variance(FEW_LAST, v, pic, off, e - 5, e))
    sd = sqrt(v); half = par.scalar["q90_sym"] * sd; stated = safe_half(half, unsafe("last", pic.rho), pic.odd || max(off, pic.doubt, pic.depart) >= APART)
    return safe_sd(sd, half, stated), stated
end

"""
    nowcast(par, now, names, series, dst4, qhour, qvalue, qage; wind = nothing, use = nothing)

Core routine on numbers.  `now`: minutes since t0; `series[i]`: minutes of station `names[i]` from t0 on (NaN where nothing was received), already
cleaned. `dst4` has the same format or is `nothing`. Supply the quick-look hour (0-based since t0), value and age in minutes at reception
in equal-length arrays. For each hour the latest valid revision visible by issue is used once. Conflicts at that receipt throw an `ArgumentError`.
The `wind` tuple holds arrival minute, VBs and sqrt(P) of the rows received so far. `use` restricts the station list.
"""
function nowcast(par::Parameters, now::Real, names, series, dst4, qhour, qvalue, qage; wind=nothing, use=nothing)
    st = State(par, now, names, series, dst4, qhour, qvalue, qage; use)
    return nowcast_from_state(st, now, wind)
end

function nowcast_from_state(st::State, now, wind)
    par = st.par
    hr = st.lo + st.n - 1; m0 = 60hr
    st.newest == 0 && return failed("no quick-look value", hr, st.notes)
    (st.n <= 25 || isempty(st.set) || all(st.misfit)) && return failed("no stations", hr, st.notes)
    pic = picture(st, wind, hr); pic === nothing && return failed("no stations", hr, st.notes)
    gap = max(hr - st.lo - st.newest, 1); finished = finished_hour(st, pic, m0 - 60, gap); running, driven = coming_hour(st, pic, m0, gap + 1)
    isfinite(finished.value) && isfinite(running.value) || return failed("no stations", hr, st.notes)
    faulty = Dict(source_name(st, c.s) => q for (q, c) in zip(pic.p, pic.cases) if c.s > 0 && q > 0.01)
    for s in eachindex(st.set)
        st.late[s] > 0 && (faulty[source_name(st, s)] = st.late[s])
        refuted = st.out[s, st.newest] || sum(@view st.rejected[s, max(1, st.n - REST_HOURS):st.n-1]) >= REST_MINUTES
        !st.usable[s] && refuted && (faulty[source_name(st, s)] = 1.0)                                    # not used at all
    end
    carry = [n for n in (source_name(st, s) for s in stations_in_use(st)) if get(faulty, n, 0.0) <= 0.5]
    append!(st.notes, ["$n is probably at fault" for (n, q) in faulty if q > 0.5])
    isempty(carry) && push!(st.notes, "no station carries the estimate"); length(carry) == 1 && push!(st.notes, "only $(carry[1]) carries the estimate")
    length(carry) == 2 && push!(st.notes, "only $(carry[1]) and $(carry[2]) carry the estimate")
    first_ = m0 - 59 - pic.t0; minutes = m0-60:pic.t0+length(pic.x)-1
    return Nowcast("ok", hr, finished, running, minutes, pic.x[first_:end], pic.y[first_:end], sym_range(st, pic)..., pic.stop - 1, carry, pic.age4, gap,
        pic.doubt, driven, st.steps, faulty, pic.expect[floor(Int, now)-pic.t0+1], st.notes)
end

"""
    quietest_days(kp; count = 5)

`kp[interval, day]` (eight values per day).  Positions of the quietest days by the international rule: mean rank of the sum of Kp, of the sum of
its squares and of its maximum.  Days with missing values are left out.
"""
function quietest_days(kp::AbstractMatrix; count=5)
    days = [d for d in axes(kp, 2) if all(isfinite, @view kp[:, d])]
    tied(v) = [(sum(<(x), v) + sum(<=(x), v) + 1) / 2 for x in v]
    r = tied([sum(kp[:, d]) for d in days]) .+ tied([sum(abs2, kp[:, d]) for d in days]) .+ tied([maximum(kp[:, d]) for d in days])
    return days[sortperm(r; alg=MergeSort)[1:min(count, length(days))]]
end

"""
    zero_level(par, now, names, series, dst4, qhour, qvalue, qage, quiet; use = nothing, scaled = true)

Zero level of the quick-look version shown at the moment of issue: what the station combination, formed with the present offset curves, gives on
quiet days.  `quiet`: complete days since t0 (0-based) within the last $(HISTORY_DAYS) days, normally the five quietest of them.  Returns 24 values
by UT hour, to be subtracted from an estimate when the level of the recalculated Dst is wanted (and added again to a forecast that is
compared with the quick-look values), or NaN when fewer than three of the days have data.
"""
function zero_level(par::Parameters, now, names, series, dst4, qhour, qvalue, qage, quiet; use=nothing, scaled=true)
    st = State(par, now, names, series, dst4, qhour, qvalue, qage; use); ns = length(st.set); z = fill(NaN, 24)
    (st.n <= 72 || st.newest == 0 || ns == 0) && return z
    for u in 1:24
        i = st.n + 1 - mod(st.n + 1 - u, 24); o = @view st.O[1:ns, i]; y = Float64[]           # newest offsets for this UT hour
        for d in quiet
            j = 24d + u - st.lo
            1 <= j < st.n || continue
            S = [s for s in 1:ns if isfinite(st.H[s, j]) && isfinite(o[s])]
            isempty(S) || push!(y, combine(weights(par, st.set[S]), [st.H[s, j] - o[s] for s in S], u - 0.5))
        end
        length(y) >= 3 && (z[u] = sum(y) / length(y))
    end
    all(isfinite, z) || return fill(NaN, 24)
    B = [harmonics(u - 0.5)[k] for u in 1:24, k in 1:5]; z = B * (B \ z); m = sum(z) / 24                    # two harmonics
    return scaled ? LEVEL_MEAN * m .+ LEVEL_HOUR .* (z .- m) : z
end

"""
    nowcast(par, now::DateTime, t0::DateTime, stations::AbstractDict, store::QuickLookStore; dst4 = nothing, wind = nothing, use = nothing)

`stations`: name => minutes from `t0` (00:00 UTC, at least $(HISTORY_DAYS) days before) on, as received, NaN for missing; the values are cleaned
here.  `dst4`: the same for the Dst4 index.  `wind`: result of [`wind_arrivals`](@ref) for the rows received so far.
"""
function nowcast(par::Parameters, now::DateTime, t0::DateTime, stations::AbstractDict, store::QuickLookStore; dst4=nothing, wind=nothing, use=nothing)
    return first(checked_nowcast(par, now, t0, stations, store; dst4, wind, use))
end

# Share one station screen with the snapshot history. The state keeps
# only its recent window. Translate refused hours to one-based positions
# relative to the caller's original midnight without changing the store.
function checked_nowcast(par, now, t0, stations, store; dst4=nothing, wind=nothing, use=nothing)
    args = plain_input(now, t0, stations, store, dst4)
    refusal_evidence = Tuple{Int,Float64,Vector{Float64}}[]
    st = State(par, args...; use, refusal_evidence)
    r = nowcast_from_state(st, first(args), wind)
    n = Dates.value(now - t0) ÷ 60000 + 1
    later(x) = length(x) > n && any(isfinite, @view x[n+1:end])
    any(later, values(stations)) && push!(r.notes, "station minutes later than the time of issue were left out")
    dst4 !== nothing && later(dst4) && push!(r.notes, "Dst4 minutes later than the time of issue were left out")
    # A late station feed can still contradict an earlier, completed hour.
    # Without a current estimate, require independent agreement among the
    # stations that passed the history checks. A missing previous value
    # disables the jump test that can act on a single station.
    refused = r.status == "ok" ? st.refused :
        [i for (i, q, d) in refusal_evidence if contradicted(d[st.usable], q, NaN)]
    return r, st.lo .+ refused
end

"the same for the zero level; `quiet`: dates of the quiet days"
zero_level(par::Parameters, now::DateTime, t0::DateTime, stations::AbstractDict, store::QuickLookStore, quiet; dst4=nothing, use=nothing, scaled=true) =
    zero_level(par, plain_input(now, t0, stations, store, dst4)..., [Dates.value(Date(d) - Date(t0)) for d in quiet]; use, scaled)

function plain_input(now, t0, stations, store, dst4)
    t0 == floor(t0, Day) || error("t0 must be 00:00 UTC of a day")
    minute(t) = Dates.value(t - t0) / 60000
    t0 <= now || throw(ArgumentError("the time of issue is before t0"))
    names = sort!(collect(keys(stations))); hours = sort!([h for h in keys(store.values) if floor(h, Hour) == h && t0 <= h <= store.values[h][2] <= received_at(store, h) <= now]); q = [store.values[h] for h in hours]
    # The spike filter has a centred window. Trim before cleaning so later minutes cannot change its decision.
    n = Dates.value(now - t0) ÷ 60000 + 1
    visible(x) = @view x[1:min(n, length(x))]
    return minute(now), names, [clean_station(visible(stations[s])) for s in names], dst4 === nothing ? nothing : clean_dst4(visible(dst4)),
        [round(Int, minute(h)) ÷ 60 for h in hours], [v[1] for v in q], [Dates.value(v[2] - h) / 60000 for (h, v) in zip(hours, q)]
end

end # module
