# The trained forecaster: loading, one forecast, and what it returns.

const TARGET_COUNT = FORECAST_HOURS + 1                 # seven hourly means and the lowest of them
const LOWEST_DST_NT = -2000.0
const HIGHEST_DST_NT = 100.0
"Values of Dst [nT] for which every forecast gives the probability that the index falls to them or lower."
const STORM_LEVELS_NT = (-50.0, -100.0, -200.0, -300.0)
const LEVEL_ERROR_LEARNED_NT = 4.0                      # the training holds start values with a standard error of up to about this much
# Equation-only forecasts use the ordinary development fit in deploy/storm_forecaster.
const DEFAULT_EQUATION = StormEquation(11.28624554994727, 6.893429234921793, 4.61845720862135, 0.23173940953082786, 9.250042655293534, 1.5589468464202305, 50.0, 0.2727832126916238, 0.05444664518421056, 80.0, 2.4)
const DEFAULT_OPINION = SecondOpinion(1.2532, -100.0, 0.8, -297.0)

"""
    StormModel

Storm equation with its trained corrections and the weight of the second equation. Without trees (`corrections` empty) the two
equations give the forecast, with a wind that relaxes to its ordinary value and with fixed relative ranges.
"""
struct StormModel
    identity::String
    equation::StormEquation
    wind::Vector{TreeEnsemble}            # driving divided by the present V*B, one for each hour after the newest measurement
    pressure::Vector{TreeEnsemble}        # square root of the pressure divided by the present pressure, for the same hours
    spread::Union{Nothing,WindSpread}     # winds that may follow these predictions
    corrections::Vector{TreeEnsemble}     # one for each target
    second::SecondOpinion                 # weight of the second equation in deep storms
    quantiles::Matrix{TreeEnsemble}       # target x probability
    probabilities::Vector{Float64}
    widening::Vector{Float64}             # factor of the distance from the median, one for each probability
    tail::Float64
    hourly_curve::HourlyCurve
    wind_gap::Union{Nothing,WindGapModel}
end

StormModel(identity,equation,wind,pressure,spread,corrections,second,quantiles,
           probabilities,widening,tail,curve) =
    StormModel(identity,equation,wind,pressure,spread,corrections,second,quantiles,
               probabilities,widening,tail,curve,nothing)

# Preserve the original positional constructor for manually assembled models.
StormModel(identity,equation,wind,pressure,spread,corrections,second,quantiles,
           probabilities,widening,tail; hourly_curve::HourlyCurve=Midpoints) =
    StormModel(identity,equation,wind,pressure,spread,corrections,second,quantiles,
               probabilities,widening,tail,hourly_curve)

"Model that consists of the storm equation and the second equation; it needs no files."
equation_only_model(q::StormEquation=DEFAULT_EQUATION, second::SecondOpinion=DEFAULT_OPINION) =
    StormModel(q.integration == :analytic ? "storm-equation+analytic" : "storm-equation", q, TreeEnsemble[], TreeEnsemble[], nothing, TreeEnsemble[], second, Matrix{TreeEnsemble}(undef, 0, 0), Float64[], Float64[], 0.0)

"Ensembles of a tree file as an array; their names are `prefix_1`, `prefix_2`, ... or `prefix_1_1`, `prefix_1_2`, ..."
function read_ensembles(path::AbstractString, prefix::AbstractString, sizes::Int...; io=nothing)
    found = isnothing(io) ? read_tree_file(path) : read_tree_file(io, path)
    length(found) == prod(sizes) || throw(ArgumentError("$(basename(path)) holds $(length(found)) ensembles instead of $(prod(sizes))"))
    return [get(() -> throw(ArgumentError("$(basename(path)): $(join((prefix, k...), '_')) is missing")), found, join((prefix, k...), '_')) for k in Iterators.product((1:n for n in sizes)...)]
end

function missing_model_fallback(folder, files)
    @warn "Missing storm model files, using the equation-only forecast" folder files
    return equation_only_model()
end

"""
    load_storm_model(folder; on_missing=:error, wind_gap=nothing)

Reads a trained model. The folder holds `SHA256SUMS`, `model.txt` (identity, coefficients of the equation, weight of the second
equation, names of the inputs, probabilities), `wind_spread.txt` and the tree files `wind.trees`, `pressure.trees`, `corrections.trees`, `range.trees`.
The loader checks each file against its sum and parses the same bytes, even
if a model refresh replaces a path during loading. The input names must match this code.

The default requires all seven files. With `on_missing=:equation`, an absent file
or folder triggers a warning and returns [`equation_only_model`](@ref). Its
forecasts carry the identity `"storm-equation"`. A malformed manifest or checksum
mismatch still raises an error. Reload after restoring the complete model.

An optional `wind_gap` path loads a paired continuation of this Julia fit.
It can adjust points for hours two to seven with a fresh station index but
no field or recent plasma. The first hour, ranges and probabilities are
unchanged. A mismatched parent, missing file or issue before the first
eligible date is an error. Omit the path for the original forecast.
"""
function load_storm_model(folder::AbstractString; on_missing::Symbol=:error, wind_gap=nothing)
    on_missing in (:error, :equation) || throw(ArgumentError("on_missing must be :error or :equation"))
    verified, absent = checked_model_files(folder, on_missing)
    if !isempty(absent)
        isnothing(wind_gap) || throw(ArgumentError("a wind gap fit requires its original storm model"))
        return missing_model_fallback(folder, absent)
    end
    return parse_storm_model!(verified;wind_gap)
end

function checked_model_files(folder, on_missing)
    required = ("model.txt", "wind_spread.txt", "wind.trees", "pressure.trees", "corrections.trees", "range.trees")
    absent = String[]
    verified = Dict{String,Vector{UInt8}}()
    if on_missing === :equation
        isempty(strip(folder)) && throw(ArgumentError("expected a model folder"))
        if !isdir(folder) && (ispath(folder) || islink(folder))
            throw(ArgumentError("expected a model folder at $folder"))
        end
        for name in ("SHA256SUMS", required...)
            path = joinpath(folder, name)
            if !ispath(path) && !islink(path)
                push!(absent, name)
            elseif !isfile(path)
                throw(ArgumentError("expected a regular model file at $path"))
            end
        end
        "SHA256SUMS" in absent && return verified, absent
    end
    checked = Set{String}()
    for line in readlines(joinpath(folder, "SHA256SUMS"))
        isempty(strip(line)) && continue
        entry = match(r"^([0-9a-f]{64})[ \t]+\*?(\S+)$", strip(line))
        isnothing(entry) && throw(ArgumentError("malformed entry in SHA256SUMS"))
        digest, name = entry.captures
        name in required || throw(ArgumentError("unexpected storm model file $name in SHA256SUMS"))
        name in checked && throw(ArgumentError("duplicate entry for $name in SHA256SUMS"))
        push!(checked, name)
        # Check all surviving files even when another one is missing.
        name in absent && continue
        bytes = read(joinpath(folder, name))
        bytes2hex(sha256(bytes)) == digest || throw(ArgumentError("$name of the storm model does not match its checksum"))
        verified[name] = bytes
    end
    for name in required
        name in checked || throw(ArgumentError("SHA256SUMS has no sum for $name"))
    end
    return verified, absent
end

# An older reader requires the unversioned key. It must reject a new
# package instead of silently applying the interpolation from an older fit.
function model_curve(fields)
    if haskey(fields,"wind_inputs")
        !haskey(fields,"hourly_curve") && !haskey(fields,"wind_inputs_v2") ||
            throw(ArgumentError("ambiguous wind interpolation in model.txt"))
        return OriginalCurve
    end
    haskey(fields,"wind_inputs_v2") && get(fields,"hourly_curve","")=="midpoints" ||
        throw(ArgumentError("missing or unknown wind interpolation in model.txt"))
    return Midpoints
end
wind_key(curve::HourlyCurve) = curve==Midpoints ? "wind_inputs_v2" : "wind_inputs"

function parse_storm_model!(verified;wind_gap=nothing)
    # A path may now point at a different deployment. Only consume the
    # checked bytes, releasing each buffer once its parser has finished.
    source(name) = IOBuffer(pop!(verified, name))
    trees(name, prefix, sizes...) = read_ensembles(name, prefix, sizes...; io=source(name))
    fields = read_fields(source("model.txt"), "model.txt")
    numbers(key) = field_numbers(fields, key)
    exactly(count, key) = (x = numbers(key); length(x) == count ? x : throw(ArgumentError("$key in model.txt needs $count numbers")))
    wind_names, input_names = input_name_lists()
    curve = model_curve(fields)
    all(k -> haskey(fields, k), ("identity", "equation", "second_opinion", "inputs")) || throw(ArgumentError("model.txt is not complete"))
    split(fields[wind_key(curve)], ',') == wind_names || throw(ArgumentError("the wind inputs of the storm model differ from those of this code"))
    split(fields["inputs"], ',') == input_names || throw(ArgumentError("the inputs of the storm model differ from those of this code"))
    probabilities = numbers("probabilities"); widening = numbers("widening"); tail = only(numbers("tail"))
    # Interpolation needs a positive interval on both sides of the median.
    n = length(probabilities)
    length(widening) == n && n >= 3 && isodd(n) && probabilities[(n + 1) ÷ 2] == 0.5 &&
        all(>(0), diff(probabilities)) && 0 < first(probabilities) && last(probabilities) < 1 &&
        all(>(0), widening) && 0 <= tail < 10 ||
        throw(ArgumentError("the ranges of the storm model are not described correctly"))
    gap = if !isnothing(wind_gap)
        hash_of(name) = bytes2hex(sha256(verified[name]))
        parent = wind_gap_parent(hash_of,curve,exactly(11,"equation"),exactly(4,"second_opinion"))
        read_wind_gap(wind_gap,parent,length(input_names))
    end
    spread = read_wind_spread(read_fields(source("wind_spread.txt"), "wind_spread.txt"))
    identity = fields["identity"]
    isnothing(gap) || (identity *= "+wind-gap-" * gap.checksum[1:16])
    model = StormModel(identity, StormEquation(exactly(11, "equation")...; integration=:euler),
                       trees("wind.trees", "wind", FORECAST_HOURS),
                       trees("pressure.trees", "pressure", FORECAST_HOURS), spread,
                       trees("corrections.trees", "correction", TARGET_COUNT),
                       SecondOpinion(exactly(4, "second_opinion")...),
                       trees("range.trees", "range", TARGET_COUNT, length(probabilities)),
                       probabilities, widening, tail, curve, gap)
    maximum(input_count, model.wind) <= length(wind_names) && maximum(input_count, model.pressure) <= length(wind_names) && maximum(input_count, model.corrections) <= length(input_names) && maximum(input_count, model.quantiles) <= length(input_names) + 2 ||
        throw(ArgumentError("the trees of the storm model use unknown inputs"))
    return model
end

"Names of the inputs of the wind continuation and of the corrections, in order."
function input_name_lists()
    h = StormHistory(DateTime(2000), (fill(NaN, 600) for _ in 1:9)..., 0, fill(NaN, 50)); q = DEFAULT_EQUATION; wind_run = WindRun(q, h)
    ws = Workspace(naming_writer(), naming_writer())
    main_inputs!(ws, h, q, wind_run, prepare!(ws, h, q, wind_run, 3000, known_at(3000)))
    return ws.wind_inputs.names, ws.inputs.names
end

"""
    DriverForecast

Solar wind driving supplied to the primary storm equation. `hourly`
contains seven finite inputs in mV/m. Wind hour one starts at `origin`,
the end of the newest available Bz bin at L1. It need not start at
the issue time. With no usable Bz bin, `origin` is `nothing`.

The `source` is `:fitted` for predicted hourly means, `:relaxation` for
midpoints of a return from recent driving to the quiet value, or `:quiet`
when recent driving is also unavailable. The `reason` for using a fallback
is `:no_model` when no wind fit was supplied or `:no_scale` when the
fit lacks a positive finite speed times field strength. A fitted
prediction has reason `:none`. A quiet fallback is an assumption.
"""
struct DriverForecast
    origin::Union{Nothing,DateTime}
    hourly::NTuple{FORECAST_HOURS,Float64}
    source::Symbol
    reason::Symbol
end

@inline function wind_fallback(m::StormModel, s::IssueState)
    isempty(m.wind) && return :no_model
    return isfinite(s.size) && s.size > 0 ? :none : :no_scale
end

function driving_forecast(m::StormModel, h::StormHistory, s::IssueState, ws::Workspace)
    origin = s.known.field == NO_DATA ? nothing : h.origin + Minute(STEP_MINUTES * s.known.field)
    reason = wind_fallback(m,s)
    if reason === :none
        all(isfinite, ws.hours) || throw(ArgumentError("incomplete wind prediction"))
        source = :fitted
    else
        all(isnan, ws.hours) || throw(ArgumentError("unexpected wind prediction"))
        source = isfinite(recent_driver(ws.window)) ? :relaxation : :quiet
    end
    hourly = driving_knots(s.now, ws.hours)
    all(isfinite, hourly) || throw(ArgumentError("invalid driving continuation"))
    return DriverForecast(origin, hourly, source, reason)
end

"""
    StormForecast

Forecast issued at `time`. `hourly[h]` is the mean index of hour `h` after the issue [nT], `lowest` the
expected lowest hourly mean. `low`, `median` and `high` bound the central 90% range for the seven hours and
the lowest value (last element). `odds[level, target]` is the probability of a value at or below
`STORM_LEVELS_NT[level]`; [`chance_of_lowest`](@ref) gives it for any other level. `equation` gives the storm equation alone.
`driving` gives its finite wind inputs and their source (see [`DriverForecast`](@ref)).
`driver` retains the raw wind fit in mV/m for replay and contains seven `NaN`s when the fit cannot run.
`ages` are elapsed minutes since the newest field, plasma and index
data and since the end of the last hour with a known Dst. Missing streams use 7200 minutes.
`distributions[end]` is the width-adjusted fit of the minimum before enforcing the hourly bounds.
`minimum_width` is its effective width factor after accounting for start uncertainty. Use
[`chance_of_lowest`](@ref) for probabilities of the reported minimum.
"""
struct StormForecast
    time::DateTime
    identity::String
    level::Float64
    hourly::Vector{Float64}
    lowest::Float64
    low::Vector{Float64}
    median::Vector{Float64}
    high::Vector{Float64}
    odds::Matrix{Float64}
    equation::Vector{Float64}
    driver::Vector{Float64}
    ages::NTuple{4,Int}
    distributions::Vector{ErrorDistribution}
    minimum_width::Float64
    minimum_grid::Union{Vector{CrossingKnot},ControlledCrossing}
    driving::Union{Nothing,DriverForecast}
end

# Older positional calls do not supply the inputs needed to identify the wind source.
StormForecast(time,identity,level,hourly,lowest,low,median,high,odds,equation,driver,ages,distributions,factor,grid) =
    StormForecast(time,identity,level,hourly,lowest,low,median,high,odds,equation,driver,ages,distributions,factor,grid,nothing)

# Forecasts constructed with the earlier argument list have no extra
# adjustment of the minimum after the hourly bounds are enforced.
StormForecast(time,identity,level,hourly,lowest,low,median,high,odds,equation,driver,ages,distributions) =
    StormForecast(time,identity,level,hourly,lowest,low,median,high,odds,equation,driver,ages,distributions,1.,crossing_grid(distributions))

"""
    chance_of_lowest(forecast, level)

Probability that at least one of the seven hourly Dst values is at or
below `level` [nT]. The chance lies between the largest hourly probability
and their sum. Between two thresholds the increase in chance cannot
exceed the sum of the seven increases. These bounds require no assumption
about the independence of successive hours.
"""
function chance_of_lowest(f::StormForecast, level::Real)
    return crossing_probability(f.distributions,f.minimum_grid,level)
end

"""
    storm_size(target, level, run, spread, last_spread)

Size of the error to expect [nT]; the ranges are learned in units of it, so that they grow with storms beyond the learned ones. It
contains the forecast hour, the standard deviations `spread` and `last_spread` of the runs with drawn winds for this target and for
the seventh hour, the change from the present `level` to the mean `run`, and the depth of the run. Both are counted from the zero level.
The factors come from the errors in the training years (`research/storm_forecaster/diagnostics/size_of_errors.jl`). Without drawn winds the spreads are NaN and count as zero.
"""
@inline function storm_size(target::Int, level::Float64, run::Float64, spread::Float64, last_spread::Float64)
    a = isfinite(spread) ? 1.3 * spread : 0.0; b = isfinite(last_spread) ? 0.45 * last_spread : 0.0
    return sqrt((2.2 + 0.45 * min(target, FORECAST_HOURS))^2 + a^2 + b^2 + (0.5 * (run - level))^2 + (0.07 * min(run, 0.0))^2)
end

"""
Part of the standard error of the start value [nT] that the trained ranges do not contain, because the training has no start values as
uncertain as this. It lasts for all hours: a wrong start value is usually wrong in its zero level.
"""
function unlearned_level_error(known::KnownUntil)
    sd = known.level_error
    # At this scale removing the learned variance cannot change a Float64.
    sd >= sqrt(floatmax(Float64)) && return sd
    return sqrt(max(sd^2 - LEVEL_ERROR_LEARNED_NT^2, 0.0))
end

# standard error that an old or missing start value adds to the equations alone (training years, research/storm_forecaster/native/fallback.jl)
const OLD_LEVEL_NT, OLD_LEVEL_HOURS, UNSEEN_WIND_NT, NO_LEVEL_NT = 4.2, 3.0, 1.6, 8.0
"The same for a start value that is `hours` hours old, when the wind of `unseen` of these hours is not known either. Only the ranges without trees need it, the trained ones see the ages of the data."
old_level_error(hours::Real, unseen::Real) = hypot(OLD_LEVEL_NT * sqrt(1 - exp(-hours / OLD_LEVEL_HOURS)), UNSEEN_WIND_NT * unseen)
# newest_known has already discarded missing hourly values. The age model
# was fitted with report times, but eligibility uses the center of the hour.
start_source(s::IssueState) = first(level_source(s.issue, s.known, s.storm, s.known.hour != NO_HOUR))
function old_level_error(s::IssueState, source::Symbol=start_source(s))
    source === :wind && return NO_LEVEL_NT
    field, _, index, dst = data_ages(s.issue, s.known)
    steps = isfinite(s.storm.level) ? min(index, dst) : dst
    return old_level_error(steps / 12, min(steps, field) / 12)
end

"""
Predicted driving and pressure in the seven hours after the newest measurement, NaN without the measurements or the trees for them. Each of the
two needs only its own present value, as in the training: without a total field or a speed there is no driving, but still a pressure.
"""
function predict_wind!(ws::Workspace, m::StormModel, s::IssueState)
    fill!(ws.hours, NaN)
    fill!(ws.pressures, NaN)
    p = measured_pressure(ws.window)
    wind = wind_fallback(m,s) === :none
    pressure = !isempty(m.pressure) && isfinite(p)
    wind || pressure || return nothing
    x = checked_tree_inputs(view(ws.wind_inputs.values, 1:ws.wind_inputs.count))
    # The fit stores both continuations as Float32. Check that range,
    # retaining full precision for the physical equations.
    for k in 1:FORECAST_HOURS
        if wind
            ws.hours[k] = s.size * max(evaluate_on_checked_row(m.wind[k],x), 0.0)
            isfinite(Float32(ws.hours[k])) || throw(ArgumentError("invalid wind prediction"))
        end
        if pressure
            ws.pressures[k] = p * max(evaluate_on_checked_row(m.pressure[k],x), 0.0)^2
            isfinite(Float32(ws.pressures[k])) || throw(ArgumentError("invalid pressure prediction"))
        end
    end
    return nothing
end

"""
Reduce an extra downward correction during a rapid, severe fall with stale plasma.
Use the fitted equation at the same issue as an anchor. Ages are in minutes.
This experimental point adjustment leaves the separate minimum and odds intact.
"""
function plasma_recovery!(value, equation, level, sd, ages, change)
    length(value) == TARGET_COUNT && length(equation) == FORECAST_HOURS ||
        throw(DimensionMismatch("expected eight targets and seven equation values"))
    field, plasma, index, _ = ages
    # The training table stores level.f32 and the dst_change_1 input at
    # single precision. Branch on exactly those values, even at a tie.
    depth, fall = Float32(level), Float32(change)
    # elapsed_minutes includes the partial five-minute bin. The last
    # usable bin reaches 7204 minutes before the missing marker (7200).
    isfinite(depth) && depth <= -150 && isfinite(fall) && fall <= -40 &&
        0 <= field <= 10 && 0 <= index <= 10 && 180 < plasma < STEP_MINUTES * (AGE_LIMIT_BINS + 1) &&
        isfinite(sd) && sd > 0 || return value
    all(isfinite, equation) && all(isfinite, value) || throw(ArgumentError("nonfinite recovery forecast"))
    # The travel-time estimate can use three hours of speed. Increase the
    # influence of the equation up to one day and at most half at any lead.
    ratio = min(sd / LEVEL_ERROR_LEARNED_NT, 1.0)
    weight = ratio^2 / (1 + ratio^2) * min((plasma - 180) / 1260, 1.0)
    for j in 1:FORECAST_HOURS
        if equation[j] > value[j]
            value[j] = clamp(value[j] + weight * (equation[j] - value[j]), LOWEST_DST_NT, HIGHEST_DST_NT)
        end
    end
    return value
end

# The hourly Dst value anchors the minute index. With an older anchor, the
# difference between the latest offset and its six-hour mean can persist.
@inline function dst_lag_hours(sd, ages)
    _, _, index, dst = ages
    return iszero(sd) && 0 <= index <= 10 && dst >= 60 ? min(fld(dst, 60), 6) : 0
end

"First-hour calibration above the lowest fitted knot. Preserve every storm threshold."
function dst_lag_distribution(d::ErrorDistribution, lag::Integer, offset, mean_offset)
    0 <= lag <= 6 || throw(ArgumentError("invalid hourly Dst delay"))
    lag == 0 && return d
    v = d.values
    v[1] > first(STORM_LEVELS_NT) || return d
    # Match the single-precision inputs used by the historical replay.
    a, b = Float64(Float32(offset)), Float64(Float32(mean_offset))
    isfinite(a) && isfinite(b) || return d
    drift = (b-a)*(lag-1)/10
    middle = quantile_of(d, .5)
    revised = copy(v)
    for i in 2:length(v)
        z = d.scores[i]
        revised[i] = middle + drift + sign(z)*hypot(v[i]-middle, z*sqrt(lag))
    end
    # A correction that would cross the original lower tail is unsupported.
    revised[2] > v[1] || return d
    return ErrorDistribution(d.scores, revised, d.tail; lower_slope=d.lower_slope)
end

# A missing minute index leaves the last completed Dst measurement as
# the start. The received hourly series becomes final 125 minutes after
# the start of an hour, or 65 minutes after its end.
@inline function index_gap_start(level,ages)
    field, plasma, index, dst = ages
    return index >= STEP_MINUTES * AGE_LIMIT_BINS && 65 <= dst < 125 &&
        max(field,plasma) < dst && Float32(level) <= -50f0
end

function index_gap_point!(point, equation, level, ages)
    index_gap_start(level,ages) || return false
    # Smooth the correction only. Keep the sixth hour's physical response
    # even when it bends sharply between the two neighbouring forecasts.
    residual(h) = point[h] - equation[h]
    candidate = point[6] + (residual(5) - 2 * residual(6) + residual(7)) / 4
    isfinite(candidate) || return false
    candidate = clamp(candidate, LOWEST_DST_NT, HIGHEST_DST_NT)
    (candidate == point[6] || changes_storm_class(point[6],candidate)) && return false
    point[6] = candidate
    point[8] = min(point[8],candidate)
    return true
end

"""
    forecast(model, history, issue; known=known_at(issue), widths=ones(8), wind_run=WindRun(model.equation, history), workspace=Workspace(), plasma_recovery=false, station_model=nothing, plasma_relaxation=false, dst_lag=false, station_response=false, ground_model=nothing, index_gap=false, plasma_partition=false, delay_consensus=false, plasma_injection=false, index_trend=false, silence_alignment=false, dst_offset=false, ground_decline=false, short_decline=false, estimated_dst=false)

Forecast for the seven hours after minute `issue` of the history, from the data in `known`. `widths[1:7]` stretch
the hourly distributions around their medians. `widths[8]` adjusts the 90% range of their minimum around
its own median, as far as the hourly distributions allow. See [`RangeControl`](@ref).
A start value that states a large standard error (`known.level_error`) widens the ranges of all hours.
Set `estimated_dst=true` if the same error applies to an estimated hourly Dst when it supplies the start.
Widths and standard errors that yield indistinguishable or nonfinite quantile knots raise an `ArgumentError`.
Reuse a `wind_run` only with its original equation, time axis and unchanged wind measurements.
Rebuild the run after any in-place changes to those arrays.
With `plasma_recovery=true`, a fitted model applies an experimental point correction for
stale plasma during a rapid storm fall. Its identity gains the suffix `+plasma-recovery`.
The plasma adjustment leaves ranges, odds, expected minimum and equation-only fallback unchanged.

With `plasma_relaxation=true`, a separate experimental correction gives a one-sixth
share to the Burton equation at hours two to five in storms with weak driving, fresh
field and index, and plasma older than 30 hours. This can also lower the expected
minimum. The identity gains the suffix `+plasma-relaxation`.

With `dst_lag=true`, the first-hour distribution of a fitted model can account
for delayed hourly Dst when the minute index has zero reported error and is at
most ten minutes old. Only quantiles above the lowest knot are recalibrated,
and only if that knot is above −50 nT. Storm probabilities and point forecasts
remain unchanged. The identity gains the suffix `+dst-lag`.

With `station_response=true`, a fitted model can adjust points for hours five to
seven using recent pressure during strong driving and a fresh station estimate.
Above the largest station standard error in training (18.541033 nT in Float32),
the error still widens the ranges but the pressure adjustment is disabled.
With a `station_model` it also blends the first hour when the field is more than
seven hours late and the station level exceeds −50 nT. With a fresh zero-error
index and late hourly Dst, a predicted crossing of −50 nT can instead give the
second equation a share at that lead. Hour two keeps its original point if
plasma trails the field by at least three hours. This experimental option
leaves ranges and probabilities unchanged.

With a `ground_model`, the first-hour point can use recent index changes and
hourly Dst offsets when plasma is over 30 hours old. This experimental fit
requires a current hourly Dst, field and zero-error index at most ten minutes
old, a level in (−100, −50] nT and an initial first-hour point above −100 nT.
Files trained with `--activity` also require `plasma_relaxation=true`. The
second hour then uses recent ground variability at levels of −50 nT or lower.
This two-hour option preserves the storm threshold classifications at both hours. Neither
fit changes the ranges or probabilities. Use the fit only from its first
eligible UTC issue.

With `plasma_partition=true` and `plasma_relaxation=true`, a fitted
model can adjust the seventh hour during the same weak driving. This also
requires a current hourly Dst and zero reported index error. The fixed
weights use data through 2013. Issue from 2014-01-01 00:00 UTC. The nominal
fifth percentile controls the adjustment, independent of `widths`. A change
of storm class cancels the adjustment. The minimum can fall. Intervals and
odds are unchanged. This option is experimental.

With `delay_consensus=true`, a fitted model can adjust hours two and
three during an explicitly delayed wind feed. The two wind cutoffs must
coincide, both measurements must be more than ten minutes old, and the
index must be fresh with zero reported error. Use only for starts in
(−150, −50] nT. A move toward persistence and four physical estimates
requires all five to be on the same side of the point and support from
the ground trend. The newest wind must be at most two hours old, or the
delivery cutoff at least twelve hours behind its estimated arrival at Earth.
Intermediate delays leave the points unchanged. Only the minimum
may change with the hourly points. Probabilities and intervals stay
fixed. This is a development option for issues from 2014-01-01 UTC.

With `plasma_injection=true`, a fitted model can lower hours two and
three during a severe fall with a current magnetic field, a fresh index
and explicitly delayed plasma more than 30 hours old. The correction
requires a sustained southward field and excess injection supported by
the ground measurements. An hourly point can cross a warning threshold
only if the seven-hour minimum was already at or below it. This option
leaves probabilities and intervals fixed. Use it for development only
from 2014-01-01 UTC.

With `index_gap=true`, a fitted model can smooth its sixth-hour point
correction during a minute-index outage. This requires a starting level at
or below −50 nT, no minute index in five days, an hourly Dst age of at
least 65 and less than 125 minutes, and newer field and plasma readings.
The correction at hour six takes weights 1/4, 1/2 and 1/4 on the differences
between points and the storm equation at hours five to seven. It never
crosses a storm threshold. The expected minimum may fall. Intervals and
probabilities stay fixed. This is an experimental development option.

With `index_trend=true` and `index_gap=true`, a fitted model also
smooths residuals at hours five and six. A bounded three-hour trend
contributes only if it agrees with the error over the latest observed
hour. The change preserves hourly and minimum warning classes from
the index-gap forecast. The lower point can reduce the minimum. Odds
and intervals are unchanged. This development option requires an
issue on or after 2014-01-01 UTC.

With `dst_offset=true`, a fitted model updates the first three point
forecasts during a two- to six-hour delay of hourly Dst. It uses
a current minute index, current wind and the last available offsets
between the two indices. The adjustment requires a storm start at or
below −50 nT. Estimated indices and nonzero station errors are excluded.
The development option preserves warning classes and leaves the ranges
and odds unchanged. It is available from 2014-01-01 UTC.

With `silence_alignment=true`, a fitted model compares two forecasts for
the same future hours during a simultaneous interruption of all feeds.
Use only when the field and plasma cutoffs in `known` still refer to the
last successful poll, which had a five-minute wind delay. The option
requires a full hour without a ground update and waits until the last
wind measurement should have reached Earth. Both starting estimates must
exceed −100 nT. The correction preserves warning classes, ranges and
probabilities. The predicted minimum may fall. This development option
requires an issue on or after 2014-01-01 UTC.

With `ground_decline=true`, a fitted model can lower points for the
first three hours when the wind receipt cutoff is at least 30 minutes
old. The index must be at most ten minutes old and the hourly Dst
less than an hour old. Use only from 2014-01-01 UTC. A fall over
three ground windows and the last one-hour equation error must
support a faster decline. Hourly and minimum warning classes, ranges
and probabilities are preserved. The minimum itself can fall.
This development option adds `+ground-decline` to the identity.

With `short_decline=true`, a fitted model can lower the first three
hourly points during an interruption of both wind feeds. The latest
five-minute reading must confirm a decline over ten and fifteen
minutes. The starting value must exceed −50 nT, and a point at or
below −100 nT stays fixed. This option runs after `ground_decline`
if both are enabled. It preserves the same warning classes, ranges
and probabilities and adds `+short-decline` to the identity. Use
only from 2014-01-01 UTC.

With an optional `station_model`, a complete wind outage and a fresh station estimate
allow a separate first-hour point forecast. The optional `--carry` fit also updates
the second hour for starts at or below −50 nT if its storm classification stays the same.
Either point can lower the predicted minimum. Probabilities and intervals retain their
independently trained values. Use a model available by the time of issue. Missing inputs
or station errors outside (0, 18.541033] nT at training precision disable the regression.
"""
Base.@noinline function forecast(m::StormModel, h::StormHistory, issue::Integer; known::KnownUntil=known_at(issue), widths::AbstractVector{<:Real}=ones(TARGET_COUNT),
                  wind_run::WindRun=WindRun(m.equation, h), workspace::Workspace=Workspace(), plasma_recovery::Bool=false,
                  station_model::Union{Nothing,StationModel}=nothing, plasma_relaxation::Bool=false, dst_lag::Bool=false, station_response::Bool=false,
                  ground_model::Union{Nothing,GroundModel}=nothing, index_gap::Bool=false, plasma_partition::Bool=false, delay_consensus::Bool=false, plasma_injection::Bool=false, index_trend::Bool=false, silence_alignment::Bool=false, dst_offset::Bool=false,
                  ground_decline::Bool=false, short_decline::Bool=false, estimated_dst::Bool=false,quiet::Union{Nothing,QuietRequest}=nothing)
    return first(forecast_and_level(m,h,issue;known,widths,wind_run,workspace,plasma_recovery,
        station_model,plasma_relaxation,dst_lag,station_response,ground_model,index_gap,plasma_partition,delay_consensus,plasma_injection,index_trend,silence_alignment,dst_offset,ground_decline,short_decline,estimated_dst,quiet))
end

# Return the level used to build level_minus_dst, before the display
# cap. Both entry points use a single preparation and forecast.
function forecast_and_level(m::StormModel,h::StormHistory,issue::Integer;
                            known::KnownUntil=known_at(issue),widths::AbstractVector{<:Real}=ones(TARGET_COUNT),
                            wind_run::WindRun=WindRun(m.equation,h),workspace::Workspace=Workspace(),kwargs...)
    s = prepare!(workspace, h, m.equation, wind_run, issue, known; fitted_inputs=!isempty(m.corrections))
    predict_wind!(workspace, m, s)
    f = complete_forecast(m,h,wind_run,s,widths,workspace;kwargs...)
    return f,s.level
end

const CURRENT_LIMIT_MINUTES = 6 * 60

"""
    forecast_if_current(model, history, issue; known=known_at(issue), kwargs...)

Return a [`StormForecast`](@ref) only if at least one usable observation is
at most six hours old. Otherwise return `nothing`, meaning that no forecast
should be issued. Missing data and a quiet forecast have different meanings.

Use the end of the newest available Bz bin, the end of the last reported
Dst hour, or the newest minute index bin if the index can be placed on the
Dst scale. Plasma alone cannot supply a storm level. As in [`forecast`](@ref),
`issue` is in minutes from the history origin and `known` limits receipts.
All remaining keywords go to `forecast` when a forecast can be issued.
"""
function forecast_if_current(m::StormModel, h::StormHistory, issue::Integer;
                             known::KnownUntil=known_at(issue), kwargs...)
    current_inputs(h,issue,known) || return nothing
    # The quiet-level fit also needs older observations inside the original limits.
    return forecast(m,h,Int(issue);known,kwargs...)
end

function current_inputs(h::StormHistory, issue::Integer, known::KnownUntil)
    0 <= issue <= typemax(Int) || throw(ArgumentError("issue must be a nonnegative minute"))
    check_history_shape(h)
    t = Int(issue)
    k = newest_known(h, known, t)
    earliest = t - CURRENT_LIMIT_MINUTES
    # The missing-bin marker is zero, which might itself lie in the last six hours.
    return (k.field != NO_DATA && STEP_MINUTES * k.field >= earliest) ||
             (k.hour != NO_HOUR && 60 * (k.hour + 1) >= earliest) ||
             (k.index != NO_DATA && STEP_MINUTES * k.index >= earliest &&
              isfinite(storm_level(h,k).level))
end

"The forecast from the state `s` and the predicted driving and pressure that lie in the workspace."
function complete_forecast(m::StormModel, h::StormHistory, wind_run::WindRun, s::IssueState, widths::AbstractVector{<:Real}, ws::Workspace; plasma_recovery::Bool=false,
                           station_model::Union{Nothing,StationModel}=nothing, plasma_relaxation::Bool=false, dst_lag::Bool=false, station_response::Bool=false,
                           ground_model::Union{Nothing,GroundModel}=nothing, index_gap::Bool=false, plasma_partition::Bool=false, delay_consensus::Bool=false, plasma_injection::Bool=false, index_trend::Bool=false, silence_alignment::Bool=false, dst_offset::Bool=false,
                           ground_decline::Bool=false, short_decline::Bool=false, estimated_dst::Bool=false,quiet::Union{Nothing,QuietRequest}=nothing)
    short_decline && isempty(m.corrections) &&
        throw(ArgumentError("short decline requires a fitted model"))
    ground_decline && isempty(m.corrections) &&
        throw(ArgumentError("ground decline requires a fitted model"))
    dst_offset && isempty(m.corrections) &&
        throw(ArgumentError("Dst offset correction requires a fitted model"))
    silence_alignment && isempty(m.corrections) &&
        throw(ArgumentError("silence alignment requires a fitted model"))
    index_trend && (!index_gap || isempty(m.corrections)) &&
        throw(ArgumentError("index trend requires index_gap=true and a fitted model"))
    plasma_injection && isempty(m.corrections) &&
        throw(ArgumentError("plasma injection requires a fitted model"))
    delay_consensus && isempty(m.corrections) &&
        throw(ArgumentError("delay consensus requires a fitted model"))
    if !isnothing(quiet) && (isempty(m.quantiles) || isempty(m.corrections))
        throw(ArgumentError("quiet feedback requires a fitted model"))
    end
    plasma_partition && !plasma_relaxation &&
        throw(ArgumentError("plasma partition requires plasma relaxation"))
    Base.require_one_based_indexing(widths)
    length(widths) == TARGET_COUNT && all(w -> 0 < Float64(w) < Inf, widths) || throw(ArgumentError("$TARGET_COUNT positive widths are needed"))
    present = zero_at(s.zero, s.issue); main_inputs!(ws, h, m.equation, wind_run, s, m.spread, m.hourly_curve)
    run = copy(ws.runs.base); equation = run[1:FORECAST_HOURS]; value = copy(run)
    x = view(ws.inputs.values, 1:ws.inputs.count)
    # The range trees were fitted to columns saved after each stage in
    # Float32. Reproduce those inputs separately from the live point values.
    fitted = isempty(m.quantiles) ? nothing : Float32.(run)
    if !isempty(m.corrections)
        checked_tree_inputs(x)
        for k in 1:TARGET_COUNT
            correction = evaluate_on_checked_row(m.corrections[k],x)
            value[k] += correction
            if !isnothing(fitted)
                fitted[k] += correction
                isfinite(fitted[k]) || throw(ArgumentError("invalid fitted point forecast"))
            end
        end
    end
    for k in 1:FORECAST_HOURS
        value[k] += opinion_weight(m.second, k, s.level - present) * (ws.second[k] - value[k])
    end
    if !isnothing(fitted)
        depth = Float64(Float32(s.level)) - Float32(present)
        for k in 1:FORECAST_HOURS
            other = Float64(Float32(ws.second[k]))
            fitted[k] += opinion_weight(m.second, k, depth) * (other - fitted[k])
        end
        # Use the same Float32 values as final.f32, before clipping,
        # optional corrections or any feedback from earlier issues.
        if !isnothing(quiet)
            quiet.raw = ntuple(k->Float64(fitted[k]),FORECAST_HOURS)
        end
        clamp!(fitted, LOWEST_DST_NT, HIGHEST_DST_NT)
        fitted[end] = minimum(fitted)
    end
    clamp!(value, LOWEST_DST_NT, HIGHEST_DST_NT)
    value[end] = min(value[end], minimum(view(value, 1:FORECAST_HOURS)))
    low = similar(value); middle = similar(value); high = similar(value); odds = zeros(length(STORM_LEVELS_NT), TARGET_COUNT); distributions = Vector{ErrorDistribution}(undef, TARGET_COUNT)
    # DstNow can estimate a completed hour from fewer than the five
    # bins required for an index offset. Its reported error then belongs
    # to the hourly start. Count it once even if both inputs are present.
    source = start_source(s)
    hourly_error = estimated_dst && source === :dst
    if isempty(m.quantiles)
        station = source === :index || hourly_error ? unlearned_level_error(s.known) : 0.0
        uncertain = hypot(station, old_level_error(s, source))
    else
        uncertain = isfinite(s.storm.level) || hourly_error ? unlearned_level_error(s.known) : 0.0
    end
    ages = elapsed_minutes(s.issue, s.known)
    use_lag = dst_lag && !isempty(m.quantiles)
    factor = Float64(widths[TARGET_COUNT])
    for k in 1:TARGET_COUNT
        size_nt = storm_size(k, s.level - present, run[k] - present, ws.runs.spread[k], ws.runs.spread[FORECAST_HOURS])
        tree_value = isnothing(fitted) ? value[k] : fitted[k]
        width = k == TARGET_COUNT ? 1. : Float64(widths[k])
        d = error_distribution(m, x, k, value[k], present, s.level, size_nt, width, tree_value)
        if k == TARGET_COUNT
            factor = minimum_width(factor,d,uncertain)
        end
        d = with_added_error(d, uncertain)
        if k == 1 && use_lag && isfinite(s.storm.level)
            lag = dst_lag_hours(s.known.level_error, ages)
            d = dst_lag_distribution(d, lag, s.storm.offset, s.storm.mean_offset)
        end
        distributions[k] = d
        low[k] = clamp(quantile_of(d, 0.05), LOWEST_DST_NT, HIGHEST_DST_NT); middle[k] = clamp(quantile_of(d, 0.5), LOWEST_DST_NT, HIGHEST_DST_NT); high[k] = clamp(quantile_of(d, 0.95), LOWEST_DST_NT, HIGHEST_DST_NT)
        for (i, limit) in enumerate(STORM_LEVELS_NT); odds[i, k] = probability_below(d, limit); end
    end
    knots = controlled_grid(distributions,factor)
    for (i,x) in enumerate(STORM_LEVELS_NT)
        odds[i,end] = crossing_probability(distributions,knots,x)
    end
    low[end] = lowest_limit(distributions, low, 0.05, knots)
    middle[end] = lowest_limit(distributions, middle, 0.5, knots)
    high[end] = lowest_limit(distributions, high, 0.95, knots)
    if factor != 1
        # Retain the unprojected, width-adjusted eighth fit alongside
        # the reported curve. Its variance includes the independent
        # starting error once. Arbitrary crossing queries use the same
        # knots as the three reported quantiles and four alert levels.
        raw = distributions[end]
        mid = quantile_of(raw,.5)
        distributions[end] = ErrorDistribution(raw.scores,mid .+ factor .* (raw.values .- mid),raw.tail)
    end
    identity = m.identity
    instant = h.origin + Minute(s.issue)
    if !isnothing(m.wind_gap)
        instant >= m.wind_gap.available ||
            throw(ArgumentError("wind gap fit is unavailable at this issue"))
    end
    initial = ntuple(k->value[k],FORECAST_HOURS)
    if plasma_recovery && !isempty(m.corrections)
        identity *= "+plasma-recovery"
        if isfinite(s.storm.level)
            # Use the same two cutoffs as dst_change_1 in the fit.
            change = current_dst(h, s.issue, s.known, s.level) - issue_hour(h, s.issue, s.known, 1)
            plasma_recovery!(value, equation, s.level, s.known.level_error, ages, change)
        end
    end
    if plasma_relaxation && !isempty(m.corrections)
        identity *= "+plasma-relaxation"
        if isfinite(s.storm.level) && use_relaxation(s.level,s.now.driver,ages)
            mix_relaxation!(value,burton_relaxing(ws.window,s.now,s.level))
        end
    end
    response = station_response && !isempty(m.quantiles) && !isempty(m.corrections)
    if response && isfinite(s.storm.level) && predicted_crossing(value,s.level,s.known.level_error,ages)
        # Use the measured level and predicted hourly driving, as in the
        # independent historical reference. Keep the original second run.
        driving = [isfinite(e) ? e : QUIET_FIELD_MV_M for e in ws.hours]
        reference = run_second!(similar(ws.second), ws.window, s.now, s.level; driving,curve=m.hourly_curve)
        mix_crossing!(value,reference,ages)
    elseif response && isfinite(s.storm.level) &&
           station_driving(s.level, s.now.driver, s.known.level_error, ages)
        weight = station_pressure_weight(ws.window)
        if !iszero(weight)
            for k in 5:FORECAST_HOURS
                # Widths from a range controller must never move a point.
                nominal = distributions[k]
                if widths[k] != 1
                    scale = storm_size(k, s.level-present, run[k]-present, ws.runs.spread[k], ws.runs.spread[FORECAST_HOURS])
                    original = error_distribution(m, x, k, value[k], present, s.level, scale, 1., fitted[k])
                    nominal = with_added_error(original, uncertain)
                end
                station_pressure!(value, k, weight, quantile_of(nominal,.5), quantile_of(nominal,.05))
            end
        end
    end
    if !isnothing(station_model) && !isempty(m.corrections)
        station_point!(value,station_model,instant,s.level,ages,x; partial=response)
        identity *= "+station-" * station_model.checksum[1:16]
    end
    if !isnothing(ground_model) && !isempty(m.corrections)
        ground_point!(value,ground_model,h,s.issue,s.level,s.known.level_error,ages;plasma_relaxation)
        identity *= "+ground-" * ground_model.checksum[1:16]
    end
    use_lag && (identity *= "+dst-lag")
    response && (identity *= "+station-response")
    if index_gap && !isempty(m.corrections)
        index_gap_point!(value,equation,s.level,ages)
        identity *= "+index-gap"
        if index_trend
            instant >= INDEX_TREND_AVAILABLE ||
                throw(ArgumentError("index trend is unavailable before 2014 UTC"))
            identity *= "+index-trend"
            if index_gap_start(s.level,ages)
                err,change = INDEX_TREND_COLUMNS()
                index_trend_point!(value,equation,s.level,ages,x[err],x[change])
            end
        end
    end
    if plasma_partition && !isempty(m.quantiles) && !isempty(m.corrections)
        instant >= PLASMA_PARTITION_AVAILABLE ||
            throw(ArgumentError("plasma partition weights are unavailable before 2014 UTC"))
        identity *= "+plasma-partition"
        if isfinite(s.storm.level) && use_partition(s.level,s.now.driver,s.known.level_error,ages)
            # Use the same nominal tail as the replay, even if an online
            # width has been requested for the displayed range.
            lower = low[7]
            if widths[7] != 1
                scale = storm_size(7,s.level-present,run[7]-present,ws.runs.spread[7],ws.runs.spread[7])
                nominal = error_distribution(m,x,7,value[7],present,s.level,scale,1.,fitted[7])
                lower = quantile_of(nominal,.05)
            end
            driving = [isfinite(e) ? e : QUIET_FIELD_MV_M for e in ws.hours]
            reference = run_second!(similar(ws.second),ws.window,s.now,s.level;driving,curve=m.hourly_curve)
            partition_point!(value,h,s.known.field,s.known.index,s.level,lower,reference[7],ages[3])
        end
    end
    if !isnothing(quiet)
        quiet.shifts = quiet_shifts(quiet.history,instant,ages,something(quiet.cutoff,instant))
        quiet_point!(value,equation,ws.runs.spread,s.level,s.now.driver,ages,quiet.shifts)
        identity *= "+quiet-bias"
    end
    if delay_consensus
        instant >= DELAY_CONSENSUS_AVAILABLE ||
            throw(ArgumentError("delay consensus is unavailable before 2014 UTC"))
        identity *= "+delay-consensus"
        if isfinite(s.storm.level) && delayed_wind(s.issue,s.limits,ages,s.level,s.known.level_error)
            traces = delay_trajectories(ws.window,s.now,s.level,ws.hours)
            lag = s.issue - STEP_MINUTES*s.limits.field
            delay_consensus!(value,traces,s.level,ages[1],s.now.driver,s.now.travel_minutes,
                             lag,delay_changes(h,s))
        end
    end
    if plasma_injection
        instant >= PLASMA_INJECTION_AVAILABLE ||
            throw(ArgumentError("plasma injection is unavailable before 2014 UTC"))
        identity *= "+plasma-injection"
        if isfinite(s.storm.level) && plasma_injection_start(s.issue,s.limits,ages,s.level,s.known.level_error)
            inputs = map(k->x[k],INJECTION_COLUMNS())
            traces = delay_trajectories(ws.window,s.now,s.level,ws.hours)
            plasma_injection!(value,traces,s.level,inputs)
        end
    end
    if !isnothing(m.wind_gap) && isfinite(s.storm.level)
        wind_gap_point!(value,initial,m.wind_gap,s.known.level_error,ages,x,m.second,s.level-present)
    end
    if dst_offset
        instant >= DST_OFFSET_AVAILABLE ||
            throw(ArgumentError("Dst offset correction is unavailable before 2014 UTC"))
        identity *= "+dst-offset"
        if !estimated_dst && isfinite(s.storm.level)
            dst_offset_point!(value,s.level,ages,s.known.level_error,s.now.driver,
                              s.storm.offset,s.storm.mean_offset)
        end
    end
    if silence_alignment
        instant >= SILENCE_ALIGNMENT_AVAILABLE ||
            throw(ArgumentError("silence alignment is unavailable before 2014 UTC"))
        identity *= "+silence-alignment"
        gap = silence_minutes(s.issue,s.limits,ages,s.level,s.now.driver,s.now.travel_minutes)
        if gap>0 && instant-Minute(gap)>=SILENCE_ALIGNMENT_AVAILABLE
            # Reissue from identical absolute receipt limits. Do not
            # reuse the caller's workspace, adaptive widths or quiet
            # feedback from the later issue. Alignment is off by default.
            previous = forecast(m,h,s.issue-gap;known=s.limits,wind_run,
                                plasma_recovery,station_model,station_response,ground_model,
                                plasma_relaxation,plasma_partition,dst_lag,estimated_dst,dst_offset)
            align_silence!(value,equation,previous,gap,s.level,s.now.driver)
        end
    end
    if ground_decline
        instant >= GROUND_DECLINE_AVAILABLE ||
            throw(ArgumentError("ground decline is unavailable before 2014 UTC"))
        identity *= "+ground-decline"
        if !estimated_dst && source===:index && ground_decline_start(s.issue,s.limits,ages,s.known.level_error)
            changes = map(k->x[k],GROUND_DECLINE_COLUMNS())
            ground_decline_point!(value,s.level,changes)
        end
    end
    if short_decline
        instant >= GROUND_DECLINE_AVAILABLE ||
            throw(ArgumentError("short decline is unavailable before 2014 UTC"))
        identity *= "+short-decline"
        if !estimated_dst && source===:index &&
                short_decline_start(s.issue,s.limits,ages,s.known.level_error,s.level,s.now.travel_minutes)
            short_decline_point!(value,h,s.known.index)
        end
    end
    return StormForecast(instant, identity, clamp(s.level, LOWEST_DST_NT, HIGHEST_DST_NT), value[1:FORECAST_HOURS], value[end], low, middle, high, odds, equation, copy(ws.hours), ages, distributions, factor, knots,
                         driving_forecast(m,h,s,ws))
end

# Errors with relaxing wind in units of storm_size (training years, storm.jl fallback).
const EQUATION_ONLY_PROBABILITIES = [0.05, 0.25, 0.5, 0.75, 0.95]
const EQUATION_ONLY_ERRORS = [-2.47, -0.96, -0.21, 0.48, 1.71]

"Distribution of the index for one target around the forecast `value` with errors in units of `size_nt`; `width` stretches it around its median. The trees see the depth of the forecast below the `zero` level and its change from the present `level`."
function error_distribution(m::StormModel, x::AbstractVector{Float32}, target::Int, value::Float64, zero::Float64, level::Float64, size_nt::Float64, width::Float64=1.0, tree_value::Real=value)
    if isempty(m.quantiles)
        # The median error of the equation alone is nonzero. Changing the
        # width must leave that bias correction, and hence the median, fixed.
        errors = EQUATION_ONLY_ERRORS
        if width != 1.0
            middle = errors[3]
            errors = middle .+ width .* (errors .- middle)
        end
        return ErrorDistribution(normal_quantile.(EQUATION_ONLY_PROBABILITIES), value .+ size_nt .* errors, 0.2)
    end
    n = length(m.probabilities); q = Vector{Float64}(undef, n)
    inputs = vcat(x, Float32(tree_value) - Float32(zero), Float32(tree_value) - Float32(level))
    checked_tree_inputs(inputs)
    for i in 1:n; q[i] = evaluate_on_checked_row(m.quantiles[target, i],inputs); end
    sort!(q); middle = q[(n+1)÷2]
    # Repair crossings and tied predictions at nominal width. Applying a
    # fixed minimum gap after stretching can shift the median or turn an
    # unrepresentable request into a much wider distribution.
    for i in 1:n; q[i] = middle + m.widening[i] * (q[i] - middle); end
    for i in 2:n; q[i] = max(q[i], q[i-1] + 1e-3); end
    if width != 1.0
        middle = q[(n+1)÷2]
        for i in 1:n; q[i] = middle + width * (q[i] - middle); end
    end
    return ErrorDistribution(normal_quantile.(m.probabilities), value .+ size_nt .* q, m.tail)
end
