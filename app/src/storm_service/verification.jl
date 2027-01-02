# Forecasts issued at full hours are compared with the quick-look values as soon as these are final. The outcomes correct the
# width of the ranges slowly and give the running score that is published with every forecast.

"A forecast issued at a full hour: value, range and what a constant level would have given; `done[k]` once target `k` has been compared."
mutable struct PastForecast
    const issued::DateTime
    const level::Float64
    const value::Vector{Float64}
    const low::Vector{Float64}
    const high::Vector{Float64}
    const done::Vector{Bool}
end
PastForecast(f::SF.StormForecast) = PastForecast(f.time, f.level, vcat(f.hourly, f.lowest), copy(f.low), copy(f.high), fill(false, SF.TARGET_COUNT))

"One comparison: time of issue, target (1 to 7 hours, 8 for the lowest hour), forecast, range, level at issue and outcome."
struct Comparison
    issued::DateTime
    target::Int
    value::Float64
    low::Float64
    high::Float64
    level::Float64
    outcome::Float64
end

const SCORE_DAYS = 30
const KEEP_FORECASTS = Day(5)          # quick-look values that come later than this are not used any more

"Final quick-look value of the hour that begins at `hour`; `NaN` while it is not final."
function final_value(quick::DstNow.QuickLookStore, hour::DateTime, at::DateTime=typemax(DateTime); received_by::DateTime=at)
    value, seen = get(quick.values, hour, (NaN, NEVER))
    return isfinite(value) && min(seen, at) - hour >= Minute(FINAL_AFTER_MIN) && receipt_time(quick, hour) <= received_by ? value : NaN
end

"Compares the past forecasts with new final values. Returns the new comparisons, in the order of the hours."
function compare!(past::Dict{DateTime,PastForecast}, control::SF.RangeControl, quick::DstNow.QuickLookStore, now::DateTime; received_by::DateTime=now)
    new = Comparison[]
    for issued in sort!(collect(keys(past)))
        if now - issued > KEEP_FORECASTS
            delete!(past, issued)
            continue
        end
        f = past[issued]; outcomes = [final_value(quick, issued + Hour(k - 1), now; received_by) for k in 1:SF.FORECAST_HOURS]; push!(outcomes, all(isfinite, outcomes) ? minimum(outcomes) : NaN)
        for k in 1:SF.TARGET_COUNT
            (f.done[k] || !isfinite(outcomes[k])) && continue
            SF.learn!(control, k, f.low[k], f.high[k], outcomes[k]); f.done[k] = true
            push!(new, Comparison(issued, k, f.value[k], f.low[k], f.high[k], f.level, outcomes[k]))
        end
        all(f.done) && delete!(past, issued)
    end
    return new
end

"The result can count only after the last hour of its target has matured, also when the clock was set back."
in_score(c::Comparison, now::DateTime) = now - Day(SCORE_DAYS) <= c.issued &&
    c.issued + Hour(min(c.target, SF.FORECAST_HOURS) - 1) + Minute(FINAL_AFTER_MIN) <= now

"Scores of the last $SCORE_DAYS days for each forecast hour."
function running_score(c::AbstractVector{Comparison}, now::DateTime)
    rms(x) = sqrt(sum(abs2, x) / length(x))
    return map(1:SF.FORECAST_HOURS) do k
        x = [a for a in c if a.target == k && in_score(a, now)]
        isempty(x) && return (hour=k, forecasts=0, rms_error_nt=nothing, rms_error_of_constant_level_nt=nothing, share_in_range=nothing)
        (hour=k, forecasts=length(x), rms_error_nt=tenth(rms([a.value - a.outcome for a in x])), rms_error_of_constant_level_nt=tenth(rms([a.level - a.outcome for a in x])), share_in_range=round(count(a -> a.low <= a.outcome <= a.high, x) / length(x), digits=3))
    end
end
tenth(x::Real) = isfinite(x) ? round(Float64(x), digits=1) : nothing

# ---- on disk -------------------------------------------------------------------------------------------------------------
"Range widths, open forecasts, the alert level and the notices of the outlook as JSON."
save_state(path, control::SF.RangeControl, past, alert, notices=()) = replace_file(path) do io
    JSON.json(io, (log_width=control.log_width, past=[(issued=string(f.issued), level=f.level, value=f.value, low=f.low, high=f.high, done=f.done) for f in values(past)],
        alert=(level=alert.level, since=string(alert.since), recent=[(string(t), lowest, chances...) for (t, lowest, chances) in alert.recent]), notices=collect(notices)))
end
"Reads the state again; a missing or damaged file gives the state of a new service."
function load_state(path; watch_chance::Real=WATCH_CHANCE)
    past = Dict{DateTime,PastForecast}(); isfile(path) || return SF.RangeControl(), past, AlertLevel(watch_chance), Notice[]
    try
        s = JSON.parse(read(path, String)); numbers(x) = Float64[x...]
        for f in s.past; t = DateTime(f.issued); past[t] = PastForecast(t, Float64(f.level), numbers(f.value), numbers(f.low), numbers(f.high), Bool[f.done...]); end
        all(f -> all(==(SF.TARGET_COUNT) ∘ length, (f.value, f.low, f.high, f.done)), values(past)) || throw(ArgumentError("wrong number of targets"))
        all(f -> isfinite(f.level) && all(isfinite, f.value) && all(isfinite, f.low) && all(isfinite, f.high) &&
            all(f.low .<= f.high), values(past)) || throw(ArgumentError("invalid pending forecast"))
        alert = AlertLevel(watch_chance, [(DateTime(x[1]), Float64(x[2]), (numbers(x[3:5])...,)) for x in s.alert.recent], Int(s.alert.level), DateTime(s.alert.since))
        0 <= alert.level <= 4 && all(x -> isfinite(x[2]) && all(p -> 0 <= p <= 1, x[3]), alert.recent) || throw(ArgumentError("invalid alert history"))
        notices = read_notices(get(s, :notices, ()))
        return SF.RangeControl(numbers(s.log_width)), past, alert, notices
    catch e
        e isa InterruptException && rethrow()
        @warn "the state of the storm service cannot be read; it starts anew" path exception = e
        return SF.RangeControl(), Dict{DateTime,PastForecast}(), AlertLevel(watch_chance), Notice[]
    end
end

const COMPARISON_HEADER = "issued,target,value_nt,low_nt,high_nt,level_at_issue_nt,outcome_nt"
comparison_file(folder, issued) = joinpath(folder, "comparisons_$(Dates.format(issued, dateformat"yyyy-mm")).csv")
append_comparisons(folder, new) = foreach(c -> append_lines(comparison_file(folder, c.issued), [join((c.issued, c.target, c.value, c.low, c.high, c.level, c.outcome), ',')]; header=COMPARISON_HEADER), new)
"The comparisons of the last days; lines that cannot be read are left out."
function load_comparisons(folder, now::DateTime)
    out = Comparison[]; places = Dict{Tuple{DateTime,Int},Int}()
    # A 30-day window may reach across February into January.
    for month in firstdayofmonth(Date(now - Day(SCORE_DAYS))):Month(1):Date(now)
        path = comparison_file(folder, month); isfile(path) || continue
        for line in eachline(path)
            f = split(line, ','); length(f) == 7 || continue
            time = tryparse(DateTime, f[1]); target = tryparse(Int, f[2]); x = tryparse.(Float64, f[3:7])
            (time === nothing || target === nothing || !(1 <= target <= SF.TARGET_COUNT) || !all(usable_number, x) || x[2] > x[3]) && continue
            c = Comparison(time, target, x...); in_score(c, now) || continue
            # A retry can repeat the last write after a crash. Count each target once.
            k = get!(places, (time, target), length(out) + 1)
            k > length(out) ? push!(out, c) : (out[k] = c)
        end
    end
    return out
end
