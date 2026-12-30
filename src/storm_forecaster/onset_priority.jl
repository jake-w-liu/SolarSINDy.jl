const ONSET_PRIORITY_AVAILABLE = DateTime(2014)

# A new onset must follow twelve consecutive above-threshold hours.
# Each possible onset one to seven hours ahead shares the six most
# recent completed hours. A low estimate there suggests a repeat.
const ONSET_PRIORITY_FIELDS = ("level_minus_dst","dst_min_6","level_error")
onset_columns(names) = map(k->only(findall(==(k),names)),ONSET_PRIORITY_FIELDS)
# Resolve the feature names lazily, once per process. Each live call reads
# only the values produced for its own forecast.
const ONSET_COLUMNS = Base.OncePerProcess(() -> onset_columns(last(input_name_lists())))

function onset_evidence(level, difference, minimum_change, sd, ages, limit)
    all(isfinite,(level,difference,sd)) && sd>=0 && 0<=min(ages[3],ages[4])<=10 || return 0.
    # Preserve the single precision used for the fitted features.
    current = Float32(level)-Float32(difference)
    function weight(delta)
        isfinite(delta) || return 0.
        depth = limit - Float64(current+Float32(delta))
        return iszero(sd) ? Float64(depth>=0) : clamp(depth/(2*Float64(sd)),0.,1.)
    end
    return .875*weight(0.) + .125*weight(minimum_change)
end

function onset_weights(level, inputs, cols, ages)
    a,b,c = cols
    return ntuple(k -> onset_evidence(level,inputs[a],inputs[b],inputs[c],ages,STORM_LEVELS_NT[k]),2)
end

function onset_pair(p50,p100,weights)
    0<=p100<=p50<=1 && all(w -> 0<=w<=1,weights) ||
        throw(ArgumentError("invalid onset priority inputs"))
    # At most halve the odds weight for a repeat. Retain severity order.
    score(p,w) = p/(1+w*(1-p))
    severe = score(p100,weights[2])
    return max(severe,score(p50,weights[1])),severe
end

"""
    forecast_with_onset_priority(model, history, issue; kwargs...)

Experimental ranking from the same inputs as [`forecast_if_current`](@ref).
Return `nothing` for a stale forecast. Otherwise return `(;forecast, priority)`.
The ordinary forecast keeps its original probabilities, ranges and seven-hour
watch. The two rows of `priority` rank possible onsets at −50 and −100 nT for
each of the next seven hours. Compare scores at the same level and lead.

A recent low estimate reduces the priority of a repeat. When the index and
Dst are both over ten minutes old, or the level uncertainty is unavailable,
the ranking uses the original hourly probabilities. The weights, chosen on
development folds through 2013, require an issue on or after 1 January 2014
UTC. The scores have no probability interpretation or automatic cutoff.
This function issues no alerts.
"""
function forecast_with_onset_priority(m::StormModel,h::StormHistory,issue::Integer;
                                      workspace::Workspace=Workspace(),known::KnownUntil=known_at(issue),kwargs...)
    current_inputs(h,issue,known) || return nothing
    f,level = forecast_and_level(m,h,Int(issue);workspace,known,kwargs...)
    f.time >= ONSET_PRIORITY_AVAILABLE ||
        throw(ArgumentError("onset priority weights are unavailable before 2014 UTC"))
    x = view(workspace.inputs.values,1:workspace.inputs.count)
    weights = onset_weights(level,x,ONSET_COLUMNS(),f.ages)
    priority = Matrix{Float64}(undef,2,FORECAST_HOURS)
    for k in 1:FORECAST_HOURS
        priority[1,k],priority[2,k] = onset_pair(f.odds[1,k],f.odds[2,k],weights)
    end
    return (;forecast=f,priority)
end
