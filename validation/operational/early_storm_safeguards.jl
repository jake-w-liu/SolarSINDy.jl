#!/usr/bin/env julia

# Constants of the legacy operator chosen without recent storms.
#
# The deployed constants were selected with seven storms of 2023-2025 among the development cases
# (inertial_sindy_rate_guard_selection.jl, inertial_sindy_state_inertia_selection.jl and the R0 sweep
# of operational_replay.jl). The Dst mixture is scored on those years. This script repeats the
# selection on the catalogued storms with a minimum Dst* of -100 nT or less that ended before 2019:
# the training storms (1967-2006) and the validation storms (2011-2018). The candidate values, the
# conditions on both groups and the tie rules are those of the deployed selection.
#
# Run from the package root, then pass the output to analog_base_table.jl in SOLARSINDY_SAFEGUARDS_CSV:
#   julia --project=. validation/operational/early_storm_safeguards.jl OUTPUT.csv

using CSV
using DataFrames
using Dates
using Printf
using Statistics

isdefined(@__MODULE__, :run_broad_replay) || include(joinpath(@__DIR__, "operational_broad_replay.jl"))

const EARLY_STORM_END = DateTime(2019, 1, 1)
const EARLY_STORM_R0_GRID = (3.75, 7.5, 15.0, 1e9)       # the values of the deployed sweep
const EARLY_STORM_WEIGHT_GRID = 0.0:0.125:1.0
const EARLY_STORM_BIAS_LIMIT_NT = 10.0
const EARLY_STORM_TIE_NT = 0.01

"Constants with which every safeguard returns the center unchanged."
neutral_safeguards(r0) = merge(LEGACY_SAFEGUARDS, (
    r0_nt_per_h=Float64(r0), max_drop_nt=0.0, extreme_max_drop_nt=0.0, one_hour_weight=1.0,
    h1_quiet_weight=1.0, h1_deepening_weight=1.0, h2_quiet_weight=1.0, h3_quiet_weight=1.0,
    extreme_max_h=0.0,
))

_rms(errors) = sqrt(mean(abs2, errors))
_centers(d, s) = _apply_legacy_safeguards.(d.center, d.latest, d.step, d.rate, Ref(s))
_step_rmse(d, center, split, h) = (m = (d.split .== split) .& (d.step .== h); _rms(center[m] .- d.obs[m]))
_mean_rmse(d, center, split) = mean(_step_rmse(d, center, split, h) for h in LEADS)

"Error and bias at 6 h where Dst was falling by more than 15 nT/h and the target was below -100 nT."
function _deep(d, center, split)
    m = (d.split .== split) .& (d.step .== 6) .& (d.rate .< MAIN_RATE) .& (d.obs .< -100.0)
    any(m) || error("no deep six-hour rows in the $split storms")
    residual = d.obs[m] .- center[m]
    return (bias=mean(residual), rmse=_rms(residual))
end

"The smaller error of persistence and of the earlier SINDy core, which every candidate must beat."
_reference(d, split, h) = min(_step_rmse(d, d.latest, split, h), _step_rmse(d, d.core, split, h))
_beats(d, center, h) = all(_step_rmse(d, center, s, h) < _reference(d, s, h) for s in ("train", "val"))

"""
    select_early_storm_safeguards(cases) -> NamedTuple

`cases(r0)` returns the replayed storm rows for one recovery constant, with the columns `split`,
`step`, `obs`, `latest`, `rate`, `core` and `center`, the center before any safeguard.
"""
function select_early_storm_safeguards(cases)
    tables = Dict(r0 => cases(r0) for r0 in EARLY_STORM_R0_GRID)
    for r0 in EARLY_STORM_R0_GRID
        @printf("R0 = %-7g mean RMSE [nT] train %.3f validation %.3f\n", r0,
                _mean_rmse(tables[r0], tables[r0].center, "train"),
                _mean_rmse(tables[r0], tables[r0].center, "val"))
    end
    r0 = argmin(r -> _mean_rmse(tables[r], tables[r].center, "val"), EARLY_STORM_R0_GRID)
    d = tables[r0]
    s = neutral_safeguards(r0)

    # Keep the latest Dst in an extreme storm only if that lowers the error in the early storms.
    extreme = (d.latest .<= EXTREME_INERTIA_DST_NT) .& (d.step .<= EXTREME_INERTIA_MAX_H)
    groups = [extreme .& (d.split .== g) for g in ("train", "val")]
    helps = all(_rms(d.latest[m] .- d.obs[m]) < _rms(d.center[m] .- d.obs[m]) for m in groups if any(m))
    println("rows at or below $(EXTREME_INERTIA_DST_NT) nT: ", count.(groups), "; keep the latest Dst there: ", helps)
    helps && any(extreme) && (s = merge(s, (extreme_max_h=Float64(EXTREME_INERTIA_MAX_H),)))

    base = _centers(d, s)
    best = nothing
    passing = 0
    for factor in 0.2:0.025:0.4, drop in (30.0, 40.0, 50.0), extreme_drop in (70.0, 80.0, 100.0, 120.0),
        extreme_rate in (-40.0, -50.0, -60.0)

        t = merge(s, (factor=Float64(factor), max_drop_nt=drop, extreme_max_drop_nt=extreme_drop,
                      extreme_rate_nt_per_h=extreme_rate))
        c = _centers(d, t)
        all(("train", "val")) do g
            deep = _deep(d, c, g)
            abs(deep.bias) <= EARLY_STORM_BIAS_LIMIT_NT && deep.rmse <= _deep(d, base, g).rmse &&
                _mean_rmse(d, c, g) <= _mean_rmse(d, base, g)
        end || continue
        passing += 1
        key = (_mean_rmse(d, c, "val"), _deep(d, c, "val").rmse, t.factor, drop, extreme_drop, extreme_rate)
        (best === nothing || key < best[1]) && (best = (key, t))
    end
    best === nothing && error("no rate projection passes on the early storms")
    s = best[2]
    println("rate projection: $passing of 324 candidates pass")

    one_hour = [(_step_rmse(d, c, "val", 1), w) for w in EARLY_STORM_WEIGHT_GRID
                for c in (_centers(d, merge(s, (one_hour_weight=w,))),) if _beats(d, c, 1)]
    isempty(one_hour) && error("no one-hour weight passes on the early storms")
    s = merge(s, (one_hour_weight=minimum(one_hour)[2],))

    # Each state weight acts at one step, so the steps can be scored separately.
    function scored(h, changes)
        c = _centers(d, merge(s, changes))
        return _beats(d, c, h) ? _step_rmse(d, c, "val", h) : Inf
    end
    W = EARLY_STORM_WEIGHT_GRID
    first_hour = Dict((q, a) => scored(1, (h1_quiet_weight=q, h1_deepening_weight=a)) for q in W, a in W)
    second = Dict(q => scored(2, (h2_quiet_weight=q,)) for q in W)
    third = Dict(q => scored(3, (h3_quiet_weight=q,)) for q in W)
    sixth = scored(6, (;))
    scores = [(first_hour[(q1, a1)] + second[q2] + third[q3] + sixth, q1, a1, q2, q3)
              for q1 in W, a1 in W, q2 in W, q3 in W]
    lowest = minimum(first, scores)
    isfinite(lowest) || error("no state weights pass on the early storms")
    tied = filter(x -> x[1] <= lowest + EARLY_STORM_TIE_NT, vec(scores))
    chosen = first(sort(tied; by=x -> (-x[2], -(x[2] + x[3] + x[4] + x[5]), -x[4], -x[5], -x[3], x[1])))
    return merge(s, (h1_quiet_weight=chosen[2], h1_deepening_weight=chosen[3],
                     h2_quiet_weight=chosen[4], h3_quiet_weight=chosen[5]))
end

"Replay the early storms once and return the function that gives their rows for one R0."
function early_storm_cases()
    selected = select_broad_storms(load_storm_catalog())
    selected = selected[in.(String.(selected.split), Ref(("train", "val"))), :]
    ends = _parse_broad_datetime.(selected.recovery_end_time)
    maximum(ends) < EARLY_STORM_END || error("an early storm ends after $EARLY_STORM_END")
    core = load_operational_core(OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION)
    earlier = load_operational_core(OPERATIONAL_SINDY_CORE_MODEL_VERSION)
    ridge(v) = read_inertial_sindy_calibration(operational_calibration_artifacts(v).point_csv)
    cal, earlier_cal = ridge(OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION), ridge(OPERATIONAL_SINDY_CORE_MODEL_VERSION)
    archive = _load_replay_archive(minimum(year, _parse_broad_datetime.(selected.onset_time)) - 1, maximum(year, ends))
    println(nrow(selected), " storms, ", minimum(_parse_broad_datetime.(selected.onset_time)), " to ", maximum(ends))
    return function (r0)
        parts = DataFrame[]
        for row in eachrow(selected)
            storm = _storm_from_row(row)
            rows = replay_operational_storm(
                storm, core, cal, earlier, earlier_cal, archive.lookup; r0=r0,
                replay_inputs=archive.inputs, apply_rate_guard=false, safeguards=neutral_safeguards(r0),
            )
            rows[!, :split] .= storm.split
            push!(parts, rows)
        end
        rows = reduce(vcat, parts)
        return (split=String.(rows.split), step=Int.(rows.lead), obs=rows.obs, latest=rows.persistence,
                rate=rows.rate, core=rows.sindy_core, center=rows.inertial_sindy_pre_rate_guard)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: early_storm_safeguards.jl OUTPUT.csv")
    chosen = select_early_storm_safeguards(early_storm_cases())
    mkpath(dirname(abspath(ARGS[1])))
    CSV.write(ARGS[1], DataFrame([chosen]))
    foreach(k -> println(rpad(k, 24), "deployed ", rpad(LEGACY_SAFEGUARDS[k], 8), " early storms ", chosen[k]), keys(chosen))
end
