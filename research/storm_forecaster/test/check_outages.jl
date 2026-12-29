# Replay the same development storm hours under each of five losses. This is
# a supplementary stress test. It never changes the sample of score_lost.py.
include(joinpath(@__DIR__, "..", "references.jl"))
include(joinpath(@__DIR__, "..", "storm_trial.jl"))
using Mmap

const SCENARIOS = ("ordinary", "wind 24 h late", "wind absent", "plasma 48 h late",
                   "minute index absent", "storm level 3 h late")
const PLASMA_DELAYS = (0, 1, 3, 8, 16, 24, 48, 72, 96)

# The displayed Dst datum changes on day nine at 00 UTC. This reproduces
# train.level_changes for full hours, including the artificially late page.
function same_datum(issue, arrived=issue)
    epoch(m) = yearmonth(DateTime(1995) + Minute(m) - Day(8))
    return epoch(arrived) == epoch(issue + 7*60 - 1)
end

function outages(r, earlier)
    k, b = r.known, earlier.known
    r.issue == earlier.issue + 180 || error("wrong preceding issue")
    known(f, p) = SF.KnownUntil(f, p, k.index, k.hour, k.level_error)
    with(loss, cutoff, moment=r.issue) = TableRow(r.issue, loss, r.view, cutoff, moment, 0, 0)
    return (r,
            with(TableRows.wind_late, known(k.field - 288, k.plasma - 288)),
            with(TableRows.wind_lost, known(k.field - 25*288, k.plasma - 25*288)),
            with(TableRows.plasma_lost, known(k.field, k.plasma - 2*288)),
            with(TableRows.index_lost, SF.KnownUntil(k.field, k.plasma, SF.NO_DATA, final_hour(r))),
            with(TableRows.dst_and_index_late, SF.KnownUntil(k.field, k.plasma, b.index,
                                                            b.hour, b.level_error), earlier.issue))
end

function plasma_outages(r)
    k = r.known
    return map(PLASMA_DELAYS) do lag
        lag == 0 && return r
        cutoff = SF.KnownUntil(k.field, k.plasma - 12lag, k.index, k.hour, k.level_error)
        TableRow(r.issue, TableRows.plasma_lost, r.view, cutoff, r.issue, 0, 0)
    end
end

function paired_storms(folder; record=nothing, adaptive=false, plasma_recovery=false, plasma_sweep=false)
    allow_post2019() && error("keep the later assessment sealed")
    require_assessment(FIRST_TEST_HOUR-1)
    root = ENV["STORM_HOME"]
    run = joinpath(root, "runs", "norm")
    table = get(ENV, "STORM_TABLE", joinpath(root, "table"))
    m = SF.load_storm_model(folder)
    h = stored_history()
    estimates = read_estimates()
    received = received_history(h, estimates)
    rows = table_rows(estimates)
    own = ReceivedView(received, estimates)
    # Map the existing tables, accessing only the selected development rows.
    function mapped(name, n)
        filesize(name) == n * length(rows) * sizeof(Float32) || error("wrong table size for $name")
        return open(name, "r") do stream
            Mmap.mmap(stream, Matrix{Float32}, (n, length(rows)))
        end
    end
    level = mapped(joinpath(run, "level.f32"), 1)
    y = mapped(joinpath(table, "targets.f32"), 7)
    stored = mapped(joinpath(run, "final.f32"), 8)
    refs = mapped(joinpath(run, "references.f32"), 28)
    ordinary = Dict(r.issue => i for (i, r) in pairs(rows)
                    if r.view == 1 && r.kind == TableRows.none && r.issue % 60 == 0 &&
                       within_scope(r.issue))
    first = 60*(24*Dates.value(Date(2014)-Date(1995)) + 1)
    # Select on the ordinary issue's estimated start, before imposing any
    # outage. Selection and outcome are never passed into a forecast.
    eligible = [i for (issue, i) in ordinary if issue >= first && level[1, i] <= -50]
    pick = sort([i for i in eligible if same_datum(rows[i].issue)])
    length(pick) == 1137 || error("different storm sample from the frozen received split")
    println(length(eligible)-length(pick), " excluded at the ordinary Dst datum change")
    run_fit = SF.WindRun(m.equation, received.late)
    run_ref = SF.WindRun(SF.DEFAULT_EQUATION, received.late)
    ws, ref_ws = SF.Workspace(), SF.Workspace()
    names = SF.input_name_lists()[2]
    extra = map(name -> only(findall(==(name), names)), StormTrial.ADAPTIVE_INPUTS)
    change = only(findall(==("dst_change_1"), names))
    scenarios = plasma_sweep ? ["plasma delay $lag h" for lag in PLASMA_DELAYS] : SCENARIOS
    R, last = zeros(7, 4, 1), zeros(1)
    sums, covered = zeros(7, 7, length(scenarios)), zeros(Int, 7, length(scenarios))
    control = zeros(7, length(scenarios))
    changed = Set{Int}()
    worsened = improved = 0
    n = 0
    for i in pick
        row = rows[i]
        paired = same_datum(row.issue, row.issue - 180)
        truth = y[:, i]
        all(isfinite, truth) || error("missing paired outcome at row $i")
        prior = rows[ordinary[row.issue - 180]]
        cases = plasma_sweep ? plasma_outages(row) : outages(row, prior)
        for (j, r) in enumerate(cases)
            data = seen_by!(own, r)
            s = SF.prepare!(ws, data, m.equation, run_fit, r.issue, r.known)
            SF.predict_wind!(ws, m, s)
            f = SF.complete_forecast(m, data, run_fit, s, ones(8), ws)
            reference_row!(R, last, 1, ref_ws, data, SF.DEFAULT_EQUATION, run_ref,
                           r.issue, r.known, reshape(Float32.(f.driver), 7, 1))
            if j == 1
                maximum(abs.(f.hourly - stored[1:7, i])) < 1e-3 || error("control forecast at row $i")
                maximum(abs.(vec(R) - refs[:, i])) < 1e-3 || error("control equations at row $i")
                paired || break
            end
            err = isfinite(s.storm.level) ? s.known.level_error : NaN
            start = StormTrial.Start(s.level, s.now.driver, err, f.ages)
            # No prior daily errors in this isolated-issue stress test.
            trial = StormTrial.points(start, vcat(f.hourly, f.lowest), last[1], R[:, 2, 1], zeros(7))
            high = f.high[1:7]
            low = f.low[1:7]
            high[1] = min(100., high[1] + StormTrial.upper_margin(start, f.median[1]))
            if adaptive || plasma_recovery
                q = hcat((dist.values for dist in f.distributions)...)
                measurements = map(k -> ws.inputs.values[k], extra)
                trial, first_range = StormTrial.adaptive(start, trial, q, R[:, 2, 1], measurements)
                low[1], high[1] = max(-2000., first_range[2]), min(100., first_range[6])
            end
            if plasma_recovery
                control[:, j] .+= (trial[1:7] .- truth).^2
                before = copy(trial)
                SF.plasma_recovery!(trial, f.equation, start.level, start.error, start.ages, ws.inputs.values[change])
                if Float32(start.level) <= -150
                    # Recompute the production API from the raw history. On the
                    # active branch no other trial point rule applies.
                    issued = SF.forecast(m, data, r.issue; known=r.known, wind_run=run_fit,
                                         workspace=ws, plasma_recovery=true)
                    issued.hourly - f.hourly ≈ trial[1:7] - before[1:7] ||
                        error("different API and trial corrections at row $i")
                    issued.odds == f.odds && issued.lowest == f.lowest ||
                        error("recovery changed storm probabilities or minimum at row $i")
                end
                if before != trial
                    push!(changed, r.issue)
                    delta = (trial[1:7] .- truth).^2 - (before[1:7] .- truth).^2
                    improved += count(<(0), delta)
                    worsened += count(>(0), delta)
                end
            end
            predictions = hcat(f.hourly, trial[1:7], fill(last[1], 7), R[:, :, 1])
            all(isfinite, predictions) || error("nonfinite forecast at row $i")
            if !isnothing(record)
                record(r.issue, j, start, predictions, truth)
            end
            sums[:, :, j] .+= (predictions .- truth).^2
            covered[:, j] .+= low .<= truth .<= high
        end
        n += paired
    end
    println(length(pick)-n, " further excluded at the three-hour delay")
    println(n, " common storm starts. Each row gives original, trial and best reference RMSE in nT, then coverage.")
    if plasma_recovery
        println(length(changed), " distinct changed issues, $improved improved and $worsened worse issue-lead pairs across scenarios")
        println("Final column gives adaptive control RMSE in nT.")
    end
    for (j, name) in enumerate(scenarios), h in 1:7
        rms = sqrt.(sums[h, :, j] ./ n)
        @printf("%-23s %d h   %.5f  %.5f  %.5f   %d/%d", name, h, rms[1], rms[2],
                minimum(rms[3:7]), covered[h, j], n)
        plasma_recovery && @printf("   %.5f", sqrt(control[h, j]/n))
        println()
    end
end

if abspath(PROGRAM_FILE) == @__FILE__()
    isempty(ARGS) && error("provide the model folder")
    flags = ARGS[2:end]
    all(in(("--adaptive", "--plasma-recovery", "--plasma-sweep")), flags) ||
        error("usage: check_outages.jl MODEL_FOLDER [--adaptive] [--plasma-recovery] [--plasma-sweep]")
    paired_storms(ARGS[1]; adaptive="--adaptive" in flags, plasma_recovery="--plasma-recovery" in flags,
                  plasma_sweep="--plasma-sweep" in flags)
end
