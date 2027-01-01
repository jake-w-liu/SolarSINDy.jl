# Compares a packaged model in Julia with the training program for 4000 rows.   check_package.jl RUN MODEL
#
# The tables of the training program come from the code of the service, and both programs use the same trees. The predicted driving and pressure must therefore agree
# with the files of the run except for the rounding of these files, and every forecast must agree in its mean and its range. Trees jump at their thresholds. A value that lies
# next to a threshold can therefore fall on the other side of it when it is rounded. A forecast that differs is calculated once more with the rounded numbers of the training
# program, and then nothing may differ.
include(joinpath(@__DIR__,"storm.jl"))
using .StormResearch: SF, TableRows, verified_reconstruction, received_history,
                      ReceivedView, seen_by!, within_scope
const ROUNDING = 1e-6
const SAME_NT = 1e-3
t0 = time()
reconstruction = verified_reconstruction(ARGS...)
(;model,pick,estimates,rows,h) = reconstruction
run, X = reconstruction.dir, reconstruction.data
println("checked and loaded in ",round(time()-t0,digits=1)," s, ",model.identity)
received = received_history(h, estimates); H = (h, received.late); own = ReceivedView(received, estimates)
seen(r) = r.view == 0 ? h : seen_by!(own, r)
all(i -> within_scope(rows[i].issue), pick) || error("verification rows exceed the assessment period")
hours_of(name) = (x = reshape(reinterpret(Float32, read(joinpath(run, name))), 7, :); size(x, 2) == length(rows) || error("$name does not belong to these rows"); x)
driver, pressure = hours_of("driver.f32"), hours_of("pressure.f32")
runs = map(x -> SF.WindRun(model.equation, x), H); ws = SF.Workspace()
using .StormResearch: wind_difference
SF.forecast(model, h, rows[1].issue; wind_run=runs[1], workspace=ws)
wind = 0.0; knots = 0.0; largest = zeros(4, 16); where_ = zeros(Int, 4, 16); changed = 0; rounded = 0; seconds = 0.0; station_starts = 0
for (j, i) in enumerate(pick)
    global wind, knots, seconds, changed, rounded, station_starts; r = rows[i]; data = seen(r); g = 1 + Int(r.kind) + 8r.view
    seconds += @elapsed f = SF.forecast(model, data, r.issue; known=r.known, wind_run=runs[r.view+1], workspace=ws)
    StormResearch.verify_reported_ranges(f, model.tail, SAME_NT)
    expected = StormResearch.verification_limits(X, j, model.tail)
    d = (maximum(abs.(vcat(f.hourly, f.lowest) .- X[1, :, j])), StormResearch.range_differences(f, expected)...)
    all(isfinite, d) || error("non-finite comparison at row $i")
    gap = maximum(abs(f.distributions[k].values[q]-X[q+1,k,j]) for k in 1:8, q in 1:7)
    isfinite(gap) || error("non-finite quantile comparison at row $i")
    knots = max(knots,gap)
    if gap > SAME_NT || any(>(SAME_NT), d)
        changed += 1
        x = Float32.(ws.inputs.values[1:ws.inputs.count])
        rounded += StormResearch.rounded_forecast_matches(reconstruction, j, i, x,
            vcat(f.hourly, f.lowest), r.known, expected, SAME_NT)
    end
    # First verify the unmodified training archive, including any
    # threshold-rounding check above. Then check the station-only
    # forecast with the error of its actual hourly start.
    options = StormResearch.station_forecast_options(estimates,r,data)
    if options.estimated_dst
        updated = SF.forecast(model,data,r.issue; options...,wind_run=runs[r.view+1],workspace=ws)
        updated.hourly==f.hourly && updated.lowest==f.lowest ||
            error("hourly start error changed the point forecast at row $i")
        q = [d.values[k] for k in 1:7, d in f.distributions]
        StormResearch.add_station_error!(q,options.known.level_error,model.tail)
        maximum(abs(updated.distributions[h].values[k]-q[k,h]) for h in 1:8, k in 1:7)<=SAME_NT ||
            error("wrong station-only quantiles at row $i")
        limits = StormResearch.verification_limits(q,model.tail)
        all(x->x<=SAME_NT,StormResearch.range_differences(updated,limits)) ||
            error("wrong station-only limits at row $i")
        StormResearch.verify_reported_ranges(updated,model.tail,SAME_NT)
        station_starts += 1
    end
    for m in 1:4; d[m] > largest[m, g] && (largest[m, g] = d[m]; where_[m, g] = i); end
    s = SF.prepare!(ws, data, model.equation, runs[r.view+1], r.issue, r.known); SF.predict_wind!(ws, model, s)
    wind = max(wind, wind_difference(ws.hours, view(driver, :, i), s.size), wind_difference(ws.pressures, view(pressure, :, i), SF.measured_pressure(ws.window)))
end
station_starts>0 && println("Checked $station_starts station-only hourly starts")
println(round(1000 * seconds / length(pick), digits=2), " ms for each forecast"); println("largest difference of the predicted driving and pressure: ", round(wind, sigdigits=2), " of their present values")
println("Largest difference across all seven quantiles in nT was ",knots)
println(changed, " of ", length(pick), " forecasts differ by more than $SAME_NT nT; ", rounded, " of them agree when the rounded numbers of the training program are used. Largest differences of the mean, 5%, 50% and 95% values [nT]:")
for g in 1:16; any(where_[:, g] .> 0) && println("  ", g > 8 ? "as received" : "archive", ", lost data ", mod(g - 1, 8), ": ", round.(largest[:, g], sigdigits=3), " in rows ", where_[:, g]); end
b = @allocated SF.forecast(model, h, rows[1].issue; wind_run=runs[1], workspace=ws); println("memory for one forecast: ", b, " bytes")
wind < ROUNDING || error("the packaged model predicts another driving or pressure than the training program"); changed == rounded || error("the packaged model differs from the training program")
