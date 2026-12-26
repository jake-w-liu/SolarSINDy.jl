# Compares a packaged model in Julia with the training program for 4000 rows.   check_package.jl RUN MODEL
#
# The tables of the training program come from the code of the service, and both programs use the same trees. The predicted driving and pressure must therefore agree
# with the files of the run except for the rounding of these files, and every forecast must agree in its mean and its range. Trees jump at their thresholds. A value that lies
# next to a threshold can therefore fall on the other side of it when it is rounded. A forecast that differs is calculated once more with the rounded numbers of the training
# program, and then nothing may differ.
include(joinpath(@__DIR__, "build_table_core.jl")); include(joinpath(@__DIR__, "table_rows.jl")); include(joinpath(@__DIR__, "received_view.jl"))
const ROUNDING = 1e-6                    # of the present driving or pressure: a thousand leaves of size 0.01, each rounded to a Float32
const SAME_NT = 1e-3
run, folder = ARGS
using JSON
spec = JSON.parse(read(joinpath(run, "split.json"), String))
(max(spec.train[2] + SF.FORECAST_HOURS, spec.test[2]) < FIRST_TEST_HOUR || allow_post2019()) || error("post-2019 checks are sealed")
t0 = time(); model = SF.load_storm_model(folder); println("loaded in ", round(time() - t0, digits=1), " s; ", model.identity)
h = stored_history(); estimates = read_estimates(); received = received_history(h, estimates); H = (h, received.late); rows = table_rows(estimates); own = ReceivedView(received, estimates)
seen(r) = r.view == 0 ? h : seen_by!(own, r)
pick = reinterpret(Int64, read(joinpath(run, "check_rows.i64"))) .+ 1
length(pick) == length(unique(pick)) == 4000 || error("expected 4000 distinct verification rows")
all(i -> within_scope(rows[i].issue), pick) || error("verification rows exceed the assessment period")
X = reshape(reinterpret(Float32, read(joinpath(run, "check_values.f32"))), 8, 8, :)      # value and 7 quantiles, target, row
size(X, 3) == length(pick) && all(isfinite, X) || error("missing or invalid verification data")
hours_of(name) = (x = reshape(reinterpret(Float32, read(joinpath(run, name))), 7, :); size(x, 2) == length(rows) || error("$name does not belong to these rows"); x)
driver, pressure = hours_of("driver.f32"), hours_of("pressure.f32")
runs = map(x -> SF.WindRun(model.equation, x), H); ws = SF.Workspace(); lim(x) = clamp(x, SF.LOWEST_DST_NT, SF.HIGHEST_DST_NT)
"Quantile `m` of all targets; that of the lowest hour is the smallest of the eight."
limits(m, j) = (x = lim.(X[m, :, j]); x[end] = minimum(x); x)
"Largest differences of the mean, the 5%, the 50% and the 95% value from those of the training program."
differences(f, j) = (v = vcat(f.hourly, f.lowest); (maximum(abs.(v .- X[1, :, j])), maximum(abs.(f.low .- limits(3, j))), maximum(abs.(f.median .- limits(5, j))), maximum(abs.(f.high .- limits(7, j)))))
"Forecast `j` in row `i` of the table with the numbers of the training program instead of those of the service, which are `x` and `value`: true if the numbers agree up to their rounding and the forecast is the same."
function same_with_rounded_numbers(j, i, x, value, known)
    from_file(name, k) = open(io -> (seek(io, 4 * k * (i - 1)); reinterpret(Float32, read(io, 4k))), joinpath(run, name)); names = split(read(joinpath(run, "names.txt"), String))
    y = collect(from_file("inputs.f32", length(names))); base = Float64.(from_file("base.f32", 8)); spread = Float64.(from_file("spread.f32", 8)); second = Float64.(from_file("second.f32", 8)); level = Float64(from_file("level.f32", 1)[1])
    zero_ = Float64(y[findfirst(==("zero_level"), names)]); final = Float64.(X[1, :, j])
    all(k -> isequal(x[k], y[k]) || abs(x[k] - y[k]) <= 1e-5 * max(1, abs(y[k])), eachindex(y)) && maximum(abs.(value .- final)) <= SAME_NT || return false
    mean_ = [base[k] + model.corrections[k](y) for k in 1:8]; for k in 1:7; mean_[k] += SF.opinion_weight(model.second, k, level - zero_) * (second[k] - mean_[k]); end
    mean_ = lim.(mean_); mean_[8] = min(mean_[8], minimum(mean_[1:7])); maximum(abs.(mean_ .- final)) <= SAME_NT || return false
    for k in 1:8
        d = SF.with_added_error(SF.error_distribution(model, y, k, final[k], zero_, level, SF.storm_size(k, level - zero_, base[k] - zero_, spread[k], spread[7])), SF.unlearned_level_error(known))
        maximum(abs(lim(SF.quantile_of(d, p)) - lim(X[m, k, j])) for (p, m) in ((0.05, 3), (0.5, 5), (0.95, 7))) <= SAME_NT || return false
    end
    return true
end
"Largest difference in units of the present value `now`, which the trees multiply; a value that only one of the two programs has counts as infinitely different."
wind_difference(a, b, now) = maximum(((x, y),) -> isnan(x) && isnan(y) ? 0.0 : isnan(x) || isnan(y) ? Inf : max(abs(x - y) - eps(y), 0.0) / now, zip(a, b))
SF.forecast(model, h, rows[1].issue; wind_run=runs[1], workspace=ws)
wind = 0.0; largest = zeros(4, 16); where_ = zeros(Int, 4, 16); changed = 0; rounded = 0; seconds = 0.0
for (j, i) in enumerate(pick)
    global wind, seconds, changed, rounded; r = rows[i]; data = seen(r); g = 1 + Int(r.kind) + 8r.view
    seconds += @elapsed f = SF.forecast(model, data, r.issue; known=r.known, wind_run=runs[r.view+1], workspace=ws); d = differences(f, j)
    all(isfinite, d) || error("non-finite comparison at row $i")
    if any(>(SAME_NT), d); changed += 1; rounded += same_with_rounded_numbers(j, i, Float32.(ws.inputs.values[1:ws.inputs.count]), vcat(f.hourly, f.lowest), r.known); end
    for m in 1:4; d[m] > largest[m, g] && (largest[m, g] = d[m]; where_[m, g] = i); end
    s = SF.prepare!(ws, data, model.equation, runs[r.view+1], r.issue, r.known); SF.predict_wind!(ws, model, s)
    wind = max(wind, wind_difference(ws.hours, view(driver, :, i), s.size), wind_difference(ws.pressures, view(pressure, :, i), SF.measured_pressure(ws.window)))
end
println(round(1000 * seconds / length(pick), digits=2), " ms for each forecast"); println("largest difference of the predicted driving and pressure: ", round(wind, sigdigits=2), " of their present values")
println(changed, " of ", length(pick), " forecasts differ by more than $SAME_NT nT; ", rounded, " of them agree when the rounded numbers of the training program are used. Largest differences of the mean, 5%, 50% and 95% values [nT]:")
for g in 1:16; any(where_[:, g] .> 0) && println("  ", g > 8 ? "as received" : "archive", ", lost data ", mod(g - 1, 8), ": ", round.(largest[:, g], sigdigits=3), " in rows ", where_[:, g]); end
b = @allocated SF.forecast(model, h, rows[1].issue; wind_run=runs[1], workspace=ws); println("memory for one forecast: ", b, " bytes")
wind < ROUNDING || error("the packaged model predicts another driving or pressure than the training program"); changed == rounded || error("the packaged model differs from the training program")
