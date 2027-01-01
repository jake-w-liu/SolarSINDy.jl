# Fits the eight free coefficients of the storm equation to the error one to seven hours ahead, with the
# wind that really arrived.
#
#   fit_equation.jl RUN FIRST_HOUR LAST_HOUR      RUN is the folder of the run; it gets the file `equation`
#
# Hours are counted from 1995-01-01. The hours marked in left_out.u8 of the run (train.py split) are not used.
include(joinpath(@__DIR__, "build_table_core.jl"))

# b, c0, a, E0, tau_extra, E_tau, Es, p, f, tau_slow, tau_min; Es, tau_slow and tau_min stay as they are
const START = [11.3, 9.0, 4.8, 0.3, 9.4, 1.5, 50.0, 0.29, 0.06, 80.0, 2.4]
const FREE = [1, 2, 3, 4, 5, 6, 8, 9]
const LOWER = [0, 0, 0.5, 0, 0.1, 0.1, 5, -0.3, 0, 8, 0.5]
const UPPER = [20, 40, 14, 3, 60, 60, 900, 0.8, 0.9, 200, 8.0]

struct FitCases
    field::Matrix{Float64}      # driving in the 84 steps after the issue, one column for each case
    pressure::Matrix{Float64}
    level::Vector{Float64}
    start_pressure::Vector{Float64}
    slow_bin::Vector{Int}
    target::Matrix{Float64}
    weight::Vector{Float64}
end


function cases(h, hours; r)
    ws = SF.Workspace(); fields = Vector{Float64}[]; pressures = Vector{Float64}[]; level = Float64[]; start = Float64[]; bins = Int[]; targets = Vector{Float64}[]; weight = Float64[]
    # driving with short gaps closed, as in the forecaster
    n = SF.bin_count(h); driver = fill(NaN, n); pressure = fill(NaN, n); v = NaN; va = 10^6; f = NaN; fa = 10^6; p = NaN; pa = 10^6
    for j in 1:n
        isfinite(h.v[j]) ? (v = h.v[j]; va = 0) : (va += 1); isfinite(h.bz[j]) ? (f = h.bz[j]; fa = 0) : (fa += 1); isfinite(h.p[j]) ? (p = h.p[j]; pa = 0) : (pa += 1)
        va <= 24 && fa <= 6 && (driver[j] = v * max(-f, 0) * 1e-3); pa <= 24 && (pressure[j] = p)
    end
    for t in hours
        I = 60 * (t + 1); known = SF.known_at(I); s = SF.storm_level(h, known); isfinite(s.level) || continue
        y = [SF.hourly_dst(h, t + k) for k in 1:7]; all(isfinite, y) || continue
        SF.fill_window!(ws.window, h, known); now = SF.PresentWind(ws.window, known, I); a = fld(I, 5) - now.travel_steps
        a + 84 <= n || continue
        e = driver[a+1:a+84]; q = pressure[a+1:a+84]; all(isfinite, e) && all(isfinite, q) || continue
        push!(fields, e); push!(pressures, q); push!(level, s.level); push!(start, now.arriving_pressure); push!(bins, a); push!(targets, y); push!(weight, 1 / sqrt(20 + abs(min(minimum(y), s.level))))
    end
    return FitCases(reduce(hcat, fields), reduce(hcat, pressures), level, start, bins, reduce(hcat, targets), weight)
end

"`wind` holds the driving and the pressure of the slow part (`slow_wind`)."
function residuals!(r, c::FitCases, p, wind)
    q = SF.StormEquation(p...); slow = SF.slow_values(q, wind...); decay = SF.slow_multiplier(q); n = length(c.level)
    Threads.@threads :static for b in 1:Threads.nthreads()
        out = zeros(7)
        for i in b:Threads.nthreads():n
            @views SF.run_storm!(out, q, c.field[:, i], c.pressure[:, i], c.level[i], c.start_pressure[i], SF.slow_since(slow, decay, c.slow_bin[i] - SF.SLOW_MEMORY_BINS, c.slow_bin[i]))
            for k in 1:7; r[7(i-1)+k] = c.weight[i] * (out[k] - c.target[k, i]); end
        end
    end
    return r
end

"Least squares by the Levenberg-Marquardt method; coefficients stay inside their bounds."
function fit(c::FitCases, wind; rounds=20)
    p = copy(START); m = 7length(c.level); r = zeros(m); trial = zeros(m); J = zeros(m, length(FREE)); residuals!(r, c, p, wind); damping = 1e-3; cost = sum(abs2, r)
    for _ in 1:rounds
        for (k, i) in enumerate(FREE)
            step = 1e-3 * max(abs(p[i]), 0.1); p[i] + step > UPPER[i] && (step = -step)
            s = copy(p); s[i] += step; residuals!(trial, c, s, wind); @views J[:, k] .= (trial .- r) ./ step
        end
        A = J' * J; g = J' * r; improved = false
        for _ in 1:8
            step = -((A + damping * Diagonal(diag(A))) \ g); s = copy(p); s[FREE] .= clamp.(p[FREE] .+ step, LOWER[FREE], UPPER[FREE])
            new = sum(abs2, residuals!(trial, c, s, wind))
            if new < cost
                gain = (cost - new) / cost; p = s; r .= trial; cost = new; damping = max(damping / 5, 1e-9); improved = gain > 1e-7; break
            end
            damping *= 4
        end
        improved || break
    end
    return p, sqrt(cost / m)
end

"Error of the equation in hours 1 to 7, for all cases and for those of `chosen`."
function errors(c::FitCases, p, wind)
    r = residuals!(zeros(7length(c.level)), c, p, wind); e = reshape(r, 7, :) ./ c.weight'
    return [sqrt(sum(abs2, view(e, k, :)) / size(e, 2)) for k in 1:7], [sum(view(e, k, :)) / size(e, 2) for k in 1:7]
end

"Full-hour labels may not reuse an outcome of a held-out forecast."
function fit_hours(first, last, left_out, protected)
    length(left_out) == length(protected) > last + SF.FORECAST_HOURS || error("incomplete exclusion masks")
    all(<=(1), left_out) && all(<=(1), protected) || error("invalid exclusion masks")
    hours = [t for t in first:last if iszero(left_out[t+1]) && all(iszero, view(protected, t+2:t+1+SF.FORECAST_HOURS))]
    isempty(hours) && error("no training hours after exclusions")
    return hours
end

using JSON
function run(folder, first, last)
    split_data = JSON.parsefile(joinpath(folder, "split.json");duplicate_keys=:error)
    collect(split_data.train) == [first, last] || error("equation fitting bounds differ from split.json")
    0 <= first <= last || error("invalid fitting period")
    last + SF.FORECAST_HOURS < FIRST_TEST_HOUR || allow_post2019() || error("post-2019 training is sealed")
    if isnothing(get(split_data, :leave_out, nothing)) && isnothing(get(split_data, :leave_out_wind, nothing))
        split_data.test[1] - (last + SF.FORECAST_HOURS) - 1 >= 168 || error("training target encroaches on the embargo")
    end
    left_out = read(joinpath(folder, "left_out.u8"))
    protected = read(joinpath(folder, "left_out_targets.u8"))
    hours = fit_hours(first, last, left_out, protected)
    excluded = !isnothing(get(split_data, :leave_out, nothing)) || !isnothing(get(split_data, :leave_out_wind, nothing))
    excluded == any(!iszero, left_out) == any(!iszero, protected) || error("masks conflict with split.json")
    h = stored_history(;hours=required_archive_hours((last + SF.FORECAST_HOURS,))); r = MersenneTwister(1)
    lowest(t) = minimum(x -> isfinite(x) ? x : 999.0, (SF.hourly_dst(h, t + k) for k in 0:7))
    active = [t for t in hours if lowest(t) <= -40]
    pick(x, n) = length(x) <= n ? x : sort(shuffle(r, x)[1:n])
    chosen = vcat(pick(active, 20_000), pick(hours, 20_000)); c = cases(h, chosen; r); wind = SF.slow_wind(h); t0 = time(); p, rms = fit(c, wind)
    write(joinpath(folder, "equation"), join(p, ',')); @printf("%d cases, weighted error %.4f, %.0f s: %s\n", length(c.level), rms, time() - t0, join((@sprintf("%.4g", x) for x in p), ' '))
    if !hold_scores() && excluded
        test = cases(h, [t for t in first:last if left_out[t+1] == 1 && lowest(t) <= -100]; r); e, bias = errors(test, p, wind)
        @printf("left-out times, %d hours with a value at or below -100 nT and the wind that followed: rms %s, bias %s\n", length(test.level), join((@sprintf("%.1f", x) for x in e), ' '), join((@sprintf("%.1f", x) for x in bias), ' '))
    end
end
abspath(PROGRAM_FILE) == @__FILE__() && run(ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]))
