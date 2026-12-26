# Great storms before 1995, which no part of the forecaster has seen. Only the hourly archive has their wind, and only for a part of the
# hours. Every hourly mean becomes twelve equal five-minute values, and there is no minute index: the last hourly Dst is all that is known.
# An hourly mean is used only when its whole hour has reached Earth, so the wind under way between L1 and Earth stays unknown.
#
#   old_storms.jl MODEL_FOLDER HOURLY_FILE
include(joinpath(@__DIR__, "references.jl"))

const FILLS = (999.9, 999.9, 999.9, 999.9, 9999999.0, 999.9, 9999.0, 99999.0)        # B, Bx, By, Bz (GSM), temperature, density, speed, Dst
function read_hourly(path, years)
    rows = [f for f in (split(l) for l in eachline(path)) if parse(Int, f[1]) in years]
    value(f, c, fill) = (x = parse(Float64, f[c]); abs(x) >= abs(fill) - 1e-3 ? NaN : x)
    a = [value(f, c, FILLS[k]) for f in rows, (k, c) in enumerate((9, 13, 16, 17, 23, 24, 25, 41))]
    parse(Int, rows[1][2]) == 1 && parse(Int, rows[1][3]) == 0 && length(rows) == 24 * Dates.value(Date(last(years) + 1) - Date(first(years))) || error("the hourly archive has gaps")
    return a
end

"""
History with the wind moved back to L1 by the ballistic travel time. When the wind becomes slower, the later hour would reach bins of the hour before it. They keep the
values of the earlier hour, so that a forecast at the end of an hour knows nothing of the next one.
"""
function hourly_history(path, years)
    a = read_hourly(path, years); hours = size(a, 1); n = 12hours; total = zeros(n, 7); count = zeros(Int, n, 7); travel = travel_bins(view(a, :, 7))
    written = 0
    for t in 1:hours
        for j in max(12(t - 1) + 1 - travel[t], written + 1):12t-travel[t]
            for c in 1:7; isfinite(a[t, c]) && (total[j, c] += a[t, c]; count[j, c] += 1); end
        end
        written = max(written, 12t - travel[t])
    end
    column(c) = (x = [count[j, c] > 0 ? total[j, c] / count[j, c] : NaN for j in 1:n]; [isfinite(x[j]) ? x[j] : j > 2 ? (isfinite(x[j-1]) ? x[j-1] : x[j-2]) : NaN for j in 1:n])
    b, bx, by, bz, t, density, v = column.(1:7)
    return SF.StormHistory(DateTime(first(years)), bx, by, bz, b, v, density, t, SF.dynamic_pressure.(density, v), fill(NaN, n), 0, a[:, 8]), travel
end
"Travel time from L1 in steps of five minutes with the speed of each hour or the last known one."
function travel_bins(v)
    speed = 420.0; seconds(x) = (L1_DISTANCE_RE - BOW_SHOCK_DISTANCE_RE) * EARTH_RADIUS_KM / x
    return [(isfinite(x) && (speed = x); round(Int, seconds(speed) / 300)) for x in v]
end

"Minima at or below `limit`, at least three days apart, the deepest first."
function storm_minima(dst, limit)
    order = sort([t for t in eachindex(dst) if isfinite(dst[t]) && dst[t] <= limit]; by=t -> dst[t]); out = Int[]
    for t in order; all(s -> abs(s - t) > 72, out) && push!(out, t); end
    return out
end

function old_storms(model_folder, path)
    require_assessment(-1)
    model = model_folder == "equation" ? SF.equation_only_model() : SF.load_storm_model(model_folder); h, travel = hourly_history(path, 1963:1994); wind_run = SF.WindRun(model.equation, h); ws = SF.Workspace(); rms(x) = sqrt(sum(abs2, x) / length(x)); r = MersenneTwister(3)
    for (limit, below) in ((-200, -200), (-100, -100))
        minima = storm_minima(h.dst, limit); limit == -100 && filter!(t -> h.dst[t] > -200, minima); parts = Matrix{Float64}[]; names = String[]
        for t0 in minima
            errors = Vector{Float64}[]
            for t in t0-24:t0+48                                                          # issue at the end of the hour t (counted from 1)
                (t > 24 * 30 && t + 7 <= length(h.dst)) || continue
                issue = 60t; newest = 12t - travel[t]; known = SF.KnownUntil(newest, newest, SF.NO_DATA, t - 1)
                all(isfinite, view(h.dst, t:t+7)) && any(isfinite, view(h.bz, newest-6:newest)) && any(isfinite, view(h.v, newest-36:newest)) || continue
                f = SF.forecast(model, h, issue; known, wind_run, workspace=ws); R = zeros(7, 4, 1); L = zeros(1); reference_row!(R, L, 1, ws, h, model.equation, wind_run, issue, known, reshape(f.driver, 7, 1))
                for k in 1:7; y = h.dst[t+k]; push!(errors, [k; y; h.dst[t]; f.hourly[k] - y; f.equation[k] - y; R[k, :, 1] .- y; h.dst[t] - y; f.low[k] <= y <= f.high[k]]); end
            end
            isempty(errors) && continue
            push!(parts, reduce(hcat, errors)); push!(names, "$(Dates.format(h.origin + Hour(t0 - 1), "yyyy-mm-dd HH")) h $(round(Int, h.dst[t0])) nT")
        end
        println("=== storms with a minimum of $limit nT or less", limit == -100 ? " and above -200 nT" : "", ": $(length(minima)), with wind $(length(parts))")
        limit == -200 && for (s, x) in zip(names, parts); println("   ", s, ": ", size(x, 2) ÷ 7, " issues, rms error 1 to 7 h new ", join((@sprintf("%.0f", rms(x[4, x[1, :].==k])) for k in 1:7), ' '), ", O'Brien ", join((@sprintf("%.0f", min(rms(x[6, x[1, :].==k]), rms(x[7, x[1, :].==k]))) for k in 1:7), ' ')); end
        for (label, pick) in (("all hours", x -> trues(size(x, 2))), ("observed at or below $below nT", x -> x[2, :] .<= below), ("start at or below -100 nT", x -> x[3, :] .<= -100))
            println(label); titles = ("new", "equation alone", "O'Brien relaxing", "O'Brien predicted", "Burton relaxing", "Burton predicted", "persistence")
            for k in (1, 2, 3, 4, 6, 7)
                sets = [x[:, pick(x) .& (x[1, :] .== k)] for x in parts]; all_rows = reduce(hcat, sets); size(all_rows, 2) < 20 && continue; e = [rms(all_rows[3+c, :]) for c in 1:7]; best = 1 + argmin(e[2:end]); best == 2 && (best = 1 + argmin([Inf; e[3:end]]))
                draws = map(1:2000) do _; s = reduce(hcat, sets[rand(r, eachindex(sets), length(sets))]); size(s, 2) < 5 ? 0.0 : rms(s[4, :]) - rms(s[3+best, :]); end; sort!(draws)
                @printf("  %d h (%4d): %s | new minus %s %.2f [%.2f, %.2f] | ranges hold %.0f%%\n", k, size(all_rows, 2), join((@sprintf("%s %.1f", titles[c], e[c]) for c in 1:7), ", "), titles[best], e[1] - e[best], draws[51], draws[1950], 100 * sum(all_rows[11, :]) / size(all_rows, 2))
            end
        end
    end
end
old_storms(ARGS...)
