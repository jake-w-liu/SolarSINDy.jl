# Artificial extremes: storms stronger than any measured one, single wrong values and impossible values.   extremes.jl [MODEL_FOLDER]
include(joinpath(@__DIR__, "build_table_core.jl"))
model = isempty(ARGS) ? SF.equation_only_model() : SF.load_storm_model(ARGS[1])
h = stored_history(); fields = (:bx, :by, :bz, :b, :v, :n, :t, :p, :index)
"A part of the archive as its own history, 40 days before and 2 days after `time`."
function piece(time)
    c = SF.minutes_after(h, time) ÷ 5; r = c-288*40+1:c+288*2; o = h.origin + Minute(5 * (first(r) - 1)); f = (first(r) - 1) ÷ 12 - h.first_hour + 1
    return o, Dict(k => copy(getfield(h, k)[r]) for k in fields), h.dst[f:f+42*24-1], 288 * 40
end
build(o, d, dst) = SF.StormHistory(o, (d[k] for k in fields)..., 0, dst)
function show_forecast(label, f; previous=Inf)
    physical(x) = SF.LOWEST_DST_NT <= x <= SF.HIGHEST_DST_NT
    physical(f.level) && physical(f.lowest) && all(physical, f.hourly) &&
        all(physical, f.low) && all(physical, f.high) || error("$label: nonfinite or out-of-bounds forecast")
    all(f.low .<= f.median .<= f.high) || error("$label: invalid quantile order")
    all(x -> 0 <= x <= 1, f.odds) || error("$label: invalid probability")
    f.lowest <= minimum(f.hourly) || error("$label: minimum exceeds an hourly forecast")
    f.lowest < previous || error("$label: stronger driving did not deepen the forecast minimum")
    println(rpad(label, 52), " level ", lpad(round(Int, f.level), 5), "  hours ", join(lpad.(round.(Int, f.hourly), 6)), "  lowest ", lpad(round(Int, f.lowest), 6), "  90% ", round(Int, f.low[end]), " to ", round(Int, f.high[end]), "  odds -100/-200/-300 ", join(round.(f.odds[2:4, end], digits=2), "/"))
    return f.lowest
end
println("--- the storm of 20 November 2003 at 16 h with the wind made stronger")
o, d, dst, c = piece(DateTime(2003, 11, 20, 16))
previous_storm = Inf
for (fb, fv) in ((0.25, 1), (0.5, 1), (1, 1), (1.5, 1), (2, 1), (2, 1.5), (3, 1.5), (4, 2), (4, 3))
    e = copy(d); r = c-36:length(d[:bz]); for k in (:bx, :by, :bz, :b); e[k] = copy(d[k]); e[k][r] .*= fb; end
    e[:v] = copy(d[:v]); e[:v][r] .*= fv; e[:p] = copy(d[:p]); e[:p][r] .*= fv^2; H = build(o, e, dst)
    global previous_storm = show_forecast("field x $fb, speed x $fv (V*Bs now $(round(-minimum(filter(isfinite, e[:bz][c-6:c] .* e[:v][c-6:c])) / 1000, digits=0)) mV/m)", SF.forecast(model, H, 5c); previous=previous_storm)
end
println("--- a quiet day with wrong values"); o, d, dst, c = piece(DateTime(2009, 6, 10, 12)); show_forecast("as measured", SF.forecast(model, build(o, d, dst), 5c))
function changed(label, edits)
    e = Dict(k => copy(v) for (k, v) in d); y = copy(dst); edits(e, y); H = build(o, e, y); f = SF.forecast(model, H, 5c); show_forecast(label, f)
end
changed("one value of Bz = -100 nT, newest", (e, y) -> (e[:bz][c-1] = -100; e[:b][c-1] = 100))
changed("one value of Bz = -100 nT, one hour ago", (e, y) -> (e[:bz][c-12] = -100; e[:b][c-12] = 100))
changed("Bz = -9999", (e, y) -> (e[:bz][c-3:c] .= -9999))
changed("speed = 0", (e, y) -> (e[:v][c-100:c] .= 0))
changed("speed = Inf, density NaN", (e, y) -> (e[:v][c-5:c] .= Inf; e[:n][c-50:c] .= NaN))
changed("minute index = 99999", (e, y) -> (e[:index][c-20:c] .= 99999))
changed("minute index 100 nT too low in the last bin", (e, y) -> (e[:index][c-1] -= 100))
changed("no wind at all", (e, y) -> foreach(k -> e[k] .= NaN, (:bx, :by, :bz, :b, :v, :n, :t, :p)))
changed("no index and no Dst", (e, y) -> (e[:index] .= NaN; y .= NaN))
changed("nothing at all", (e, y) -> (foreach(k -> e[k] .= NaN, fields); y .= NaN))
for offset in (480, 500)
    changed("Dst of the last hours wrong by +$offset", (e, y) -> (y[40*24-2:40*24] .+= offset))
end
println("--- step from quiet wind to a steady southward field of growing strength, forecasts one hour after its start");
previous_field = Dict{Int,Float64}()
for bz in (5, 10, 20, 40, 80, 160, 320), v in (500, 1000, 2500)
    e = Dict(k => copy(x) for (k, x) in d); r = c-12:c; e[:bz][r] .= -bz; e[:by][r] .= 0; e[:bx][r] .= 0; e[:b][r] .= bz * 1.05; e[:v][r] .= v; e[:n][r] .= 20; e[:p][r] .= 2e-6 * 20 * v^2; e[:t][r] .= 5e5
    previous_field[v] = show_forecast("Bz = -$bz nT, V = $v km/s", SF.forecast(model, build(o, e, dst), 5c);
                                      previous=get(previous_field, v, Inf))
end
