# Forecasts of two published storm equations with the same start value and the same wind as the new forecaster.
#
#   references.jl OUT DRIVER     DRIVER holds the predicted wind of every row (from the wind models of the run)
#
# O'Brien and McPherron (2000): dD*/dt = -4.4 (E - 0.49) - D*/tau, tau = 2.40 exp(9.74 / (4.69 + E)) h, D* = D - 7.26 sqrt(P) + 11.
# Burton et al. (1975):         dD*/dt = -5.4 (E - 0.5) - D*/7.7 h,                             D* = D - 0.20 sqrt(P') + 20,
#                               with P' in eV/cm^3; one nPa is 6241.5 eV/cm^3, so the factor is 15.8 nT for nPa.
# E is V*Bs in mV/m. After the measured wind each equation runs once with the relaxing and once with the predicted wind. An old
# start value is carried forward by the equation itself. The fifth column is the newest measured level.
include(joinpath(@__DIR__, "build_table_core.jl"))
include(joinpath(@__DIR__, "table_rows.jl")); include(joinpath(@__DIR__, "received_view.jl"))

function step_equation(kind, x, e, dt)
    if kind == 1
        tau = 2.40 * exp(9.74 / (4.69 + e)); rate = e > 0.49 ? -4.4 * (e - 0.49) : 0.0
    else
        tau = 7.7; rate = e > 0.5 ? -5.4 * (e - 0.5) : 0.0
    end
    equilibrium = rate * tau
    return equilibrium + (x - equilibrium) * exp(-dt / tau)
end
pressure_term(kind, p) = kind == 1 ? 7.26 * sqrt(p) - 11.0 : 0.20 * sqrt(6241.5 * p) - 20.0

"Use the newest measured level, then the last Dst in the 240 completed hours preceding issue."
function last_level(h, issue, known, storm, hour_limit)
    level, steps = SF.newest_level(h, issue, known, storm)
    isfinite(level) && return level, steps
    # The service reports NO_HOUR after five days. The persistence control
    # has a longer window and must still obey the original receipt cutoff.
    hour = fld(issue, 60)
    for t in min(hour - 1, hour_limit):-1:hour - 24*10
        d = SF.hourly_dst(h, t)
        isfinite(d) && return d, SF.CARRY_LIMIT_STEPS
    end
    return -11.0, SF.CARRY_LIMIT_STEPS
end

function reference_row!(R, L, i, ws, h, q, wind_run, issue, limits, W)
    state = SF.prepare!(ws, h, q, wind_run, issue, limits)
    w = ws.window; now = state.now
    level, age = last_level(h, issue, state.known, state.storm, state.limits.hour)
    L[i] = level
    hours = [isfinite(W[k, i]) ? Float64(W[k, i]) : SF.QUIET_FIELD_MV_M for k in 1:7]
    for (c, (kind, wind)) in enumerate(((1, :relaxing), (1, :predicted), (2, :relaxing), (2, :predicted)))
        before = min(now.first_step - age - 1, SF.WINDOW_BINS); p0 = before >= 1 ? SF.trailing_mean(w.pressure, 6, 0, 0.34, before) : NaN
        x = level - pressure_term(kind, isfinite(p0) ? p0 : now.pressure)
        for k in 1-age:84
            j = now.first_step + k - 1
            if j <= SF.WINDOW_BINS
                e = j >= 1 ? w.driver[j] : NaN; p = j >= 1 ? w.pressure[j] : NaN; isfinite(e) || (e = now.driver); isfinite(p) || (p = now.pressure)
            else
                m = SF.wind_age(j); e = SF.continued(wind, now.driver, m, hours); p = SF.later_pressure(now.pressure, m, false, SF.NO_PRESSURES)
            end
            x = step_equation(kind, x, e, 1 / 12); k >= 1 || continue
            hour = cld(k, 12); k % 12 == 1 && (R[hour, c, i] = 0); R[hour, c, i] += (x + pressure_term(kind, p)) / 12
        end
    end
    return nothing
end

function main(out, driver_file)
    estimates = read_estimates(); rows = table_rows(estimates); h = table_history(rows); received = received_history(h, estimates); H = (h, received.late); n = length(rows)
    W = reshape(collect(reinterpret(Float32, read(driver_file))), 7, n); q = SF.DEFAULT_EQUATION; runs = map(x -> SF.WindRun(q, x), H); R = fill(NaN32, 7, 4, n); L = fill(NaN32, n)
    active = allow_post2019() ? eachindex(rows) : findall(r -> last_target_hour(r.issue) < FIRST_TEST_HOUR, rows)
    each_row((ws, v, a) -> (i = active[a]; r = rows[i]; reference_row!(R, L, i, ws, r.view == 0 ? h : seen_by!(v, r), q, runs[r.view+1], r.issue, r.known, W)), length(active); state=() -> ReceivedView(received, estimates))
    write(joinpath(out, "references.f32"), R); write(joinpath(out, "persistence.f32"), L); println("references: ", n, " rows; columns O'Brien relaxing, O'Brien predicted, Burton relaxing, Burton predicted")
end
abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS...)
