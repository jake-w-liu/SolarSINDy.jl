# How do forecasts change when the zero level of all shown Dst values is wrong for weeks, as in September 2020 by about -30 nT? The start
# value, its past, the index and the outcome of the received view are moved by the same amount; a good forecast moves with them.
#
#   wrong_level.jl RUN MODEL FIRST_YEAR LAST_YEAR [ERROR ...]        errors in nT, default 0 -30 -10 10 30
# Use --project=research/storm_forecaster/native. RUN accepts a path or run name.
isdefined(@__MODULE__,:StormResearch) || include(joinpath(@__DIR__,"storm.jl"))
module WrongLevel
using Dates, Printf
import ..StormResearch as R
using ..StormResearch: SF, Estimates, StormHistory, TableRows, day_of, LAST_EARLY_DAY,
                       require_assessment, last_target_hour, each_row, ReceivedView, seen_by!

"The received view with all values of the index and of Dst moved by `c`."
function moved(received, e::Estimates, c)
    # Only the index and Dst move. Share the measured wind with its
    # cached run to avoid comparing every wind bin at every forecast.
    late = StormHistory(received.late, received.late.dst .+ c; copy_index=true)
    map!(x -> SF.valid_value(x+c,SF.VALID_RANGE[9]),late.index,late.index)
    hourly = copy(e.hourly); hourly[1:13, :] .+= c
    rows = copy(e.rows); rows[1:25, :] .+= c
    without = copy(e.late); without[1:13, :] .+= c
    first_index = map(x -> SF.valid_value(x+c,SF.VALID_RANGE[9]),received.first_index)
    return (; early=StormHistory(late, received.early.dst .+ c), late, first_index), Estimates(hourly, rows, e.first, e.moments, without, e.before)
end

function main(run, folder, first_year, last_year, errors...)
    first, last = parse(Int, first_year), parse(Int, last_year)
    1995 <= first <= last <= 9998 || error("invalid diagnostic years")
    finish = DateTime(last+1)
    require_assessment(Dates.value(Date(finish) - Date(1995))*24 - 1)
    (;model,estimates,rows,h) = R.verified_reconstruction(run,folder)
    received = R.received_history(h,estimates)
    Y = R.matrix(R.table(),"targets",7,length(rows))
    year(r) = Dates.year(h.origin + Hour(fld(r.issue, 60) - 1)); changes(r) = day_of(h, r.issue) <= LAST_EARLY_DAY && day_of(h, r.issue + 419) > LAST_EARLY_DAY
    chosen = [i for (i, r) in enumerate(rows) if r.view == 1 && r.kind == TableRows.none && r.issue % 60 == 0 && first <= year(r) <= last && h.origin + Hour(last_target_hour(r.issue)) < finish && fld(r.issue, 60) % 3 == 0 && !changes(r) && all(isfinite, view(Y, :, i))]
    wind_run = SF.WindRun(model.equation, received.late); println(length(chosen), " forecasts, received view, ", first_year, " to ", last_year)
    for c in (isempty(errors) ? (0.0, -30.0, -10.0, 10.0, 30.0) : parse.(Float64, errors))
        own, shifted = moved(received, estimates, c); E = zeros(8, length(chosen)); inside = fill(false, 8, length(chosen)); level = zeros(length(chosen))
        each_row((ws, v, j) -> begin
            i = chosen[j]; r = rows[i]; f = SF.forecast(model, seen_by!(v, r), r.issue; known=r.known, wind_run, workspace=ws); y = [Y[:, i]; minimum(view(Y, :, i))] .+ c
            E[:, j] .= [f.hourly; f.lowest] .- y; inside[:, j] .= f.low .<= y .<= f.high; level[j] = f.level - c
        end, length(chosen); state=() -> ReceivedView(own, shifted))
        for (name, on) in (("all hours", trues(length(chosen))), ("start at or below -50 nT", level .<= -50))
            rms(k) = sqrt(sum(abs2, view(E, k, on)) / count(on)); mean_(k) = sum(view(E, k, on)) / count(on)
            @printf("level wrong by %+5.0f nT, %-25s %6d hours: rms error in hours 1 to 7 and of the lowest %s; mean error in hour 7 %+.2f; 90%% ranges hold in %s%%\n", c, name, count(on), join((@sprintf("%.2f", rms(k)) for k in 1:8), "/"), mean_(7), join((@sprintf("%.1f", 100 * count(view(inside, k, on)) / count(on)) for k in (1, 3, 5, 7, 8)), "/"))
        end
    end
end
end

abspath(PROGRAM_FILE)==@__FILE__() && WrongLevel.main(ARGS...)
