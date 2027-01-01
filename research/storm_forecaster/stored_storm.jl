# A storm from the development years with the forecasts of the training program, for the tests of the package.   stored_storm.jl RUN MODEL OUT
#
# The program looks among the 4000 rows of check_package.jl, in the archive view, for the storm with the most rows within three days. Dst must fall by at least 30 nT to -80 nT or below
# after one of these times of issue, and another row must lack some data. The program writes the 90 days before the first of the rows and the time up to the last one to OUT/storm.bin, and the forecasts that the training program gives for them to OUT/storm.txt. The test of the package reads
# both and makes the same forecasts from the data alone. The expected values come from the selected training run.
# Use --project=research/storm_forecaster/native. RUN accepts a path or run name.
isdefined(@__MODULE__,:StormResearch) || include(joinpath(@__DIR__,"storm.jl"))
module StoredStorm
using Dates, Printf
import ..StormResearch as R
using ..StormResearch: SF
# The hourly wind-only index starts with zero current at the origin. It enters the
# 14-day zero-level fit. Warm up that index before the first fitting window.
const DAYS_BEFORE, LONGEST_STORM = 90, 60 * 24 * 3                   # days of data before the first forecast; minutes from the first to the last one
function main(run,folder,out)
    R.require_assessment(R.FIRST_TEST_HOUR-1)
    (;dir,model,pick,data,rows,h) = R.verified_reconstruction(run,folder;archive_only=true)
    level = R.column(dir,"level.f32",Float32,length(rows))
    X = data
    # The archive rows use their original cutoffs, independently of the real-time estimates.
    # The last seven-hour target must have ended by midnight on 1 January 2020.
    eligible(r) = r.view == 0 && r.issue >= DAYS_BEFORE * 1440 && h.origin + Minute(r.issue) + Hour(7) <= DateTime(2020)
    usable = [j for j in eachindex(pick) if eligible(rows[pick[j]])]; sort!(usable; by=j -> rows[pick[j]].issue)
    together(j) = [i for i in usable if 0 <= rows[pick[i]].issue - rows[pick[j]].issue <= LONGEST_STORM]
    lowest(j) = minimum(SF.hourly_dst(h, rows[pick[j]].issue ÷ 60 + k) for k in 0:6); begins(j) = lowest(j) <= min(-80, level[pick[j]] - 30)
    deep = [j for j in usable if any(begins, together(j)) && length(unique(rows[pick[i]].kind for i in together(j))) >= 2]
    isempty(deep) && error("no storm with enough rows"); chosen = together(argmax(j -> length(together(j)), deep))
    from = 1440 * (fld(minimum(rows[pick[j]].issue for j in chosen), 1440) - DAYS_BEFORE); to = 60 * cld(maximum(rows[pick[j]].issue for j in chosen), 60); steps = from÷5+1:to÷5
    cut(x) = Float32.(x[steps]); hours = from÷60:to÷60-1; origin = h.origin + Minute(from)
    binary = IOBuffer()
    let io = binary
        write(io, htol(Int32(length(steps))), htol(Int32(length(hours))))
        for x in (h.bx, h.by, h.bz, h.b, h.v, h.n, h.t, h.p, h.index); write(io, htol.(cut(x))); end
        write(io, htol.(Float32[SF.hourly_dst(h, t) for t in hours]))
    end
    numbers(x) = join((@sprintf("%.17g", v) for v in x), ' ')
    summary = IOBuffer()
    let io = summary
        println(io, "# Forecasts of the training program. First line: model and beginning of the data. Then for each forecast: minutes from this beginning to the issue; newest five-minute step with field,")
        println(io, "# plasma and index data and last hour with a known Dst, counted from the beginning; then the mean, the 5%, the 50% and the 95% value of the seven hours and of the lowest one [nT]")
        println(io, model.identity, ' ', origin)
        for j in chosen
            r = rows[pick[j]]; k = r.known
            limits = R.verification_limits(X, j, model.tail)
            println(io, r.issue - from, " | ", join((max(k.field - from ÷ 5, 0), max(k.plasma - from ÷ 5, 0), max(k.index - from ÷ 5, 0), max(k.hour - from ÷ 60, -1)), ' '), " | ", numbers(X[1, :, j]), " | ", join(numbers.((limits.low, limits.median, limits.high)), " | "))
        end
    end
    R.InputStore.publish(out,"storm.bin"=>take!(binary),"storm.txt"=>take!(summary))
    println(length(chosen), " forecasts of ", origin + Day(DAYS_BEFORE), " to ", h.origin + Minute(to), ", start levels ", join((round(Int, level[pick[j]]) for j in chosen), ' '), ", lowest hours that followed ", join((lowest(j) for j in chosen), ' '), ", lost data ", join((Int(rows[pick[j]].kind) for j in chosen), ' '), "; ", filesize(joinpath(out, "storm.bin")) ÷ 1000, " kB")
end
end

abspath(PROGRAM_FILE)==@__FILE__() && StoredStorm.main(ARGS...)
