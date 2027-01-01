# Start values and minute index as a real-time user would have had them since February 2012, from the module DstNow with station
# minutes, their delays and the hourly Dst that was shown at the time.
#
#   start_values.jl hours DSTNOW_FOLDER MINUTES_FOLDER OUT      at the end of every hour          -> start_values.f32
#   start_values.jl rows  DSTNOW_FOLDER MINUTES_FOLDER OUT      for the other rows of the tables  -> start_rows.f32, start_rows.i64 with their moments, and start_late.f32
#
# received_view.jl describes the values. Moments without an estimate hold NaN.
include(joinpath(@__DIR__, "build_table_core.jl")); include(joinpath(@__DIR__, "table_rows.jl")); include(joinpath(@__DIR__, "received_view.jl"))
include(joinpath(abspath(ARGS[2]), "DstNow.jl")); using .DstNow

const FIRST_DAY = Dates.value(Date(2012) - Date(1995))
const DELAY_MIN = Dict("HON" => 2, "SJG" => 2, "GUA" => 2, "TUC" => 2, "KAK" => 12, "GUI" => 12, "HYB" => 12)

"""
Estimate at `moment` (minutes after 1995) with quick-look values that are `late` hours later than usual, which need not be full hours. Fills `out` with the
five-minute means of the index from the beginning of the last finished hour on, the Dst of this hour and its standard error.
`minutes` are raw series from 2012 on, the last column is Dst4. `shown(hour, moment)` is the Dst of an hour after 1995 as shown then.
"""
function estimate!(out, par, names, minutes, shown, moment, late)
    wait = round(Int, 60late); issue = moment - 1440FIRST_DAY; first = 24 * (issue ÷ 1440 - 25); first >= 0 || return nothing                 # hours after 2012-01-01
    now = issue - 60first; available = size(minutes, 1) - 60first
    available > now - 60 || return nothing           # as in the service, no station minute in the last hour
    # Trim before the centred spike filter. An archive can end part way through the normal feed delay.
    visible(i, count) = view(minutes, 60first+1:60first+min(count, available), i)
    series = [clean_station(visible(i, now - DELAY_MIN[s])) for (i, s) in enumerate(names)]
    raw4 = visible(8, max(0, 10 * floor(Int, (now - 3.75) / 10)))
    dst4 = any(isfinite, raw4) ? clean_dst4(raw4) : nothing
    # During an interruption the displayed version stays at the level of the last received page.
    received = moment - wait
    dst(k) = shown(24FIRST_DAY + first + k, received)
    hours = [k for k in 0:now÷60-1 if now - 60k >= FINAL_AFTER_MIN + wait && isfinite(dst(k))]
    r = nowcast(par, now, names, series, dst4, hours, [round(dst(k)) for k in hours], [Float64(now - 60k - wait) for k in hours])
    r.status == "ok" && isfinite(r.last.value) && isfinite(r.last.sd) || return nothing
    bins = length(out) - 2; begins = 60 * (now ÷ 60) - 60
    for b in 1:bins
        s = 0.0; c = 0
        for m in begins+5(b-1):begins+5b-1; k = m - r.minutes[1] + 1; k <= length(r.index_dst) && isfinite(r.index_dst[k]) && (s += r.index_dst[k]; c += 1); end
        c >= 2 && (out[b] = s / c)
    end
    out[bins+1] = r.last.value; out[bins+2] = r.last.sd
    return nothing
end

"Runs `work(i)` for `1:n` on all threads."
function in_parallel(work, n, t0=time())
    next = Threads.Atomic{Int}(1)
    @sync for _ in 1:Threads.nthreads()
        Threads.@spawn while true
            i = Threads.atomic_add!(next, 1); i > n && break; i % 20000 == 0 && (@printf("%d of %d, %.0f s\n", i, n, time() - t0); flush(stdout)); work(i)
        end
    end
end

"Raw station minutes. Cleaning depends on which minutes had reached the service at each issue."
read_start_minutes(folder) = reshape(reinterpret(Float32, read(joinpath(folder, "minutes.f32"))), :, 8)

"Exclusive limit in minutes since 1995 for start-value diagnostics. A score hold takes priority."
function start_report_before()
    get(ENV, "HOLD_SCORES", "0") == "1" && return 0
    stop = get(ENV, "STORM_ALLOW_POST2019", "0") == "1" ? Date(2026) : Date(2020)
    return 1440 * Dates.value(stop - Date(1995))
end

# Private snapshots may keep their own parameters alongside the module.
# Only this checkout's source may use this checkout's deployed parameters.
function station_parameters(module_folder)
    name = "dstnow_parameters.txt"
    file = joinpath(module_folder, name)
    root = normpath(joinpath(@__DIR__, "..", ".."))
    if !ispath(file) && !islink(file) && samefile(module_folder, joinpath(root, "src", "dst_now"))
        file = joinpath(root, "deploy", "dst_now", name)
    end
    return load_parameters(file)
end

function main(stage, module_folder, folder, out)
    stage in ("hours", "rows") || throw(ArgumentError("start_values: expected hours or rows"))
    # A synthetic display falls back to the archive after station coverage.
    # Never write those values under the ordinary DstNow filenames.
    StationReceipt.harmonic() && error("build the station sensitivity with station_only.jl")
    StationReceipt.check(out,SHOWN_STORE)
    # The development snapshot can end exactly at the issue boundary. Preserve row IDs without
    # generating any estimate for the later forecast years until they are explicitly enabled.
    before = get(ENV, "STORM_ALLOW_POST2019", "0") == "1" ? typemax(Int) : 1440 * Dates.value(Date(2020) - Date(1995))
    InputStore.ready(folder)
    InputStore.ready(out)
    par = station_parameters(module_folder); names = String.(split(readline(joinpath(folder, "minutes.txt"))))
    minutes = read_start_minutes(folder)
    h = stored_history(); versions = shown_dst(h); shown(hour, moment) = shown_at(h, versions, hour, moment); mkpath(out)
    if stage == "hours"
        hours = 24 * (FIRST_DAY + 27):24*11680-1; E = fill(NaN32, 14, last(hours) + 1)
        hours = filter(h -> 60 * (h + 1) < before, hours)
        in_parallel(i -> estimate!(view(E, :, hours[i] + 1), par, names, minutes, shown, 60 * (hours[i] + 1), 0), length(hours))
        InputStore.publish(out,"start_values.f32"=>E)
        report(E, h, t -> shown(t, 60 * (t + 1)), hours)
    else
        rows = [r for r in table_rows() if r.estimate > 0]; E = fill(NaN32, 26, length(rows)); wanted = [r for r in rows if r.issue < before && r.kind != TableRows.index_lost && r.kind != TableRows.no_index]
        in_parallel(i -> (r = wanted[i]; estimate!(view(E, :, r.estimate), par, names, minutes, shown, r.moment, r.late)), length(wanted))
        moments = row_moments(rows); before_row = late_columns(moments); L = fill(NaN32, 14, before_row[end])
        # The hours of an interruption: at the end of each the newest quick-look values were as old as at the moment of the row, less the time between.
        ends = [(before_row[r.estimate] + i, 60(hour + 1), (60(hour + 1) - r.moment) / 60 + r.late) for r in wanted for (i, hour) in enumerate(hours_without_page(r.moment, r.late))]
        in_parallel(i -> ((column, moment, late) = ends[i]; estimate!(view(L, :, column), par, names, minutes, shown, moment, late)), length(ends))
        InputStore.publish(out,"start_rows.f32"=>E,"start_late.f32"=>L,"start_rows.i64"=>moments)
        report_rows(E, shown, wanted)
    end
end

function report_rows(E, shown, wanted)
    before = start_report_before()
    before == 0 && return nothing
    for a in LATE_HOURS
        # Received rows begin in 2001. Read a target only where a station estimate exists.
        z = [(E[25, r.estimate] - shown(fld(r.moment, 60) - 1, r.moment), E[26, r.estimate]) for r in wanted
             if r.kind == TableRows.dst_late && r.late == a && 1440FIRST_DAY + 60 <= r.moment <= r.issue < before && isfinite(E[25, r.estimate])]
        filter!(x -> isfinite(x[1]), z)
        isempty(z) && continue
        @printf("quick-look values %d hours later than usual: rms error %.2f nT, stated %.2f, %d rows\n", a, sqrt(sum(x -> x[1]^2, z) / length(z)), sqrt(sum(x -> x[2]^2, z) / length(z)), length(z))
    end
end

function report(E, h, dst, hours)
    year(t) = Dates.year(DateTime(1995) + Hour(t)); rms(v) = isempty(v) ? NaN : sqrt(sum(x -> x^2, v) / length(v))
    before = start_report_before()
    before == 0 && return nothing
    for y in 2012:year(before ÷ 60 - 1)
        z = [(E[13, t+1] - dst(t), dst(t), E[14, t+1]) for t in hours if year(t) == y && 60(t+1) < before && isfinite(dst(t))]; ok = [a for a in z if isfinite(a[1])]; low = [a for a in ok if a[2] <= -50]
        @printf("%d: estimates in %.1f%% of the hours, rms error %.2f nT, stated %.2f; Dst <= -50: %.2f (%d hours), stated %.2f\n", y, 100length(ok) / length(z), rms(first.(ok)), rms(last.(ok)), rms(first.(low)), length(low), rms(last.(low)))
    end
end
abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS...)
