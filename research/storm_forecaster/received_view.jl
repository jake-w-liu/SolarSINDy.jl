# The data as a real-time user had them: the wind from the real-time streams of ACE (from August 2001), DSCOVR (from August 2016) and SOLAR-1
# (from June 2026), merged by realtime.jl, the hourly Dst as it was shown (from February 2011) and, from February 2012, the start value and the
# minute index that DstNow gives from station minutes at the time of issue. Needs build_table_core.jl and table_rows.jl.

"""
Real-time estimates written by start_values.jl; `NaN` where the stations gave none. `hourly` holds for each hour after the origin
the twelve five-minute means of the index, the estimate of its Dst and the standard error of this estimate, as they were at the
end of that hour. `rows` holds the same for each row between the full hours or with lost data: the index from the beginning of
the last finished hour on (24 values), the Dst of this hour and its error, as they were at the moment of the row. `moments` tells for
which moment and which delay of the quick-look values each of them was made. `late` holds the same as `hourly` for the hours that
ended after the last quick-look values of a row had arrived; see [`hours_without_page`](@ref).
"""
struct Estimates
    hourly::Matrix{Float32}
    rows::Matrix{Float32}
    first::Int                    # first hour with an estimate
    moments::Matrix{Int64}        # one pair per estimate
    late::Matrix{Float32}
    before::Vector{Int}           # for each estimate of a row the number of columns of `late` that belong to earlier ones
    station_hash::Union{Nothing,String}
end
Estimates(hourly,rows,first,moments,late,before) = Estimates(hourly,rows,first,moments,late,before,nothing)
include("station_receipt.jl")
# The error authorizes access to the current station index. With a
# missing value and a finite error, the running hour could instead
# retain the index made at the end of that hour.
function station_error(a,i)
    level,sd = a[end-1,i],a[end,i]
    (isfinite(level) && isfinite(sd) && sd >= 0) || (isnan(level) && isnan(sd)) ||
        error("invalid station estimate or standard error in column $i")
    return sd
end
function read_matrix(path, height)
    a = collect(reshape(reinterpret(Float32, read(path)), height, :))
    for i in axes(a,2)
        station_error(a,i)
    end
    return a
end
const REALTIME_STORE = get(ENV, "STORM_REALTIME_STORE", joinpath(get(ENV, "STORM_HOME", pwd()), "realtime"))
"""
Reads the estimates of a folder. Every row needs its time of issue and quick-look delay. A missing,
empty or partial sidecar cannot certify an estimate. Only build_table.jl can skip estimates altogether
when preparing its preliminary wind and target tables.
"""
function read_estimates(folder=REALTIME_STORE)
    InputStore.ready(folder)
    record = StationReceipt.check(folder,SHOWN_STORE)
    hours, values, times, delayed = StationReceipt.starts()
    hourly = read_matrix(joinpath(folder,hours), 14)
    path = joinpath(folder,times)
    isfile(path) && filesize(path) > 0 || error("missing or empty $times in $folder")
    moments = collect(reshape(reinterpret(Int64, read(path)), 2, :))
    rows = read_matrix(joinpath(folder,values), 26)
    size(moments, 2) == size(rows, 2) || error("different numbers of moments and start values in $folder")
    first = findfirst(isfinite, view(hourly, 13, :))
    isnothing(first) && error("no hourly start values in $folder")
    late = read_matrix(joinpath(folder,delayed), 14); before = late_columns(moments)
    size(late, 2) == before[end] || error("$delayed in $folder was made for other rows")
    isnothing(record) || first-1==record.first || error("wrong beginning of the station series")
    return Estimates(hourly, rows, first - 1, moments, late, before, isnothing(record) ? nothing : record.hash)
end
"""
Hours that ended after the last quick-look values had arrived and before the last finished hour, for a row at `moment` with values that are `late` hours later than usual.
The service made a start value at the end of each of them without newer values, and keeps it until they arrive.
"""
hours_without_page(moment, late) = late == 0 ? (1:0) : fld(moment - 60late, 60):fld(moment, 60)-2
"Number of these hours before each estimate, and in total at the end."
late_columns(moments) = cumsum([0; [length(hours_without_page(m, l)) for (m, l) in eachcol(moments)]])
"Moments and delays for which the start values of these rows are made, one column for each estimate."
row_moments(rows) = (own = [r for r in rows if r.estimate > 0]; permutedims([getfield.(own, :moment) getfield.(own, :late)]))
first_dst(e::Estimates, hour) = 0 <= hour < size(e.hourly, 2) ? Float64(e.hourly[13, hour+1]) : NaN

"""
Hourly Dst in the two versions that users saw (shown_dst.py): `early` for issues on days 1 to 8 of a month, `late` for the other days.
Hours without a known version have the value of the archive. Both series begin at the first hourly value of the history.
"""
struct ShownDst
    early::Vector{Float64}
    late::Vector{Float64}
end
const SHOWN_STORE = get(ENV, "STORM_SHOWN_STORE", joinpath(get(ENV, "STORM_HOME", pwd()), "shown")); const LAST_EARLY_DAY = 8
# Development-only archives support prefixes of the documented
# 1995–2026 stores. Check the entire group before reading any prefix.
function received_reader(h,folder,names,perhour)
    archive_choice() === :virtual_l1 && !paired_archive(STORE) &&
        return name -> reinterpret(Float64,read(joinpath(folder,name)))
    n = length(h.index)
    h.origin == DateTime(1995) && n % 12 == 0 && 0 < n <= 12FIRST_TEST_HOUR &&
        length(h.dst) + h.first_hour == n ÷ 12 ||
        error("misaligned development archive")
    need = perhour * (n ÷ 12)
    full = perhour * 24 * Dates.value(Date(2027)-Date(1995))
    lengths = map(name -> filesize(joinpath(folder,name)),names)
    all(==(first(lengths)),lengths) && first(lengths) in (8need,8full) ||
        error("different or unsupported input lengths in $folder")
    return name -> open(io -> read!(io,Vector{Float64}(undef,need)),joinpath(folder,name))
end

function shown_dst(h::StormHistory, folder=SHOWN_STORE)
    InputStore.ready(folder)
    StationReceipt.check(REALTIME_STORE,folder)
    names = StationReceipt.shown()
    values = received_reader(h,folder,names,1)
    return displayed_versions(h,values.(names)...)
end

function displayed_versions(h,early,late)
    # Older virtual archives can have additional padding on either end.
    # Missing observations are explicit NaNs, never a short file.
    need = min(length(h.index) ÷ 12,h.first_hour+length(h.dst))
    allow_post2019() || (need = min(need,FIRST_TEST_HOUR))
    length(early)==length(late) >= need > 0 || error("incomplete or inconsistent displayed Dst")
    function version(series)
        dst = copy(h.dst)
        for (i,x) in enumerate(series)
            i <= need && isinf(x) && error("infinite displayed Dst")
            k = i - h.first_hour
            isfinite(x) && 1 <= k <= length(dst) && (dst[k] = x)
        end
        return dst
    end
    return ShownDst(version(early),version(late))
end
day_of(h::StormHistory, minute) = Dates.day(h.origin + Dates.Minute(minute))
is_early(h::StormHistory, issue) = day_of(h, issue) <= LAST_EARLY_DAY
"Dst of `hour` as it was shown at `moment` [minutes]: in the first days of a month the hours of this month in the early version, all others as they were last seen."
function shown_at(h::StormHistory, s::ShownDst, hour, moment)
    k = hour - h.first_hour + 1; 1 <= k <= length(s.late) || return NaN; day = day_of(h, moment)
    return day <= LAST_EARLY_DAY && 60hour >= moment - mod(moment, 1440) - 1440 * (day - 1) ? s.early[k] : s.late[k]
end

"""
One time of issue of the tables. `moment` is the time of the newest index [minutes], `late` the number of hours by which the quick-look
values come later than usual, and `estimate` the column of `Estimates.rows`, 0 for none.
"""
struct TableRow
    issue::Int
    kind::TableRows.Loss
    view::Int8
    known::SF.KnownUntil
    moment::Int
    late::Int
    estimate::Int
end

const FINAL_AFTER_MIN = 125          # age at which the quick-look value of an hour stays as it is, from the beginning of the hour
const LATE_HOURS = (1, 3, 8, 24, 72, 240)
"Newest hour whose quick-look value stays as it is at the moment of the row."
final_hour(r) = fld(r.moment - FINAL_AFTER_MIN, 60) - r.late

"All rows before the real-time estimates are taken into account."
function table_rows()
    issues, kinds, views = TableRows.rows(); r = MersenneTwister(7); count = 0; out = Vector{TableRow}(undef, length(issues))
    for i in eachindex(issues)
        k = TableRows.known_with_loss(issues[i], kinds[i], r); own = views[i] == 1 && (kinds[i] != TableRows.none || mod(issues[i], 60) != 0); count += own
        behind = kinds[i] == TableRows.dst_and_index_late ? SF.known_at(issues[i]).index - k.index : 0
        late = views[i] == 1 && kinds[i] == TableRows.dst_late ? LATE_HOURS[fld(issues[i], 60)-1-k.hour] : 0
        # The raw draw is an ordinal in the received view. Before
        # station coverage use only hours completed by the last page.
        if late > 0
            cutoff = fld(issues[i],60)-1-late
            k = SF.KnownUntil(k.field,k.plasma,k.index,cutoff,k.level_error)
        end
        out[i] = TableRow(issues[i], kinds[i], views[i], k, issues[i] - 5behind, late, own ? count : 0)
    end
    return out
end

"All rows with what was known in each of them. In the received view a start value has the error of its estimate."
function table_rows(e::Estimates)
    rows = table_rows()
    size(e.rows, 2) == size(e.moments, 2) && e.moments == row_moments(rows) || error("the start values were made for other rows")
    size(e.hourly, 2) > TableRows.LAST_HOUR || error("hourly start values end before the last row")
    return map(rows) do r
        last = fld(r.moment, 60) - 1; k = r.known
        r.view == 1 && last >= e.first && r.kind != TableRows.no_index || return r
        sd = r.kind == TableRows.index_lost ? NaN32 : r.estimate > 0 ?
             station_error(e.rows,r.estimate) : station_error(e.hourly,last+1)
        known = isfinite(sd) ? SF.KnownUntil(k.field, k.plasma, fld(r.moment - 5, 5), last, sd) :
                SF.KnownUntil(k.field, k.plasma, SF.NO_DATA, final_hour(r))
        return TableRow(r.issue, r.kind, r.view, known, r.moment, r.late, r.estimate)
    end
end

# Once station coverage begins, even the older nominally settled
# observations must be independent of the archive used for scoring.
function station_history(h,e,s)
    early,late = copy(s.early),copy(s.late)
    for t in max(e.first,h.first_hour):h.first_hour+length(late)-1
        k = t-h.first_hour+1
        early[k] = late[k] = first_dst(e,t)
    end
    return ShownDst(early,late)
end

"Histories of the received view with the two versions of the shown Dst. The index is the one estimated at the end of each hour."
function received_history(h::StormHistory, e::Union{Nothing,Estimates}, s::ShownDst=shown_dst(h), folder=REALTIME_STORE)
    InputStore.ready(folder)
    values = received_reader(h,folder,ntuple(k -> "$k.f64",8),12)
    column(k) = collect(values("$k.f64")); index = copy(h.index)
    # During the first hour of station coverage the archive index
    # remains in use until the estimate at the end of that hour.
    first_index = !isnothing(e) && 0 <= e.first < length(index) ÷ 12 ?
                  index[12e.first+1:12e.first+12] : Float64[]
    for t in (isnothing(e) ? (1:0) : e.first:min(size(e.hourly, 2), length(index) ÷ 12)-1)
        # The live history stores station estimates only. A missing station record
        # after the first available estimate must not reveal the archived index.
        index[12t+1:12t+12] .= isfinite(e.hourly[13, t+1]) ? view(e.hourly, 1:12, t + 1) : NaN
    end
    record = StationReceipt.check(folder,SHOWN_STORE)
    if !isnothing(e)
        e.station_hash==(isnothing(record) ? nothing : record.hash) ||
            error("station estimates differ from the selected inputs")
        isnothing(record) || (s = station_history(h,e,s))
    end
    received = StormHistory(h.origin, (column(k) for k in 1:8)..., index, h.first_hour, s.late)
    return (; early=StormHistory(received, s.early), late=received, first_index)
end

"Received view of one task, in which the newest values are replaced by those known at the time of each row. Both versions share the five-minute series."
struct ReceivedView
    early::StormHistory
    late::StormHistory
    kept::@NamedTuple{early::StormHistory, late::StormHistory, first_index::Vector{Float64}}
    estimates::Estimates
    hours::Vector{Int}            # changed hours
end
function ReceivedView(kept, e::Estimates)
    h = kept.late; own = StormHistory(h, h.dst; copy_index=true)
    saved = (; early=kept.early, late=h, first_index=get(kept,:first_index,Float64[]))
    return ReceivedView(StormHistory(own, kept.early.dst), own, saved, e, Int[])
end

"The history as it was known at the time of the row."
function seen_by!(v::ReceivedView, r::TableRow)
    place(hour) = hour - v.late.first_hour + 1
    for hour in v.hours
        k = place(hour); v.early.dst[k] = v.kept.early.dst[k]; v.late.dst[k] = v.kept.late.dst[k]
        for j in 12hour+1:12hour+12; v.late.index[j] = v.kept.late.index[j]; end
    end
    # A late feed kept the version shown at its last arrival, including across day 9.
    received = r.moment - 60r.late
    h = v.late
    empty!(v.hours)
    if is_early(h, received)
        # Only this month's hours are early. A previous month always keeps its last version.
        month = fld(received, 1440) * 24 - 24 * (day_of(h, received) - 1)
        for hour in max(month, h.first_hour, 0):min(fld(received, 60) - 1, length(h.index) ÷ 12 - 1, h.first_hour + length(h.dst) - 1)
            push!(v.hours, hour)
            h.dst[place(hour)] = v.early.dst[place(hour)]
        end
    end
    last = fld(r.moment, 60) - 1
    if last < v.estimates.first
        # Use the ground cutoff, which can precede the issue in an outage.
        t = v.estimates.first
        if last+1 == t && r.known.index > 12t
            length(v.kept.first_index) == 12 || error("missing pre-station index")
            push!(v.hours,t)
            copyto!(h.index,12t+1,v.kept.first_index,1,12)
        end
        return h
    end
    # The interruption can begin before station coverage. In that
    # interval there is no backfill. Withhold unavailable hourly Dst,
    # retaining the independent archive index. Restore on the next row.
    for hour in max(fld(received,60),h.first_hour,0):v.estimates.first-1
        push!(v.hours,hour)
        h.dst[place(hour)] = NaN
    end
    # An unavailable estimate cannot fall through to an unreleased Dst or an
    # archive index offset computed with that Dst. Restore both on the next row.
    function change!(hour, x)
        push!(v.hours, hour)
        h.dst[place(hour)] = x
        isfinite(x) || fill!(view(h.index, 12hour+1:12hour+12), NaN)
        return isfinite(x)
    end
    # The usual estimate of an hour that ended during the interruption used quick-look values that this row
    # must not know. `late` holds the one that the service made at that time, without them.
    without = hours_without_page(r.moment, r.late)
    for hour in max(final_hour(r) + 1, v.estimates.first):last-1
        if hour < first(without) || isempty(without)
            change!(hour, first_dst(v.estimates, hour))
        else
            own = view(v.estimates.late, :, v.estimates.before[r.estimate] + hour - first(without) + 1)
            change!(hour, Float64(own[13])) && (h.index[12hour+1:12hour+12] .= view(own, 1:12))
        end
    end
    if r.estimate == 0
        change!(last, first_dst(v.estimates, last))
    elseif change!(last, Float64(v.estimates.rows[25, r.estimate]))
        push!(v.hours, last + 1); for b in 1:24; h.index[12last+b] = v.estimates.rows[b, r.estimate]; end
    end
    return h
end

# In the two station-only experiments even a nominally settled hour is
# an estimate. Follow the same substitutions as seen_by!, including the
# estimate made during a page interruption. A displayed Dst is different.
function station_hour_error(e::Estimates, r::TableRow, hour)
    r.view==1 && !isnothing(e.station_hash) && hour>=e.first || return nothing
    last = fld(r.moment,60)-1
    hour<=min(last,r.known.hour) || error("unavailable station hour at issue $(r.issue)")
    SF.steps_since(hour,r.issue)<=SF.CARRY_LIMIT_STEPS || return nothing
    without = hours_without_page(r.moment,r.late)
    sd = if hour==last && r.estimate>0
        station_error(e.rows,r.estimate)
    elseif hour>final_hour(r) && hour in without
        station_error(e.late,e.before[r.estimate]+hour-first(without)+1)
    else
        station_error(e.hourly,hour+1)
    end
    isfinite(sd) || error("unavailable station estimate at issue $(r.issue)")
    return Float64(sd)
end

# Supply the error of the hour that actually provided the start. Keep
# the original limits for the wind run, zero level and missing index.
function station_forecast_options(e::Estimates,r::TableRow,data::StormHistory)
    normal = (;known=r.known,estimated_dst=false)
    r.view==1 && !isnothing(e.station_hash) || return normal
    k = SF.newest_known(data,r.known,r.issue)
    isfinite(SF.storm_level(data,k).level) && return normal
    sd = station_hour_error(e,r,k.hour)
    isnothing(sd) && return normal
    a = r.known
    return (;known=SF.KnownUntil(a.field,a.plasma,a.index,a.hour,sd),estimated_dst=true)
end
