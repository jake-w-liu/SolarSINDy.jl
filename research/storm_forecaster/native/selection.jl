# Hours and rows in the on-disk tables are zero based. Julia array indices start at one.
const EPOCH = DateTime(1995)
const HORIZON = 7
const EMBARGO = 168
const FOLDS = 5
const PROBS = [.01, .05, .25, .5, .75, .95, .99]
root() = get(ENV, "STORM_HOME", pwd())
table() = get(ENV, "STORM_TABLE", joinpath(root(), "table"))
textfile(dir, name) = strip(read(joinpath(dir, name), String))
number(dir, name) = parse(Int, textfile(dir, name))
function column(dir, name, T, n=nothing)
    file = joinpath(dir, name)
    count, extra = divrem(filesize(file), sizeof(T))
    iszero(extra) && (isnothing(n) || count == n) || error("wrong size for $file")
    count == 0 && return T[]
    # Windows holds a mapped file against truncation or removal until GC.
    # Keep the small metadata and masks independent of the file lifetime.
    if filesize(file) <= 16*1024^2
        return read!(file,Vector{T}(undef,count))
    end
    open(io -> Mmap.mmap(io, Vector{T}, count), file, "r")
end
matrix(dir, name, cols, n) = reshape(column(dir, name * ".f32", Float32, cols*n), cols, n)
function features(dir, prefix, n)
    names = readlines(joinpath(dir, prefix * "names.txt"))
    !isempty(names) && allunique(names) && all(!isempty, names) || error("invalid feature names")
    return names, matrix(dir, prefix * "inputs", length(names), n)
end
feature(names, name) = only(findall(==(name), names))
calyear(hour) = year(EPOCH + Hour(hour))
held(s) = !isnothing(get(s, "leave_out", nothing)) || !isnothing(get(s, "leave_out_wind", nothing))
function specification(dir, bounds=nothing)
    # The same run must remain eligible for diagnostic_run after training.
    path = joinpath(dir,"split.json")
    isfile(path) && !islink(path) || error("missing or linked split.json")
    s = JSON.parsefile(path;duplicate_keys=:error)
    for k in ("train", "test")
        v = s[k]
        v isa AbstractVector && length(v) == 2 && all(x -> x isa Int, v) &&
            0 <= v[1] <= v[2] <= typemax(Int) ÷ 60 - 200 || error("invalid $k hours")
    end
    a, b = s["train"]
    c, d = s["test"]
    isnothing(bounds) || (a, b) == bounds || error("equation bounds differ from split.json")
    stop = max(b + HORIZON, d)
    if stop >= FIRST_TEST_HOUR
        allow_post2019() || error("post-2019 training and assessment are sealed")
        for stage in ("targets", "wind")
            number(table(), stage * "_last_hour.txt") >= stop || error("rebuild $stage for the requested period")
        end
    end
    if held(s)
        values = filter(!isnothing, [get(s, k, nothing) for k in ("leave_out", "leave_out_wind")])
        (a, b) == (c, d) && length(values) == 1 && only(values) isa Real &&
            !(only(values) isa Bool) && isfinite(only(values)) || error("expected one holdout and identical bounds")
    else
        c - b - HORIZON - 1 >= EMBARGO || error("training targets need a 168-hour embargo")
    end
    return s
end

# The received series uses the previous month's reference through day
# eight. A score on the version at issue remains a valid comparison even
# when its simulated value cannot settle before the reference changes.
function same_dst_version(first::DateTime,last::DateTime)
    last < DateTime(2011,2) && return true
    return yearmonth(first-Day(LAST_EARLY_DAY))==yearmonth(last-Day(LAST_EARLY_DAY))
end

function feedback_available(issue,h,view)
    view==1 || return true
    start = EPOCH+Minute(issue)
    return same_dst_version(start,start+Minute(60*(h-1)+FINAL_AFTER_MIN))
end

function metadata(dir, bounds=nothing)
    spec = specification(dir, bounds)
    issue = column(table(), "issues.i64", Int64)
    n = length(issue)
    n > 0 && all(t -> 60 <= t <= 60*24*365250 && t % 5 == 0, issue) || error("invalid five-minute issue times")
    kind = column(table(), "kinds.i8", Int8, n)
    view = column(table(), "views.i8", Int8, n)
    arrived = column(table(), "arrived.i64", Int64, n)
    known = column(table(), "known_hours.i64", Int64, n)
    all(k -> 0 <= k <= 7, kind) && all(v -> v in (0, 1), view) || error("invalid kind or view")
    all(i -> 0 <= arrived[i] <= issue[i] && arrived[i]%5==0, eachindex(issue)) || error("invalid arrival minute")
    anchor = fld.(issue, 60) .- 1
    all(i -> known[i] <= anchor[i], eachindex(issue)) || error("hourly reading after issue")
    # Before station coverage only completed hours at page receipt
    # are available. With stations the current estimate or the latest
    # settled hour may be used. Reject mixed clocks from older tables.
    for i in eachindex(issue)
        view[i]==1 && kind[i]==Int(TableRows.dst_late) || continue
        delay,part = divrem(issue[i]-arrived[i],60)
        released = fld(arrived[i],60)-1
        settled = fld(arrived[i]-FINAL_AFTER_MIN,60)
        part==0 && delay in LATE_HOURS && known[i] in (released,anchor[i],settled) ||
            error("incompatible Dst receipt at row $i, rebuild tables and retrain")
    end
    final = last_target_hour.(issue)
    years = calyear.(anchor)
    valid = map(eachindex(issue)) do i
        last = EPOCH + Minute(issue[i]+419)
        if view[i] == 1
            same_dst_version(EPOCH+Minute(arrived[i]),last)
        else
            k = known[i]
            m = k < fld(issue[i]-1475+59, 60) ? issue[i] : 60k
            last < DateTime(2021) || yearmonth(EPOCH + Minute(m)) == yearmonth(last)
        end
    end
    (; spec, n, issue, kind, view, arrived, anchor, final, years, valid)
end

# Field bins are one-based. The last bin available to a research
# issue ends at least five minutes earlier and at most two days earlier.
function wind_bins(m)
    bins = column(table(), "wind_bin.i64", Int64, m.n)
    for i in eachindex(bins)
        t = bins[i]
        t == SF.NO_DATA && continue
        t > 0 && m.kind[i] != Int(TableRows.wind_lost) &&
            1 <= fld(m.issue[i],5)-t <= SF.FIELD_AGE_LIMIT_BINS ||
            error("invalid field bin for wind labels at row $i")
    end
    return bins
end

function preflight(dir, bounds)
    m = metadata(dir, bounds)
    wind_bins(m)
    for stage in ("wind", "targets")
        allow_post2019() || number(table(), stage*"_last_hour.txt") == FIRST_TEST_HOUR-1 ||
            error("rebuild $stage for the development period")
    end
    return m
end

function selection(m, left)
    a, b = m.spec["train"]
    c, d = m.spec["test"]
    length(left) > maximum(m.final) && all(x -> x in (0, 1), left) || error("invalid holdout mask")
    test, train = falses(m.n), falses(m.n)
    protected = falses(length(left))
    event = held(m.spec)
    for i in eachindex(m.issue)
        near = left[m.anchor[i]+1] == 1
        near && !event && error("unexpected holdout")
        m.valid[i] || continue
        t = m.issue[i]-60
        eligible = 60a <= t <= 60b
        train[i] = eligible && !near && m.years[i] == calyear(m.final[i])
        test[i] = event ? eligible && near : t >= 60c && m.final[i] <= d
        if event && test[i]
            protected[m.anchor[i]+2:m.final[i]+1] .= true
        end
    end
    if event
        for i in findall(train)
            any(@view protected[m.anchor[i]+2:m.final[i]+1]) && (train[i] = false)
        end
    end
    any(train) && any(test) && !any(train .& test) || error("empty or overlapping training and test rows")
    (; m..., train, test, fold=mod.(m.years, FOLDS), left, protected)
end

function split_rows(dir)
    m = metadata(dir)
    a, b = m.spec["train"]
    left = falses(maximum(m.anchor)+200)
    if held(m.spec)
        dst = !isnothing(get(m.spec, "leave_out", nothing))
        y = dst ? matrix(table(), "targets", 7, m.n) : matrix(table(), "wind_size", 1, m.n)
        for i in eachindex(m.issue)
            h = m.anchor[i]
            a-79 <= h <= b+72 && calyear(m.final[i]) <= calyear(b) || continue
            for j in axes(y, 1)
                (dst ? y[j,i] <= m.spec["leave_out"] : y[j,i] >= m.spec["leave_out_wind"]) || continue
                k = dst ? h+j : h
                left[max(0,k-72)+1:k+73] .= true
            end
        end
    end
    masks = selection(m, left)
    write(joinpath(dir, "left_out.u8"), UInt8.(left))
    write(joinpath(dir, "left_out_targets.u8"), UInt8.(masks.protected))
    return masks
end

function masks_for(dir)
    m = metadata(dir)
    s = selection(m, column(dir, "left_out.u8", UInt8, maximum(m.anchor)+200))
    column(dir, "left_out_targets.u8", UInt8, length(s.left)) == s.protected ||
        error("holdout targets do not match the test rows")
    return s
end

function wind_mask(m)
    bins = wind_bins(m)
    map(eachindex(bins)) do i
        t = bins[i]
        0 < t <= 12length(m.left)-84 || return false
        a, b = fld(t, 12), fld(t+83, 12)
        calyear(a) == m.years[i] == calyear(b) &&
            !any(@view m.protected[a+1:b+1]) && !any(!iszero, @view m.left[a+1:b+1])
    end
end

# PCG XSL RR 128/64. These starting states fix the sampling streams used
# by the published wind, pressure, correction and quantile experiments.
const STREAMS = (
    (UInt128(207833532711051698738587646355624148094), UInt128(194290289479364712180083596243593368443)),
    (UInt128(139756322654377766727085075210351969228), UInt128(121863417007658695389390353187995180015)),
    (UInt128(323726261719206589602543583274561722519), UInt128(222003063171874261427395693950637096479)))
function uniforms(seed, n)
    state, increment = STREAMS[seed]
    values = Vector{Float64}(undef, n)
    for i in eachindex(values)
        state = state * 0x2360ed051fc65da44385df649fccf645 + increment
        bits = bitrotate((state ⊻ (state >> 64)) % UInt64, -Int(state >> 122))
        values[i] = (bits >> 11) * 0x1.0p-53
    end
    return values
end
