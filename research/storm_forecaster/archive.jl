# Read five-minute OMNI wind on an assigned clock and hourly Dst on its original clock.
using CSV, Dates

const FIVE_MINUTE_FILLS = Dict(10 => 999999.0, 14 => 9999.99, 15 => 9999.99, 18 => 9999.99, 19 => 9999.99, 22 => 99999.9, 26 => 999.99, 27 => 9999999.0,
                               28 => 99.99, 32 => 9999.99, 42 => 99999.0)

"Reads selected columns (numbers from 1) of a file with columns separated by spaces; fill values become NaN."
function read_columns(path::AbstractString, columns::Vector{Int}, fills)
    file = CSV.File(path; delim=' ', ignorerepeated=true, header=false, select=columns, types=Float64)
    out = Matrix{Float64}(undef, length(file), length(columns))
    for (k, c) in enumerate(columns)
        x = file[Symbol("Column", c)]; f = get(fills, c, NaN)
        for i in eachindex(x); v = x[i]; out[i, k] = isfinite(f) && abs(v - f) < 1e-6 * max(1, abs(f)) + 1e-9 ? NaN : v; end
    end
    return out
end

# The OMNI record ends at second 300i. If the assigned shift is d seconds,
# the first bin ending at or after measurement is ceil((300i-d)/300).
# Column 10 is signed integer seconds. A negative shift can move the
# inferred measurement to a later bin. The missing code is 999999.
function measurement_bin(i::Int, shift::Real)
    isinteger(shift) && -999999 <= shift < 999999 || return 0
    return max(0, i - fld(Int(shift), 300))
end

function archive_bins(shift, monitor, v, axis)
    axis in (:virtual_l1, :measured) || throw(ArgumentError("expected :virtual_l1 or :measured"))
    axis === :measured && return [measurement_bin(i,shift[i]) for i in eachindex(shift)]
    distance = (L1_DISTANCE_RE - BOW_SHOCK_DISTANCE_RE) * EARTH_RADIUS_KM
    bins = zeros(Int,length(shift)); speed = NaN
    for i in eachindex(shift)
        isfinite(v[i]) && (speed = v[i])
        minutes = isfinite(monitor[i]) && monitor[i] <= 180 ? distance / (isfinite(speed) ? speed : 420.0) / 60 : shift[i] / 60
        measured = 5i - minutes
        isfinite(measured) && measured > 0 && (bins[i] = ceil(Int, measured / 5))
    end
    return bins
end

function archive_values(x,bins)
    n = length(x)
    total = zeros(n); count = zeros(Int, n)
    for i in 1:n
        j = bins[i]
        if 1 <= j <= n && isfinite(x[i]); total[j] += x[i]; count[j] += 1; end
    end
    y = [count[j] > 0 ? total[j] / count[j] : NaN for j in 1:n]
    # single records that crowd into one bin leave short holes next to it
    filled = copy(y)
    for j in 1:n
        isfinite(y[j]) && continue
        j > 1 && isfinite(y[j-1]) ? (filled[j] = y[j-1]) : j > 2 && isfinite(y[j-2]) && (filled[j] = y[j-2])
    end
    return filled
end

# Retain original arrival-clock words 5 to 13 outside the model, with
# the two-decimal phase-front RMS in hundredths. Preserve all fill codes.
function archive_timing(a)
    clock = Matrix{Int32}(undef,9,size(a,1))
    for i in axes(a,1)
        for j in 1:5
            clock[j,i] = a[i,15+j]
        end
        clock[6,i] = isnan(a[i,5]) ? 999999 : a[i,5]
        clock[7,i] = a[i,21]
        clock[8,i] = round(Int32,100a[i,22])
        clock[9,i] = a[i,23]
    end
    return clock
end

# The measured-axis experiment only needs hourly data through last_year.
# Stop at its last hour even if the raw file contains later years.
function archive_hours(path, last_year)
    values = NTuple{4,Float64}[]
    for line in eachline(path)
        row = split(line; limit=42)
        y, d, h = (parse(Int,row[i]) for i in 1:3)
        y <= last_year || break
        1 <= d <= daysinyear(y) && 0 <= h < 24 || error("invalid hourly OMNI date")
        value = parse(Float64,row[41])
        push!(values, (y,d,h,value == 99999 ? NaN : value))
        y == last_year && d == daysinyear(y) && h == 23 && break
    end
    isempty(values) && error("missing hourly archive")
    return [v[k] for v in values, k in 1:4]
end

"""
    read_archive(folder, first_year, last_year; axis=:virtual_l1)

Read five-minute OMNI and hourly Dst as a StormHistory. The default
simulates an upstream monitor for records with a known spacecraft X at
most 180 Earth radii by assigning the ballistic travel time. This applies
through 2006 in the development files. Elsewhere the file shift is used.

With axis=:measured use the signed OMNI time shift for every monitor,
skipping missing shifts and rounding the inferred end up to a five-minute
boundary. Neither clock reconstructs original receipt times. Both keep
the published arrival-frame GSM components and the original ground clock.
"""
function read_archive(folder::AbstractString, first_year::Int, last_year::Int; axis=:virtual_l1)
    return first(archive_data(folder,first_year,last_year,axis,false))
end

# Avoid holding two copies of the multi-year clock and input columns.
function bounded_rows(folder,first_year,last_year,columns)
    capacity = 288 * Dates.value(Date(last_year+1)-Date(first_year))
    matrix = Matrix{Float64}(undef,capacity,length(columns))
    n = 0
    for y in first_year:last_year
        part = read_columns(joinpath(folder,"omni_5min$y.asc"),columns,FIVE_MINUTE_FILLS)
        for i in axes(part,1)
            part[i,1] == y && 1 <= part[i,2] <= daysinyear(y) && 0 <= part[i,3] < 24 &&
                0 <= part[i,4] < 60 || error("invalid five-minute OMNI date")
        end
        size(part,1) <= capacity-n || error("more OMNI records than five-minute intervals")
        copyto!(view(matrix,n+1:n+size(part,1),:),part)
        n += size(part,1)
    end
    return view(matrix,1:n,:)
end

function archive_data(folder,first_year,last_year,axis,keep_clock; verify_reference=nothing)
    bounded = axis === :measured || !isnothing(verify_reference)
    axis in (:virtual_l1, :measured) || throw(ArgumentError("expected :virtual_l1 or :measured"))
    first_year <= last_year || throw(ArgumentError("last year precedes first year"))
    bounded && !(1995 <= first_year <= last_year <= 2019) &&
        throw(ArgumentError("development archives cover years 1995–2019 only"))
    origin = DateTime(first_year)
    columns = [1, 2, 3, 4, 10, 14, 15, 18, 19, 22, 26, 27, 28, 32, 42]
    keep_clock && append!(columns, (5,6,7,8,9,11,12,13))
    a = if bounded
        bounded_rows(folder,first_year,last_year,columns)
    else
        reduce(vcat,[read_columns(joinpath(folder,"omni_5min$y.asc"),columns,FIVE_MINUTE_FILLS) for y in first_year:last_year])
    end
    n = size(a,1)
    start = [(Dates.value(DateTime(Int(a[i, 1])) - origin) ÷ 60000) + 1440 * (Int(a[i, 2]) - 1) + 60 * Int(a[i, 3]) + Int(a[i, 4]) for i in 1:n]
    all(start[i] == 5 * (i - 1) for i in 1:n) || error("the time axis of the five-minute archive has gaps")
    shift, b, bx, by, bz, v, density, temperature, pressure, monitor, index = (a[:, k] for k in 5:15)
    path = joinpath(folder, "omni2_all_years.dat")
    hourly = bounded ? archive_hours(path,last_year) : read_columns(path, [1, 2, 3, 41], Dict(41 => 99999.0))
    first_hour = Dates.value(DateTime(Int(hourly[1, 1])) + Day(Int(hourly[1, 2]) - 1) + Hour(Int(hourly[1, 3])) - origin) ÷ 3_600_000
    for i in axes(hourly, 1)
        (Dates.value(DateTime(Int(hourly[i, 1])) - origin) ÷ 3_600_000) + 24 * (Int(hourly[i, 2]) - 1) + Int(hourly[i, 3]) == first_hour + i - 1 ||
            error("the time axis of the hourly archive has gaps")
    end
    function project(mode)
        bins = archive_bins(shift,monitor,v,mode)
        wind(x) = archive_values(x,bins)
        return StormHistory(origin,wind(bx),wind(by),wind(bz),wind(b),wind(v),wind(density),
                            wind(temperature),wind(pressure),index,first_hour,hourly[:,4])
    end
    clock = keep_clock ? archive_timing(a) : nothing
    isnothing(verify_reference) || verify_reference(project(:measured),clock)
    return project(axis),clock
end
