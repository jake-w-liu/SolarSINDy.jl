# Reads the five-minute and hourly OMNI archives and puts the wind back on the time axis of its measurement at L1.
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

"""
    read_archive(folder, first_year, last_year)

Five-minute OMNI files `omni_5minYYYY.asc` and the hourly file `omni2_all_years.dat` as a `StormHistory`.

The time shift of each record is subtracted, which returns the time at which the spacecraft measured it.
A monitor near Earth (before 2004) is treated as if it had been at L1, with the ballistic travel time.
"""
function read_archive(folder::AbstractString, first_year::Int, last_year::Int)
    origin = DateTime(first_year)
    columns = [1, 2, 3, 4, 10, 14, 15, 18, 19, 22, 26, 27, 28, 32, 42]
    parts = [read_columns(joinpath(folder, "omni_5min$y.asc"), columns, FIVE_MINUTE_FILLS) for y in first_year:last_year]
    a = reduce(vcat, parts); n = size(a, 1)
    start = [(Dates.value(DateTime(Int(a[i, 1])) - origin) ÷ 60000) + 1440 * (Int(a[i, 2]) - 1) + 60 * Int(a[i, 3]) + Int(a[i, 4]) for i in 1:n]
    all(start[i] == 5 * (i - 1) for i in 1:n) || error("the time axis of the five-minute archive has gaps")
    shift, b, bx, by, bz, v, density, temperature, pressure, monitor, index = (a[:, k] for k in 5:15)
    distance = (L1_DISTANCE_RE - BOW_SHOCK_DISTANCE_RE) * EARTH_RADIUS_KM
    bins = zeros(Int, n); speed = NaN
    for i in 1:n
        isfinite(v[i]) && (speed = v[i])
        minutes = isfinite(monitor[i]) && !(monitor[i] > 180) ? distance / (isfinite(speed) ? speed : 420.0) / 60 : shift[i] / 60
        measured = start[i] + 5 - minutes
        isfinite(measured) && measured > 0 && (bins[i] = ceil(Int, measured / 5))
    end
    function on_measurement_axis(x)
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
    hourly = read_columns(joinpath(folder, "omni2_all_years.dat"), [1, 2, 3, 41], Dict(41 => 99999.0))
    first_hour = Dates.value(DateTime(Int(hourly[1, 1])) + Day(Int(hourly[1, 2]) - 1) + Hour(Int(hourly[1, 3])) - origin) ÷ 3_600_000
    for i in axes(hourly, 1)
        (Dates.value(DateTime(Int(hourly[i, 1])) - origin) ÷ 3_600_000) + 24 * (Int(hourly[i, 2]) - 1) + Int(hourly[i, 3]) == first_hour + i - 1 ||
            error("the time axis of the hourly archive has gaps")
    end
    return StormHistory(origin, on_measurement_axis(bx), on_measurement_axis(by), on_measurement_axis(bz), on_measurement_axis(b), on_measurement_axis(v),
                        on_measurement_axis(density), on_measurement_axis(temperature), on_measurement_axis(pressure), index, first_hour, hourly[:, 4])
end
