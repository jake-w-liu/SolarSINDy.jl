# Data of the last weeks in memory and on disk, one file for each name and day.

"""
    DayStore(fields, steps)

Values of named series on a regular time axis with `steps` steps a day and `fields` values in each step. A value that was
not received is `NaN`. Whole days are kept as matrices (field, step).
"""
struct DayStore
    fields::Int
    steps::Int
    days::Dict{Tuple{String,Date},Matrix{Float32}}
    changed::Set{Tuple{String,Date}}
end
DayStore(fields::Integer, steps::Integer) = DayStore(fields, steps, Dict{Tuple{String,Date},Matrix{Float32}}(), Set{Tuple{String,Date}}())

names_of(s::DayStore) = sort!(unique(first.(keys(s.days))))
step_of(s::DayStore, time::DateTime) = Int(Dates.value(time - DateTime(Date(time))) ÷ (86_400_000 ÷ s.steps)) + 1

"Takes the values of one step. An answer without any finite value does not replace what is known."
function store!(s::DayStore, name::AbstractString, time::DateTime, values)
    length(values) == s.fields || throw(DimensionMismatch("$(s.fields) values are needed"))
    any(isfinite, values) || return s
    key = (String(name), Date(time)); day = get!(() -> fill(NaN32, s.fields, s.steps), s.days, key); k = step_of(s, time)
    if !all(isequal(Float32(values[i]), day[i, k]) for i in eachindex(values)); day[:, k] .= values; push!(s.changed, key); end
    return s
end

"The values of one step; all `NaN` when nothing is known."
function step_values(s::DayStore, name::AbstractString, time::DateTime)
    day = get(s.days, (String(name), Date(time)), nothing)
    return day === nothing ? fill(NaN, s.fields) : Float64.(view(day, :, step_of(s, time)))
end

"One field of a series from the beginning of `first` over `days` days."
function series(s::DayStore, name::AbstractString, field::Integer, first::Date, days::Integer)
    out = fill(NaN, days * s.steps)
    for d in 0:days-1
        day = get(s.days, (String(name), first + Day(d)), nothing); day === nothing || (out[d*s.steps+1:(d+1)*s.steps] .= view(day, field, :))
    end
    return out
end

"Time of the newest step with a value in `field` up to `through`; `NEVER` without any."
function newest_time(s::DayStore, name::AbstractString, field::Integer=1; through::DateTime=typemax(DateTime))
    for day in sort!([d for (n, d) in keys(s.days) if n == name]; rev=true)
        day > Date(through) && continue
        stop = day == Date(through) ? step_of(s, through) : s.steps
        k = findlast(isfinite, view(s.days[(String(name), day)], field, 1:stop)); k === nothing || return DateTime(day) + Millisecond((k - 1) * (86_400_000 ÷ s.steps))
    end
    return NEVER
end

"Time of the first day of a series; the year 9999 without any."
oldest_time(s::DayStore, name::AbstractString) = DateTime(minimum((d for (n, d) in keys(s.days) if n == name); init=Date(9999)))

"Writes `write_content(io)` to a new file and then puts it in the place of `path`, so that no reader ever sees a part of it."
function replace_file(write_content, path::AbstractString)
    mkpath(dirname(path)); part = path * ".part"
    open(write_content, part, "w")
    for attempt in 1:10                       # on Windows a reader that has the file open delays the change
        try
            # A forced move may remove the destination recursively when a rename fails.
            Base.Filesystem.rename(part, path)
            return path
        catch e
            e isa Union{Base.IOError,SystemError} && !isdir(path) && attempt < 10 || rethrow()
            sleep(0.05attempt)
        end
    end
end

"""
Adds `lines` to a log; an empty or new one gets the `header` first. When the last line was cut off by a crash or a full disk, the new lines begin on a line of their own, so that only that one is lost.
"""
function append_lines(path::AbstractString, lines; header=nothing)
    isempty(lines) && return path
    mkpath(dirname(path)); text = IOBuffer(); size = isfile(path) ? filesize(path) : 0
    if size == 0; header === nothing || println(text, header)
    elseif open(io -> read(seek(io, size - 1), UInt8), path) != UInt8('\n'); println(text); end
    foreach(line -> println(text, line), lines); open(io -> write(io, take!(text)), path, "a")
    return path
end

"Writes the changed days to `folder` and removes days before `first` from memory and disk."
function save!(s::DayStore, folder::AbstractString, first::Date)
    for (name, day) in s.changed
        data = vec(get(s.days, (name, day), Float32[])); isempty(data) || day < first || replace_file(io -> (write(io, data); write(io, sha256(reinterpret(UInt8, data)))), joinpath(folder, "$(name)_$day.f32"))
    end
    empty!(s.changed); filter!(((key, _),) -> key[2] >= first, s.days)
    isdir(folder) && for file in readdir(folder)
        m = match(DAY_FILE, file); m === nothing && continue
        day = tryparse(Date, m[2]); day !== nothing && day < first && rm(joinpath(folder, file); force=true)
    end
    return s
end
const DAY_FILE = r"^(.+)_(\d{4}-\d{2}-\d{2})\.f32$"

"Reads the days from `first` on. A damaged file is left out and reported."
function load!(s::DayStore, folder::AbstractString, first::Date)
    isdir(folder) || return s
    for file in readdir(folder)
        m = match(DAY_FILE, file); m === nothing && continue
        day = tryparse(Date, m[2]); path = joinpath(folder, file); n = 4 * s.fields * s.steps
        if day === nothing || !isfile(path) || filesize(path) != n + 32; @warn "damaged file of the storm service left out" file; continue; end
        day < first && continue
        bytes = read(path)
        if length(bytes) != n + 32 || sha256(view(bytes, 1:n)) != view(bytes, n+1:n+32); @warn "damaged file of the storm service left out" file; continue; end
        s.days[(String(m[1]), day)] = reshape(collect(reinterpret(Float32, bytes[1:n])), s.fields, s.steps)
    end
    return s
end
