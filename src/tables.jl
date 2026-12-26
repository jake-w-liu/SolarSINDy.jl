using Durations: Timestamp

# A date with a time arrives from the CSV package as a `Timestamp`. All programs here compute with `DateTime`.
const _TIME_COLUMNS = Dict(Timestamp{Nanosecond} => DateTime, Timestamp{Microsecond} => DateTime)

# A table must not hide this damage: an open quote takes the rest of the file into one field, text behind a
# closing quote changes the value, and fields beyond the header would be lost.
const _DAMAGE = (:unclosed_quote, :invalid_quoted_field, :long_row)

"""
    read_table(source; options...) -> DataFrame

Read a CSV file, or the content of an `IO`, as every program of this package expects it: a date with a
time becomes a `DateTime`, text a `String`, and an empty field `missing`. The options are those of
`CSV.File`. A file with a damaged quote or with more fields in a row than in its header is refused with an
`ArgumentError`. Fields that are missing at the end of a row are `missing`. The file can be rewritten or
deleted as soon as the function has returned.
"""
function read_table(source; options...)
    # The CSV package maps larger files into memory. Windows then refuses to rewrite such a file until the
    # garbage collector has removed the mapping.
    file = CSV.File(source; stringtype=String, typemap=_TIME_COLUMNS, maxproblems=typemax(Int),
                    buffer_in_memory=true, options...)
    for problem in CSV.problems(file)
        problem.kind in _DAMAGE || continue
        name = source isa AbstractString ? source : "table"
        throw(ArgumentError("$name is damaged in row $(problem.row): $(problem.message)"))
    end
    return DataFrame(CSV.Tables.CopiedColumns(file))
end

# The text of a field. All tables of this project write a time as 2026-01-02T03:04:05.0, and checksums of some
# files depend on that. An empty text is an empty field, so that a reader finds `missing` and not a value.
_field(value) = value
_field(value::DateTime) = Dates.format(value, Dates.ISODateTimeFormat)
_field(value::AbstractString) = isempty(value) ? missing : value

"""
    write_table(target, table; options...)

Write a table as CSV and return `target`. A `DateTime` is written like `2026-01-02T03:04:05.0`, and an empty
text becomes an empty field, which `read_table` returns as `missing`. The options are those of `CSV.write`.
"""
function write_table(target, table; options...)
    frame = DataFrame(table; copycols=false)
    for name in names(frame)
        column = frame[!, name]
        any(value -> value isa Union{DateTime,AbstractString}, column) && (frame[!, name] = map(_field, column))
    end
    return CSV.write(target, frame; options...)
end
