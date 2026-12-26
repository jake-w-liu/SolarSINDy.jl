"""
Which years each draw of the yearly bootstrap uses: 10,000 draws of 31 years (1995 to 2025) with replacement.

The table of the paper is stored as a file. `stored_indices` accepts it only when its bytes equal those of a table
that is generated again, so the result does not depend on the version of Julia that wrote the file.
"""
module CMEGSMBootstrap

using Random, SHA, TOML, Dates

const INPUT_SHA = "14c7d83be58729868e8c86f949cbdc541f54f68f7891e07c3c569da91f9ff760"
const POPULATION_SHA = "b81228b4b0954dfec881d5a57ae9f7a76bb7e9a73aeee84bf17a0dcfdaf99fb9"
const PROVIDER_SHA = "4ab51b795b549e7a26c0a8f17206abcad0c493ddd7255f62549335d0300d0d24"
const PROTOCOL_SHA = "df44b33c835f1df7479d11e672676054db9c0925a829fee7c2059e481cd58276"
const SEED = 170281
const DRAWS = 10000
const DEFAULT_INPUT = joinpath(@__DIR__, "frozen_population_years.toml")

need(value, message) = value || throw(ArgumentError(message))
digest(bytes) = bytes2hex(sha256(bytes))
hex64(value) = value isa AbstractString && occursin(r"^[0-9a-f]{64}$", value)

"The content of an ordinary file of limited size that did not change while it was read."
function bounded_bytes(path, maximum)
    need(isfile(path) && !islink(path), "ordinary bounded input required")
    before = stat(path)
    need(0 <= before.size <= maximum, "input byte bound")
    bytes = open(path, "r") do io
        read(io, maximum + 1)
    end
    after = stat(path)
    need(length(bytes) == before.size == after.size && length(bytes) <= maximum, "input grew or changed size")
    need(before.mtime == after.mtime && before.ctime == after.ctime, "input changed while reading")
    bytes
end

function population_values(data)
    need(Set(keys(data)) == Set(("schema", "frozen_population_sha256", "provider_sha256", "frozen_protocol_sha256",
        "event_count", "event_order", "year_universe", "event")), "population metadata keys")
    need(data["schema"] == "cme_gsm_frozen_population_years_v1", "population schema")
    need(data["frozen_population_sha256"] == POPULATION_SHA && data["provider_sha256"] == PROVIDER_SHA &&
        data["frozen_protocol_sha256"] == PROTOCOL_SHA, "frozen population provenance")
    need(data["event_count"] === 551 && data["event_order"] == "original_frozen_population_order", "full population required")
    rows = data["event"]
    need(rows isa AbstractVector && length(rows) == 551, "551 event lineage rows required")
    ids = String[]; years = Int[]
    for (index, row) in enumerate(rows)
        need(Set(keys(row)) == Set(("index", "id", "mo_start_utc", "utc_year")), "event metadata keys")
        need(row["index"] === index, "original event order changed")
        id = row["id"]; stamp = row["mo_start_utc"]; y = row["utc_year"]
        need(id isa String && occursin(r"^[A-Za-z0-9_.-]{1,128}$", id), "event ID")
        need(stamp isa String && endswith(stamp, "+00:00"), "strict UTC MO-start metadata")
        parsed = DateTime(chop(stamp; tail=6))
        need(y isa Integer && !(y isa Bool) && y == year(parsed), "MO-start calendar year differs")
        push!(ids, id); push!(years, Int(y))
    end
    need(allunique(ids), "duplicate event ID")
    universe = sort!(unique(years))
    need(data["year_universe"] == universe, "year universe must use all frozen starts in sorted order")
    (; ids=Tuple(ids), event_years=Tuple(years), years=Tuple(universe), K=length(universe))
end

function load_population(path=DEFAULT_INPUT)
    bytes = bounded_bytes(path, 262144)
    need(digest(bytes) == INPUT_SHA, "frozen population metadata byte hash differs")
    value = population_values(TOML.parse(String(copy(bytes))))
    (; value..., bytes, sha256=INPUT_SHA)
end

"Write the table: one line for each draw, `K` numbers from 1 to `K` separated by commas. `pick(1:K)` draws a number."
function write_index_csv(io::IO, K::Integer, draws::Integer, pick)
    need(!(K isa Bool) && !(draws isa Bool) && 1 <= K <= 551 && 1 <= draws <= DRAWS, "matrix geometry bound")
    for draw in 1:draws
        for slot in 1:K
            value = pick(1:K)
            need(value isa Integer && !(value isa Bool) && 1 <= value <= K, "index outside frozen block domain")
            write(io, string(value))
            write(io, slot == K ? 0x0a : 0x2c)
        end
    end
    nothing
end

function csv_values(path, K::Integer, draws::Integer; expected_sha256::AbstractString)
    need(1 <= K <= 551 && 1 <= draws <= DRAWS && hex64(expected_sha256), "validator geometry/hash")
    bytes = bounded_bytes(path, draws * K * (ndigits(K) + 1))
    need(digest(bytes) == expected_sha256, "matrix byte hash differs")
    need(!isempty(bytes) && last(bytes) == 0x0a && all(b -> b in 0x30:0x39 || b == 0x2c || b == 0x0a, bytes), "canonical CSV bytes required")
    lines = split(String(copy(bytes)), '\n'; keepempty=true)
    need(length(lines) == draws + 1 && isempty(last(lines)), "matrix row geometry differs")
    values = Matrix{Int}(undef, draws, K)
    for draw in 1:draws
        fields = split(lines[draw], ','; keepempty=true)
        need(length(fields) == K, "matrix column geometry differs")
        for slot in 1:K
            need(occursin(r"^[1-9][0-9]*$", fields[slot]), "canonical decimal index required")
            value = parse(Int, fields[slot])
            need(1 <= value <= K, "index outside frozen block domain")
            values[draw, slot] = value
        end
    end
    values
end

"The bytes of the table, generated again from its seed."
function index_table()
    rng = MersenneTwister(SEED); io = IOBuffer()
    write_index_csv(io, load_population().K, DRAWS, range -> rand(rng, range))
    take!(io)
end

"Read the stored table in `directory`. Its bytes must have the expected digest and equal a table generated now."
function stored_indices(directory; expected_sha256)
    path = joinpath(directory, "BOOTSTRAP_INDICES.csv")
    values = csv_values(path, load_population().K, DRAWS; expected_sha256)
    need(digest(index_table()) == expected_sha256, "a newly generated table differs from the stored one")
    values
end

end
