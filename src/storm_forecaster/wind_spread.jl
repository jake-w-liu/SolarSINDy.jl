# Winds that may follow the predicted one.
#
# The wind models give the mean driving of each of the seven hours after the newest measurement. The storm equation is
# not linear in the driving: strong driving shortens the decay time, and driving below the threshold adds nothing. A
# single run with the mean wind loses energy too fast and gains too little. The forecast is therefore the mean of
# many runs, each with a wind that can really follow. The spread of these runs also tells how uncertain the storm is.

const WIND_COUNT = 64                                    # winds of one forecast
const FORECAST_HOURS = 7
const JOIN_STEPS = 6                                     # steps after the newest measurement in which the driving moves to the drawn wind

"""
    WindSpread(levels, centres, quantiles, places, edges, bursts)

Distribution of the hourly driving around its predicted mean, in units of V*B at the time of issue, and the structure within
the hour. The predicted means are divided into classes:

  - `centres[c, h]`: mean prediction of class `c` for hour `h`
  - `quantiles[l, c, h]`: value that is not exceeded with probability `levels[l]` when the prediction lies in class `c`
  - `places[w, h]`: probability at which wind `w` stands in hour `h`
  - `bursts[s, b]`: value in five-minute step `s` of an hour, divided by the mean of the hour, for means from `edges[b]` on
"""
struct WindSpread
    levels::Vector{Float64}
    centres::Matrix{Float64}
    quantiles::Array{Float64,3}
    places::Matrix{Float64}
    edges::Vector{Float64}
    bursts::Matrix{Float64}
    level_index::Matrix{Int}       # each place lies between two levels: index of the lower one and share of the way to the upper one
    level_share::Matrix{Float64}
    function WindSpread(levels, centres, quantiles, places, edges, bursts)
        refuse(text) = throw(ArgumentError("spread of the wind: $text"))
        classes = size(centres, 1); rising(x) = all(>(0), diff(x))
        length(levels) >= 2 && rising(levels) && 0 < levels[1] && levels[end] < 1 || refuse("the levels must rise between 0 and 1")
        classes >= 2 && size(centres, 2) == FORECAST_HOURS && size(quantiles) == (length(levels), classes, FORECAST_HOURS) || refuse("the classes do not fit together")
        all(h -> rising(view(centres, :, h)), 1:FORECAST_HOURS) || refuse("the classes must rise")
        all(x -> isfinite(x) && x >= 0, quantiles) && all(x -> isfinite(x) && x >= 0, centres) && all(>=(0), diff(quantiles, dims=1)) || refuse("the quantiles must not fall")
        size(places) == (WIND_COUNT, FORECAST_HOURS) && all(x -> 0 < x < 1, places) || refuse("$WIND_COUNT winds with places between 0 and 1 are needed")
        size(bursts) == (STEPS_PER_HOUR, length(edges)) && edges[1] == 0 && rising(edges) && all(>=(0), bursts) && all(b -> isapprox(sum(view(bursts, :, b)), STEPS_PER_HOUR; rtol=1e-4), eachindex(edges)) || refuse("the bursts within an hour must have the mean one")
        index = [clamp(searchsortedlast(levels, x), 1, length(levels) - 1) for x in places]
        share = [clamp((x - levels[i]) / (levels[i+1] - levels[i]), 0.0, 1.0) for (x, i) in zip(places, index)]
        return new(levels, centres, quantiles, places, edges, bursts, index, share)
    end
end

"Lines `key = value` of a text file."
read_fields(path::AbstractString) = open(io -> read_fields(io, path), path)

function read_fields(io::IO, path::AbstractString)
    fields = Dict{String,String}()
    for line in eachline(io)
        isempty(strip(line)) && continue
        occursin('=', line) || throw(ArgumentError("$(basename(path)) holds a line without a value"))
        key, value = strip.(split(line, '='; limit=2))
        (isempty(key) || isempty(value)) && throw(ArgumentError("empty name or value in $(basename(path))"))
        haskey(fields, key) && throw(ArgumentError("duplicate entry $key in $(basename(path))"))
        fields[key] = value
    end
    return fields
end
"Numbers of one field, separated by commas."
function field_numbers(fields::Dict{String,String}, key::AbstractString)
    haskey(fields, key) || throw(ArgumentError("the model has no entry $key"))
    values = parse.(Float64, split(fields[key], ','))
    all(isfinite, values) || throw(ArgumentError("non-finite number in $key"))
    return values
end

"Reads the spread of the wind from `wind_spread.txt` of a model."
read_wind_spread(path::AbstractString) = read_wind_spread(read_fields(path))

function read_wind_spread(f::Dict{String,String})
    numbers(key...) = field_numbers(f, join(key, '_')); hours = 1:FORECAST_HOURS
    centres = reduce(hcat, [numbers("centres", h) for h in hours]); classes = size(centres, 1); edges = numbers("edges")
    quantiles = [reduce(hcat, [numbers("quantiles", h, c) for c in 1:classes]) for h in hours]
    return WindSpread(numbers("levels"), centres, cat(quantiles...; dims=3), reduce(hcat, [numbers("places", h) for h in hours]), edges, reduce(hcat, [numbers("bursts", b) for b in eachindex(edges)]))
end

"""
    draw_winds!(winds, spread, hours, size)

Mean driving of every wind in every hour [mV/m] for the predicted means `hours` [mV/m] and `size`, V*B at the time of issue. A
prediction above the highest class keeps the shape of its distribution.
"""
function draw_winds!(winds::Matrix{Float64}, s::WindSpread, hours::AbstractVector{Float64}, size::Float64)
    @inbounds for h in 1:FORECAST_HOURS
        m = hours[h] / size; c = view(s.centres, :, h); n = length(c)
        i = clamp(searchsortedlast(c, m), 1, n - 1); a = clamp((m - c[i]) / (c[i+1] - c[i]), 0.0, 1.0); scale = size * max(m / c[n], 1.0)
        for w in 1:WIND_COUNT
            l = s.level_index[w, h]; b = s.level_share[w, h]
            at(k) = (1 - b) * s.quantiles[l, k, h] + b * s.quantiles[l+1, k, h]
            winds[w, h] = scale * ((1 - a) * at(i) + a * at(i + 1))
        end
    end
    return winds
end
