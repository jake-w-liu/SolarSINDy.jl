#!/usr/bin/env julia

# Write a copy of the extracted hourly OMNI file in which row t carries the solar wind of hour t+1.
# Dst and the other indices stay in place. The operational archive runs use it together with
# SOLARSINDY_ARCHIVE_WIND_LEAD_H=1 to give every forecast the wind hour that is complete when the
# Dst hour it starts from is complete. The output name must contain "wind_lead_1h".
#
#   julia --project=. validation/operational/advance_archive_wind.jl omni_extracted.csv omni_wind_lead_1h.csv

const HEADER = "year,doy,hour,By,Bz,T,n,V,Pdyn,Dst,AE,AL,AU"
const WIND_FIELDS = 4:9                                       # By, Bz, T, n, V, Pdyn
const MISSING_WIND = ["999.9", "999.9", "9999999.", "999.9", "9999.", "99.99"]

"Hourly rows as fields, with the wind fields taken from the next row and missing in the last one."
function advance_wind(rows::Vector{<:AbstractVector})
    shifted = [String.(row) for row in rows]
    for i in eachindex(rows)
        shifted[i][WIND_FIELDS] = i < length(rows) ? String.(rows[i+1][WIND_FIELDS]) : copy(MISSING_WIND)
    end
    return shifted
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: advance_archive_wind.jl INPUT.csv OUTPUT.csv")
    occursin("wind_lead_1h", basename(ARGS[2])) || error("the output name must contain wind_lead_1h")
    lines = readlines(ARGS[1])
    lines[1] == HEADER || error("unexpected header: $(lines[1])")
    rows = split.(lines[2:end], ',')
    all(row -> length(row) == 13, rows) || error("a row does not have 13 fields")
    hour_index = [parse(Int, row[3]) for row in rows]
    all(i -> hour_index[i+1] == mod(hour_index[i] + 1, 24), 1:length(rows)-1) || error("the rows are not hourly")
    open(ARGS[2], "w") do io
        println(io, HEADER)
        foreach(row -> println(io, join(row, ',')), advance_wind(rows))
    end
end
