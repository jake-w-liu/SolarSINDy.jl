# First-hour prediction during a complete loss of both solar wind streams.
# Use only the station measurements available at issue. Never reconstruct
# a missing station feature from a later record or from archived wind.
const STATION_FIELDS = ("level_minus_dst","dst_change_1","dst_change_2","dst_change_3",
                        "index_change_15","index_change_30","index_change_60","index_sd_60",
                        "offset","mean_offset","level_error","day_sin","day_cos")
station_columns(names) = map(k->only(findall(==(k),names)), STATION_FIELDS)

"""
    StationModel

An optional regression for the first hour when both wind streams are missing.
The model stores the first safe UTC issue, sample count and coefficients.
A model is immutable. Its identity includes the checksum of its input schema and fit.
"""
struct StationModel
    available::DateTime
    rows::Int
    coefficients::NTuple{15,Float64}
    columns::NTuple{13,Int}
    checksum::String
    function StationModel(available::DateTime, rows::Integer, coefficients)
        15 <= rows <= typemax(Int) || throw(ArgumentError("insufficient station rows"))
        length(coefficients)==15 || throw(DimensionMismatch("expected 15 station coefficients"))
        beta = Tuple(Float64.(coefficients))
        all(isfinite,beta) || throw(ArgumentError("nonfinite station coefficient"))
        cols = station_columns(input_name_lists()[2])
        digest = bytes2hex(sha256(station_record(available,rows,beta)))
        new(available,rows,beta,cols,digest)
    end
end

function station_record(available,rows,beta)
    join(("DstStation1",string(available),string(rows),join(STATION_FIELDS,','),join(beta,',')), '\n') * "\n"
end

"Read a checksummed, versioned station fit written by the Julia research trainer."
function load_station_model(path::AbstractString)
    isfile(path) && 0<filesize(path)<=4096 || throw(ArgumentError("invalid station file"))
    record = readlines(path)
    length(record)==6 && record[1]=="DstStation1" && record[4]==join(STATION_FIELDS,',') ||
        throw(ArgumentError("unexpected station model format"))
    model = StationModel(DateTime(record[2]),parse(Int,record[3]),parse.(Float64,split(record[5],',')))
    model.checksum==record[6] && join(record[1:5],"\n")*"\n" ==
        station_record(model.available,model.rows,model.coefficients) ||
        throw(ArgumentError("station checksum mismatch"))
    return model
end

# The feature order is shared with the trainer. Training tables and the
# operational input writer both record each feature at single precision.
@inline function station_features(level,instant,x,cols)
    f(k) = Float64(x[cols[k]])
    return (1.,Float64(Float32(level)),f(1),f(2),f(5),f(6),f(7),f(8),f(9)-f(10),f(11),
            minute(instant)/60,f(12),f(13),f(3),f(4))
end

"Replace the first point when a fresh station estimate is the only timely measurement."
function station_point!(point, model::StationModel, instant, level, ages, x, cols=model.columns)
    instant >= model.available || throw(ArgumentError("station fit is unavailable at this issue"))
    field,plasma,index,_ = ages
    # A missing stream is reported as 7200 minutes. The final usable
    # plasma bin can be 7200–7204 minutes old between five-minute ticks.
    field==5 * AGE_LIMIT_BINS && plasma>=5 * AGE_LIMIT_BINS && 0<=index<=10 || return false
    length(point)==TARGET_COUNT || throw(DimensionMismatch("expected seven hours and their minimum"))
    z = station_features(level,instant,x,cols)
    # With no station estimate, missing history or missing calendar inputs,
    # retain the original trained forecast. A zero error marks the archive.
    all(isfinite,z) && z[10]>0 || return false
    prediction = z[2] + sum(k->z[k]*model.coefficients[k],eachindex(z))
    isfinite(prediction) || throw(ArgumentError("nonfinite station forecast"))
    point[1] = clamp(prediction,LOWEST_DST_NT,HIGHEST_DST_NT)
    point[end] = min(point[end],point[1])
    return true
end
