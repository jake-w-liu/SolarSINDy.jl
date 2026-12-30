# Station predictions during a complete loss of both solar wind streams.
# Use only the station measurements available at issue. Never reconstruct
# a missing station feature from a later record or from archived wind.
const STATION_FIELDS = ("level_minus_dst","dst_change_1","dst_change_2","dst_change_3",
                        "index_change_15","index_change_30","index_change_60","index_sd_60",
                        "offset","mean_offset","level_error","day_sin","day_cos")
station_columns(names) = map(k->only(findall(==(k),names)), STATION_FIELDS)

"""
    StationModel

An optional regression for the first hour when both wind streams are missing.
A fit made with `carry=true` can also adjust the second hour during a storm.
The model stores the first safe UTC issue, sample count and coefficients.
A model is immutable. Its identity includes the checksum of its input schema and fit.
"""
struct StationModel
    available::DateTime
    rows::Int
    coefficients::NTuple{15,Float64}
    columns::NTuple{13,Int}
    carry::Bool
    checksum::String
    function StationModel(available::DateTime, rows::Integer, coefficients; carry::Bool=false)
        15 <= rows <= typemax(Int) || throw(ArgumentError("insufficient station rows"))
        length(coefficients)==15 || throw(DimensionMismatch("expected 15 station coefficients"))
        beta = Tuple(Float64.(coefficients))
        all(isfinite,beta) || throw(ArgumentError("nonfinite station coefficient"))
        cols = station_columns(input_name_lists()[2])
        digest = bytes2hex(sha256(station_record(available,rows,beta,carry)))
        new(available,rows,beta,cols,carry,digest)
    end
end

function station_record(available,rows,beta,carry::Bool=false)
    join((carry ? "DstStation2" : "DstStation1",string(available),string(rows),join(STATION_FIELDS,','),join(beta,',')), '\n') * "\n"
end

"Read a checksummed, versioned station fit written by the Julia research trainer."
function load_station_model(path::AbstractString)
    isfile(path) && 0<filesize(path)<=4096 || throw(ArgumentError("invalid station file"))
    record = readlines(path)
    length(record)==6 && record[1] in ("DstStation1","DstStation2") && record[4]==join(STATION_FIELDS,',') ||
        throw(ArgumentError("unexpected station model format"))
    model = StationModel(DateTime(record[2]),parse(Int,record[3]),parse.(Float64,split(record[5],','));
                         carry=record[1]=="DstStation2")
    model.checksum==record[6] && join(record[1:5],"\n")*"\n" ==
        station_record(model.available,model.rows,model.coefficients,model.carry) ||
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

# The first-hour regression uses the reported error as a linear predictor.
# The pressure correction uses it through the estimated width. Neither
# relationship was fitted beyond the largest error in the training data.
const STATION_MAX_ERROR_NT = 18.541033f0
@inline supported_station_error(sd) = 0 < sd && Float32(sd) <= STATION_MAX_ERROR_NT

"Use a fresh station estimate alone in an outage or, optionally, in a blend during a delay."
function station_point!(point, model::StationModel, instant, level, ages, x, cols=model.columns; partial=false)
    instant >= model.available || throw(ArgumentError("station fit is unavailable at this issue"))
    field,plasma,index,_ = ages
    # A missing stream is reported as 7200 minutes. The final usable
    # plasma bin can be 7200–7204 minutes old between five-minute ticks.
    lost = field==5 * AGE_LIMIT_BINS && plasma>=5 * AGE_LIMIT_BINS
    delay = partial && field>60*FORECAST_HOURS && Float32(level)>-50f0
    (lost || delay) && 0<=index<=10 || return false
    length(point)==TARGET_COUNT || throw(DimensionMismatch("expected seven hours and their minimum"))
    z = station_features(level,instant,x,cols)
    # With no station estimate, missing history or missing calendar inputs,
    # retain the original trained forecast. A zero error marks the archive.
    all(isfinite,z) && supported_station_error(z[10]) || return false
    prediction = z[2] + sum(k->z[k]*model.coefficients[k],eachindex(z))
    isfinite(prediction) || throw(ArgumentError("nonfinite station forecast"))
    estimate = clamp(prediction,LOWEST_DST_NT,HIGHEST_DST_NT)
    if model.carry && lost && Float32(level)<=-50f0
        # Average two estimates of hour two. One preserves the original
        # hourly change, the other moves halfway toward the station forecast.
        first, second = point[1], point[2]
        carried = second + (estimate-first)
        halfway = (estimate+second)/2
        candidate = clamp((carried+halfway)/2,LOWEST_DST_NT,HIGHEST_DST_NT)
        if !changes_storm_class(second,candidate)
            point[2] = candidate
            point[end] = min(point[end],candidate)
        end
    end
    point[1] = lost ? estimate : (point[1]+estimate)/2
    point[end] = min(point[end],point[1])
    return true
end

const STATION_PRESSURE_MAX_ERROR_NT = STATION_MAX_ERROR_NT

# In a storm driven by recent wind, pressure changes the estimated depth
# near the severe threshold. The three inputs are successive root-pressure
# means covering 15, 15 and 30 minutes, in the precision used by the fit.
@inline function station_driving(level, driver, error, ages)
    field, plasma, index, _ = ages
    return supported_station_error(error) &&
           -Inf < Float32(level) <= -50f0 && 2f0 <= Float32(driver) < Inf &&
           0 <= field <= 10 && 0 <= plasma <= 10 && 0 <= index <= 10
end

function station_pressure_weight(a, b, c)
    all(x -> isfinite(x) && x >= 0, (a,b,c)) || return 0.
    root = (Float64(Float32(a)) + Float64(Float32(b)) + 2 * Float64(Float32(c))) / 4
    relative = root^2 / PRESSURE_REFERENCE_NPA
    isfinite(relative) || throw(ArgumentError("invalid station pressure"))
    return (relative^2 - 1) / (relative^2 + 1)
end
function station_pressure_weight(w::WindWindow)
    p = w.root_p
    return station_pressure_weight(trailing_mean(p,3), trailing_mean(p,3,3), trailing_mean(p,6,6))
end

"Point adjustment at hours five to seven using the nominal lower half of the fitted interval."
function station_pressure!(point, hour, weight, middle, low)
    length(point)==TARGET_COUNT || throw(DimensionMismatch("expected seven hours and their minimum"))
    5 <= hour <= 7 && -1 <= weight <= 1 || throw(ArgumentError("invalid pressure adjustment"))
    isfinite(point[hour]) && isfinite(point[end]) || throw(ArgumentError("invalid original storm forecast"))
    scale = (middle-low)/1.6448536269514722
    isfinite(middle) && 0 < scale < Inf || throw(ArgumentError("invalid pressure interval"))
    z = (-100-middle)/scale
    shift = ((hour-4)/3) * weight * scale * exp(-z*z/2) / sqrt(2pi)
    point[hour] = clamp(point[hour]-shift, LOWEST_DST_NT, HIGHEST_DST_NT)
    point[end] = min(point[end], point[hour])
    return point
end
