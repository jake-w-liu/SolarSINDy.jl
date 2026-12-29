# With no recent plasma measurements, short changes in the ground index
# still contain information on the first hour of a moderate storm.
const GROUND_LAGS = (1,3,6,12,24,48,168)
const GROUND_BINS = (2,4,6,9,12)

"First-hour residual fit for long plasma outages. The first eligible issue is in UTC."
struct GroundModel
    available::DateTime
    rows::Int
    coefficients::NTuple{26,Float64}
    checksum::String
    function GroundModel(available::DateTime, rows::Integer, coefficients)
        26 <= rows <= typemax(Int) || throw(ArgumentError("insufficient ground rows"))
        length(coefficients)==26 || throw(DimensionMismatch("expected 26 ground coefficients"))
        beta = Tuple(Float64.(coefficients))
        all(isfinite,beta) || throw(ArgumentError("nonfinite ground coefficient"))
        new(available,rows,beta,bytes2hex(sha256(ground_record(available,rows,beta))))
    end
end

function ground_record(available,rows,beta)
    join(("DstGround1",string(available),string(rows),join(beta,',')), '\n') * "\n"
end

"Read a versioned and checksummed ground fit produced by the Julia trainer."
function load_ground_model(path::AbstractString)
    isfile(path) && 0<filesize(path)<=4096 || throw(ArgumentError("invalid ground file"))
    lines = readlines(path)
    length(lines)==5 && first(lines)=="DstGround1" || throw(ArgumentError("unexpected ground model format"))
    m = GroundModel(DateTime(lines[2]),parse(Int,lines[3]),parse.(Float64,split(lines[4],',')))
    m.checksum==lines[5] && join(lines[1:4],"\n")*"\n"==ground_record(m.available,m.rows,m.coefficients) ||
        throw(ArgumentError("ground checksum mismatch"))
    return m
end

# All features are differences in nT. A gap contributes a neutral difference.
# The cap applies to individual contrasts before the regression.
@inline ground_contrast(x) = isfinite(x) ? clamp(x,-35.,35.) : 0.

function ground_features(h::StormHistory, issue, index, hour)
    1 <= index <= min(fld(issue,5),length(h.index)) && hour == fld(issue,60)-1 ||
        throw(ArgumentError("invalid ground measurement cutoffs"))
    frac = mod(issue,60)/60
    offset(lag) = hour_offset(h,hour-lag,index)
    current = offset(0)
    total = 0.
    count = 0
    past = Vector{Float64}(undef,length(GROUND_LAGS))
    k = 1
    for lag in 1:last(GROUND_LAGS)
        d = offset(lag)
        if isfinite(d)
            total += d
            count += 1
        end
        if lag==GROUND_LAGS[k]
            past[k] = count==0 ? NaN : total/count-current
            k += 1
        end
    end
    # Compare the same clock hours on the last one, three and seven days.
    function daily(days,ahead)
        sum_offset = 0.
        n = 0
        for day in 1:days
            d = offset(24day-ahead)
            if isfinite(d)
                sum_offset += d
                n += 1
            end
        end
        return n==0 ? NaN : sum_offset/n
    end
    cycle = map((1,3,7)) do days
        (1-frac)*daily(days,1) + frac*daily(days,2) - daily(days,0)
    end
    # Two-bin means relative to the newest ten minutes and deviations
    # from the line joining those ten minutes to the same time an hour ago.
    avg(lag) = trailing_mean(h.index,2,lag,0.34,index)
    now = avg(0)
    recent = map(lag->avg(lag)-now,GROUND_BINS)
    bend = ntuple(j->recent[j]-(GROUND_BINS[j]/12)*recent[end],3)
    step = index > 1 ? h.index[index]-h.index[index-1] : NaN
    # A fixed-size tuple lets Julia compile the whole correction in advance.
    fields = (ntuple(j->past[j],length(GROUND_LAGS))...,ntuple(j->frac*past[j],4)...,
              cycle...,bend...,map(x->x*frac,bend)...,step,recent...)
    return map(ground_contrast,fields)
end

@inline function use_ground(level, prediction, sd, ages)
    field,plasma,index,dst = ages
    return iszero(sd) && 0<=field<=10 && plasma>1800 && 0<=index<=10 && 0<=dst<60 &&
           -100f0<Float32(level)<=-50f0 && -100f0<Float32(prediction)<Inf
end

function ground_point!(point,model::GroundModel,h::StormHistory,issue,level,sd,ages)
    h.origin + Minute(issue) >= model.available || throw(ArgumentError("ground fit is unavailable at this issue"))
    length(point)==TARGET_COUNT || throw(DimensionMismatch("expected seven hours and their minimum"))
    use_ground(level,point[1],sd,ages) || return false
    index = fld(issue-ages[3],5)
    hour = fld(issue,60)-1
    index>0 || return false
    # Require a measured start on the Dst scale. A carried or reconstructed
    # level can be finite even when the index has no valid anchor.
    isfinite(storm_level(h,KnownUntil(0,0,index,hour)).level) || return false
    z = ground_features(h,issue,index,hour)
    delta = sum(j->z[j]*model.coefficients[j],eachindex(z))
    isfinite(delta) || throw(ArgumentError("nonfinite ground correction"))
    point[1] = clamp(point[1]+delta,LOWEST_DST_NT,HIGHEST_DST_NT)
    point[end] = min(point[end],point[1])
    return true
end
