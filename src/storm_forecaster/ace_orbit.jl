"""
Reconstruct ACE orbital latitude on UTC hour starts. Release time and
measurement time are independent. Later releases never rewrite earlier
rotations. Shared by the monthly archive converter and snapshot reader.
"""
module ACEOrbit

using LinearAlgebra

function waves(h,period)
    angle = 2pi .* h ./ 24 ./ period
    hcat(ones(length(h)),h ./ 1000,cos.(angle),sin.(angle))
end

# Use the historical six-hour subsampling and 165–195 day period grid.
# Use positions from at most 200 days before the anchor. Require at least
# 165 days of support. Extrapolate only the periodic part of the fit.
const ORBIT_DAYS = 200
const ORBIT_MAX_DEG = rad2deg(atan(40,200))
function past_wave(v,known,last)
    anchor = known[last]
    start = searchsortedfirst(view(known,1:last),anchor-24ORBIT_DAYS)
    near = known[start:6:last]
    length(near)>=4 && anchor-near[1]>=165*24 || return nothing
    function fit(period)
        x = waves(near .- anchor,period)
        coeff = x \ v[near]
        return (sum(abs2,x*coeff-v[near]),period,coeff)
    end
    _,period,coeff = argmin(first,fit.(165:195))
    return (;period,coeff)
end

# The newest eligible position is fixed within this range. Estimate
# the harmonic only if at least one hour actually needs extrapolation.
function fill_span!(output,source,v,known,last,lo,hi)
    (lo>hi || iszero(last)) && return
    j = known[last]
    stop = min(hi,j+24ORBIT_DAYS)
    lo>stop && return
    for i in lo:min(j+48,stop)
        output[i] = v[j]
        source[i] = j
    end
    first = max(lo,j+49)
    first>stop && return
    model = past_wave(v,known,last)
    isnothing(model) && return
    for i in first:stop
        s,c = sincospi((i-j)/(12*model.period))
        # Anchor the harmonic part at the newest available latitude.
        predicted = v[j]+(c-1)*model.coeff[3]+s*model.coeff[4]
        isfinite(predicted) || error("nonfinite ACE orbit extrapolation")
        output[i] = clamp(predicted,-ORBIT_MAX_DEG,ORBIT_MAX_DEG)
        source[i] = j
    end
end

function orbit_asof(v,available)
    length(v)==length(available) || error("misaligned position times")
    known = findall(isfinite,v)
    !any(isinf,v) && all(i->abs(v[i])<=ORBIT_MAX_DEG,known) || error("invalid ACE latitude")
    issorted(available[known]) && all(i->available[i]>=i,known) || error("invalid ACE release order")
    output = fill(NaN,length(v))
    source = zeros(Int,length(v))
    lo = 1
    for (last,j) in pairs(known)
        due = available[j]
        fill_span!(output,source,v,known,last-1,lo,min(due-1,length(v)))
        lo = due
    end
    fill_span!(output,source,v,known,length(known),lo,length(v))
    return (;values=output,source)
end
end
