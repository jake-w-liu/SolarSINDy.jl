# Seventh-hour recovery during weak driving without recent plasma.
# The current Dst, relative to -11 nT, is the sum of two currents. Estimate
# their split and the response to southward Bz from the preceding six hours.
const PLASMA_PARTITION_AVAILABLE = DateTime(2014)

@inline function use_partition(level,driver,sd,ages)
    field,_,index,dst = ages
    return iszero(sd) && 0<=field && 0<=index && 0<=dst<60 &&
           LOWEST_DST_NT<=level && use_relaxation(level,driver,ages)
end

# Minimize A*x^2 + 2B*x*y + C*y^2 - 2u*x - 2v*y for a fast current
# total <= x <= 0 [nT] and a response 0 <= y <= 6 [1/h].
function partition_fit(A,B,C,u,v,total)
    det = A*C-B*B
    A>0 && det>0 && total<0 && all(isfinite,(A,B,C,u,v,total)) ||
        throw(ArgumentError("invalid current partition"))
    fast,rate = (C*u-B*v)/det,(A*v-B*u)/det
    total<=fast<=0 && 0<=rate<=6 && return fast,rate
    # The optimum is on one of the four edges, possibly at a corner.
    candidates = ((total,clamp((v-B*total)/C,0.,6.)), (0.,clamp(v/C,0.,6.)),
                  (clamp(u/A,total,0.),0.), (clamp((u-6B)/A,total,0.),6.))
    cost((x,y)) = A*x*x+2B*x*y+C*y*y-2u*x-2v*y
    return argmin(cost,candidates)
end

# Fit at the end of the most recent ground bin. Each field sample
# arrives ten bins after its measurement, even if the two cutoffs differ.
function partition_seventh(h::StormHistory,field,index,level,index_age)
    lag = DRIVEN_TRAVEL_STEPS + field - index
    1<=field<=length(h.bz) && 1<=index<=length(h.index) && lag>0 &&
        0<=index_age<=10 && LOWEST_DST_NT<=level<=-11. || throw(ArgumentError("invalid partition inputs"))
    field-lag>=72 && index>72 && level < -11. || return nothing
    series = IndexReadings(h.index)
    now = trailing_mean(series,2,0,0.34,index)
    isfinite(now) || return nothing
    total = level + 11.
    fast = exp(-STEP_HOURS/3)
    slow = exp(-STEP_HOURS/24)
    wf,ws = 3*(1-fast)*.8,24*(1-slow)*.2
    # Prior penalties [nT^2] are (F-total/2)^2/4 and 100*(rate-2)^2.
    A,B,C,u,v = .25,0.,100.,total/8,200.
    rf = rs = 1.
    bf = bs = 0.
    missing = 0
    for k in 1:72
        z = h.bz[field-lag+1-k]
        if isfinite(z)
            bf += rf*wf*max(-z,0.)
            bs += rs*ws*max(-z,0.)
        else
            missing += 1
        end
        rf *= fast
        rs *= slow
        k%6==0 && 4missing<=k || continue
        previous = total + trailing_mean(series,2,k,0.34,index) - now
        isfinite(previous) || continue
        # Project the two exponential recurrences back k bins, scaling by
        # fast^k. The resulting observation has form z = a*F + b*rate.
        a,b,z = 1-rf/rs,bf+rf/rs*bs,previous*rf-(rf/rs)*total
        A += a*a
        B += a*b
        C += b*b
        u += a*z
        v += b*z
    end
    x,rate = partition_fit(A,B,C,u,v,total)
    y = total-x
    current = 0.
    count = 0
    for j in field-5:field
        z = h.bz[j]
        isfinite(z) || continue
        current += max(-z,0.)
        count += 1
    end
    count>0 || return nothing
    current /= count
    # Advance to issue before counting forecast bins. A partial bin of
    # the clock is excluded from all five-minute integrations.
    stop = FORECAST_STEPS + fld(index_age,STEP_MINUTES)
    result = 0.
    for k in 1:stop
        if k<=lag
            z = h.bz[field-lag+k]
            south = isfinite(z) ? max(-z,0.) : current
        else
            south = current*exp(-(k-lag)*STEP_HOURS/6)
        end
        xn = x*fast - wf*rate*south
        yn = y*slow - ws*rate*south
        k>stop-STEPS_PER_HOUR && (result += (-11+(x+y+xn+yn)/2)/STEPS_PER_HOUR)
        x,y = xn,yn
    end
    return result
end

# 'low' is the nominal fifth percentile, independent of a range controller.
# 'reference' is O'Brien and McPherron with the predicted driving.
function partition_point!(point,h,field,index,level,low,reference,index_age)
    length(point)==TARGET_COUNT || throw(DimensionMismatch("expected seven points and their minimum"))
    all(isfinite,point) && isfinite(low) && isfinite(reference) ||
        throw(ArgumentError("nonfinite partition forecast"))
    old = point[7]
    if Float32(low)<=-100f0
        change = (clamp(low,LOWEST_DST_NT,HIGHEST_DST_NT)-old)/32
    else
        projection = partition_seventh(h,field,index,level,index_age)
        isnothing(projection) && return false
        delta = projection-old
        agree = delta*(reference-old)>0
        change = delta * (agree ? 3/8 : 3/16)
    end
    updated = clamp(old+change,LOWEST_DST_NT,HIGHEST_DST_NT)
    (updated==old || changes_storm_class(old,updated)) && return false
    point[7] = updated
    point[8] = min(point[8],updated)
    return true
end
