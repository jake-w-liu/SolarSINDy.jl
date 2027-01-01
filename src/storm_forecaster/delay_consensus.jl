# A fresh ground index and an explicitly delayed wind feed. The cutoff
# distinguishes an interrupted feed from holes in an otherwise current one.
# The observations themselves can be older than their delivery cutoffs.
const DELAY_CONSENSUS_AVAILABLE = DateTime(2014)

@inline function delayed_wind(issue,limits,ages,level,sd)
    field,plasma,index,dst = ages
    0 <= index <= 10 && 0 <= dst < 60 && iszero(sd) &&
        -150f0 < Float32(level) <= -50f0 || return false
    limits.field == limits.plasma && field == plasma || return false
    lag = issue - STEP_MINUTES*limits.field
    return 10 < lag <= field < STEP_MINUTES*AGE_LIMIT_BINS
end

# Independent of the training code. Match its four physical trajectories
# from the same fresh ground level, including the pressure of the latest
# measured half hour at startup, the midpoint convention for the predicted
# driver, and rounding after each five-minute contribution to an hour.
function delay_trajectories(w::WindWindow,now::PresentWind,level,driving)
    length(driving)==FORECAST_HOURS ||
        throw(DimensionMismatch("expected seven hourly drivers"))
    hours = map(driving) do e
        isnan(e) && return QUIET_FIELD_MV_M
        0 <= e && isfinite(Float32(e)) || throw(ArgumentError("invalid hourly driver"))
        Float64(Float32(e))
    end
    p0 = reference_start_pressure(w,now)
    a = b = level - second_pressure_term(p0)
    c = d = level - burton_pressure(p0)
    decay = exp(-STEP_HOURS/7.7)
    function burton(x,e)
        equilibrium = 7.7 * (e > .5 ? -5.4 * (e-.5) : 0.)
        return equilibrium + (x-equilibrium)*decay
    end
    out = zeros(Float32,3,4)
    for j in 1:3STEPS_PER_HOUR
        i = now.first_step+j-1
        if i<=WINDOW_BINS
            relax = predicted = i>=1 && isfinite(w.driver[i]) ? w.driver[i] : now.driver
            p = i>=1 && isfinite(w.pressure[i]) ? w.pressure[i] : now.pressure
        else
            t = wind_age(i)
            relax = continued(:relaxing,now.driver,t,NO_PRESSURES)
            predicted = continued(:predicted,now.driver,t,hours,Midpoints)
            p = later_pressure(now.pressure,t,false,NO_PRESSURES)
        end
        a = second_step(a,relax)
        b = second_step(b,predicted)
        c = burton(c,relax)
        d = burton(d,predicted)
        h = cld(j,STEPS_PER_HOUR)
        u,v = second_pressure_term(p),burton_pressure(p)
        out[h,1] += (a+u)/STEPS_PER_HOUR
        out[h,2] += (b+u)/STEPS_PER_HOUR
        out[h,3] += (c+v)/STEPS_PER_HOUR
        out[h,4] += (d+v)/STEPS_PER_HOUR
    end
    return out
end

# Return the shortest move toward all five estimates. The current level
# supplies the persistence estimate. A zero vote means that at least one
# estimate lies on either side of the point or coincides with it.
@inline function delay_vote(point,level,refs,h)
    lo,hi = extrema(@view refs[h,:])
    return clamp(point[h],min(lo,level),max(hi,level))-point[h]
end

# Match the elapsed times and single precision used by index_inputs!.
# An observation later than the reported cutoff cannot enter these slopes.
const DELAY_CHANGES = ("index_change_15","index_change_30","index_change_60",
                       "dst_change_1","dst_change_3","dst_change_6")
function delay_changes(h,s)
    index = IndexReadings(h.index)
    last = s.known.index
    level = trailing_mean(index,2,0,0.34,last)
    change(bins) = Float32(level-trailing_mean(index,2,bins,0.34,last))
    dst = current_dst(h,s.issue,s.known,s.level)
    earlier(hours) = Float32(dst-issue_hour(h,s.issue,s.known,hours))
    return (change(3),change(6),change(12),earlier(1),earlier(3),earlier(6))
end

# Match the shortest and longest observation windows to distinct
# evidence. During the first two hours use the measured index change
# only if it exceeds both a passive hourly decay scale and twice the
# preceding change in hourly means. Once the missing interval spans two
# relaxation times, require the direction to agree with the ground record.
# Intermediate delays have neither basis for a change.
function delay_fraction(move,start,age,lag,travel,driver,changes)
    iszero(move) && return 0.
    short,half,hour,one,three,six = changes
    up = move>0
    passive = abs(start)/7.7
    if age<=120
        up && (start<=-100 || driver>.5) && return 0.
        isfinite(hour) && isfinite(one) || return 0.
        (up ? hour : -hour) >= max(passive,2abs(one)) || return 0.
        return up ? 1. : .5
    end
    lag-travel>=2FIELD_RELAXATION_MIN || return 0.
    all(isfinite,(short,half,hour)) || return 0.
    direction = up ? 1 : -1
    count(v->direction*v>=0,(short,half,hour))>=2 || return 0.
    if up || start<=-100
        all(isfinite,(three,six)) && direction*three>=0 && direction*six>=0 || return 0.
    end
    # A prolonged gap cannot establish that strong driving has persisted.
    !up && 5.4max(0.,driver-.5)>passive && return 0.
    return 1.
end

function delay_consensus!(point,refs,level,age,driver,travel,lag,changes)
    length(point)==TARGET_COUNT && size(refs,1)>=3 && size(refs,2)==4 && length(changes)==6 ||
        throw(DimensionMismatch("expected eight points, four trajectories and six changes"))
    motion = Float64.(Float32.(changes))
    all(isfinite,point) && all(isfinite,@view(refs[1:3,:])) &&
        -150f0 < Float32(level) <= -50f0 && 0 <= Float32(driver) < Inf &&
        0 < Float32(travel) < Inf && 10 < lag <= age < STEP_MINUTES*AGE_LIMIT_BINS &&
        !any(isinf,motion) ||
        throw(ArgumentError("invalid delayed wind inputs"))
    # Make every decision from the unadjusted path. Changes cannot
    # manufacture agreement at the next hour.
    start = Float64(Float32(level))
    a,b,c = ntuple(h->delay_vote(point,start,refs,h),3)
    coherent = a*b > 0 && b*c > 0
    growing = abs(a)<=abs(b)<=abs(c)
    driving = Float64(Float32(driver))
    duration = Float64(Float32(travel))
    gap = max(0.,age-duration)
    # Do not correct the second hour at a deep start under active
    # driving. After one full hour of unobserved input require the
    # agreement to persist through all three forecast hours.
    second = (start > -100 || driving <= .5) && (gap <= 60 || coherent)
    w2 = second ? .5/(1+gap/FIELD_RELAXATION_MIN) : 0.
    w3 = coherent ? (growing ? .4 : .25) : 0.
    changed = false
    for (h,move) in ((2,w2*b),(3,w3*c))
        old = point[h]
        old > -150 || continue
        share = delay_fraction(move,start,age,lag,duration,driving,motion)
        iszero(share) && continue
        # Screen the full proposal before reducing the size of a recent
        # decline. Shortening a rejected move must not make it eligible.
        changes_warning_class(old,old+move) && continue
        next = clamp(old+share*move,LOWEST_DST_NT,HIGHEST_DST_NT)
        (old==next || changes_warning_class(old,next)) && continue
        point[h] = next
        point[end] = min(point[end],next)
        changed = true
    end
    return changed
end
