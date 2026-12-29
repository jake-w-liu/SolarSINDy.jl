# The relaxation trial uses the same physical inputs as the research
# reference in references.jl. Keep the two integrations independent.
@inline function use_relaxation(level,driver,ages)
    field,plasma,index,_ = ages
    return field<=10 && index<=10 && plasma>1800 && Float32(level)<=-50f0 && 0<=Float32(driver)<2f0
end

@inline burton_pressure(p) = .20 * sqrt(6241.5 * p) - 20.

# For an up-to-date ground index, the start is the measured level with no
# carry step. E is in mV/m, pressure in nPa, Dst in nT and decay time in h.
function burton_relaxing(w::WindWindow,now::PresentWind,level)
    x = level - burton_pressure(reference_start_pressure(w,now))
    decay = exp(-STEP_HOURS/7.7)
    out = zeros(FORECAST_HOURS)
    for k in 1:FORECAST_STEPS
        i = now.first_step+k-1
        if i > WINDOW_BINS
            minutes = wind_age(i)
            e = continued(:relaxing,now.driver,minutes,NO_PRESSURES)
            p = later_pressure(now.pressure,minutes,false,NO_PRESSURES)
        else
            e = i>=1 && isfinite(w.driver[i]) ? w.driver[i] : now.driver
            p = i>=1 && isfinite(w.pressure[i]) ? w.pressure[i] : now.pressure
        end
        injection = -5.4 * max(0.,e-.5)
        x = decay*x + 7.7*(1-decay)*injection
        out[cld(k,STEPS_PER_HOUR)] += (x + burton_pressure(p))/STEPS_PER_HOUR
    end
    return out
end

function mix_relaxation!(point,burton)
    length(point)==TARGET_COUNT && length(burton)==FORECAST_HOURS ||
        throw(DimensionMismatch("expected eight points and seven Burton values"))
    all(isfinite,burton) || throw(ArgumentError("nonfinite Burton forecast"))
    # Five earlier chronological comparisons agreed on hours 2–5.
    # Their refitted mean share on the development training set was 0.1674.
    for h in 2:5
        point[h] = clamp(point[h]+(burton[h]-point[h])/6,LOWEST_DST_NT,HIGHEST_DST_NT)
        point[end] = min(point[end],point[h])
    end
    return point
end
