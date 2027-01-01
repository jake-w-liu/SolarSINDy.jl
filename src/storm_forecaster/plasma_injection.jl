# Severe storms with a measured field but a long, explicitly recorded
# plasma delay. Use only features computed with the original issue limits.
const PLASMA_INJECTION_AVAILABLE = DateTime(2014)
const INJECTION_FIELDS = ("bz_15","by_15","b_15","bz_60b","bz_120b","southward_run",
                          "dst_change_3","dst_change_6","index_change_60",
                          "equation_error_1","equation_error_3","driver_now")
injection_columns(names) = map(k->only(findall(==(k),names)),INJECTION_FIELDS)
const INJECTION_COLUMNS = Base.OncePerProcess(() -> injection_columns(last(input_name_lists())))

@inline function plasma_injection_start(issue,limits,ages,level,sd)
    field,plasma,index,dst = ages
    0<=field<=10 && 1800<plasma<STEP_MINUTES*AGE_LIMIT_BINS &&
        0<=index<=10 && 0<=dst<60 && iszero(sd) &&
        LOWEST_DST_NT<=Float32(level)<=-150f0 || return false
    # A naturally missing plasma sample at a current cutoff is different
    # from an interruption. A cutoff older than a reported sample is invalid.
    lag = issue - STEP_MINUTES * limits.plasma
    return 10 < lag <= plasma && 0 <= issue - STEP_MINUTES*limits.field <= field
end

# With a constant input Q, dD/dt = -Q - D/tau has solution
# D(t) = D0 - (Q + D0/tau) * tau * (1-exp(-t/tau)).
# Average over [h-1,h] instead of using the value at the end of that hour.
@inline function injection_mean(level,net,h)
    tau = 7.7
    response = tau*(1-exp(-(h-1)/tau)*(-expm1(-1/tau))*tau)
    return level-net*response
end

function plasma_injection!(point,refs,level,values)
    length(point)==TARGET_COUNT && size(refs,1)>=3 && size(refs,2)==4 &&
        length(values)==length(INJECTION_FIELDS) ||
        throw(DimensionMismatch("expected eight points, four trajectories and twelve inputs"))
    start = Float64(Float32(level))
    x = map(v->Float64(Float32(v)),values)
    all(isfinite,point) && all(isfinite,@view(refs[2:3,3:4])) &&
        LOWEST_DST_NT<=start<=-150 && !any(isinf,x) ||
        throw(ArgumentError("invalid plasma injection inputs"))
    z,y,b,z1,z2,run,d3,d6,last,err1,err3,driver = x
    # Compare the squared mean southward component with half the
    # squared mean field magnitude. The southward component must have
    # strengthened relative to its mean 60 to 120 minutes earlier.
    z<0 && b>0 && 2z^2>=b^2 && 2abs(y)<=-z &&
        z1<0 && z<z2<=z/2 && d3<0 && d6<0 && last<0 && err1<0 || return false
    # After tau*log(5) hours of constant forcing the distance from
    # equilibrium has fallen to one fifth of its initial value. Use this
    # time as a limit on extrapolation from a continuous southward run.
    0<run<STEPS_PER_HOUR*7.7*log(5) && driver>=2 || return false
    input = 5.4*(driver-.5)
    decay = -start/7.7
    net = input-decay
    net>0 || return false
    # These overlap in time. The last hour is counted twice on purpose.
    # Reduce the third-hour change and require evidence of extra injection
    # on the scale of at least half an hour of passive decay.
    limit = isfinite(err3) ? max(0.,-(err1+err3)/4) : 0.
    changed = false
    for h in 2:3
        h==3 && -err1<decay/2 && continue
        old = point[h]
        bound = max(refs[h,3],refs[h,4],injection_mean(start,net,h))
        room = max(0.,old-bound)*(1-decay/input)
        move = h==2 ? min(room,limit) : min(room,-err1)/2
        next = clamp(old-move,LOWEST_DST_NT,HIGHEST_DST_NT)
        # An hourly threshold crossing is allowed only if the original
        # seven-hour minimum already reached that threshold.
        (next>=old || changes_warning_class(point[end],min(point[end],next))) && continue
        point[h] = next
        point[end] = min(point[end],next)
        changed = true
    end
    return changed
end
