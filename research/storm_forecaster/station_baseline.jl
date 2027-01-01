# Optional station-only estimate of the change in the common background.
# All daily inputs have a full day of clearance before a forecast can use
# them. At midnight even the last 12 minutes of yesterday may be in flight.
const ROTATION_DAYS = 27
const MAX_ROTATIONS = 12
const FIRST_BACKGROUND_DAY = 3ROTATION_DAYS + 2  # one-based

function station_days(full)
    n,bins = size(full)
    n==length(STATIONS) && bins%288==0 || throw(DimensionMismatch("expected whole station days"))
    days = bins÷288
    level = fill(NaN,n,days)
    activity = fill(Inf,days)
    hourly = Matrix{Float64}(undef,n,24)
    changes = Vector{Float64}(undef,n)
    for d in 1:days
        for s in 1:n
            for h in 1:24
                stop = 288(d-1)+12h
                total,count = 0.,0
                for b in stop-11:stop
                    x = full[s,b]
                    isfinite(x) || continue
                    total += x
                    count += 1
                end
                hourly[s,h] = count>=9 ? total/count : NaN
            end
            # Never change a site's daily mean by dropping parts of the
            # diurnal cycle. One unobserved hour excludes that site-day.
            level[s,d] = mean(@view hourly[s,:])
        end
        # Use the absolute common hourly change, scaled by latitude.
        # An isolated excursion at one observatory has limited influence.
        sum_change, hours = 0.,0
        for h in 2:24
            k = 0
            for s in 1:n
                x = (hourly[s,h]-hourly[s,h-1])/SCALE[s]
                isfinite(x) && (changes[k+=1]=x)
            end
            if k>=4
                sum_change += abs(median!(@view changes[1:k]))
                hours += 1
            end
        end
        hours>=20 && (activity[d]=sum_change/hours)
    end
    return (;level,activity)
end

# Estimate the field at one site on day d. Within each preceding rotation
# use the least active quarter of days, with at least 15 candidates. Fit
# the median pairwise slope between rotations and project to the issue day.
function quiet_trend(days,s,d)
    t = Float64[]
    y = Float64[]
    for j in 0:MAX_ROTATIONS-1
        stop = d-2-j*ROTATION_DAYS
        stop>=ROTATION_DAYS || break
        indices = filter(i->isfinite(days.level[s,i]) && isfinite(days.activity[i]),
                         stop-ROTATION_DAYS+1:stop)
        length(indices)>=15 || continue
        sort!(indices;by=i->(days.activity[i],i))
        resize!(indices,cld(length(indices),4))
        push!(t,mean(indices))
        push!(y,median(days.level[s,indices]))
    end
    length(t)>=3 || return NaN
    slopes = [(y[i]-y[j])/(t[i]-t[j]) for j in 2:length(t) for i in 1:j-1]
    slope = clamp(median!(slopes),-.25,.25)
    return median!(y .+ (d .- t).*slope)
end

# The current model subtracts a moving upper quartile from each station.
# A common overestimate of that background lowers the inferred Dst by
# the same amount. Add back half the discrepancy, limited to 6 nT.
function secular_offsets(data::Bins)
    days = station_days(data.full)
    n = length(days.activity)
    size(data.quiet)==(length(STATIONS),24n) || throw(DimensionMismatch("expected hourly quiet curves"))
    offset = zeros(n)
    for d in FIRST_BACKGROUND_DAY:n
        shifts = Float64[]
        for s in eachindex(STATIONS)
            predicted = quiet_trend(days,s,d)
            isfinite(predicted) || continue
            # Yesterday's quiet curve itself uses only still earlier days.
            background = mean(Float64,@view data.quiet[s,24(d-2)+1:24(d-1)])
            x = (background-predicted)/SCALE[s]
            abs(x)<40 && push!(shifts,x)
        end
        length(shifts)>=4 && (offset[d] = clamp(.5median!(shifts),-6.,6.))
    end
    return offset
end

function check_offsets(offsets,required)
    isnothing(offsets) && return
    Base.require_one_based_indexing(offsets)
    offsets isa AbstractVector{<:Real} && length(offsets)>=required &&
        all(x -> -6 <= x <= 6,offsets) || throw(ArgumentError("invalid daily station offsets"))
    return
end
