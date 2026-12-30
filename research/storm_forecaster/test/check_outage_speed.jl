# Compare two estimates of the next seven hourly wind speeds, independently
# of the Dst fit. The comparison uses only the development period.
if !isdefined(@__MODULE__, :StormResearch)
    include(joinpath(@__DIR__, "..", "storm.jl"))
end

module OutageSpeedCheck
using Dates, Random, Statistics
import ..StormResearch
const R = StormResearch
const S = R.SF

"One issue every twelve hours. Observe the target only after making the forecast."
function paired(h, first, last, delay; extended_memory=false)
    first <= last < DateTime(2020) || error("invalid development period")
    window = S.WindWindow()
    issues = Int[]
    errors = NTuple{7,Float64}[]
    baseline = NTuple{7,Float64}[]
    missing_field = incomplete = blends = guarded = 0
    for date in first:Hour(12):last
        t = S.minutes_after(h,date)
        R.within_scope(t) && date + Hour(7) < DateTime(2020) || error("target outside development")
        # The first extended case is one bin past the five-day cutoff.
        lag = 60delay + (extended_memory && delay == 120 ? 5 : 0)
        k = S.known_at(t; plasma_delay=lag)
        f = S.forecast_outage_speed(h,t; known=k,window,extended_memory)
        if isnothing(f)
            missing_field += 1
            continue
        end
        control = if extended_memory
            ordinary = S.forecast_outage_speed(h,t; known=k,window)
            ordinary.baseline == f.baseline || error("changed the held speed")
            ordinary.hourly
        else
            f.baseline
        end
        # Hour j consists of the twelve complete bins ending at t + 60j.
        function observed(j)
            stop = t ÷ 5 + 12j
            stop <= length(h.v) || return NaN
            vals = filter(isfinite,h.v[stop-11:stop])
            return length(vals) >= 9 ? mean(vals) : NaN
        end
        y = ntuple(observed,7)
        if !all(isfinite,y)
            incomplete += 1
            continue
        end
        all(isfinite,f.hourly) && isfinite(f.baseline) || error("nonfinite speed forecast")
        all(x -> (x >= 600) == (f.baseline >= 600),f.hourly) || error("changed 600 km/s classification")
        push!(issues,t)
        push!(errors, f.hourly .- y)
        push!(baseline, control .- y)
        blends += count(x -> x in (:rotation,:extended_rotation),f.source)
        guarded += count(==(:threshold),f.source)
    end
    isempty(issues) && error("no paired issues")
    return (;issues,errors=stack(errors),baseline=stack(baseline),missing_field,incomplete,blends,guarded)
end

"Resample entire 35-day blocks with all seven leads and both forecasts together."
function compare(d)
    block = d.issues .÷ (35*1440)
    ids = Dict(w=>j for (j,w) in enumerate(unique(block)))
    n = length(ids)
    n >= 2 || error("fewer than two time blocks")
    sums = zeros(n,3)
    for (i,k) in pairs(block)
        j = ids[k]
        sums[j,1] += sum(abs2,view(d.baseline,:,i))
        sums[j,2] += sum(abs2,view(d.errors,:,i))
        sums[j,3] += 7
    end
    rng = Xoshiro(20261230)
    function difference()
        a = b = m = 0.0
        for _ in 1:n
            i = rand(rng,1:n)
            a += sums[i,1]
            b += sums[i,2]
            m += sums[i,3]
        end
        return (sqrt(b)-sqrt(a))/sqrt(m)
    end
    ci = quantile([difference() for _ in 1:10000],[.025,.975])
    bylead(err) = vec(sqrt.(mean(abs2,err;dims=2)))
    return (; paired=length(d.issues), d.missing_field,d.incomplete,d.blends,d.guarded,
            blocks=n, baseline=sqrt(mean(abs2,d.baseline)), revised=sqrt(mean(abs2,d.errors)),
            difference95=ci, by_lead=bylead(d.errors)-bylead(d.baseline))
end

function run(args=ARGS)
    isempty(args) || args == ["--extended-memory"] || error("expected only --extended-memory")
    extended_memory = !isempty(args)
    delays = extended_memory ? (120,144,168,216) : (48,96,168)
    R.allow_post2019() && error("use the sealed development configuration")
    archive = R.stored_history()
    received = R.received_history(archive,nothing).late
    for (view,h,start) in ((1,received,DateTime(2001,10,1)),(0,archive,DateTime(1995,2,1)))
        for delay in delays, (first,last) in ((start,DateTime(2013,12,31,12)),
                                           (DateTime(2014),DateTime(2019,12,31,12)))
            d = paired(h, first, last, delay; extended_memory)
            if extended_memory
                minutes = 60delay + (delay == 120 ? 5 : 0)
                println((;view,minutes,first,last,control=:rotation,compare(d)...))
            else
                println((;view,delay,first,last,compare(d)...))
            end
        end
    end
end
end

abspath(PROGRAM_FILE) == @__FILE__() && OutageSpeedCheck.run()
