# julia --project=native diagnostics/later_wind.jl
# Compare half-hour starts and later hourly means over the historical
# fixed 19*365 days from January 1995. Count distinct days separately.
if !isdefined(@__MODULE__, :StormResearch)
    include(joinpath(@__DIR__,"..","storm.jl"))
end
module LaterWind
using Statistics
import ..StormResearch as R
const BINS = 288*365*19
const LEADS = (1,2,3,4,5,6,7,8,10,12,15,18,21,24,30,36)
const CLASSES = ((1,2),(2,4),(4,8),(8,15),(15,99))

function trailing(x,w)
    w>0 || error("expected a positive trailing window")
    result = fill(NaN,length(x))
    # Subtract cumulative sums in the original order to preserve class ties.
    sums = zeros(w)
    counts = zeros(Int,w)
    total = 0.
    count = 0
    for i in eachindex(x)
        if isfinite(x[i])
            total += x[i]
            count += 1
        end
        j = mod1(i,w)
        n = count-counts[j]
        2n>=w && (result[i]=(total-sums[j])/n)
        sums[j],counts[j] = total,count
    end
    result
end

function summary(x,quiet,classes)
    current = trailing(x,6)
    later = trailing(x,12)
    starts = 289:6:length(x)-12*40
    return map(classes) do (lo,hi)
        rows = [i for i in starts if lo<=current[i]<hi]
        days = length(unique(fld.(rows.-1,288)))
        now = isempty(rows) ? missing : mean(current[rows])
        means = map(LEADS) do h
            v = filter(isfinite,later[rows .+ 12h])
            isempty(v) ? missing : mean(v)
        end
        fraction = map(y->(y-quiet)/(now-quiet),means)
        (;lo,hi,starts=length(rows),days,now,means,fraction)
    end
end

function read_wind(store,k)
    path = joinpath(store,"$k.f64")
    filesize(path)%8==0 && filesize(path)>=8BINS || error("incomplete five-minute archive")
    x = open(io->read!(io,Vector{Float64}(undef,BINS)),path)
    !any(isinf,x) && any(isfinite,x) || error("invalid wind observations")
    x
end

function main(args;io=stdout)
    isempty(args) || error("later_wind.jl takes no arguments")
    R.allow_post2019() && error("the development period must remain sealed")
    R.require_assessment(BINS÷12-1)
    bz,v,p = (read_wind(R.STORE,k) for k in (3,5,8))
    e = v.*max.(-bz,0.).*1e-3
    any(isfinite,e) || error("no paired field and speed")
    pressure = filter(isfinite,p)
    println(io,(;bins=BINS,leads_hours=LEADS,mean_driver_mvm=mean(filter(isfinite,e)),
                mean_pressure_npa=mean(pressure),median_pressure_npa=median!(pressure)))
    for (source,values,quiet,classes) in ((:driver_mvm,e,.35,CLASSES),
                                         (:pressure_npa,p,2.,((3,5),(5,8),(8,15),(15,99))))
        for x in summary(values,quiet,classes)
            println(io,(;source,quiet,x...))
        end
        exp6 = map(h->exp(-(h-.5)/6),LEADS)
        exp10 = map(h->exp(-(h-.5)/10),LEADS)
        println(io,(;source,exp6,exp10))
        if source==:driver_mvm
            blend = map(h->.7exp(-(h-.5)/4)+.3exp(-(h-.5)/20),LEADS)
            println(io,(;source,blend))
        end
    end
end
end

abspath(PROGRAM_FILE)==@__FILE__() && LaterWind.main(ARGS)
