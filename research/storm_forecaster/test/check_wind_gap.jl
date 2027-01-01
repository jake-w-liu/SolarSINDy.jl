# Paired development errors, retaining unchanged hours and repeated
# forecasts from the same storm. Use the received chronology throughout.
include(joinpath(@__DIR__,"..","storm.jl"))
module WindGapCheck
using Dates, Random, Statistics
import ..StormResearch
const R = StormResearch
const START = 1440 * Dates.value(Date(2014)-Date(1995))
const STOP = 1440 * Dates.value(Date(2020)-Date(1995))

function summarize(issue,old,new)
    length(issue)==length(old)==length(new)>0 || error("missing paired forecasts")
    all(isfinite,old) && all(isfinite,new) || error("invalid paired errors")
    all(i->START<=i<STOP,issue) || error("outside development chronology")
    function totals(days)
        bins = zeros(3,cld(STOP-START,1440days))
        for i in eachindex(issue)
            k = 1+fld(issue[i]-START,1440days)
            bins[1,k] += old[i]^2
            bins[2,k] += new[i]^2
            bins[3,k] += 1
        end
        return bins
    end
    function change(sums)
        a,b,n = sums
        return n>0 ? sqrt(b/n)-sqrt(a/n) : NaN
    end
    # Resample the calendar, including empty blocks. Keep all leads and
    # repeated issue times together. Skip draws with no paired target.
    blocks = totals(27)
    n = size(blocks,2)
    draws = rand(Xoshiro(111127),1:n,n,4000)
    delta = Float64[]
    for indices in eachcol(draws)
        sample = zeros(3)
        for i in indices
            sample .+= @view blocks[:,i]
        end
        value = change(sample)
        isfinite(value) && push!(delta,value)
    end
    weeks = totals(7)
    total = vec(sum(weeks;dims=2))
    deleted = [change(total-x) for x in eachcol(weeks) if 0<x[3]<total[3]]
    # Report sparse rows without pretending that one independent block
    # can measure sampling uncertainty.
    occupied = count(>(0),blocks[3,:])
    interval = occupied<2 || isempty(delta) ? nothing : quantile(delta,[.025,.975])
    rms(x) = sqrt(mean(abs2,x))
    return (;n=length(old),before=rms(old),after=rms(new),change=rms(new)-rms(old),
            closer=count(abs.(new).<abs.(old)),farther=count(abs.(new).>abs.(old)),
            blocks=occupied,draws=length(delta),interval,weeks=length(deleted),
            deleted=isempty(deleted) ? nothing : extrema(deleted))
end

function check(name,station,wind_gap)
    R.allow_post2019() && error("wind gap comparison requires a sealed assessment")
    R.require_assessment(R.FIRST_TEST_HOUR-1)
    dir = R.checked_run(name)
    options = (station_model=R.SF.load_station_model(station),station_response=true,
               dst_lag=true,index_gap=true)
    a = R.replay(dir,2014,2019,1,:recovery;options...)
    b = R.replay(dir,2014,2019,1,:recovery;options...,wind_gap)
    for key in (:r,:issue,:ages,:kind,:q,:y,:level,:refs,:equation,:tail,:lag_slopes)
        isequal(getproperty(a,key),getproperty(b,key)) || error("changed $key")
    end
    a.point[1,:]==b.point[1,:] || error("first hour changed")
    for i in eachindex(a.issue)
        a.point[:,i]==b.point[:,i] && continue
        R.SF.wind_gap_start(a.error_sd[i],a.ages[i]) || error("ineligible start changed")
        b.point[8,i]==min(a.point[8,i],minimum(b.point[1:7,i])) || error("inconsistent minimum")
        for t in (-30.,-50.,-100.,-150.,-200.,-250.,-300.)
            (a.point[:,i].<=t)==(b.point[:,i].<=t) || error("crossed $t nT")
        end
    end
    rows = R.outage_groups(a)["wind lost"]
    println("Wind gap model ",b.gap_checksum)
    println("Ordinary issues changed ",count(i->a.point[:,i]!=b.point[:,i],a.full))
    for hours in ((1,2,3,4,6,7),Tuple(1:7),((h,) for h in 1:7)...), cell in (:all,:start,:observed)
        key = [(i,h) for h in hours for i in R.comparison_rows(a,rows,h,cell)]
        isempty(key) && error("no observations for $hours, $cell")
        errors(d) = [d.point[h,i]-a.y[h,i] for (i,h) in key]
        times = [a.issue[i] for (i,h) in key]
        result = summarize(times,errors(a),errors(b))
        println((;hours,cell,result...))
    end
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)==3 || error("expected a run name, station file and wind gap file")
    WindGapCheck.check(ARGS...)
end
