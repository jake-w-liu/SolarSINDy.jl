# Compare paired errors on the received development sample. These changes
# were selected during development and are not independent validation.
if !isdefined(@__MODULE__, :StormResearch)
    include(joinpath(@__DIR__,"..","storm.jl"))
end
module StationResponseCheck
using Statistics, Random
import ..StormResearch
const R = StormResearch

function paired(issue, before, after)
    length(before) == length(after) == length(issue) > 0 || error("missing paired forecasts")
    all(isfinite,before) && all(isfinite,after) || error("invalid errors")
    ids = fld.(issue,7*24*60)
    weeks = sort(unique(ids))
    length(weeks)>=2 || error("at least two separate weeks are needed")
    byweek = [findall(==(week),ids) for week in weeks]
    sizes = length.(byweek)
    a = [sum(abs2,before[i]) for i in byweek]
    b = [sum(abs2,after[i]) for i in byweek]
    rng = Xoshiro(20261229)
    deltas = map(1:5000) do _
        take = rand(rng,eachindex(weeks),length(weeks))
        (sqrt(sum(b[take]))-sqrt(sum(a[take])))/sqrt(sum(sizes[take]))
    end
    years = R.calyear.(fld.(issue,60))
    rms(x) = sqrt(mean(abs2,x))
    byyear = map(sort(unique(years))) do year
        i = findall(==(year),years)
        (; year,n=length(i),change=rms(after[i])-rms(before[i]))
    end
    return (; n=length(issue),weeks=length(weeks),before=rms(before),after=rms(after),
            interval=quantile(deltas,[.025,.975]),byyear)
end

function check(name,fit)
    R.allow_post2019() && error("station response requires a sealed assessment")
    R.require_assessment(R.FIRST_TEST_HOUR-1)
    dir = R.checked_run(name)
    station_model = R.SF.load_station_model(fit)
    a = R.replay(dir,2014,2019,1,:recovery;station_model)
    b = R.replay(dir,2014,2019,1,:recovery;station_model,station_response=true)
    a.r==b.r && a.q==b.q && a.point[2:4,:]==b.point[2:4,:] ||
        error("mismatched rows, intervals or unaffected points")
    for h in (1,5,6,7)
        # All affected issues at hour one, ordinary on-the-hour starts
        # for pressure, excluding repeated simulated outages of a storm.
        rows = h==1 ? eachindex(a.r) : a.full
        ix = filter(i -> isfinite(a.y[h,i]) && a.point[h,i]!=b.point[h,i],rows)
        y = a.y[h,ix]
        println("hour ",h," ",paired(a.issue[ix],a.point[h,ix]-y,b.point[h,ix]-y))
    end
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)==2 || error("expected run name and station file")
    StationResponseCheck.check(ARGS...)
end
