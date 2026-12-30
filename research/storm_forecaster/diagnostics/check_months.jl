# julia --project=native diagnostics/check_months.jl RUN [VIEW]
# Width sensitivity at ordinary issue hours. No controller state is persisted.
if !isdefined(@__MODULE__, :StormResearch)
    include(joinpath(@__DIR__,"..","storm.jl"))
end
module MonthCheck
using Dates, Statistics
import ..StormResearch as R

function summarize(d,h,step)
    t = d.issue[d.full]
    !isempty(t) && issorted(t) && allunique(t) && all(iszero,t.%60) ||
        error("expected unique full-hour forecasts in chronological order")
    month = yearmonth.(R.EPOCH .+ Hour.(t .÷ 60 .- 1))
    y = d.y[h,d.full]
    lo,hi,width = R.interval_replay(d,h;step)
    all(isfinite,lo) && all(isfinite,hi) && all(lo.<=hi) && all(isfinite,width) ||
        error("invalid corrected interval")
    inside = lo .<= y .<= hi
    valid = isfinite.(y)
    severe = valid .& (d.level[d.full].<=-50)
    rates = Float64[]
    for date in unique(month)
        use = (month.==Ref(date)) .& valid
        count(use)>=400 && push!(rates,mean(inside[use]))
    end
    coverage(mask) = any(mask) ? mean(inside[mask]) : missing
    percentiles = isempty(rates) ? missing : quantile(rates,[.05,.5,.95])
    lowest = isempty(rates) ? missing : minimum(rates)
    return (;h,step,width=mean(width),n=count(valid),covered=coverage(valid),
             months=length(rates),percentiles,lowest,starts=count(severe),low_covered=coverage(severe))
end

function report(d;io=stdout)
    # The month of the completed hour, including a 00:00 issue, determines membership.
    println(io,(;run=basename(d.dir),view=d.view,hours=length(d.full)))
    return map(Iterators.product(R.LEADS,(0.,.002,.005,.01,.02,.04))) do (h,step)
        row = summarize(d,h,step)
        println(io,row)
        row
    end
end

function main(args;io=stdout)
    length(args) in (1,2) || error("use check_months.jl RUN [VIEW]")
    R.allow_post2019() && error("the development period must remain sealed")
    R.require_assessment(0)
    view = length(args)==1 ? 0 : parse(Int,args[2])
    view in (0,1) || error("expected view 0 or 1")
    dir = R.checked_run(args[1])
    first,last = R.calyear.(R.specification(dir)["test"])
    return report(R.replay(dir,first,last,view,:default);io)
end
end

abspath(PROGRAM_FILE)==@__FILE__() && MonthCheck.main(ARGS)
