# Verify the delayed-Dst calibration on development data, including the
# issues at which the first knot prevented a change. No model is fitted.
if !isdefined(@__MODULE__, :StormResearch)
    include(joinpath(@__DIR__, "..", "storm.jl"))
end
module DstLagCheck
using Statistics, Random
import ..StormResearch
const R = StormResearch
const S = R.SF

function interval(lo, hi, y)
    length(lo) == length(hi) == length(y) > 0 || error("unpaired interval scores")
    all(a -> all(isfinite,a), (lo,hi,y)) && all(lo .<= hi) || error("invalid interval data")
    width = hi - lo
    score = width + 20 .* (max.(0.,lo-y) + max.(0.,y-hi))
    return (; hits=sum(lo .<= y .<= hi), width=mean(width), mean_score=mean(score)), score
end

function week_interval(issues, changes)
    length(issues) == length(changes) && all(isfinite,changes) || error("unpaired weekly changes")
    totals = Dict{Int,Tuple{Float64,Int}}()
    for (t,delta) in zip(issues,changes)
        week = fld(t,7*24*60)
        s,n = get(totals,week,(0.,0))
        totals[week] = (s+delta,n+1)
    end
    weeks = sort!(collect(keys(totals)))
    length(weeks) >= 2 || error("at least two weeks are required")
    rng = Xoshiro(20261229)
    draws = map(1:10000) do _
        sum_score, count = 0., 0
        for j in eachindex(weeks)
            s,n = totals[rand(rng,weeks)]
            sum_score += s
            count += n
        end
        sum_score/count
    end
    return (; weeks=length(weeks), change=mean(changes), interval=quantile(draws,[.025,.975]))
end

function check(name)
    R.allow_post2019() && error("delayed Dst development requires a sealed assessment")
    R.require_assessment(R.FIRST_TEST_HOUR-1)
    dir = R.checked_run(name)
    raw = R.replay(dir,2014,2019,0,:default)
    revised = R.replay(dir,2014,2019,0,:default; dst_lag=true)
    raw.r == revised.r && raw.point == revised.point && raw.q[:,2:end,:] == revised.q[:,2:end,:] ||
        error("calibration changed a point or a later distribution")
    selected = findall(eachindex(raw.r)) do i
        iszero(raw.error_sd[i]) && 0 <= raw.ages[i][3] <= 10 && raw.ages[i][4] >= 60
    end
    Set(selected) == Set(keys(revised.lag_inputs)) || error("unexpected set of delayed issues")
    changed = findall(i -> raw.q[:,1,i] != revised.q[:,1,i], eachindex(raw.r))
    Set(changed) == Set(keys(revised.lag_slopes)) && issubset(changed,selected) ||
        error("missing or unexpected change")
    for i in selected
        a,b = R.replay_distribution(raw,1,i), R.replay_distribution(revised,1,i)
        first(a.values) == first(b.values) && a.lower_slope == b.lower_slope ||
            error("the lower tail changed")
        all(x -> S.probability_below(a,x)==S.probability_below(b,x), S.STORM_LEVELS_NT) ||
            error("a storm probability changed")
    end
    rows = filter(i -> isfinite(raw.y[1,i]),selected)
    function score(d)
        interval(clamp.(d.q[2,1,rows],-2000.,100.),clamp.(d.q[6,1,rows],-2000.,100.),d.y[1,rows])
    end
    before, a = score(raw)
    after, b = score(revised)
    weekly = week_interval(raw.issue[rows],b-a)
    return (; eligible=length(selected), scored=length(rows), changed=length(changed), before, after, weekly)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    println(DstLagCheck.check(only(ARGS)))
end
