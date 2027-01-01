# julia --project=native --check-bounds=yes test/trial_cases.jl
# Write temporary cases for the independent scalar check in check_trial.jl.
# No fitted weights, service histories or forecasts are changed.
if !isdefined(@__MODULE__, :StormResearch)
    include(joinpath(@__DIR__,"..","storm.jl"))
end
module TrialCases
using Dates
import ..StormResearch as R
const Z = R.normal_z.([.01,.05,.25,.5,.75,.95,.99])
const INPUTS = ("p_15","p_30b","p_60b","offset","mean_offset","dst_change_1")

function quiet(d,i)
    field,_,index,_ = d.ages[i]
    d.error_sd[i]>0 && d.level[i]>-30 && d.driver[i]<2 && max(field,index)<=10
end

# Prefix sums by UTC clock hour. A whole-day source can only enter a
# query after its own lead has matured on the last received page.
function history(d)
    ts = d.issue[d.full]
    !isempty(ts) && issorted(ts) && allunique(ts) &&
        all(i->d.kind[i]==0 && d.issue[i]%60==0,d.full) || error("invalid clock history")
    return map(0:23) do hour
        rows = [i for i in d.full if d.issue[i]÷60%24==hour && quiet(d,i)]
        total = zeros(7,length(rows)+1)
        count = zeros(Int,size(total))
        for (j,i) in pairs(rows), h in 1:7
            e = d.y[h,i]-d.point[h,i]
            # Independently enumerate the first monthly change after
            # this issue instead of using the replay's date formula.
            issue = DateTime(1995)+Minute(d.issue[i])
            reset = DateTime(year(issue),month(issue),9)
            issue>=reset && (reset += Month(1))
            if d.view==1 && reset>=DateTime(2011,2) && issue+Hour(h-1)+Minute(125)>=reset
                e = NaN
            end
            total[h,j+1] = total[h,j]+(isfinite(e) ? clamp(e,-15.,15.) : 0.)
            count[h,j+1] = count[h,j]+isfinite(e)
        end
        (;issue=d.issue[rows],total,count)
    end
end

function clock(hist,d,i)
    minute,arrived = d.issue[i],d.arrived[i]
    arrived<=minute || error("a receipt cannot follow the issue")
    b = zeros(7)
    quiet(d,i) || return b
    start,remainder = fldmod(minute,60)
    fraction = remainder/60
    for (hour,factor) in ((start,1-fraction),(start+1,fraction))
        iszero(factor) && continue
        p = hist[hour%24+1]
        a = searchsortedfirst(p.issue,60*(hour-90*24))
        for h in 1:7
            cutoff = arrived-60*(h-1)-(d.view==1 ? 125 : 60)
            z = searchsortedlast(p.issue,cutoff)+1
            if z>a
                b[h] += factor*(p.total[h,z]-p.total[h,a])/(30+p.count[h,z]-p.count[h,a])
            end
        end
    end
    b
end

# Interpolate normal scores and invert the quadratic tails analytically.
function below(q,tail,x)
    k = clamp(searchsortedlast(q,x),1,6)
    slope = (Z[k+1]-Z[k])/(q[k+1]-q[k])
    a = clamp(x,q[1],q[end])
    v = abs(x-a)*slope
    distance = 2v/(sqrt(1+4tail*v)+1)
    R.normal_cdf(Z[k]+(a-q[k])*slope+sign(x-a)*distance)
end

function probability(q,tail,burton)
    odds(x) = maximum(k->below(view(q,:,k),tail,x),1:8)
    p = odds(-100.)
    translated = q[:,8] .- q[4,8] .+ minimum(burton)
    a,b,c = (below(translated,tail,x) for x in (-200.,-100.,-50.))
    c>a || return p
    low,high = odds(-200.),odds(-50.)
    shifted = low+(high-low)*((b-a)/(c-a))
    individual = maximum(k->below(view(q,:,k),tail,-100.),1:7)
    return max(individual,clamp(p+(2/3)*(shifted-p),low,high))
end

function forecast(d,i,bias,measurements)
    field,plasma,index,dst = d.ages[i]
    level,driver,sd = d.level[i],d.driver[i],d.error_sd[i]
    obrien = d.refs[:,2,i]
    base = d.point[:,i]
    point = copy(base)
    q = d.q[:,:,i]
    point[1:7] .+= clamp(1+base[8]/60,.5,1.) .* bias
    if field>420 && index<=10 && sd>0
        point[1] = (base[1]+d.last_level[i])/2
    end
    strong = driver>=2 && sd>0
    lost = index==7200 && dst<=1440 && level<=-50
    if (strong || lost) && max(field,plasma)<=10 && level>-100
        w = (0:6)./12 .* ifelse.(lost .& (obrien.>=level),.5,1.)
        point[1:7] .+= w .* (obrien .- base[1:7])
    end
    clamp!(point,-2000.,100.)
    point[8] = minimum(point)
    if 60<min(index,dst)<=1440 && min(field,plasma)<=5 && index<7200 && sd>0 && q[4,1]>-30
        gap = q[5:7,1].-q[4,1]
        q[5:7,1] .+= gap./gap[2]
    end
    prob = probability(q,d.tail,d.refs[:,4,i])
    upper = q[6,1]
    adaptive = copy(point)
    a,b,c,offset,mean_offset,change = measurements
    if sd==0 && index<=10 && dst>=60
        age = fld(dst,60)
        drift = isfinite(offset) && isfinite(mean_offset) ? mean_offset-offset : 0.
        drift *= min((age-1)/10,.5)
        if level>-50
            share = clamp.((-50 .- point[1:7])./100,0.,.5)
            adaptive[1:7] .+= share.*(obrien.-point[1:7])
        end
        adaptive[1:7] .+= drift.*(1 .- (0:6)./12)
        median = q[4,1]
        q[:,1] = median+drift .+ sign.(Z).*hypot.(q[:,1].-median,sqrt(min(age,6)).*Z)
    end
    active = level<=-50 && driver>=2 && max(field,plasma)<=10 &&
             all(x->isfinite(x) && x>=0,(a,b,c))
    # The historical trial predates the explicit cap on station uncertainty.
    # Count cases where the current policy declines that pressure correction.
    excluded = active && !isnan(sd) && Float32(sd)>R.SF.STATION_PRESSURE_MAX_ERROR_NT
    if active && !excluded
        pressure = (.25a+.25b+.5c)^2
        weight = (pressure^2-9)/(pressure^2+9)
        median = q[4,5:7]
        scale = (median.-q[2,5:7])./Z[6]
        density = exp.(-.5 .* ((-100 .- median)./scale).^2)./sqrt(2pi)
        adaptive[5:7] .-= weight.*scale.*density.*((1:3)./3)
    end
    clamp!(adaptive,-2000.,100.)
    adaptive[8] = minimum(adaptive)
    recovered = copy(adaptive)
    if isfinite(Float32(level)) && Float32(level)<=-150 && isfinite(Float32(change)) && Float32(change)<=-40 &&
       isfinite(sd) && sd>0 && max(field,index)<=10 && 180<plasma<=7200
        variance = min(sd,4.)^2
        share = variance/(variance+16)*min((plasma-180)/1260,1.)
        recovered[1:7] .+= share.*max.(0.,d.equation[:,i].-adaptive[1:7])
    end
    clamp!(recovered,-2000.,100.)
    recovered[8] = minimum(recovered)
    all(recovered.>=adaptive) && recovered[8]==adaptive[8] || error("recovery deepened a forecast")
    q[:,2:8]==d.q[:,2:8,i] || error("changed a later range")
    return (;point,upper,prob,adaptive,first=q[:,1],recovered,excluded)
end

function cases(file,d,inputs)
    n = length(d.issue)
    n>0 && size(inputs)==(6,n) && d.view in (0,1) && d.mode==:default &&
        issorted(d.issue) && all(i->d.s.view[i]==d.view,d.r) || error("unaligned trial inputs")
    R.require_assessment(R.last_target_hour(last(d.issue)))
    hist = history(d)
    skipped = 0
    open(file,"w") do io
        for i in eachindex(d.issue)
            p = forecast(d,i,clock(hist,d,i),inputs[:,i])
            skipped += p.excluded
            row = Float64[d.issue[i],d.kind[i],d.level[i],d.driver[i],d.error_sd[i],
                          d.ages[i]...,d.point[:,i]...,d.last_level[i],d.refs[:,2,i]...,d.refs[:,4,i]...,
                          vec(d.q[:,:,i])...,d.tail,d.y[:,i]...,p.point...,p.upper,p.prob,i-1,
                          d.arrived[i],d.view,inputs[1:5,i]...,p.adaptive...,p.first...,d.equation[:,i]...,
                          inputs[6,i],p.recovered...]
            length(row)==145 || error("unexpected trial record size")
            write(io,row)
        end
    end
    return (;view=d.view,n,pressure_excluded=skipped)
end

function collect_cases(file,view)
    dir = R.checked_run("norm")
    spec = R.specification(dir)
    spec["train"]==[720,166368] && spec["test"]==[166560,219143] && !R.held(spec) ||
        error("expected the ordinary development split")
    d = R.replay(dir,2014,2019,view,:default)
    length(d.issue)==(131441,95335)[view+1] || error("unexpected development issue count")
    names,x = R.features(dir,"",d.s.n)
    columns = [R.feature(names,k) for k in INPUTS]
    inputs = Float64.(x[columns,d.r])
    return cases(file,d,inputs)
end

function verify(file)
    script = joinpath(@__DIR__,"check_trial.jl")
    run(`$(Base.julia_cmd()) --startup-file=no --threads=1 --check-bounds=yes $script $file`)
end

function main(args)
    isempty(args) || error("trial_cases.jl takes no arguments")
    R.allow_post2019() && error("the development period must remain sealed")
    R.require_assessment(R.FIRST_TEST_HOUR-1)
    for view in (0,1)
        mktempdir() do folder
            file = joinpath(folder,"trial.f64")
            println(collect_cases(file,view))
            GC.gc()
            verify(file)
        end
    end
end
end

abspath(PROGRAM_FILE)==@__FILE__() && TrialCases.main(ARGS)
