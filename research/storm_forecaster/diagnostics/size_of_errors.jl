# julia --project=native diagnostics/size_of_errors.jl RUN...
# Compare historical Gaussian error scales. Nothing is written to a model.
if !isdefined(@__MODULE__, :StormResearch)
    include(joinpath(@__DIR__,"..","storm.jl"))
end
module ErrorSize
using Statistics
import ..StormResearch as R
const ORIGINAL = (2.,.6,0.,.30,.08,.08,0.)
const FACTORS = (.1,.15,.2,.25,.3,.35,.4,.5,.6,.8,1.)

# Adaptive Nelder-Mead. Preserve the historical 5% initial simplex, the
# 4000-call budget and stopping tests in parameter and likelihood units.
function minimize(f,start)
    n = length(start)
    n>0 && all(isfinite,start) || error("invalid initial point")
    expand,contract,shrink = 1+2/n,.75-.5/n,1-1/n
    x = [copy(start) for _ in 1:n+1]
    for k in 1:n
        x[k+1][k] = iszero(start[k]) ? .00025 : 1.05start[k]
    end
    evaluations = 0
    function cost(a)
        evaluations += 1
        evaluations<=4000 || error("error-scale fit exhausted the evaluation budget")
        v = f(a)
        isfinite(v) ? v : Inf
    end
    values = cost.(x)
    for iteration in 1:4000
        order = sortperm(values)
        x,values = x[order],values[order]
        isfinite(values[1]) || error("no valid initial error scale")
        if values[end]-values[1]<=1e-7 && all(v->maximum(abs,v.-x[1])<=1e-4,x)
            return (;point=x[1],loss=values[1],evaluations,iteration)
        end
        center = sum(x[1:n])/n
        reflected = 2center-x[end]
        candidate = cost(reflected)
        if candidate<values[1]
            enlarged = center.+expand.*(center.-x[end])
            extended = cost(enlarged)
            x[end],values[end] = extended<candidate ? (enlarged,extended) : (reflected,candidate)
        elseif candidate<values[n]
            x[end],values[end] = reflected,candidate
        else
            outside = candidate<values[end]
            base = outside ? reflected : x[end]
            narrowed = center.+contract.*(base.-center)
            narrowed_cost = cost(narrowed)
            if outside ? narrowed_cost<=candidate : narrowed_cost<values[end]
                x[end],values[end] = narrowed,narrowed_cost
            else
                for k in 2:n+1
                    x[k] = x[1].+shrink.*(x[k].-x[1])
                    values[k] = cost(x[k])
                end
            end
        end
    end
    error("error-scale fit did not converge")
end

function sample(s,point,y,level)
    n = length(level)
    size(point)==size(y)==(8,n) || error("misaligned point and target matrices")
    any(s.train .& s.test) && error("overlapping train and test rows")
    on = vec(all(isfinite,point;dims=1) .& all(isfinite,y;dims=1))
    low = vec(point[8,:])
    active = (level.<=-25) .| (low.<=-30) .| (abs.(low.-level).>=12)
    # One uniform draw per original table row, before any filtering.
    selected = on .& s.train .& (R.uniforms(1,n).<ifelse.(active,.5,.125))
    even = findall(selected .& iseven.(s.years))
    odd = findall(selected .& isodd.(s.years))
    test = findall(on .& s.test .& (s.kind.==0))
    any(isempty,(even,odd,test)) && error("empty error-scale sample")
    return (;even,odd,test,weights=ifelse.(active,1.,4.))
end

function read_data(dir)
    spec = R.specification(dir)
    R.require_assessment(maximum((spec["test"][2],spec["train"][2]+R.HORIZON)))
    R.verify_replay_files(dir,"share")
    s = R.masks_for(dir)
    names,x = R.features(dir,"",s.n)
    z = Float64.(x[R.feature(names,"zero_level"),:])
    level = Float64.(R.column(dir,"level.f32",Float32,s.n)).-z
    base = Float64.(R.matrix(dir,"base",8,s.n)).-z'
    point = R.point_array(dir,s.n).-z'
    observed = Float64.(R.truth(s.n)).-z'
    spread = R.matrix(dir,"spread",8,s.n)
    selected = sample(s,point,observed,level)
    function data(rows)
        widths = Float64.(spread[:,rows])
        widths[isnan.(widths)] .= 0.
        y = observed[:,rows].-point[:,rows]
        estimates = base[:,rows]
        l = level[rows]
        all(a->all(isfinite,a),(widths,y,estimates,l)) || error("invalid scale inputs")
        return (;level=l,spread=widths,base=estimates,error=y,weight=selected.weights[rows])
    end
    return data(selected.even),data(selected.odd),data(selected.test)
end

@inline function variance(p,d,h,j)
    level,x = d.level[j],d.base[h,j]
    (p[1]+p[2]*min(h,7))^2+(p[3]*d.spread[h,j])^2+(p[4]*(x-level))^2+
        (p[5]*min(level,0.))^2+(p[6]*min(x,0.))^2+(p[7]*d.spread[7,j])^2
end

function loss(p,d;factor=1.)
    total = 0.
    for j in eachindex(d.level), h in 1:8
        v = factor*variance(p,d,h,j)
        0<v<Inf || return Inf
        total += d.weight[j]*(log(v)+d.error[h,j]^2/v)
    end
    return total/(16sum(d.weight))
end

function fit(d,free,start)
    p = zeros(7)
    function cost(x)
        p[free] = x
        loss(p,d)
    end
    answer = minimize(cost,start)
    p[free] = abs.(answer.point)
    return p
end

function report(dir;io=stdout)
    fitdata,other,test = read_data(dir)
    plain = fit(fitdata,[1,2,4,6],[2.1,.67,.75,.13])
    wind = fit(fitdata,[1,2,3,4,6],[2.8,.33,1.45,.53,.09])
    both = fit(fitdata,[1,2,3,4,6,7],[2.8,.33,1.3,.5,.09,.2])
    println(io,(;run=basename(dir),parameters=(:constant,:per_hour,:spread,:change,:level,:base,:spread_7),
                plain,wind,both))
    println(io,"The best original multiplier uses each sample's own outcomes. It is retrospective.")
    for (sample,d) in ((:even_training,fitdata),(:odd_training,other),(:test,test))
        best = minimum(m->loss(ORIGINAL,d;factor=m),FACTORS)
        println(io,(;sample,n=length(d.level),best,plain=loss(plain,d),wind=loss(wind,d),both=loss(both,d)))
        sample==:even_training && continue
        for (group,use) in ((:quiet,d.level.>-25),(:moderate,-50 .< d.level .<=-25),
                            (:storm,-100 .< d.level .<=-50),(:intense,d.level.<=-100),
                            (:spread15,d.spread[7,:].>=15),(:spread30,d.spread[7,:].>=30))
            rows = findall(use)
            length(rows)>=100 || continue
            ratios(p) = [sqrt(mean(j->d.error[h,j]^2/variance(p,d,h,j),rows)) for h in 1:8]
            println(io,(;sample,group,n=length(rows),original=ratios(ORIGINAL),
                        wind=ratios(wind),both=ratios(both)))
        end
    end
end

function main(args)
    !isempty(args) || error("use size_of_errors.jl RUN...")
    R.allow_post2019() && error("the development period must remain sealed")
    R.require_assessment(0)
    for name in args
        report(R.checked_run(name))
    end
end
end

abspath(PROGRAM_FILE)==@__FILE__() && ErrorSize.main(ARGS)
