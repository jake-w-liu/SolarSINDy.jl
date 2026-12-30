# Read-only counterparts of the auxiliary tables printed during earlier fits.
# julia --project=native diagnostics/fit_components.jl RUN
if !isdefined(@__MODULE__, :StormResearch)
    include(joinpath(@__DIR__,"..","storm.jl"))
end
module FitComponents
using Statistics
import ..StormResearch as R

function checked(dir)
    R.allow_post2019() && error("requires a sealed later assessment")
    R.require_assessment(0)
    spec = R.specification(dir)
    R.require_assessment(max(spec["train"][2]+R.HORIZON,spec["test"][2]))
    R.verify_replay_files(dir)
    saved,_ = R.training_record(dir)
    names = ["wind_names.txt","wind_inputs.f32","wind_size.f32","wind_bin.i64",
             "wind_targets.f32","pressure_targets.f32"]
    R.verify_source_group(saved["inputs"]["files"],R.table(),"issues.i64",names,"wind table")
end

function errors(rows,y,p;subset=(h,i)->true)
    size(y)==size(p) || error("misaligned component forecasts")
    return map(axes(y,1)) do h
        n = 0
        total = 0.
        for i in rows
            subset(h,i) || continue
            x,t = p[h,i],y[h,i]
            (isinf(x) || isinf(t)) && error("infinite target or forecast")
            isfinite(x) && isfinite(t) || continue
            n += 1
            total += (Float64(x)-t)^2
        end
        (;n,rms=n>0 ? sqrt(total/n) : missing)
    end
end

# Reconstruct the randomized within-class ranks, using training data only.
# For equal observed ratios each row gets its own place in the tied interval.
function spread_scores(expected,observed)
    n = size(expected,2)
    n>0 && size(observed)==size(expected)==(7,n) || error("misaligned wind ratios")
    p = [collect(0:18) .* .05; .93; .96; .98; .99; .997; 1.]
    draws = R.uniforms(1,7n)
    z = zeros(n,7)
    k = 0
    for h in 1:7
        forecast = @view expected[h,:]
        y = @view observed[h,:]
        edges = R.percentile.(Ref(sort(forecast)),p)
        bin = clamp.(searchsortedlast.(Ref(edges),forecast),1,length(edges)-1)
        for b in 1:length(edges)-1
            rows = findall(==(b),bin)
            isempty(rows) && error("empty wind class at lead $h")
            sorted = sort(y[rows])
            for i in rows
                lo,hi = searchsortedfirst(sorted,y[i])-1,searchsortedlast(sorted,y[i])
                k += 1
                u = (lo+(hi-lo)*draws[k])/length(rows)
                z[i,h] = R.normal_z(clamp(u,.0001,.9999))
            end
        end
    end
    return z
end

function spread(io,s,scale,wind,driver,mask)
    rows = [i for i in eachindex(s.issue) if s.train[i] && s.kind[i]==0 && s.view[i]==0 &&
        mask[i] && isfinite(scale[i]) && scale[i]>.3 && all(isfinite,@view wind[:,i]) &&
        all(isfinite,@view driver[:,i])]
    size_now = Float64.(scale[rows])
    forecast = driver[:,rows]./permutedims(size_now)
    observed = wind[:,rows]./permutedims(size_now)
    corr = cor(spread_scores(forecast,observed))
    println(io,(;wind_training_rows=length(rows),correlation_with_first_hour=corr[1,:]))
    for (lo,hi) in ((.3,2),(2,4),(4,8),(8,15),(15,99))
        use = findall(lo.<=size_now.<hi)
        averages(a) = isempty(use) ? missing : [mean(@view a[h,use]) for h in (1,3,6)]
        println(io,(;lo,hi,n=length(use),leads=(1,3,6),
                    observed_ratio=averages(observed),predicted_ratio=averages(forecast)))
    end
end

function ordinary(s,v)
    return findall(s.test .& (s.kind.==0) .& (s.issue.%60 .==0) .& (s.view.==v))
end

function wind_table(io,dir,s)
    names,data = R.features(R.table(),"wind_",s.n)
    now = Float64.(data[R.feature(names,"p_now"),:])
    scale = R.column(R.table(),"wind_size.f32",Float32,s.n)
    wind = R.matrix(R.table(),"wind_targets",7,s.n)
    driver = R.matrix(dir,"driver",7,s.n)
    target = R.matrix(R.table(),"pressure_targets",7,s.n)
    pressure = R.matrix(dir,"pressure",7,s.n)
    spread(io,s,scale,wind,driver,R.wind_mask(s))
    for view in (0,1)
        rows = ordinary(s,view)
        big = filter(i->scale[i]>=8,rows)
        println(io,(;view,wind_rms=errors(rows,wind,driver),strong_wind_rms=errors(big,wind,driver)))
        filter!(i->isfinite(now[i]) && now[i]>0,rows)
        root = sqrt.(Float64.(pressure[:,rows]))
        baseline = [sqrt(2+(now[i]-2)*exp(-(60(h-1)+30)/600)) for h in 1:7, i in rows]
        y = target[:,rows]
        for (limit,keep) in ((0,eachindex(rows)),(8,findall(>=(8),now[rows])))
            println(io,(;view,minimum_npa=limit,root_pressure_rms=errors(keep,y,root),
                        relaxing_rms=errors(keep,y,baseline)))
        end
    end
end

function extrapolated(own,second,depth,opinion)
    model = R.SF.SecondOpinion(0.,opinion.start,opinion.limit,opinion.known)
    out = Float64.(own)
    for i in eachindex(depth), h in 1:7
        isfinite(depth[i]) || continue
        w = R.SF.opinion_weight(model,h,Float64(depth[i]))
        out[h,i] += w*(Float64(second[h,i])-own[h,i])
    end
    return out
end

function corrected(io,dir,s,y,level,depth,own,second,opinion,parts)
    stored = parse.(Float64,split(R.textfile(dir,"second_opinion.txt"),','))
    tuple(stored...)==(opinion.slope,opinion.start,opinion.limit,opinion.known) ||
        error("recomputed second equation disagrees with the run")
    deep = [i for i in findall(s.train) if s.kind[i]==0 && isfinite(depth[i]) &&
            depth[i]<=opinion.start && all(isfinite,@view own[:,i]) &&
            all(isfinite,@view second[:,i]) && all(isfinite,@view y[:,i])]
    println(io,(;opinion.slope,opinion.known,deep_rows=length(deep),
                deep_hours=length(unique(s.issue[deep].÷60)),
                omitted_folds=[(;part.slope,part.known) for part in parts]))
    base = R.matrix(dir,"base",8,s.n)
    final = R.matrix(dir,"final",8,s.n)
    threshold = something(get(s.spec,"leave_out",nothing),-100.)
    for view in (0,1)
        rows = ordinary(s,view)
        below(h,i) = y[h,i]<=threshold
        println(io,(;view,threshold,corrected=errors(rows,y,own),base=errors(rows,y,base),
                    deep_corrected=errors(rows,y,own;subset=below),
                    deep_base=errors(rows,y,base;subset=below)))
        filter!(i->all(isfinite,@view own[:,i]) && all(isfinite,@view y[:,i]),rows)
        beyond = extrapolated(own[:,rows],second[:,rows],depth[rows],opinion)
        for limit in (999,-50,-100,-150,-200)
            here = findall(<=(limit),level[rows])
            length(here)>=20 || continue
            use = rows[here]
            println(io,(;view,limit,n=length(use),corrected=errors(use,y,own),combined=errors(use,y,final),
                        beyond_training=errors(here,y[:,rows],beyond),second=errors(use,y,second),
                        equation=errors(use,y,base)))
        end
    end
    for kind in 1:7
        rows = findall(s.test .& (s.kind.==kind))
        println(io,(;kind,corrected=errors(rows,y,own),base=errors(rows,y,base)))
    end
end

function coverage(rows,y,lo,hi)
    sel = filter(i->isfinite(y[i]),rows)
    return (;n=length(sel),covered=count(i->lo[i]<=y[i]<=hi[i],sel))
end

function intervals(io,s,y,level,z)
    test = findall(s.test)
    q = z["q"]
    regular = findall(i->s.kind[i]==0 && s.view[i]==0 && s.issue[i]%60==0,test)
    received = findall(i->s.kind[i]==0 && s.view[i]==1,test)
    lost = findall(i->s.kind[i]>0,test)
    low(rows) = filter(i->level[test[i]]<=-50,rows)
    println(io,(;widening=z["widening"],tail=z["tail"]))
    for h in 1:8
        t = y[h,test]
        lo,hi = (Float64.(q[:,h,k]) for k in (2,6))
        summary(rows) = coverage(rows,t,lo,hi)
        width = isempty(regular) ? missing : mean(hi[regular]-lo[regular])
        println(io,(;target=h,archive=summary(regular),start_low=summary(low(regular)),
                    observed_low=summary(filter(i->t[i]<=-50,regular)),width_nt=width,
                    received=summary(received),received_low=summary(low(received)),lost=summary(lost)))
    end
end

function main(args;io=stdout)
    length(args)==1 || error("use fit_components.jl RUN")
    dir = R.checked_run(only(args))
    checked(dir)
    # Recover the existing fold parameters without modifying the run.
    s,depth,own,second,opinion,parts = R.opinion_fits(dir)
    y = R.truth(s.n)
    level = R.column(dir,"level.f32",Float32,s.n)
    z = R.read_ranges(dir,s)
    println(io,"Stored Float32 stages. The eighth target is the minimum in seven hours.")
    println(io,(;training_rows=count(s.train),test_rows=count(s.test),
                left_out=count(!iszero,s.left[1 .+ (s.spec["train"][1]:s.spec["train"][2])])))
    wind_table(io,dir,s)
    corrected(io,dir,s,y,level,depth,own,second,opinion,parts)
    intervals(io,s,y,level,z)
end
end
abspath(PROGRAM_FILE)==@__FILE__() && FitComponents.main(ARGS)
