# Reconstruct the historical calibration of the equation-only forecast from
# the relaxing run, before applying the point corrections or any range trees.
const FALLBACK_LIMIT = 24.01
const FALLBACK_PROBS = (.05,.25,.5,.75,.95)

function fallback_rows(dir,s,mask)
    names,x = features(dir,"",s.n)
    level = column(dir,"level.f32",Float32,s.n)
    obs = matrix(table(),"targets",7,s.n)
    other = matrix(dir,"second",8,s.n)
    opinion = SF.SecondOpinion(parse.(Float64,split(textfile(dir,"second_opinion.txt"),','))...)
    zero = feature(names,"zero_level")
    runs = [feature(names,"run_relaxing_$h") for h in 1:7]
    cols = feature.(Ref(names),("index_age","dst_age","field_age"))
    idx = Int[]
    for i in findall(mask)
        (isinf(level[i]) || any(isinf,@view obs[:,i])) && error("infinite level or target")
        isfinite(level[i]) && all(isfinite,@view obs[:,i]) && push!(idx,i)
    end
    n = length(idx)
    n>0 || error("no complete fallback rows")
    hours,unseen = zeros(n),zeros(n)
    errors,scale = zeros(8,n),zeros(8,n)
    for (j,i) in pairs(idx)
        ages = map(cols) do col
            bins = x[col,i]
            isinteger(bins) && 0<=bins<=SF.AGE_LIMIT_BINS || error("invalid sensor age")
            Float64(bins)/12
        end
        hours[j] = min(ages[1],ages[2])
        unseen[j] = min(hours[j],ages[3])
        z = Float64(x[zero,i])
        depth = Float64(level[i])-z
        lowest = Inf
        for h in 1:8
            # The independent minimum receives no share of the second equation.
            base = h==8 ? lowest : Float64(x[runs[h],i])+level[i]
            lowest = min(lowest,base)
            pred = h==8 ? lowest : base + SF.opinion_weight(opinion,h,depth)*(Float64(other[h,i])-base)
            target = h==8 ? minimum(@view obs[:,i]) : obs[h,i]
            errors[h,j] = target-pred
            scale[h,j] = SF.storm_size(h,depth,base-z,NaN,NaN)
        end
    end
    all(isfinite,errors) && all(x->0<x<Inf,scale) || error("invalid fallback forecast or scale")
    return (;errors,scale,hours,unseen)
end

function fallback_extra(c,hours,unseen)
    old,time,wind,none = c
    hours>FALLBACK_LIMIT && return none
    return sqrt(old^2*(-expm1(-hours/time))+(wind*unseen)^2)
end

function fallback_bound(q,k,size,extra)
    own = (q[5]-q[1])/(2*1.6448536)*size
    return size*(q[3]+sqrt(1+(extra/own)^2)*(q[k]-q[3]))
end

function fallback_loss(data,rows,q,c)
    total = 0.
    for j in rows
        extra = fallback_extra(c,data.hours[j],data.unseen[j])
        for h in 1:8, k in 1:5
            residual = data.errors[h,j]-fallback_bound(q,k,data.scale[h,j],extra)
            total += max(FALLBACK_PROBS[k]*residual,(FALLBACK_PROBS[k]-1)*residual)
        end
    end
    return total/(40*length(rows))
end

function fallback_fit(data)
    n = length(data.hours)
    size(data.errors)==size(data.scale)==(8,n) && length(data.unseen)==n &&
        all(isfinite,data.errors) && all(x->0<x<Inf,data.scale) &&
        all(i->0<=data.unseen[i]<=data.hours[i]<Inf,1:n) || error("invalid fallback sample")
    fresh = findall(<(.1),data.hours)
    late = findall(t->.1<=t<=FALLBACK_LIMIT,data.hours)
    absent = findall(>(FALLBACK_LIMIT),data.hours)
    any(isempty,(fresh,late,absent)) && error("need current, delayed and missing starts")
    ratios = sort!(vec(data.errors[:,fresh]./data.scale[:,fresh]))
    q = map(p->round(percentile(ratios,p);digits=2),FALLBACK_PROBS)
    all(isfinite,q) && all(k->q[k]<q[k+1],1:4) || error("degenerate fallback quantiles")
    c = (4.,2.,1.,8.)
    # The two age regimes have disjoint coefficients. Retain the original
    # step sizes, visit order and tolerance in mean pinball loss.
    for (rows,free) in ((late,1:3),(absent,4:4))
        best = fallback_loss(data,rows,q,c)
        isfinite(best) || error("invalid initial fallback loss")
        for step in (1.5,1.2,1.1,1.05,1.02)
            for pass in 1:1000
                moved = false
                for j in free, factor in (step,1/step)
                    candidate = Base.setindex(c,c[j]*factor,j)
                    loss = fallback_loss(data,rows,q,candidate)
                    if loss<best-1e-7
                        c,best,moved = candidate,loss,true
                    end
                end
                moved || break
                pass<1000 || error("fallback fit did not converge")
            end
        end
    end
    rounded = map(v->round(v;digits=1),c)
    all(isfinite,rounded) && rounded[2]>0 || error("unusable fallback time scale")
    return (;q,c=rounded)
end

function fallback_coverage(io,data,fit)
    t,w = data.hours,data.unseen
    function report(label,indices)
        n = length(indices)
        n>=60 || return
        function coverage(h,added)
            hits = count(indices) do j
                extra = added ? fallback_extra(fit.c,t[j],w[j]) : 0.
                bound(k) = fallback_bound(fit.q,k,data.scale[h,j],extra)
                bound(1)<=data.errors[h,j]<=bound(5)
            end
            return hits/n
        end
        leads = (1,2,4,7,8)
        println(io,(;label,n,leads,adjusted=map(h->coverage(h,true),leads),
                    original=map(h->coverage(h,false),leads)))
    end
    report("current",findall(<(.1),t))
    for (a,b) in ((.1,.6),(.6,2.),(2.,8.),(8.,FALLBACK_LIMIT))
        report("level lag [$a,$b) h",findall(i->a<=t[i]<b && w[i]<.3,eachindex(t)))
    end
    for (a,b) in ((.3,1.),(1.,2.),(2.,4.),(4.,6.),(6.,FALLBACK_LIMIT))
        report("joint lag [$a,$b) h",findall(i->t[i]<=FALLBACK_LIMIT && a<=w[i]<b,eachindex(t)))
    end
    report("absent",findall(>(FALLBACK_LIMIT),t))
end

function fallback_check(dir;io=stdout)
    spec = specification(dir)
    require_assessment(max(spec["train"][2]+HORIZON,spec["test"][2]))
    verify_replay_files(dir,"share")
    s = masks_for(dir)
    train = fallback_rows(dir,s,s.train)
    fit = fallback_fit(train)
    println(io,(;errors=fit.q,old_nt=fit.c[1],time_hours=fit.c[2],wind_nt=fit.c[3],absent_nt=fit.c[4]))
    println(io,"Training")
    fallback_coverage(io,train,fit)
    println(io,"Assessment")
    fallback_coverage(io,fallback_rows(dir,s,s.test),fit)
    return fit
end
