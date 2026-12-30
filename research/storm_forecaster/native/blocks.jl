# A separate prequential comparison. The last issue of each storm must finish
# its embargo and all seven outcomes must settle before any of its weights apply.
const BLOCK_FIRST = 60*(24Dates.value(Date(2014)-Date(1995))+1)
const BLOCK_LAST = 60*(FIRST_TEST_HOUR-7)
block_hour(t) = t isa Real && BLOCK_FIRST <= t <= BLOCK_LAST && t%60==0
function regime(f,p,i)
    all(a->0<=a<=7200,(f,p,i)) || error("invalid outage age")
    i==7200 ? 5 : i>60 ? 6 : f==7200 ? 3 : f>420 ? 2 : p>420 ? 4 : 1
end

"Strictly convex least squares under nonnegative weights summing to at most one."
function simplex(gram,rhs)
    best = 0.
    out = zeros(4)
    for mask in 1:15
        idx = filter(k->!iszero(mask & (1<<(k-1))),1:4)
        A,b = gram[idx,idx],rhs[idx]
        F = cholesky(Symmetric(A))
        w = F \ b
        if sum(w)>1
            dir = F \ ones(length(idx))
            w .-= dir .* ((sum(w)-1)/sum(dir))
        end
        loss = dot(w,A*w)-2dot(w,b)
        if loss<best && all(>=(0),w)
            best = loss
            fill!(out,0)
            out[idx] = w
        end
    end
    return out
end

function past_storms(file)
    allow_post2019() && error("requires a sealed later assessment")
    require_assessment(FIRST_TEST_HOUR-1)
    frame = CSV.File(file; strict=true)
    n = 1131
    length(frame)==42n || error("expected all 1131 common storm starts")
    grid(key) = reshape(collect(getproperty(frame,key)),7,6,n)
    minute = grid(:issue_min)
    t = minute[1,1,:]
    all(block_hour,t) && all(>(0),diff(t)) &&
        all(minute .== reshape(t,1,1,n)) && all(grid(:lead_h) .== 1:7) &&
        all(grid(:scenario) .== reshape(1:6,1,6)) || error("misaligned paired storm grid")
    function initial(key)
        v = grid(key)
        all(v .== v[1:1,:,:]) || error("inconsistent $key at the same issue")
        return v[1,:,:]
    end
    level = initial(:level_nt)
    all(level[1,:] .<= -50) && all(isfinite,level) || error("invalid start")
    all(regime.(initial(:field_min),initial(:plasma_min),initial(:index_min)) .== 1:6) ||
        error("incorrect outage conditions")
    trial,truth = grid(:trial_nt),grid(:observed_nt)
    x = map(grid,(:original_nt,:last_nt,:obrien_pred_nt,:burton_pred_nt))
    all(truth .== truth[:,1:1,:]) && all(v->all(isfinite,v),(x...,trial,truth,grid(:obrien_nt),grid(:burton_nt))) ||
        error("missing predictor or inconsistent observations")
    ends = [findall(>(60EMBARGO),diff(t)); n]
    ready = t[ends] .+ 60EMBARGO .+ (6*60+125)
    weights = zeros(4,7,6,length(ends)+1)
    for scenario in 1:6, h in 1:7
        G = 1000.0Matrix{Float64}(I,4,4)
        rhs = zeros(4)
        start = 1
        for (k,stop) in pairs(ends)
            rows = filter(i->level[scenario,i]<=-50,start:stop)
            for i in rows
                p = trial[h,scenario,i]
                delta = [m[h,scenario,i]-p for m in x]
                G .+= (delta*transpose(delta)) ./ length(rows)
                rhs .+= delta .* ((truth[h,scenario,i]-p)/length(rows))
            end
            weights[:,h,scenario,k+1] = simplex(G,rhs)
            start = stop+1
        end
    end
    return (;ready,weights)
end

function blocked_replay(file)
    model = past_storms(file)
    dir = checked_run("norm")
    d = replay(dir,2014,2019,1,:clock)
    raw = point_array(dir,d.s.n)
    for (i,r) in pairs(d.r)
        d.level[i]<=-50 || continue
        block = searchsortedlast(model.ready,d.arrived[i])+1
        f,p,ix,_ = d.ages[i]
        cond = regime(f,p,ix)
        for h in 1:7
            a = d.point[h,i]
            x = (raw[h,r],d.last_level[i],d.refs[h,2,i],d.refs[h,4,i])
            w = @view model.weights[:,h,cond,block]
            d.point[h,i] = clamp(a+sum(w[j]*(x[j]-a) for j in 1:4),-2000.,100.)
        end
        d.point[8,i] = min(raw[8,r],minimum(@view d.point[1:7,i]))
    end
    return merge(d,(;mode=:blocked))
end
