const ISSUES = (;realtime=EVENT_ISSUES,catalogue=EVENT_ISSUES,daily=("day 1","day 2","day 3"))
const METHODS = ("version 1","version 2","version 2.1","regression","past average","reference")
leads(issue) = issue in ("launch","day 3") ? (18,100) : issue in ("day before","day 2") ? (6,30) : (-1,6)

function regression_row(w)
    s = w.state
    memory = exp(-(w.opens-w.t)/24)
    field,speed = log(max(known(s.field,5.),1)),known(s.speed,420.)
    electric,ions = known(s.electric),clamp(known(s.ions,-.6),-1.3,4.)
    n,fast = 0,0.
    for c in w.clouds
        if (c.margin>=0 || c.hit) && w.opens-12<=arrival(c.arrival_speed,c.arrival_run)<=w.closes+6
            n += 1
            fast = max(fast,c.speed)
        end
    end
    [log(max(known(w.in_progress,15.),10)),field,speed,electric,ions,known(s.dst,15.),
     log(known(s.storm_share,.03)+.005),w.season,log(w.closes-w.opens),memory,memory*field,
     speed*memory,electric*memory,min(n,4),n>0,n>0 ? log(max(fast,200.)/600) : 0.,(n>0)*ions]
end
function logistic_fit(A,y)
    share = clamp(mean(y),1e-5,.9)
    b = zeros(size(A,2))
    b[1] = log(share/(1-share))
    R = Diagonal([1e-6;ones(length(b)-1)])
    function value(x)
        z = A*x
        sum(i->y[i]*z[i]-max(0,z[i])-log1p(exp(-abs(z[i]))),eachindex(z))-dot(x,R*x)/2
    end
    old = value(b)
    for _ in 1:100
        p = logistic.(A*b)
        step = (A'*(A.*(p.*(1 .-p)))+R) \ (A'*(y-p)-R*b)
        scale = 1.
        while value(b+scale*step) < old && scale>1e-6
            scale /= 2
        end
        b += scale*step
        v = value(b)
        v-old < 1e-9 && return b
        old = v
    end
    error("logistic regression failed to converge")
end
# A predictor with no training variation has no identifiable coefficient.
# Centering it by a rounded sum and dividing by 1e-9 can create a spurious
# signal at other lead times. Keep that arithmetic only for archived comparisons.
function standardized(X,test; historical=false)
    size(X,1)>0 && size(test,2)==size(X,2) || error("invalid design matrices")
    all(isfinite,X) && all(isfinite,test) || error("nonfinite regression inputs")
    if historical
        μ = permutedims([foldl(+,col)/size(X,1) for col in eachcol(X)])
    else
        keep = [i for i in axes(X,2) if !all(==(X[1,i]),@view X[:,i])]
        X,test = X[:,keep],test[:,keep]
        μ = mean(X;dims=1)
    end
    σ = sqrt.(mean(abs2,X.-μ;dims=1)) .+ 1e-9
    matrix(x) = hcat(ones(size(x,1)),(x .- μ)./σ)
    matrix(X),matrix(test)
end
function regression(random,windows,stop;historical=false)
    scores = fill(NaN,length(windows),7)
    for (lo,hi) in ((-1,6),(6,30),(18,100))
        ids = findall(w->leads(w.issue)==(lo,hi),windows)
        isempty(ids) && continue
        train = filter(w->w.closes<stop && isfinite(w.depth) && lo<=w.opens-w.t<hi,random)
        !isempty(train) || error("no data for regression")
        X = stack(regression_row,train;dims=1)
        A,test = standardized(X,stack(regression_row,windows[ids];dims=1);historical)
        for j in 1:7
            b = logistic_fit(A,[Float64(w.depth>DEPTHS[j]) for w in train])
            scores[ids,j] = logistic.(test*b)
        end
    end
    all(isfinite,scores) || error("incomplete regression predictions")
    scores
end
function shares(data,issue,stop)
    old = [w.depth for w in data if w.issue==issue && w.closes<stop && isfinite(w.depth)]
    !isempty(old) || error("no earlier outcomes for $issue")
    map(d->count(>(d),old)/length(old),DEPTHS)
end

# Draw a multinomial by successive conditional binomials. For equal block
# probabilities the expected per-block count is close to one.
function binomial!(rng,n,p)
    n==0 && return 0
    p>=1 && return n
    p>.5 && return n-binomial!(rng,n,1-p)
    q = 1-p
    k = 0
    v = exp(n*log(q))
    u = uniform!(rng)
    while u>v
        u -= v
        k += 1
        if k>min(n,floor(Int,n*p+10sqrt(n*p*q+1)))
            k=0
            u=uniform!(rng)
            v=exp(n*log(q))
        else
            v *= (n-k+1)*p/(k*q)
        end
    end
    k
end
function block_score(opens,own,other,ref;draws=4000)
    # Every method uses the same independent 27-day blocks in each draw.
    n = length(opens)
    n>0 && all(length(v)==n && all(isfinite,v) for v in (opens,own,other,ref)) || error("invalid paired scores")
    ids = floor.(Int,opens./648)
    uniqueids = sort(unique(ids))
    m = length(uniqueids)
    errors = zeros(3,m)
    for i in eachindex(ids)
        j = searchsortedfirst(uniqueids,ids[i])
        errors[1,j] += own[i]
        errors[2,j] += other[i]
        errors[3,j] += ref[i]
    end
    rng = blockstream()
    skill,gain = Float64[],Float64[]
    for _ in 1:draws
        left,total,a,b,r = m,1.,0.,0.,0.
        for j in 1:m
            mult = j==m ? left : binomial!(rng,left,1/m/total)
            a += errors[1,j]*mult
            b += errors[2,j]*mult
            r += errors[3,j]*mult
            left -= mult
            total -= 1/m
            left==0 && break
        end
        r>0 || continue
        push!(skill,100(1-a/r))
        push!(gain,100(b-a)/r)
    end
    !isempty(skill) && sum(ref)>0 || error("undefined reference skill")
    interval(x) = quantile(x,[.025,.975])
    (;skill=100(1-sum(own)/sum(ref)),gain=100(sum(other)-sum(own))/sum(ref),
      skill_interval=interval(skill),gain_interval=interval(gain))
end
function rolling(data,until;historical=false)
    out = Dict{Symbol,Any}()
    for k in keys(ISSUES)
        rows = [w for w in data[k] if CHOICES<=w.t && w.closes<until && isfinite(w.depth)]
        !isempty(rows) || error("no $k scores")
        scores = Dict(label=>fill(NaN,length(rows),7) for label in METHODS)
        v1 = parameters(frozen("1"),"1")
        for (i,w) in pairs(rows)
            scores["version 1"][i,:] .= odds(v1,design(w;version="1"))
        end
        for issue in ISSUES[k]
            expected = shares(data[k],issue,CHOICES)
            for i in eachindex(rows)
                rows[i].issue==issue && (scores["reference"][i,:] .= expected)
            end
        end
        out[k] = (;rows,scores)
    end
    starts = Dict("2"=>initial(),"2.1"=>initial())
    for y in 2023:year(C.datetime(until-1))
        stop = hours(Date(y))
        for version in ("2","2.1")
            sol = fit(training(data,stop;version);start=starts[version],version)
            y==2023 && (starts[version]=sol.p)
            for (;rows,scores) in values(out)
                for (i,w) in pairs(rows)
                    year(C.datetime(w.t))==y && (scores["version $version"][i,:] .= odds(sol.p,design(w;version)))
                end
            end
        end
        ids = [(k,i) for k in keys(ISSUES) for (i,w) in pairs(out[k].rows) if year(C.datetime(w.t))==y]
        windows = [out[k].rows[i] for (k,i) in ids]
        reg = regression(data.random,windows,stop;historical)
        for (j,(k,i)) in pairs(ids)
            out[k].scores["regression"][i,:] .= reg[j,:]
        end
        for k in keys(ISSUES),issue in ISSUES[k]
            ref = shares(data[k],issue,stop)
            for (i,w) in pairs(out[k].rows)
                w.issue==issue && year(C.datetime(w.t))==y && (out[k].scores["past average"][i,:] .= ref)
            end
        end
        println("year $y, ",length(ids)," scored windows")
        flush(stdout)
    end
    all(all(x->0<=x<=1,v) for x in values(out) for v in values(x.scores)) || error("invalid annual probabilities")
    out
end

function save_scores(out,folder)
    open(joinpath(folder,"probabilities.csv"),"w") do io
        println(io,"kind,issue,t,opens,depth,method,p30,p50,p75,p100,p150,p200,p300")
        for k in keys(ISSUES)
            (;rows,scores) = out[k]
            for (i,w) in pairs(rows), name in METHODS
                println(io,join((k,w.issue,w.t,w.opens,w.depth,name,scores[name][i,:]...),','))
            end
        end
    end
    open(joinpath(folder,"skill.csv"),"w") do io
        println(io,"kind,issue,windows,depth,method,skill_percent,low,high,gain_over_method,low_gain,high_gain")
        for k in keys(ISSUES), issue in ISSUES[k]
            (;rows,scores) = out[k]
            ids = findall(w->w.issue==issue,rows)
            isempty(ids) && error("no $k $issue forecasts")
            opens = [rows[i].opens for i in ids]
            for (label,cols) in (("50",2:2),("100",4:4),("ranked",1:7))
                losses(s) = [sum(abs2(s[i,j]-(rows[i].depth>DEPTHS[j])) for j in cols) for i in ids]
                reference,own = losses(scores["reference"]),losses(scores["version 2.1"])
                for name in METHODS[1:end-1]
                    r = block_score(opens,losses(scores[name]),own,reference)
                    println(io,join((k,issue,length(ids),label,name,r.skill,r.skill_interval...,
                                     -r.gain,-r.gain_interval[2],-r.gain_interval[1]),','))
                end
            end
        end
    end
end
