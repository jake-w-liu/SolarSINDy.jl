# Offline sensitivity to transporting earlier operating points. These
# cutoffs never enter a public forecast, alert or assessment decision.
if !isdefined(@__MODULE__, :StormResearch)
    include(joinpath(@__DIR__,"..","storm.jl"))
end
module OnsetPriorityCheck
using Dates
import ..StormResearch
const R = StormResearch
const S = R.SF
const FIXED = (.05,.10,.20,.30,.50)
const BUDGET = (100,90,80)

# Same Dst sample as controls(). Used only for scoring and historical
# calibration. The receipt-limited features below determine the ranks.
function outcomes(t,v)
    firsthour = R.number(R.STORE,"history.bin")
    now = R.column(R.STORE,"10.f64",Float64)[t .- firsthour .+ 1]
    if v==1
        early,late = (R.column(R.SHOWN_STORE,"shown_$k.f64",Float64) for k in ("early","late"))
        for (j,h) in pairs(t)
            a = day(R.EPOCH+Hour(h+1))<=8 ? early[h+1] : late[h+1]
            isfinite(a) && isfinite(now[j]) && (now[j]=a)
        end
    end
    all(isfinite,now) || error("missing scoring Dst")
    return now
end

function data(d,rows,distribution; outage=false)
    dir,n = d.dir,d.s.n
    t = d.s.anchor[rows]
    outage || (issorted(t) && allunique(t)) || error("inconsistent priority sample")
    names,x = R.features(dir,"",n)
    vals(k) = x[R.feature(names,k),rows]
    level = R.column(dir,"level.f32",Float32,n)[rows]
    ix,dst = vals("index_age"),vals("dst_age")
    all(v -> all(a -> isinteger(a) && 0<=a<=S.AGE_LIMIT_BINS,v),(ix,dst)) || error("invalid input age")
    ages = [(0,0,5Int(a),5Int(b)) for (a,b) in zip(ix,dst)]
    sd = vals("level_error")
    fresh = (min.(ix,dst).<=2) .& isfinite.(sd) .& (sd.>=0)
    current = level-vals("level_minus_dst")
    raw = zeros(7,length(rows),2)
    for j in eachindex(rows), h in 1:7
        q = distribution(j,h)
        for l in 1:2
            raw[h,j,l] = S.probability_below(q,R.THRESHOLDS[l])
        end
    end
    # Only hourly priorities are scored here. Do not substitute them for
    # the separate seven-hour probability in the native warning check.
    rank = R.priority_scores(raw,level,ages,names,x,rows)
    refs = reshape(R.matrix(dir,"references",28,n)[:,rows],7,4,:)
    last = R.column(dir,"persistence.f32",Float32,n)[rows]
    y = R.matrix(R.table(),"targets",7,n)[:,rows]
    all(a -> all(isfinite,a),(level,refs,last,y)) || error("incomplete paired sample")
    now = outage ? zeros(length(t)) : outcomes(t,d.view)
    return (;t,now,raw,rank,refs,last,y,fresh,current,outage)
end

function fit_sample(d)
    s = d.s
    eligible = s.train .& vec(all(isfinite,R.point_array(d.dir,s.n);dims=1))
    rows = findall(eligible .& (s.kind.==0) .& (s.issue.%60 .== 0))
    z = R.NPZ.npzread(joinpath(d.dir,"range_training.npz"))
    z["probabilities"]==R.PROBS && z["rows"]==rows.-1 && size(z["q"])==(length(rows),8,7) &&
        all(isfinite,z["q"]) && all(>(0),diff(z["q"];dims=3)) && isfinite(z["tail"]) && z["tail"]>=0 ||
        error("invalid held-fold training ranges")
    all(i->R.calyear(s.final[i])<2014 && !s.test[i],rows) || error("overlapping training sample")
    keep = findall(==(d.view),s.view[rows])
    sort!(keep;by=j->s.issue[rows[j]])
    !isempty(keep) || error("no held-fold forecasts for this view")
    curve(j,h) = S.ErrorDistribution(R.ZSCORE,z["q"][keep[j],h,:],z["tail"])
    return data(d,rows[keep],curve)
end

ready(p,x,guard) = guard ? (p.fresh .& (p.current.>x)) : trues(length(p.t))
sample(p,x,form) = form==:eligible ? p.now.>x : trues(length(p.t))
reference(p,k,h,x) = (k==1 ? p.last : view(p.refs,h,k-1,:)) .<= x

function cutoff(ordered,n)
    0<=n<length(ordered) || error("insufficient historical negatives")
    x = ordered[n+1]
    n==0 || ordered[n]>x || error("tied historical operating point")
    return x
end

function calibrate(p,l,form,guard)
    x = R.THRESHOLDS[l]
    possible = ready(p,x,guard)
    free = sample(p,x,form)
    cuts = zeros(2,7,10,length(BUDGET))
    for h in R.LEADS
        quiet = free .& (p.y[h,:].>x)
        use = quiet .& possible
        raw = sort(p.raw[h,use,l];rev=true)
        rank = sort(p.rank[h,use,l];rev=true)
        for k in 1:10
            n = k<=5 ? count(quiet .& reference(p,k,h,x)) : count(>(FIXED[k-5]),raw)
            base = k<=5 ? cutoff(raw,n) : FIXED[k-5]
            for (b,fraction) in pairs(BUDGET)
                cuts[:,h,k,b] .= (base,cutoff(rank,div(n*fraction,100)))
            end
        end
    end
    return cuts
end

function score(io,view,cohort,p,cuts,l,form,guard)
    x = R.THRESHOLDS[l]
    possible = ready(p,x,guard)
    free = sample(p,x,form)
    pos = p.outage ? zeros(Int,0,7) : R.priority_positions(p.t,p.now,x)
    p.outage || size(pos,1)>0 || error("no qualifying onsets")
    function counts(flags)
        measured = R.priority_counts([f .& free for f in flags],p.y,p.now,x,pos)
        if p.outage
            return (;measured.hits,measured.false_count)
        end
        unrestricted = R.priority_counts(flags,p.y,p.now,x,pos)
        return (;measured...,all_hits=unrestricted.hits,all_false=unrestricted.false_count)
    end
    for k in 1:10, (b,budget) in pairs(BUDGET)
        control = k<=5 ? R.CONTROLS[k] : "p$(round(Int,100FIXED[k-5]))"
        # The decisions use only fitted constants, issue inputs and scores.
        original = counts([possible .& (p.raw[h,:,l].>cuts[1,h,k,b]) for h in R.LEADS])
        priority = counts([possible .& (p.rank[h,:,l].>cuts[2,h,k,b]) for h in R.LEADS])
        ref = k<=5 ? counts([reference(p,k,h,x) for h in R.LEADS]) : original
        events = p.outage ? nothing : size(pos,1)
        println(io,R.JSON.json((;view,cohort,form,guard,control,limit=x,budget,
                      hours=count(free),events,ref,original,priority)))
    end
end

function check(name,view; io=stdout)
    R.priority_period(2014,2019,:default)
    d = R.replay(R.checked_run(name),2014,2019,view,:default)
    !R.held(d.s.spec) && d.s.spec["train"]==[720,166368] && d.s.spec["test"]==[166560,219143] ||
        error("expected the chronological development split")
    R.verify_control_inputs(d.dir,view,R.STORE,R.SHOWN_STORE)
    fit = fit_sample(d)
    thresholds = Dict((l,f,g)=>calibrate(fit,l,f,g) for l in 1:2, f in (:eligible,:all), g in (false,true))
    for cohort in ("2014-2019","2014-2016","2017-2019","outages")
        outage = cohort=="outages"
        years = cohort=="2014-2016" ? (2014:2016) : cohort=="2017-2019" ? (2017:2019) : (2014:2019)
        rows = outage ? findall(d.kind.!=0) : filter(i -> d.s.years[d.r[i]] in years,d.full)
        all(in(Set(d.s.years[d.r[rows]])),years) || error("missing development year")
        trial = data(d,d.r[rows],(j,h)->R.replay_distribution(d,h,rows[j]);outage)
        for l in 1:2, form in (:eligible,:all), guard in (false,true)
            outage && form==:eligible && continue
            cuts = thresholds[(l,form,guard)]
            score(io,view,cohort,trial,cuts,l,form,guard)
        end
    end
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)==2 || error("expected the run name and view")
    OnsetPriorityCheck.check(ARGS[1],parse(Int,ARGS[2]))
end
