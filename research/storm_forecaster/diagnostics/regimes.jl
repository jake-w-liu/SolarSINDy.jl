# julia --project=native diagnostics/regimes.jl training RUN [VIEW]
# julia --project=native diagnostics/regimes.jl excluded RUN
if !isdefined(@__MODULE__, :ScoreTables)
    include("comparisons.jl")
end
module RegimeScores
using Dates, Statistics
import ..StormResearch as R
import ..ScoreTables as T

const POINTS = ("forecast","OBrien","OBrien predicted","Burton","Burton predicted","last")
const HELD_POINTS = ("forecast","equation","OBrien predicted","OBrien","Burton predicted","Burton","last")
const LIMITS = (-50.,-100.,-200.,-300.)

function wind_size(dir,n)
    saved,_ = R.training_record(dir)
    R.verify_source_group(saved["inputs"]["files"],R.table(),"issues.i64",["wind_size.f32"],"wind size")
    x = R.column(R.table(),"wind_size.f32",Float32,n)
    !any(isinf,x) || error("invalid wind size")
    return x
end

function training_rows(s,z,point,v)
    eligible = s.train .& vec(all(isfinite,point;dims=1))
    rows = findall(eligible .& (s.kind.==0) .& (s.issue.%60 .== 0))
    q,t,width = z["q"],z["tail"],z["widening"]
    z["rows"]==rows.-1 && z["probabilities"]==R.PROBS && size(q)==(length(rows),8,7) &&
        all(isfinite,q) && all(>(0),diff(q;dims=3)) && isfinite(t) && t>=0 &&
        length(width)==7 && all(x->isfinite(x) && x>0,width) ||
        error("invalid training rows, quantiles or calibration")
    !any(s.test[rows]) || error("assessment row in training diagnostics")
    kept = findall(==(v),s.view[rows])
    sort!(kept;by=j->s.issue[rows[j]])
    r = rows[kept]
    !isempty(r) && allunique(s.issue[r]) || error("missing or repeated hourly forecasts")
    R.require_assessment(maximum(s.final[r]))
    return r,permutedims(Float64.(q[kept,:,:]),(3,2,1)),Float64(t)
end

function training_data(dir,v)
    T.sealed()
    v in (0,1) || error("expected view 0 or 1")
    spec = R.specification(dir)
    R.require_assessment(spec["train"][2]+R.HORIZON)
    R.verify_replay_files(dir)
    R.verify_control_inputs(dir,v,R.STORE,R.SHOWN_STORE)
    s = R.masks_for(dir)
    point = R.point_array(dir,s.n)
    z = R.NPZ.npzread(joinpath(dir,"range_training.npz"))
    r,q,tail = training_rows(s,z,point,v)
    refs = reshape(Float64.(R.matrix(dir,"references",28,s.n)[:,r]),7,4,:)
    level = Float64.(R.column(dir,"level.f32",Float32,s.n)[r])
    last_level = Float64.(R.column(dir,"persistence.f32",Float32,s.n)[r])
    y = Float64.(R.matrix(R.table(),"targets",7,s.n)[:,r])
    all(x->all(isfinite,x),(refs,level,last_level)) && !any(isinf,y) ||
        error("invalid training predictions or targets")
    return (;issue=s.issue[r],full=1:length(r),mode=:default,view=v,point=point[:,r],q,tail,
             refs,y,level,last_level,wind=wind_size(dir,s.n)[r])
end


function groups(start,wind,cuts)
    return ["all"=>trues(length(start));
            ["start <= $x nT"=>start.<=x for x in (-50,-100,-150,-200)];
            ["V*B >= $x mV/m"=>wind.>=x for x in cuts]]
end

function points(io,d,h,pred,y,rows,w,labels;minimum_rows)
    lo,hi = d.q[2,h,d.full],d.q[6,h,d.full]
    for (label,mask) in labels
        pick = filter(i->mask[i],rows)
        length(pick)>=minimum_rows || continue
        e = pred[pick,:].-y[pick]
        below = mean(y[pick].<lo[pick])
        above = mean(y[pick].>hi[pick])
        coverage = mean(lo[pick].<=y[pick].<=hi[pick])
        println(io,(;h,label,rmse_nt=T.compare(w,pick,e;rms=true),bias_nt=vec(mean(e;dims=1)),
                    coverage,below,above))
    end
end

function training(d,now;io=stdout)
    t = d.issue.÷60 .- 1
    w = R.weeks(t,2000,1)
    grid = zeros(length(t),5,7)
    labels = groups(d.last_level,d.wind,(5,10,15))
    println(io,"Training diagnostics. The equation, wind spread and range calibration share training years.")
    println(io,(;view=d.view,n=length(t),first=R.EPOCH+Hour(first(t)),last=R.EPOCH+Hour(last(t)),
                point_columns=POINTS,probability_columns=("forecast","OBrien predicted")))
    for h in 1:7
        y = d.y[h,:]
        grid[:,1,h] = d.last_level
        grid[:,2:5,h] = permutedims(d.refs[h,:,:])
        pred = hcat(d.point[h,:],grid[:,2:5,h],d.last_level)
        rows = findall(isfinite,y)
        !isempty(rows) || error("no training outcomes at lead $h")
        points(io,d,h,pred,y,rows,w,labels;minimum_rows=50)
        # The historical training comparator uses residuals from these same years.
        err = T.errors(d.refs[h,2,:],d.last_level,y)
        result = T.scores(d,h,rows,R.THRESHOLDS,_ -> err,d.last_level)
        T.probability_report(io,w,rows,result,h,R.THRESHOLDS,20)
    end
    T.lead_report(io,d,(;t,now,grid),R.storm_odds(d);levels=R.THRESHOLDS,names=R.CONTROLS[1:5])
end

function reference_history(d)
    s = d.s
    ordinary = (s.kind.==0) .& (s.issue.%60 .==0) .& (s.view.==d.view)
    !any(s.train[d.r]) || error("excluded row in reference history")
    rows = findall(s.train .& ordinary)
    f = R.matrix(d.dir,"references",28,s.n)[8:14,rows]
    level = R.column(d.dir,"level.f32",Float32,s.n)[rows]
    y = R.matrix(R.table(),"targets",7,s.n)[:,rows]
    return [T.errors(f[h,:],level,y[h,:]) for h in 1:7]
end

function held_groups(start,wind,y,spec)
    threshold = get(spec,"leave_out_wind",nothing)
    cuts = isnothing(threshold) ? (8,15,25) : (threshold,1.5threshold,2.5threshold)
    lim = something(get(spec,"leave_out",nothing),-100.)
    labels = groups(start,wind,cuts)
    push!(labels,"start <= -50 and V*B >= 8"=>((start.<=-50) .& (wind.>=8)),
          "observed <= $lim (outcome)"=>y.<=lim,
          "falls by >= 40 (outcome)"=>(y.-start).<=-40,
          "start > -50 and observed <= -100 (outcome)"=>((start.>-50) .& (y.<=-100)))
    return labels
end

function minima(y,groups)
    # Rows are chronological. The first occurrence wins an exact tie.
    pick = zeros(Int,last(groups))
    for (j,g) in pairs(groups)
        if isfinite(y[j]) && (pick[g]==0 || y[j]<y[pick[g]])
            pick[g] = j
        end
    end
    return filter(!iszero,pick)
end

function excluded(d,wind,past;io=stdout)
    idx = d.full
    t = d.issue[idx].÷60 .- 1
    w = T.storm_samples(t)
    n = last(w.wk)
    low = zeros(n)
    for (j,g) in pairs(w.wk), y in view(d.y,:,idx[j])
        isfinite(y) && (low[g]=min(low[g],y))
    end
    println(io,"Whole-storm diagnostic. Outcome-selected conditions are descriptive.")
    println(io,(;view=d.view,storms=n,hours=length(t),lowest_nt=n>60 ? sort(low)[1:60] : low,
                point_columns=HELD_POINTS,probability_columns=("forecast","OBrien predicted")))
    for h in 1:7
        y = d.y[h,idx]
        pred = hcat(d.point[h,idx],d.equation[h,idx],permutedims(d.refs[h,[2,1,4,3],idx]),d.last_level[idx])
        rows = findall(isfinite,y)
        !isempty(rows) || error("no excluded outcomes at lead $h")
        labels = held_groups(d.level[idx],wind,y,d.s.spec)
        points(io,d,h,pred,y,rows,w,labels;minimum_rows=15)
        result = T.scores(d,h,idx[rows],LIMITS,_ -> past[h],d.level)
        T.probability_report(io,w,rows,result,h,LIMITS,10)
        at = minima(y,w.wk)
        e = pred[at,[1,2,3,7]].-y[at]
        println(io,(;h,lowest_hours=length(at),columns=HELD_POINTS[[1,2,3,7]],
                    bias_nt=vec(mean(e;dims=1)),rmse_nt=sqrt.(vec(mean(abs2,e;dims=1)))))
    end
end

function main(args;io=stdout)
    T.sealed()
    if length(args) in (2,3) && first(args)=="training"
        d = training_data(R.checked_run(args[2]),length(args)==2 ? 0 : parse(Int,args[3]))
        return training(d,T.levels(d.issue.÷60 .- 1,d.view);io)
    elseif length(args)==2 && first(args)=="excluded"
        dir = R.checked_run(args[2])
        spec = R.specification(dir)
        R.held(spec) || error("expected an excluded-storm split")
        R.require_assessment(spec["train"][2]+R.HORIZON)
        for v in (0,1)
            d = R.replay(dir,1995,2019,v,:default)
            wind = wind_size(dir,d.s.n)[d.r[d.full]]
            excluded(d,wind,reference_history(d);io)
        end
        return nothing
    end
    error("use regimes.jl training RUN [VIEW] or regimes.jl excluded RUN")
end
end

abspath(PROGRAM_FILE)==@__FILE__() && RegimeScores.main(ARGS)
