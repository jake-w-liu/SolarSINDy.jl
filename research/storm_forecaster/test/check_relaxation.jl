# Reconstruct the development choice of hours and weight for weak-driving
# plasma outages. This is supplementary to the strict commands in storm.jl.
if !isdefined(@__MODULE__, :StormResearch)
    include(joinpath(@__DIR__,"..","storm.jl"))
end
module RelaxationCheck
using Dates, LinearAlgebra, Statistics
import ..StormResearch
const R = StormResearch
const S = R.SF

"Least squares share of the independent Burton run at each lead."
function fit_share(point,burton,truth)
    size(point)==size(burton)==size(truth) && size(point,1)==7 && size(point,2)>0 ||
        error("expected seven nonempty paired leads")
    all(v->all(isfinite,v),(point,burton,truth)) || error("nonfinite paired inputs")
    map(1:7) do h
        delta = burton[h,:] - point[h,:]
        ss = sum(abs2,delta)
        iszero(ss) ? 0. : clamp(dot(delta,truth[h,:]-point[h,:])/ss,0.,1.)
    end
end

function periods(issue,firstyear)
    start = Dates.value(Date(firstyear)-Date(R.EPOCH))*1440
    stop = Dates.value(Date(firstyear+3)-Date(R.EPOCH))*1440
    # Keep seven targets, a partial clock hour and a full embargo before validation.
    train = findall(t->t<start-60*(R.HORIZON+1+R.EMBARGO),issue)
    valid = findall(t->start<=t<stop,issue)
    !isempty(train) && !isempty(valid) || error("empty chronological comparison")
    return train,valid
end

function compare(issue,point,burton,truth;io=stdout)
    share = fit_share(point,burton,truth)
    size(point,2)==length(issue) || error("mismatched issue times")
    rms(v) = vec(sqrt.(mean(abs2,v;dims=2)))
    improved = trues(7)
    for year in 2001:3:2013
        tr,va = periods(issue,year)
        beta = fit_share(point[:,tr],burton[:,tr],truth[:,tr])
        e = point[:,va]-truth[:,va]
        change = rms(e+beta.*(burton[:,va]-point[:,va])) - rms(e)
        improved .&= change .< 0
        println(io,(;year,fit=length(tr),validation=length(va),change_nt=change))
    end
    hours = findall(improved)
    return (;rows=length(issue),hours,share,average=isempty(hours) ? 0. : mean(share[hours]))
end

function check(name,folder;io=stdout)
    R.allow_post2019() && error("requires a sealed later assessment")
    R.require_assessment(R.FIRST_TEST_HOUR-1)
    dir = R.checked_run(name)
    s = R.masks_for(dir)
    !R.held(s.spec) && s.spec["train"][2]<24Dates.value(Date(2014)-Date(R.EPOCH)) ||
        error("expected the chronological pre-2014 development fit")
    names,x = R.features(dir,"",s.n)
    level = R.column(dir,"level.f32",Float32,s.n)
    y = R.matrix(R.table(),"targets",7,s.n)
    field,index,sd,driver = R.feature.(Ref(names),("field_age","index_age","level_error","driver_now"))
    candidates = [i for i in findall(s.train) if s.view[i]==0 && s.kind[i]==0 &&
        level[i]<=-50 && x[field,i]<=2 && x[index,i]<=2 && x[sd,i]==0 &&
        all(isfinite,@view y[:,i])]
    n = length(candidates)
    n>0 || error("no archive storm starts")
    model = S.load_storm_model(folder)
    isempty(model.corrections) && error("expected a fitted model")
    history = R.stored_history()
    rows = R.table_rows(R.read_estimates())
    run = S.WindRun(model.equation,history)
    control = S.WindRun(S.DEFAULT_EQUATION,history)
    point,wind = zeros(7,n),zeros(7,n)
    refs,last = zeros(7,4,n),zeros(n)
    # Distinct bytes avoid races between threads sharing a packed bit vector.
    use = zeros(Bool,n)
    R.each_row(n) do ws,_,j
        i = candidates[j]
        r = rows[i]
        r.issue==s.issue[i] && r.view==0 && R.within_scope(r.issue) || error("incorrect archive row")
        k = r.known
        gap = S.KnownUntil(k.field,k.plasma-48*12,k.index,k.hour,k.level_error)
        f = S.forecast(model,history,r.issue;known=gap,wind_run=run,workspace=ws)
        Float32(f.level)==level[i] && f.ages[2]>1800 || error("incorrect plasma cutoff or start")
        use[j] = ws.inputs.values[driver]<2
        if use[j]
            point[:,j] .= f.hourly
            wind[:,j] .= f.driver
            R.reference_row!(refs,last,j,ws,history,S.DEFAULT_EQUATION,control,r.issue,gap,wind)
        end
    end
    selected = candidates[use]
    result = compare(s.issue[selected],point[:,use],refs[:,3,use],Float64.(y[:,selected]);io)
    println(io,result)
    return result
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)==2 || error("usage: check_relaxation.jl RUN MODEL_FOLDER")
    RelaxationCheck.check(ARGS...)
end
