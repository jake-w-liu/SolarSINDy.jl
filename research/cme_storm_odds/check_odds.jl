"""
Compare the service and research probabilities on a local archive.

julia --project=. research/cme_storm_odds/check_odds.jl YYYY-MM-01
    [--raw DIR] [--number 200] [--seed 5] [--parameters FILE]

The date is the exclusive end. Sample the requested number of eligible
windows in each of the four tables. Check the three frozen parameter files
and, if supplied, one additional file. This command never fits, fetches or
installs a model. It does not score outcomes.
"""
module OddsParity
using Dates, Random
include("odds.jl")
const R = OddsResearch
const C = R.C
include("julia/check_file.jl")
const LEVELS = (30.,50.,75.,100.,150.,200.,300.)
const KINDS = (:random,:catalogue,:realtime,:daily)
const TOLERANCE = 1e-6

function sample_cases(m,cat,data,n,seed)
    n>0 || error("the sample size must be positive")
    rng = Xoshiro(seed)
    out = R.Window[]
    for kind in KINDS
        eligible = filter(w->isfinite(w.depth),data[kind])
        length(eligible)>=n || error("$kind has $(length(eligible)) eligible windows, requested $n")
        for i in randperm(rng,length(eligible))[1:n]
            old = eligible[i]
            # Sample the schedule only. Rebuild every window at service
            # millisecond precision, before packing any table columns.
            t,a,b = C.hours.(C.datetime.((old.t,old.opens,old.closes)))
            push!(out,R.window(m,t,a,b,R.windstate(m,t),R.underway(cat,t),old.issue,old.id,old.start;archived=false))
        end
    end
    out
end

function service_input(m,cat,w)
    s = w.state
    first = max(floor(w.t)-700,m.hourly.dst.first)
    past = C.HourlySeries(C.datetime(first),collect(R.between(m.hourly.dst,first,w.t)))
    state = C.EarthState(;dst=-s.dst,field=s.field,wind_speed=s.speed,southward=s.electric/s.speed*1000,
                         ions=s.ions,yearly_field=s.yearly_field,storm_share=s.storm_share,past_dst=past)
    # Include older CMEs and filings later than issue. The service applies
    # its own selection without seeing the research list of accepted CMEs.
    lo,hi = searchsortedfirst(cat.times,w.t-150),searchsortedlast(cat.times,w.t+24)
    state,@view(cat.order[lo:hi])
end

# A service model carries an annual-field fallback. The registered replay
# instead uses the archived measurement and a neutral 5.5 nT when neither
# record nor archive has one. Retain that comparison as a separate control.
function live_window(w,file)
    isfinite(w.state.yearly_field) && return w
    field = get(get(file.content,"fallback",Dict()),"yearly_field",5.5)
    state = merge(w.state,(;yearly_field=Float64(field)))
    R.Window(w.t,w.opens,w.closes,w.depth,w.season,w.recurrence,w.in_progress,state,w.clouds,w.issue,w.id,w.start)
end
function discrepancies(file,m,cat,w)
    state,cmes = service_input(m,cat,w)
    forecast = C.forecast(file.model,state,cmes,C.datetime(w.t),C.datetime(w.opens),C.datetime(w.closes);
                          about=isempty(w.id) ? nothing : w.id)
    length(forecast.cmes)==length(w.clouds) || error("different numbers of CMEs at $(C.datetime(w.t))")
    served = map(y->C.storm_odds(forecast,y),LEVELS)
    research(x) = R.odds(file.p,R.design(x;version=file.version,live=true),LEVELS)
    live = research(live_window(w,file))
    all(x->0<=x<=1,(served...,live...)) || error("invalid probabilities at $(C.datetime(w.t))")
    control = isfinite(w.state.yearly_field) ? 0. : maximum(abs.(served.-research(w)))
    (;delta=abs.(served.-live),control)
end
compare_case(file,m,cat,w) = discrepancies(file,m,cat,w).delta

function verify_cases(file,m,cat,rows)
    isempty(rows) && error("no windows for comparison")
    high = -Inf
    index,level,missing = 0,0,0
    control,patched = 0.,0.
    for (i,w) in pairs(rows)
        diffs = discrepancies(file,m,cat,w)
        discrepancy,k = findmax(diffs.delta)
        if !isfinite(w.state.yearly_field)
            missing += 1
            control = max(control,diffs.control)
            patched = max(patched,discrepancy)
        end
        if discrepancy>high
            high,index,level = discrepancy,i,k
        end
    end
    t = C.datetime(rows[index].t)
    name = basename(file.path)
    println(name," maximum absolute difference ",high," at ",t," for ",LEVELS[level]," nT")
    if missing>0
        println("Annual field unavailable in ",missing," of ",length(rows)," windows. Maximum difference with neutral 5.5 nT ",control,
                ", with service fallback ",file.model.usual_field," nT ",patched)
    end
    high<TOLERANCE || error("research and service odds disagree for $name at $t")
    (;name,max_abs=high,issued=t,threshold=LEVELS[level],sha=file.sha,
      missing_year=missing,neutral_max=control,fallback_max=patched)
end

function check(raw,stop;number=200,seed=5,parameters=nothing)
    day(stop)==1 && stop>=Date(2010,5) || error("use a month boundary from May 2010 onward")
    number>0 || error("the sample size must be positive")
    files = R.inventory(raw,stop)
    models = [checked_file(R.frozen(v)) for v in ("1","2","2.1")]
    isnothing(parameters) || push!(models,checked_file(parameters))
    m,cat = R.measurements(raw,stop),R.read_catalogue(raw,stop)
    rows = sample_cases(m,cat,R.build(m,cat,R.hours(stop)),number,seed)
    count_cmes = sum(w->length(w.clouds),rows)
    println(length(rows)," windows (",number," per kind), ",count_cmes," CMEs, ",length(LEVELS)," thresholds")
    results = [verify_cases(model,m,cat,rows) for model in models]
    files==R.inventory(raw,stop) && all(x->x.sha==R.filehash(x.path),models) ||
        error("inputs changed during comparison")
    (;windows=length(rows),cmes=count_cmes,results)
end

function main(args)
    usage = "check_odds.jl YYYY-MM-01 [--raw DIR] [--number N] [--seed N] [--parameters FILE]"
    isodd(length(args)) || error(usage)
    values = Dict{String,String}()
    for i in 2:2:length(args)
        k = args[i]
        k in ("--raw","--number","--seed","--parameters") && !haskey(values,k) || error(usage)
        values[k] = args[i+1]
    end
    check(get(values,"--raw",R.RAW),Date(args[1]);number=parse(Int,get(values,"--number","200")),
          seed=parse(Int,get(values,"--seed","5")),parameters=get(values,"--parameters",nothing))
end
end

abspath(PROGRAM_FILE)==@__FILE__() && OddsParity.main(ARGS)
