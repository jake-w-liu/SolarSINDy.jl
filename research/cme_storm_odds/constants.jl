"""
Reconstruct the one-time CME constants using local sources only.

julia --project=research/storm_forecaster/native research/cme_storm_odds/constants.jl
    [--raw DIR] [--extra DIR] [--archive TABLES_DIR]

The raw archive or separate --extra folder must contain donki/shocks/*.json and
icme/icmetable2.htm. By default the sensitivity refits use current Julia
window preparation up to 1 January 2023. Supply the original December 2026
NPZ tables for the historical input conventions. Both paths exclude windows
closing on or after 1 January 2023. This diagnostic writes no parameters.
"""
module OddsConstants
using Dates, LinearAlgebra, Statistics
include("compare.jl")
const R = OddsComparison.R
const C = R.C
include("julia/constant_inputs.jl")

function logit_weights(rows)
    isempty(rows) && error("no eligible reach observations")
    values = stack(rows;dims=1)
    X,y = values[:,1:end-1],values[:,end]
    all(isfinite,values) && all(z->z in (0.,1.),y) || error("invalid reach inputs")
    A,_ = R.standardized(X,X;historical=true)
    b = R.logistic_fit(A,y)
    # Convert the fitted log odds to the original input units before
    # comparing coefficients. Working on the logit scale avoids log(0).
    hcat(ones(length(y)),X) \ (A*b)
end
function estimate(rows,arrival)
    paired = filter(r->5<r[2]<160,rows.travel)
    speed = first.(paired)
    length(unique(speed))>=2 && all(>(0),speed) || error("need at least two distinct travel speeds")
    intercept,exponent = hcat(ones(length(speed)),log.(speed./600)) \ log.(getindex.(paired,2))
    residuals = filter(isfinite,last.(paired))
    isempty(residuals) && error("no shock with a simulated arrival")
    simulated = filter(r->isfinite(last(r)),rows.spread)
    other = filter(r->isnan(last(r)),rows.spread)
    !isempty(simulated) && !isempty(other) || error("need disturbances with and without simulations")
    function errors(events,weight)
        [observed-(isfinite(eta) ? weight*(eta+arrival["simulation_shift"])+(1-weight)*by_speed : by_speed)
         for (observed,by_speed,eta) in events]
    end
    percentiles(xs) = quantile(errors(xs,arrival["simulation_weight"]),[.05,.16,.5,.84,.95])
    grid = collect(0.:.05:1.)
    mae = [mean(abs,errors(simulated,w)) for w in grid]
    counts = (;travel=length(paired),shift=length(residuals),reach=length(rows.reach),waiting=length(rows.waiting),
              reach_hits=count(r->last(r)==1,rows.reach),waiting_hits=count(r->last(r)==1,rows.waiting),
              with_simulation=length(simulated),without_simulation=length(other))
    (;counts,transit=[intercept,exponent],shift=[mean(residuals)],
      reach=logit_weights(rows.reach),waiting=logit_weights(rows.waiting),
      with_simulation=percentiles(simulated),without_simulation=percentiles(other),
      grid,mae,minimum_weight=grid[argmin(mae)])
end
function compare(found,z)
    a = z["cme_arrival"]
    function spread(k)
        s = z["arrival_"*k]
        [s["range90"][1],s["range68"][1],s["centre"],s["range68"][2],s["range90"][2]]
    end
    frozen = (;transit=[a["log_transit_600"],a["transit_exponent"]],shift=[a["simulation_shift"]],
              reach=z["cme_reach"]["standard"],waiting=z["cme_reach"]["waiting"],
              with_simulation=spread("with_simulation"),without_simulation=spread("without_simulation"))
    map(keys(frozen)) do k
        digits = k==:transit ? 3 : k in (:reach,:waiting) ? 2 : 1
        rounded = round.(found[k];digits)
        (;quantity=k,rounded,stored=frozen[k],match=rounded==frozen[k])
    end
end

const TRIALS = (;simulation_weight=(.5,.8),softness=(6.5,10.5,12.5),
                opening_shift=(5.,15.,20.),end_shift=(2.,10.,14.))
function retimed(w,d,a)
    drivers = R.Driver[]
    for (x,c) in zip(d.drivers,w.clouds)
        y = isfinite(c.arrival_run) ?
            a["simulation_weight"]*(c.arrival_run+a["simulation_shift"])+(1-a["simulation_weight"])*c.arrival_speed :
            c.arrival_speed
        p = R.logistic((w.closes-y-a["end_shift"])/a["softness"]) -
            R.logistic((w.opens-y-a["opening_shift"])/a["softness"])
        push!(drivers,R.Driver(x.reach,max(p,0.),x.x))
    end
    length(drivers)==length(w.clouds)==length(d.drivers) || error("unpaired CME inputs")
    R.Observation(d.u,d.seen,d.weight,d.duration,d.other,d.progress,drivers)
end
function sensitivity(data,arrival)
    rows = [w for k in keys(R.WEIGHTS) for w in data[k] if w.closes<R.CHOICES && isfinite(w.depth)]
    base = R.training(data,R.CHOICES)
    length(rows)==length(base) || error("unpaired training rows")
    fit = R.fit(base)
    trials = NamedTuple[]
    for (name,values) in pairs(TRIALS), value in values
        revised = merge(arrival,Dict(String(name)=>value))
        changed = [retimed(w,d,revised) for (w,d) in zip(rows,base)]
        # Refit all free parameters from the same starting point for each
        # one-at-a-time perturbation. Never mutate the frozen settings.
        trial = R.fit(changed)
        push!(trials,(;name,setting=arrival[String(name)],value,loss=trial.value,delta=trial.value-fit.value))
    end
    (;n=length(base),loss=fit.value,trials)
end
function inventory(raw,tables;extra=raw)
    R.check_archive(raw)
    paths = String[joinpath(extra,"icme","icmetable2.htm"),R.frozen("2.1")]
    for d in R.months(FIRST,FILE_END), k in (:cmes,:analyses,:simulations,:shocks)
        push!(paths,R.catalogpath(k==:shocks ? extra : raw,k,d))
    end
    if isnothing(tables)
        append!(paths,[f.path for f in R.sources(raw,END)])
    else
        append!(paths,[joinpath(tables,"$k.npz") for k in keys(R.WEIGHTS)])
    end
    hashes = Dict{String,String}()
    for path in unique(paths)
        isfile(path) && !islink(path) || error("missing or linked input $path")
        hashes[path] = R.filehash(path)
    end
    R.check_archive(raw)
    hashes
end
function check(raw;tables=nothing,extra=raw)
    before = inventory(raw,tables;extra)
    frozen = R.TOML.parsefile(R.frozen("2.1"))
    arrival = frozen["cme_arrival"]
    found = estimate(catalogue_rows(raw;extra),arrival)
    comparison = compare(found,frozen)
    data = if isnothing(tables)
        R.prepare(raw,END).data
    else
        (;(k=>OddsComparison.read_table(tables,k) for k in keys(R.WEIGHTS))...)
    end
    results = sensitivity(data,arrival)
    before==inventory(raw,tables;extra) || error("changed sources during the constants check")
    println("Historical catalogue counts ",found.counts)
    for row in comparison
        println(row.quantity," ",row.rounded," (frozen ",row.stored,", match ",row.match,")")
    end
    println("Minimum arrival error at simulation weight ",found.minimum_weight)
    println("simulation_weight,mean_absolute_error_hours")
    for (w,err) in zip(found.grid,found.mae)
        println(w,",",err)
    end
    println(isnothing(tables) ? "Current Julia windows" : "Archived windows",
            ", before 2023, n=",results.n,", baseline loss ",results.loss)
    println("parameter,frozen,trial,loss,change")
    for x in results.trials
        println(join(Tuple(x),','))
    end
    (;found,comparison,results)
end
function main(args)
    usage = "constants.jl [--raw DIR] [--extra DIR] [--archive TABLES_DIR]"
    iseven(length(args)) || error(usage)
    options = Dict{String,String}()
    for i in 1:2:length(args)
        args[i] in ("--raw","--extra","--archive") && !haskey(options,args[i]) || error(usage)
        options[args[i]]=args[i+1]
    end
    raw = get(options,"--raw",R.RAW)
    check(raw;tables=get(options,"--archive",nothing),extra=get(options,"--extra",raw))
end
end

abspath(PROGRAM_FILE)==@__FILE__() && OddsConstants.main(ARGS)
