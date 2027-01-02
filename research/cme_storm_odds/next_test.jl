"""
The registered test of the storm odds. NEXT_TEST.md holds its rules.

    julia --project=. research/cme_storm_odds/next_test.jl FIRST STOP LOG_FOLDER NEW_FOLDER [--parameters FILE]

FIRST and STOP are the first days of two months. The test counts the CMEs that leave the Sun from FIRST on and the windows
that end before STOP. LOG_FOLDER is a copy of the folder `log` of the storm service. The archive in STORM_ODDS_RAW must reach
to STOP, see the command `fetch` of odds.jl. The results appear on the screen and in tables in NEW_FOLDER. FILE is a refitted
parameter file. It is scored beside the three frozen versions, in tables of its own that do not belong to the test.
"""
module NextTest
include("odds.jl")
const R = OddsResearch
using Dates, LinearAlgebra, Printf

# The two simple methods are numbers that were fixed before the first result.
const SIMPLE = R.TOML.parsefile(R.frozen_file("comparison.toml"))
const VERSIONS = ("version 1","version 2","version 2.1")
const METHODS = (VERSIONS...,"regression")
const LEVELS = (("50",2:2),("100",4:4),("ranked",1:7))
Tuple(SIMPLE["depths"])==R.DEPTHS || error("other depths in comparison.toml")
past_average(kind,issue) = Float64.(SIMPLE["past_average"][String(kind)][issue])
function regression(w)
    f = only(f for f in SIMPLE["regression"] if w.issue in f["issues"])
    x = (R.regression_row(w).-f["centre"])./f["scale"]
    [R.logistic(b[1]+dot(@view(b[2:end]),x)) for b in f["weights"]]
end

# Scores of the windows `ids` at some of the seven depths, against the past
# average. The ranked skill sums the squared errors over all depths and has
# no number of storms.
function scores(rows,ids,prob,average,levels)
    starts = [rows[i].opens for i in ids]
    observed = [rows[i].depth>R.DEPTHS[j] for i in ids,j in levels]
    losses(p) = vec(sum(abs2,p.-observed;dims=2))
    ref = losses(average[ids,levels])
    q = R.block_score(starts,losses(prob),ref,ref)
    length(levels)>1 && return (;storms=missing,expected=missing,ratio=missing,ratio_interval=(missing,missing),q.skill,q.skill_interval)
    storms,expected = sum(observed),sum(prob)
    expected>0 || return (;storms,expected,ratio=missing,ratio_interval=(missing,missing),q.skill,q.skill_interval)
    r = R.block_score(starts,vec(observed),vec(prob),vec(prob))
    (;storms,expected,ratio=1-r.skill/100,ratio_interval=1 .-reverse(r.skill_interval)./100,q.skill,q.skill_interval)
end
# The part of the error of the past average that `a` removes and `b` does not
function difference(rows,ids,a,b,average,levels=1:7)
    losses(p) = [sum(abs2(p[i,j]-(rows[i].depth>R.DEPTHS[j])) for j in levels) for i in ids]
    x = R.block_score([rows[i].opens for i in ids],losses(a),losses(b),losses(average))
    (x.gain,x.gain_interval...)
end
groups(chosen) = [(k,issue,ids) for k in (:realtime,:daily) for issue in R.ISSUES[k]
                  for ids in (findall(f->f.kind==k && f.issue==issue,chosen),) if !isempty(ids)]
cell(x) = ismissing(x) ? "" : x

function evaluate(result,dir)
    (;chosen,rows,predictions) = result
    average = stack(f->past_average(f.kind,f.issue),chosen;dims=1)
    odds = merge(predictions,Dict("regression"=>stack(regression,rows;dims=1)))
    open(joinpath(dir,"controls.csv"),"w") do io
        println(io,"row,method,p30,p50,p75,p100,p150,p200,p300")
        for i in eachindex(rows), (method,p) in (("regression",odds["regression"]),("past average",average))
            println(io,join((i,method,p[i,:]...),','))
        end
    end
    table = open(joinpath(dir,"scores.csv"),"w")
    gains = open(joinpath(dir,"differences.csv"),"w")
    println(table,"kind,issue,n,method,depth,observed,expected,ratio,ratio_low,ratio_high,skill,skill_low,skill_high")
    println(gains,"kind,issue,method,minus,ranked_gain,low,high")
    for (k,issue,ids) in groups(chosen)
        @printf("\n%s, %s: %d windows\n%-14s%5s %8s %7s %6s %17s %7s %16s\n",k,issue,length(ids),
                "","depth","storms","exp.","ratio","95 % interval","skill","95 % interval")
        for name in (METHODS...,"as announced"), (label,levels) in LEVELS
            if name=="as announced"
                # The record holds no odds of 30, 75 and 150 nT.
                (label=="ranked" || !all(i->chosen[i].announced,ids)) && continue
                prob = reshape([chosen[i].window.probabilities[label=="50" ? 1 : 2] for i in ids],:,1)
            else
                prob = odds[name][ids,levels]
            end
            s = scores(rows,ids,prob,average,levels)
            println(table,join(cell.((k,issue,length(ids),name,label,s.storms,s.expected,s.ratio,s.ratio_interval...,
                                      s.skill,s.skill_interval...)),','))
            counts = ismissing(s.ratio) ? " "^42 :
                @sprintf("%8d %7.1f %6.2f   [%5.2f, %5.2f]",s.storms,s.expected,s.ratio,s.ratio_interval...)
            @printf("%-14s%6s %s %7.1f  [%5.1f, %5.1f]\n",name,label,counts,s.skill,s.skill_interval...)
        end
        for (a,b) in ((2,1),(3,1),(3,2),(3,4))
            x = difference(rows,ids,odds[METHODS[a]],odds[METHODS[b]],average)
            println(gains,join((k,issue,METHODS[a],METHODS[b],x...),','))
            @printf("ranked skill of %s minus %s: %.1f [%.1f, %.1f] points\n",METHODS[a],METHODS[b],x...)
        end
    end
    close(table)
    close(gains)
end

include("julia/check_file.jl")

# A refitted file, scored with the same rows, outage flags and comparison
function additional(result,dir,file)
    (;rows,chosen,down,predictions) = result
    length(rows)==length(chosen)==length(down)>0 || error("incomplete replay for extra model")
    base = predictions["version 2.1"]
    size(base)==(length(rows),7) || error("wrong size of version 2.1 predictions")
    odds = stack(i->R.odds(file.p,R.design(rows[i];version=file.version,live=true,down=down[i])),eachindex(rows);dims=1)
    all(p->0<=p<=1,odds) || error("invalid extra probabilities")
    average = stack(f->past_average(f.kind,f.issue),chosen;dims=1)
    open(joinpath(dir,"additional_probabilities.csv"),"w") do io
        println(io,"row,p30,p50,p75,p100,p150,p200,p300")
        foreach(i->println(io,join((i,odds[i,:]...),',')),eachindex(rows))
    end
    open(joinpath(dir,"additional_scores.csv"),"w") do io
        println(io,"kind,issue,n,depth,observed,expected,ratio,ratio_low,ratio_high,skill,skill_low,skill_high,v21_minus_additional,low,high")
        for (k,issue,ids) in groups(chosen), (label,levels) in LEVELS
            s = scores(rows,ids,odds[ids,levels],average,levels)
            println(io,join(cell.((k,issue,length(ids),label,s.storms,s.expected,s.ratio,s.ratio_interval...,
                                   s.skill,s.skill_interval...,difference(rows,ids,base,odds,average,levels)...)),','))
        end
    end
    cut = match(r"windows of \S+ to (\d{4}-\d\d)",file.content["note"])
    stop = isnothing(cut) ? nothing : Date(cut[1]*"-01")+Month(1)
    earlier = isnothing(stop) ? "unknown" : count(w->w.t<R.hours(stop),rows)
    open(joinpath(dir,"additional.toml"),"w") do io
        R.TOML.print(io,Dict("role"=>"descriptive comparison outside the registered test",
             "model"=>basename(file.path),"version"=>file.version,"sha256"=>file.sha,
             "training_end_exclusive"=>(isnothing(stop) ? "unknown" : string(stop)),
             "issued_before_training_end"=>earlier);sorted=true)
    end
    println("\nThe refitted file is scored in additional_scores.csv. It had seen the time of ",earlier," of ",length(rows)," windows.")
end

function run(first,stop,log,out;parameters=nothing,raw=R.RAW)
    first<stop && day(first)==day(stop)==1 || error("use ordered month boundaries")
    extra = isnothing(parameters) ? nothing : checked_file(parameters)
    inputs,record = R.inventory(raw,stop),R.log_inventory(log)
    R.publish(out) do tmp
        result = R.replay(R.measurements(raw,stop),log,first,stop)
        R.save_replay(result,tmp)
        evaluate(result,tmp)
        if !isnothing(extra)
            additional(result,tmp,extra)
            R.filehash(extra.path)==extra.sha || error("additional model changed during the evaluation")
        end
        inputs==R.inventory(raw,stop) && record==R.log_inventory(log) || error("inputs changed during the evaluation")
        for (path,hashes) in (("inputs",inputs),("record",record),("frozen",R.FROZEN))
            R.checksums(joinpath(tmp,path*".sha256"),hashes)
        end
        open(joinpath(tmp,"run.toml"),"w") do io
            R.TOML.print(io,Dict("first"=>string(first),"through_exclusive"=>string(stop),
                                "command"=>"next test","julia"=>string(VERSION),"record"=>result.record);sorted=true)
        end
    end
end

function main(args;raw=R.RAW)
    length(args)==4 || (length(args)==6 && args[5]=="--parameters") ||
        error("next_test.jl FIRST STOP LOG_FOLDER NEW_FOLDER [--parameters FILE]")
    run(Date(args[1]),Date(args[2]),args[3:4]...;raw,parameters=length(args)==6 ? args[6] : nothing)
end
end

abspath(PROGRAM_FILE)==@__FILE__() && NextTest.main(ARGS)
