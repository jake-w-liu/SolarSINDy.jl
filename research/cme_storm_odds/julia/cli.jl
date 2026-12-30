function checksums(path,files)
    open(path,"w") do io
        for name in sort!(collect(keys(files)))
            println(io,files[name],"  ",name)
        end
    end
end
function publish(f,out)
    out = abspath(out)
    !ispath(out) && !islink(out) || error("choose a fresh result directory")
    mkpath(dirname(out))
    tmp = mktempdir(dirname(out);cleanup=false)
    try
        f(tmp)
        files = Dict(replace(relpath(joinpath(base,n),tmp),'\\'=>'/')=>filehash(joinpath(base,n))
                     for (base,_,names) in walkdir(tmp) for n in names)
        checksums(joinpath(tmp,"SHA256SUMS"),files)
        mv(tmp,out)
    finally
        isdir(tmp) && rm(tmp;recursive=true)
    end
    println("verified results in ",out)
    out
end
function tables(data,folder)
    for k in keys(data)
        path = joinpath(folder,String(k))
        open(path*"_windows.csv","w") do io
            println(io,"row,t,opens,closes,depth,season,recurrence,in_progress,dst,storm_share,yearly_field,field,speed,electric,ions,issue,id,start")
            for (i,w) in pairs(data[k])
                id = replace(w.id,"\""=>"\"\"")
                println(io,join((i,w.t,w.opens,w.closes,w.depth,w.season,w.recurrence,w.in_progress,
                                w.state...,w.issue,"\"$id\"",w.start),','))
            end
        end
        open(path*"_cmes.csv","w") do io
            println(io,"row,",join(fieldnames(Cloud),','))
            for (i,w) in pairs(data[k]), c in w.clouds
                println(io,i,",",join((getfield(c,f) for f in fieldnames(Cloud)),','))
            end
        end
    end
end

function workflow(action,raw,date,out;served=SERVED)
    action in ("tables","fit","score","historical-score","refit","all") || error("unknown command $action")
    before = inventory(raw,date)
    served_sha = filehash(served)
    publish(out) do tmp
        # Only the explicit reproduction command uses the old start-only OMNI cutoff.
        prepared = prepare(raw,date;historical=action=="historical-score")
        if action in ("all","tables")
            tables(prepared.data,tmp)
        end
        if action in ("all","refit","fit")
            annual = action!="fit"
            if annual
                sol = refit(prepared,date,served)
            else
                first = fit(training(prepared.data,CHOICES))
                sol = fit(training(prepared.data,hours(date));start=first.p)
            end
            name = annual ? "candidate.toml" : "research_only.toml"
            write_model(joinpath(tmp,name),sol.p,prepared,date)
        end
        if action in ("all","score","historical-score")
            forecasts = rolling(prepared.data,hours(date);historical=action=="historical-score")
            save_scores(forecasts,tmp)
        end
        before==inventory(raw,date) && served_sha==filehash(served) || error("inputs changed during computation")
        checksums(joinpath(tmp,"inputs.sha256"),before)
        open(joinpath(tmp,"run.toml"),"w") do io
            TOML.print(io,Dict("through_exclusive"=>string(date),"julia"=>string(VERSION),
                              "command"=>action,"served_sha256"=>served_sha);sorted=true)
        end
    end
end

const USAGE = """
    julia --project=. research/cme_storm_odds/odds.jl fetch YYYY-MM-01 [--refresh]
    julia --project=. research/cme_storm_odds/odds.jl tables|fit|score|historical-score|refit|all YYYY-MM-01 NEW_FOLDER [SERVED_TOML]

    julia --project=. research/cme_storm_odds/odds.jl replay FIRST STOP LOG_FOLDER NEW_FOLDER
    julia --project=. research/cme_storm_odds/odds.jl rehearse FIRST STOP NEW_FOLDER

STORM_ODDS_RAW names the raw archive. The default is raw under STORM_ODDS_HOME.
Dates are exclusive upper bounds. No command installs a candidate in the live service.
"""
function cli(args)
    args in (["--help"],["-h"]) && return print(USAGE)
    length(args)>=2 || error(USAGE)
    cmd,date = args[1],Date(args[2])
    if cmd in ("replay","rehearse")
        length(args)==(cmd=="replay" ? 5 : 4) || error(USAGE)
        return audit_record(RAW,date,Date(args[3]),args[end];log=cmd=="replay" ? args[4] : nothing)
    end
    day(date)==1 && date>=Date(2023) || error("use the first of a month from 2023")
    if cmd=="fetch"
        length(args)==2 || (length(args)==3 && args[3]=="--refresh") || error(USAGE)
        return fetch(RAW,date;refresh=length(args)==3)
    end
    length(args)==3 || (length(args)==4 && cmd in ("refit","all")) || error(USAGE)
    workflow(cmd,RAW,date,args[3];served=length(args)==4 ? args[4] : SERVED)
end
