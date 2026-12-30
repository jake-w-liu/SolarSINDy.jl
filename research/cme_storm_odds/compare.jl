"""Independent Julia replay against the archived comparison tables. Leaves the service, record and registered test untouched."""
module OddsComparison
include("odds.jl")
const R = OddsResearch
using NPZ, Dates, Statistics

const CUTOFF = R.hours("2026-12-01")
# The two event tables in the original study have repeated triplets in a
# fixed order. Check the archived labels before selecting control rows.
function issue_labels(io,kind,n)
    names = R.ISSUES[kind]
    n>0 && n%3==0 || error("expected complete triplets of $kind issues")
    read(io,8)==UInt8[0x93,0x4e,0x55,0x4d,0x50,0x59,1,0] || error("invalid issue label format")
    bytes = ltoh(read(io,UInt16))
    header = String(read(io,bytes))
    width = maximum(length,names)
    occursin("'descr': '<U$width'",header) && occursin("'shape': ($n,)",header) &&
        occursin("'fortran_order': False",header) || error("wrong shape or type of issue labels")
    labels = [names[mod1(i,3)] for i in 1:n]
    for name in labels
        for j in 1:width
            expected = j<=length(name) ? UInt32(name[j]) : UInt32(0)
            ltoh(read(io,UInt32))==expected || error("unexpected $kind issue order")
        end
    end
    eof(io) || error("extra issue labels")
    labels
end
function read_table(folder,kind)
    archive = NPZ.ZipFile.Reader(joinpath(folder,"$kind.npz"))
    try
        vars = ["w_"*String(k) for k in (:t,:opens,:closes,:depth,:season,:recurrence,:in_progress,fieldnames(R.WindState)...)]
        append!(vars,["c_row";["c_"*String(k) for k in fieldnames(R.Cloud)]])
        push!(vars,"until")
        w = npzread(archive,vars)
        Set(keys(w))==Set(vars) && w["until"]==CUTOFF || error("expected the original December 2026 control table")
        n = length(w["w_t"])
        labels = kind==:random ? fill("",n) : issue_labels(only(filter(f->f.name=="w_issue.npy",archive.files)),kind,n)
        cloudrows = w["c_row"]
        for key in vars
            key=="until" && continue
            size(w[key])==(startswith(key,"w_") ? n : length(cloudrows),) || error("unequal $kind columns")
        end
        clouds = [R.Cloud[] for _ in 1:n]
        for (j,i) in pairs(cloudrows)
            i isa Integer && 0<=i<n || error("invalid archived CME row")
            push!(clouds[i+1],R.Cloud((w["c_"*String(k)][j] for k in fieldnames(R.Cloud))...))
        end
        rows = R.Window[]
        for i in 1:n
            state = R.WindState(Tuple(w["w_"*String(k)][i] for k in fieldnames(R.WindState)))
            a,b,c = w["w_t"][i],w["w_opens"][i],w["w_closes"][i]
            a<=b<c<CUTOFF || error("invalid control window")
            isfinite(w["w_depth"][i]) || continue
            push!(rows,R.Window(a,b,c,w["w_depth"][i],w["w_season"][i],w["w_recurrence"][i],
                               w["w_in_progress"][i],state,clouds[i],labels[i],"",NaN))
        end
        !isempty(rows) || error("no usable control rows")
        rows
    finally
        close(archive)
    end
end
function comparison(result,data,dir)
    (;chosen,rows,predictions) = result
    methods = ("version 1","version 2","version 2.1","regression")
    regression = R.regression(data.random,rows,CUTOFF;historical=true)
    controls = Dict((k,issue)=>R.shares(data[k],issue,CUTOFF) for k in (:realtime,:daily) for issue in R.ISSUES[k])
    frequency = stack(f->controls[f.kind,f.issue],chosen;dims=1)
    allprob = merge(predictions,Dict("regression"=>regression))
    open(joinpath(dir,"controls.csv"),"w") do io
        println(io,"row,method,p30,p50,p75,p100,p150,p200,p300")
        for i in eachindex(rows), (method,matrix) in (("regression",regression),("past average",frequency))
            println(io,join((i,method,matrix[i,:]...),','))
        end
    end
    open(joinpath(dir,"scores.csv"),"w") do io
        println(io,"kind,issue,n,method,depth,observed,expected,ratio,ratio_low,ratio_high,skill,skill_low,skill_high")
        for k in (:realtime,:daily), issue in R.ISSUES[k]
            ids = findall(f->f.kind==k && f.issue==issue,chosen)
            isempty(ids) && continue
            starts = [rows[i].opens for i in ids]
            for name in (methods...,"as announced"), (label,levels) in (("50",2:2),("100",4:4),("ranked",1:7))
                observed = [rows[i].depth>R.DEPTHS[j] for i in ids,j in levels]
                if name=="as announced"
                    label=="ranked" && continue
                    all(i->chosen[i].announced,ids) || continue
                    prob = reshape([chosen[i].window.probabilities[label=="50" ? 1 : 2] for i in ids],:,1)
                else
                    prob = allprob[name][ids,levels]
                end
                errors(x) = vec(sum(abs2,x.-observed;dims=2))
                ref = errors(frequency[ids,levels])
                q = R.block_score(starts,errors(prob),ref,ref)
                if label=="ranked"
                    counts = ("","","","","")
                else
                    r = R.block_score(starts,vec(observed),vec(prob),vec(prob))
                    counts = (sum(observed),sum(prob),1-r.skill/100,1-r.skill_interval[2]/100,1-r.skill_interval[1]/100)
                end
                println(io,join((k,issue,length(ids),name,label,counts...,q.skill,q.skill_interval...),','))
            end
        end
    end
    open(joinpath(dir,"differences.csv"),"w") do io
        println(io,"kind,issue,method,minus,ranked_gain,low,high")
        for k in (:realtime,:daily), issue in R.ISSUES[k]
            ids = findall(f->f.kind==k && f.issue==issue,chosen)
            isempty(ids) && continue
            starts = [rows[i].opens for i in ids]
            errors(p) = [sum(abs2(p[i,j]-(rows[i].depth>R.DEPTHS[j])) for j in 1:7) for i in ids]
            ref = errors(frequency)
            for (a,b) in ((2,1),(3,1),(3,2),(3,4))
                x = R.block_score(starts,errors(allprob[methods[a]]),errors(allprob[methods[b]]),ref)
                println(io,join((k,issue,methods[a],methods[b],x.gain,x.gain_interval...),','))
            end
        end
    end
end

include("julia/check_file.jl")
include("julia/additional.jl")

function run(first,stop,log,tables,out;parameters=nothing,raw=R.RAW)
    first<stop && day(first)==day(stop)==1 || error("use ordered month boundaries")
    check() = Dict(k*".npz"=>R.filehash(joinpath(tables,k*".npz")) for k in ("random","daily","realtime"))
    extra = isnothing(parameters) ? nothing : checked_file(parameters)
    controls,inputs,record = check(),R.inventory(raw,stop),R.log_inventory(log)
    R.publish(out) do tmp
        result = R.replay(R.measurements(raw,stop),log,first,stop)
        data = (;(k=>read_table(tables,k) for k in (:random,:daily,:realtime))...)
        R.save_replay(result,tmp)
        comparison(result,data,tmp)
        if !isnothing(extra)
            additional(result,data,tmp,extra)
            R.filehash(extra.path)==extra.sha || error("additional model changed during comparison")
        end
        inputs==R.inventory(raw,stop) && record==R.log_inventory(log) && controls==check() ||
            error("inputs changed during comparison")
        for (path,hashes) in (("inputs",inputs),("record",record),("controls",controls))
            R.checksums(joinpath(tmp,path*".sha256"),hashes)
        end
        open(joinpath(tmp,"run.toml"),"w") do io
            R.TOML.print(io,Dict("first"=>string(first),"through_exclusive"=>string(stop),
                                "command"=>"archive comparison","julia"=>string(VERSION));sorted=true)
        end
    end
end

function main(args;raw=R.RAW)
    (length(args)==5 || (length(args)==7 && args[6]=="--parameters")) ||
        error("compare.jl FIRST STOP LOG_FOLDER CONTROL_TABLES NEW_FOLDER [--parameters FILE]")
    run(Date(args[1]),Date(args[2]),args[3:5]...;raw,parameters=length(args)==7 ? args[7] : nothing)
end
end

abspath(PROGRAM_FILE)==@__FILE__() && OddsComparison.main(ARGS)
