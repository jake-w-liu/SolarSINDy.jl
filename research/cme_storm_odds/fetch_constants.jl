"""
Fetch the optional source lists for the one-time constants check.

julia --project=research/storm_forecaster/native research/cme_storm_odds/fetch_constants.jl
    --out NEW_DIRECTORY

This command makes network requests. The destination must be explicit and
new. The other constants commands read local files only. Use --extra with
constants.jl to select this folder instead of looking inside the raw archive.
"""
module ConstantSources
using Dates
include("constants.jl")
const K = OddsConstants
const R = K.R

# Retain the historical queries, including every IPS version. This keeps
# these optional requests outside the normal annual preparation and fit.
const IPS = "https://ccmc.gsfc.nasa.gov/DONKI-API/get/IPS"
const ICME = "https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm"
function sources(root)
    files = R.Source[]
    for d in R.months(K.FIRST,K.FILE_END)
        url = "$IPS?startDate=$d&endDate=$(d+Month(1)-Day(1))&catalog=ALL&version=ALL"
        push!(files,R.Source(R.catalogpath(root,:shocks,d),url,:shocks,d,false))
    end
    path = joinpath(root,"icme","icmetable2.htm")
    push!(files,R.Source(path,ICME,:icme,K.END,false))
end

function receive(file,request,pause)
    mkpath(dirname(file.path))
    for delay in (0,5,15,45)
        delay>0 && pause(delay)
        status = try
            open(io->request(file.url,io),file.path,"w")
        catch e
            (e isa InterruptException || delay==45) && rethrow()
            continue
        end
        status==200 && return
        (delay==45 || !(status in (408,429) || 500<=status<=599)) &&
            error("unexpected HTTP status $status from $(file.url)")
    end
end
function check(file)
    if file.kind==:icme
        K.read_icme(file.path;incoming=true)
        return 0
    end
    # A successful empty DONKI response denotes a month with no entries.
    isempty(strip(read(file.path,String))) && write(file.path,"[]")
    rows = R.entries(file.path,:shocks)
    earth = 0
    for x in rows
        id = R.record_label(x["activityID"])
        v = something(x["versionId"],0)
        !isnothing(id) && v isa Integer && !(v isa Bool) && v>=0 ||
            error("invalid shock ID or version in $(file.path)")
        at_earth = R.shock_location(x,file.path)=="Earth"
        if isnothing(R.entry_time(x["eventTime"]))
            at_earth && error("invalid Earth shock time in $(file.path)")
            error("invalid shock time in $(file.path)")
        end
        at_earth && (earth+=1)
    end
    earth
end

function acquire(dest;request=R.get_file,pause=sleep)
    !isempty(strip(dest)) || error("specify a new directory")
    out = abspath(dest)
    R.publish(out) do tmp
        total = 0
        open(joinpath(tmp,"receipts.csv"),"w") do io
            println(io,"received_utc,path,url,bytes,sha256")
            for file in sources(tmp)
                receive(file,request,pause)
                total += check(file)
                t = Dates.format(now(UTC),"yyyy-mm-ddTHH:MM:SS")*"Z"
                name = replace(relpath(file.path,tmp),'\\'=>'/')
                println(io,join((t,name,file.url,filesize(file.path),R.filehash(file.path)),','))
                pause(.3)
            end
        end
        total>0 || error("no Earth shocks in the retrieved lists")
        !ispath(out) && !islink(out) || error("destination changed during retrieval")
    end
end

function main(args;options...)
    length(args)==2 && args[1]=="--out" && !startswith(args[2],"-") ||
        error("fetch_constants.jl --out NEW_DIRECTORY")
    acquire(args[2];options...)
end
end

abspath(PROGRAM_FILE)==@__FILE__() && ConstantSources.main(ARGS)
