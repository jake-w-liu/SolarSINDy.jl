"""Julia training, verification and offline forecasting. No service state is written."""
module StormResearch
using Dates, Mmap, Statistics, Random, Printf, LinearAlgebra, SHA
import JSON, SpecialFunctions, NPZ, CSV, ZipFile
include("references.jl")
include("native/selection.jl")
include("native/fitting.jl")
include("native/regression.jl")
include("native/calibration.jl")
include("native/ranges.jl")
include("native/chain.jl")
include("native/verification.jl")
include("native/score_errors.jl")
include("native/replay.jl")
include("native/full_hours.jl")
include("native/exclusion.jl")
include("native/watches.jl")
include("native/fallback.jl")

function run_names(list::AbstractString)
    names = String.(split(list,','))
    allunique(names) || error("a run was named twice")
    return names
end

function cli(args)
    if length(args)==4 && args[1]=="train"
        chain(args[2],(parse(Int,args[3]),parse(Int,args[4])))
    elseif length(args)==2 && args[1]=="fallback"
        fallback_check(checked_run(args[2]))
    elseif length(args)==4 && args[1]=="package"
        dir = checked_run(args[2])
        bounds = Tuple(specification(dir)["train"])
        chain(args[2],bounds; package=(abspath(args[3]),args[4]))
    elseif length(args)==2 && args[1] in ("targets","wind")
        subprocess("build_table.jl",args[1],abspath(args[2]))
    elseif length(args)==3 && args[1]=="verify"
        dir = checked_run(args[2])
        subprocess("check_package.jl",dir,abspath(args[3]))
    elseif length(args)==3 && args[1]=="exclusion" && args[3]=="default"
        exclusion_errors(checked_run(args[2]))
    elseif length(args) in (6,7) && args[1] in ("outages","outages-all","watches","full","assess") && args[6]=="default"
        stage = args[1]
        annual = stage in ("full","assess")
        length(args)==(annual ? 7 : 6) ||
            error(annual ? "provide the baseline CSV root for full or assess" : "$stage takes no baseline CSV root")
        names = run_names(args[2])
        parts = [replay(checked_run(name),parse(Int,args[3]),parse(Int,args[4]),parse(Int,args[5])) for name in names]
        d = length(parts)==1 ? only(parts) : join_replays(parts;hourly=stage!="outages" && stage!="outages-all")
        if stage=="watches"
            watch_rates(d)
            return true
        end
        outage = stage=="full" || outage_check(d;all_leads=stage=="outages-all").passed
        full = !annual || full_check(d,abspath(args[7])).passed
        return outage && full
    else
        error("""Usage
            storm.jl targets|wind TABLE
            storm.jl train NAME FIRST_HOUR LAST_HOUR
            storm.jl package NAME NEW_FOLDER IDENTITY
            storm.jl verify NAME MODEL_FOLDER
            storm.jl fallback NAME
            storm.jl watches NAME FIRST_YEAR LAST_YEAR VIEW default
            storm.jl outages|outages-all NAME FIRST_YEAR LAST_YEAR VIEW default
            storm.jl full|assess NAME FIRST_YEAR LAST_YEAR VIEW default BASELINE_ROOT
            storm.jl exclusion NAME default
            VIEW is 0 for archive or 1 for received. NAME can list several runs, such
            as y2020,y2021, whose test years are then judged as one series.""")
    end
    return true
end
end

if abspath(PROGRAM_FILE) == @__FILE__()
    StormResearch.cli(ARGS) || exit(1)
end
