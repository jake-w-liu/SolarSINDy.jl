"""Julia training, verification and offline forecasting. No service state is written."""
module StormResearch
using Dates, Libdl, Mmap, Statistics, Random, Printf, LinearAlgebra, SHA
import JSON, SpecialFunctions, NPZ, CSV
include("references.jl")
include("storm_trial.jl")
include("native/selection.jl")
include("native/trees.jl")
include("native/regression.jl")
include("native/calibration.jl")
include("native/ranges.jl")
include("native/chain.jl")
include("native/replay.jl")
include("native/full_hours.jl")
include("native/blocks.jl")
include("native/sensitivity.jl")

function cli(args)
    if length(args)==4 && args[1]=="train"
        chain(args[2],(parse(Int,args[3]),parse(Int,args[4])))
    elseif length(args)==4 && args[1]=="package"
        dir = checked_run(args[2])
        bounds = Tuple(specification(dir)["train"])
        chain(args[2],bounds; package=(abspath(args[3]),args[4]))
    elseif length(args)==2 && args[1] in ("targets","wind")
        subprocess("build_table.jl",args[1],abspath(args[2]))
    elseif length(args)==3 && args[1]=="verify"
        subprocess("check_package.jl",checked_run(args[2]),abspath(args[3]))
    elseif length(args)==4 && args[1]=="sensitivity"
        sensitivity(checked_run(args[2]),Symbol(args[3]),abspath(args[4]))
    elseif length(args)==3 && args[1]=="exclusion"
        exclusion_errors(checked_run(args[2]),Symbol(args[3]))
    elseif length(args)==3 && args[1]=="blocks"
        d = blocked_replay(args[2])
        outage = outage_check(d).passed
        full = full_check(d,abspath(args[3])).passed
        return outage && full
    elseif length(args) in (6,7) && args[1] in ("outages","full","assess")
        stage = args[1]
        length(args) == (stage=="outages" ? 6 : 7) || error("provide the baseline CSV root for full or assess")
        d = replay(checked_run(args[2]),parse(Int,args[3]),parse(Int,args[4]),parse(Int,args[5]),Symbol(args[6]))
        outage = stage=="full" || outage_check(d).passed
        full = stage=="outages" || full_check(d,abspath(args[7])).passed
        return outage && full
    else
        error("""Usage
            storm.jl targets|wind TABLE
            storm.jl train NAME FIRST_HOUR LAST_HOUR
            storm.jl package NAME NEW_FOLDER IDENTITY
            storm.jl verify NAME MODEL_FOLDER
            storm.jl outages NAME FIRST_YEAR LAST_YEAR VIEW MODE
            storm.jl full|assess NAME FIRST_YEAR LAST_YEAR VIEW MODE BASELINE_ROOT
            storm.jl sensitivity NAME MODE BASELINE_ROOT
            storm.jl exclusion NAME MODE
            storm.jl blocks PAIRED_CSV BASELINE_ROOT
            VIEW is 0 for archive or 1 for received. MODE is default, recovery, clock, adaptive or trial.""")
    end
    return true
end
end

if abspath(PROGRAM_FILE) == @__FILE__()
    StormResearch.cli(ARGS) || exit(1)
end
