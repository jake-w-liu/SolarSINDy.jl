"""Julia training, verification and offline forecasting. No service state is written."""
module StormResearch
using Dates, Libdl, Mmap, Statistics, Random, Printf, LinearAlgebra, SHA
import JSON, SpecialFunctions, NPZ, CSV, ZipFile
include("references.jl")
include("storm_trial.jl")
include("native/selection.jl")
include("native/trees.jl")
include("native/fitting.jl")
include("native/regression.jl")
include("native/calibration.jl")
include("native/ranges.jl")
include("native/chain.jl")
include("native/verification.jl")
include("native/station.jl")
include("native/wind_gap.jl")
include("native/activity.jl")
include("native/ground.jl")
include("native/score_errors.jl")
include("native/replay.jl")
include("native/outage_clocks.jl")
include("native/outage_warnings.jl")
include("native/full_hours.jl")
include("native/onset_priority.jl")
include("native/blocks.jl")
include("native/sensitivity.jl")
include("native/watches.jl")
include("native/outage_watches.jl")
include("native/fallback.jl")

function replay_options(args)
    ground_model = nothing
    index_gap = false
    plasma_partition = false
    station_model, plasma_relaxation, dst_lag, station_response = nothing, false, false, false
    i = 1
    while i <= length(args)
        if args[i]=="--station" && i<length(args) && isnothing(station_model)
            station_model = SF.load_station_model(args[i+1])
            i += 2
        elseif args[i]=="--ground" && i<length(args) && isnothing(ground_model)
            ground_model = SF.load_ground_model(args[i+1])
            i += 2
        elseif args[i]=="--station-response" && !station_response
            station_response = true
            i += 1
        elseif args[i]=="--index-gap" && !index_gap
            index_gap = true
            i += 1
        elseif args[i]=="--dst-lag" && !dst_lag
            dst_lag = true
            i += 1
        elseif args[i]=="--plasma-partition" && !plasma_partition
            plasma_partition = true
            i += 1
        elseif args[i]=="--plasma-relaxation" && !plasma_relaxation
            plasma_relaxation = true
            i += 1
        else
            error("unknown, incomplete or duplicate replay option $(args[i])")
        end
    end
    return station_model, plasma_relaxation, dst_lag, station_response, ground_model, index_gap, plasma_partition
end

function score_path(options,stage,flag,label,expected)
    i = findfirst(==(flag),options)
    isnothing(i) && return nothing,options
    count(==(flag),options)==1 || error("duplicate $flag")
    stage in ("onset-priority","watches") && error("use $label for forecast scores")
    i<length(options) && !startswith(options[i+1],"--") && !isempty(strip(options[i+1])) ||
        error("provide $expected")
    return abspath(options[i+1]),vcat(options[1:i-1],options[i+2:end])
end

wind_gap_option(options,stage) =
    score_path(options,stage,"--wind-gap","wind gap correction","a wind gap file")

function score_flag(options,stage,flag,label)
    flag in options || return false,options
    count(==(flag),options)==1 || error("duplicate $flag")
    stage in ("onset-priority","watches") && error("use $label for forecast scores")
    return true,filter(!=(flag),options)
end

function cli(args)
    if length(args)==4 && args[1]=="train"
        chain(args[2],(parse(Int,args[3]),parse(Int,args[4])))
    elseif length(args)==2 && args[1]=="fallback"
        fallback_check(checked_run(args[2]))
    elseif (length(args)==3 || (length(args)==4 && args[4]=="--activity")) && args[1]=="ground"
        model = fit_ground(checked_run(args[2]);activity=length(args)==4)
        write_ground(model,abspath(args[3]))
        println("Fitted ",model.rows," ground rows. First eligible issue ",model.available," UTC")
    elseif (length(args)==3 || (length(args)==4 && args[4]=="--carry")) && args[1]=="station"
        model = fit_station(checked_run(args[2]);carry=length(args)==4)
        write_station(model,abspath(args[3]))
        println("Fitted ",model.rows," station rows. First eligible issue ",model.available," UTC")
    elseif length(args)==3 && args[1]=="wind-gap"
        gap = fit_wind_gap(checked_run(args[2]),abspath(args[3]))
        println("Wind gap fit ",gap.checksum,". First eligible issue ",gap.available," UTC")
    elseif length(args)==4 && args[1]=="package"
        dir = checked_run(args[2])
        bounds = Tuple(specification(dir)["train"])
        chain(args[2],bounds; package=(abspath(args[3]),args[4]))
    elseif length(args)==2 && args[1] in ("targets","wind")
        subprocess("build_table.jl",args[1],abspath(args[2]))
    elseif length(args)==3 && args[1]=="verify"
        dir = checked_run(args[2])
        subprocess("check_package.jl",dir,abspath(args[3]))
    elseif length(args)==4 && args[1]=="sensitivity"
        sensitivity(checked_run(args[2]),Symbol(args[3]),abspath(args[4]))
    elseif length(args)==3 && args[1]=="exclusion"
        exclusion_errors(checked_run(args[2]),Symbol(args[3]))
    elseif length(args)==3 && args[1]=="blocks"
        d = blocked_replay(args[2])
        outage = outage_check(d).passed
        full = full_check(d,abspath(args[3])).passed
        return outage && full
    elseif length(args)>=6 && args[1] in ("outages","outages-all","outage-warnings","outage-watches","outage-clocks","outage-clocks-all","full","assess","watches","onset-priority")
        stage = args[1]
        outages_only = stage in ("outages","outages-all","outage-warnings","outage-watches","outage-clocks","outage-clocks-all")
        n = outages_only || stage=="watches" ? 6 : 7
        length(args)>=n && (n==6 || !startswith(args[7],"--")) ||
            error("provide the baseline CSV root for full, assess or onset-priority")
        stage=="onset-priority" && priority_period(parse(Int,args[3]),parse(Int,args[4]),Symbol(args[6]))
        wind_gap,options = wind_gap_option(args[n+1:end],stage)
        silence_model,options = score_path(options,stage,"--silence-alignment","silence alignment","a storm model directory")
        delay_consensus,options = score_flag(options,stage,"--delay-consensus","delay consensus")
        short_decline,options = score_flag(options,stage,"--short-decline","short decline")
        ground_decline,options = score_flag(options,stage,"--ground-decline","ground decline")
        dst_offset,options = score_flag(options,stage,"--dst-offset","Dst offset correction")
        index_trend,options = score_flag(options,stage,"--index-trend","index trend")
        plasma_injection,options = score_flag(options,stage,"--plasma-injection","plasma injection")
        quiet_bias,options = score_flag(options,stage,"--quiet-bias","quiet feedback")
        station_model,plasma_relaxation,dst_lag,station_response,ground_model,index_gap,plasma_partition = replay_options(options)
        d = replay(checked_run(args[2]),parse(Int,args[3]),parse(Int,args[4]),parse(Int,args[5]),Symbol(args[6]);
                   station_model,plasma_relaxation,dst_lag,station_response,ground_model,index_gap,plasma_partition,quiet_bias,wind_gap,delay_consensus,plasma_injection,index_trend,silence_model,dst_offset,ground_decline,short_decline)
        isnothing(wind_gap) || println("Wind gap model ",d.gap_checksum)
        delay_consensus && println("Delayed wind consensus enabled")
        plasma_injection && println("Plasma injection enabled")
        quiet_bias && println("Quiet-period feedback enabled")
        isnothing(ground_model) || println("Ground model ",ground_model.checksum)
        station_response && println("Station response enabled")
        index_gap && println("Sixth-hour minute-index correction enabled")
        isnothing(silence_model) || println("Silence alignment enabled")
        ground_decline && println("Ground decline enabled")
        short_decline && println("Short decline enabled")
        dst_offset && println("Dst offset correction enabled")
        index_trend && println("Index trend enabled")
        dst_lag && println("Delayed Dst calibration enabled for ",length(d.lag_slopes)," issues")
        plasma_relaxation && println("Plasma relaxation enabled")
        plasma_partition && println("Seventh-hour plasma partition enabled")
        isnothing(station_model) || println("Station model ",station_model.checksum)
        if stage=="onset-priority"
            priority_report(d,abspath(args[7]))
            return true
        end
        if stage=="watches"
            watch_rates(d)
            return true
        end
        stage=="outage-warnings" && return outage_warnings(d).passed
        stage=="outage-watches" && return outage_watches(d).passed
        if stage in ("outage-clocks","outage-clocks-all")
            return outage_clocks(d;all_leads=stage=="outage-clocks-all").passed
        end
        outage = stage=="full" || outage_check(d;all_leads=stage=="outages-all").passed
        full = outages_only || full_check(d,abspath(args[7])).passed
        return outage && full
    else
        error("""Usage
            storm.jl targets|wind TABLE
            storm.jl train NAME FIRST_HOUR LAST_HOUR
            storm.jl package NAME NEW_FOLDER IDENTITY
            storm.jl verify NAME MODEL_FOLDER
            storm.jl station NAME NEW_FILE [--carry]
            storm.jl wind-gap NAME NEW_FILE
            storm.jl ground NAME NEW_FILE [--activity]
            storm.jl fallback NAME
            storm.jl watches NAME FIRST_YEAR LAST_YEAR VIEW default|recovery [replay options]
            storm.jl onset-priority NAME FIRST_YEAR LAST_YEAR VIEW default|recovery BASELINE_ROOT [replay options]
            storm.jl outage-clocks|outage-clocks-all NAME FIRST_YEAR LAST_YEAR VIEW MODE [replay options]
            storm.jl outage-watches NAME FIRST_YEAR LAST_YEAR VIEW default|recovery [replay options]
            storm.jl outage-warnings NAME FIRST_YEAR LAST_YEAR VIEW MODE [replay options]
            storm.jl outages|outages-all NAME FIRST_YEAR LAST_YEAR VIEW MODE [--station FILE] [--plasma-relaxation] [--dst-lag] [--station-response] [--ground FILE] [--index-gap [--index-trend]] [--plasma-partition] [--quiet-bias] [--wind-gap FILE] [--delay-consensus] [--plasma-injection] [--silence-alignment MODEL_DIR] [--dst-offset]
            storm.jl full|assess NAME FIRST_YEAR LAST_YEAR VIEW MODE BASELINE_ROOT [--station FILE] [--plasma-relaxation] [--dst-lag] [--station-response] [--ground FILE] [--index-gap [--index-trend]] [--plasma-partition] [--quiet-bias] [--wind-gap FILE] [--delay-consensus] [--plasma-injection] [--silence-alignment MODEL_DIR] [--dst-offset]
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
