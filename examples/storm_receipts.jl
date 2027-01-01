# Capture a single response or reconstruct a fixed issue offline.
module StormReceiptsCLI
using SolarSINDy.StormSnapshots
import JSON

const USAGE = """
Usage
  julia --project=. examples/storm_receipts.jl capture DIR mag|plasma|dst
  julia --project=. examples/storm_receipts.jl [--report-driving] forecast DIR UTC [SHA256]
  julia --project=. examples/storm_receipts.jl [--report-driving] replay DIR [--adaptive [--quiet-bias]
      [--checkpoints STATE_DIR [--resume SHA256]]] < issues.txt

DIR must already exist. Capture makes one request and never issues a
forecast. The offline forecast reads the available responses through UTC,
for example 2017-01-03T00:05:00Z. Supply the previous receipt set hash
to require exactly the same inventory for a replay. The replay command
reads one UTC time with an optional hash per line in chronological order
and writes one JSON object per issue. Only wind and hourly Dst are
collected. Exit 2 means at least one issue was withheld. Exit 1 means
an error and ends the stream before the failed issue.

Use --report-driving before forecast or replay to include the wind inputs
and fallback reasons. Keep the option unchanged on checkpoint restarts.

With --adaptive, update intervals from mature hourly Dst in the same
receipt stream. A third field after UTC and receipt hash may pin the
cumulative replay hash. To resume after a restart, replay the same
issue list and hashes from its first line before appending new issues.
Add --quiet-bias to --adaptive to correct the fitted hourly means during
quiet conditions. Use the same options on restart.

With --checkpoints, write the controller to an existing local directory
before emitting each result. Retain checkpoint.sha256 with the result.
Supply it after --resume to check the last issue and continue. The next
input may repeat that issue. Older files are never deleted automatically.
"""

function replay_options(args)
    length(args)==2 && return (false,false,nothing,nothing)
    args[3]=="--adaptive" || throw(ArgumentError(USAGE))
    quiet = length(args)>=4 && args[4]=="--quiet-bias"
    i = quiet ? 5 : 4
    i>length(args) && return (true,quiet,nothing,nothing)
    length(args)-i in (1,3) && args[i]=="--checkpoints" || throw(ArgumentError(USAGE))
    length(args)==i+1 && return (true,quiet,args[i+1],nothing)
    args[i+2]=="--resume" || throw(ArgumentError(USAGE))
    return (true,quiet,args[i+1],args[i+3])
end

function execute(args; input=stdin, output=stdout, capture=capture_receipt)
    if args==["--help"]
        print(output,USAGE)
        return 0
    end
    if length(args)==3 && args[1]=="capture" && args[3] in ("mag","plasma","dst")
        receipt = capture(args[2],Symbol(args[3]))
        println(output,JSON.json(receipt))
        return 0
    end
    report_driving = !isempty(args) && first(args)=="--report-driving"
    if report_driving
        length(args)>=2 && args[2] in ("forecast","replay") || throw(ArgumentError(USAGE))
        args = args[2:end]
    end
    if length(args) in (3,4) && args[1]=="forecast"
        expected = length(args)==4 ? args[4] : nothing
        req = receipt_request(args[2],args[3]; expected_sha256=expected)
        model = load_snapshot_model(;stations=nothing,report_driving)
        result = forecast_snapshot(model,req)
        println(output,JSON.json(merge(result,(receipts=req.receipts,))))
        return result.status=="issued" ? 0 : 2
    end
    if length(args)>=2 && args[1]=="replay"
        adaptive,quiet_bias,folder,digest = replay_options(args)
        model = load_snapshot_model(;stations=nothing,report_driving)
        state = if !isnothing(digest)
            restore_replay(model,args[2],folder,digest;quiet_bias)
        elseif adaptive
            RangeReplay(model;quiet_bias)
        end
        cache = nothing
        code = 0
        for line in eachline(input)
            row = split(line)
            1<=length(row)<=(adaptive ? 3 : 2) || throw(ArgumentError("expected UTC and optional hashes"))
            expected = length(row)>=2 ? row[2] : nothing
            if adaptive
                chain = length(row)==3 ? row[3] : nothing
                step = forecast_receipts(state,args[2],row[1];expected_sha256=expected,expected_replay_sha256=chain)
                state = step.replay
            else
                step = forecast_receipts(model,args[2],row[1];cache,expected_sha256=expected)
            end
            packet = step.result
            if !isnothing(folder)
                checkpoint = save_replay_checkpoint(state,folder)
                packet = merge(packet,(;checkpoint))
            end
            println(output,JSON.json(packet))
            flush(output)
            cache = step.cache
            step.result.status=="issued" || (code = 2)
        end
        isnothing(cache) && throw(ArgumentError("no issues supplied"))
        return code
    end
    throw(ArgumentError(USAGE))
end

function main(args)
    try
        return execute(args)
    catch e
        e isa InterruptException && rethrow()
        showerror(stderr,e)
        println(stderr)
        return 1
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(StormReceiptsCLI.main(ARGS))
end
