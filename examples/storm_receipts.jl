# Capture a single response or reconstruct a fixed issue offline.
module StormReceiptsCLI
using SolarSINDy.StormSnapshots
import JSON

const USAGE = """
Usage
  julia --project=. examples/storm_receipts.jl capture DIR mag|plasma|dst
  julia --project=. examples/storm_receipts.jl forecast DIR UTC [SHA256]
  julia --project=. examples/storm_receipts.jl replay DIR [--adaptive [--quiet-bias]] < issues.txt

DIR must already exist. Capture makes one request and never issues a
forecast. The offline forecast reads the available responses through UTC,
for example 2017-01-03T00:05:00Z. Supply the previous receipt set hash
to require exactly the same inventory for a replay. The replay command
reads one UTC time with an optional hash per line in chronological order
and writes one JSON object per issue. Only wind and hourly Dst are
collected. Exit 2 means at least one issue was withheld. Exit 1 means
an error and ends the stream before the failed issue.

With --adaptive, update intervals from mature hourly Dst in the same
receipt stream. A third field after UTC and receipt hash may pin the
cumulative replay hash. To resume after a restart, replay the same
issue list and hashes from its first line before appending new issues.
Add --quiet-bias to --adaptive to correct the fitted hourly means during
quiet conditions. Use the same options on restart.
"""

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
    if length(args) in (3,4) && args[1]=="forecast"
        expected = length(args)==4 ? args[4] : nothing
        req = receipt_request(args[2],args[3]; expected_sha256=expected)
        model = load_snapshot_model(;stations=nothing)
        result = forecast_snapshot(model,req)
        println(output,JSON.json(merge(result,(receipts=req.receipts,))))
        return result.status=="issued" ? 0 : 2
    end
    quiet_bias = length(args)==4 && args[3:4]==["--adaptive","--quiet-bias"]
    adaptive = quiet_bias || (length(args)==3 && args[3]=="--adaptive")
    if (length(args)==2 || adaptive) && args[1]=="replay"
        model = load_snapshot_model(;stations=nothing)
        state = adaptive ? RangeReplay(model;quiet_bias) : nothing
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
            println(output,JSON.json(step.result))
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
