# Offline seven-hour forecast. Read one JSON packet or one packet per line.
# Example from the package root
# julia --project=. examples/storm_snapshot.jl snapshot.json
module StormSnapshotCLI

using SolarSINDy.StormSnapshots

const USAGE = """
Usage
  julia --project=. examples/storm_snapshot.jl [options] SNAPSHOT.json
  julia --project=. examples/storm_snapshot.jl [options] -

Options
  --model DIRECTORY          Fitted storm model with checksums
  --equation                 Use the two equations without fitted trees
  --stations FILE            Station parameters
  --no-stations              Use hourly Dst only for the ground level
  --fallback                 Allow missing model or station files
  --stream                   Read one JSON object per line, loading the model once
  --report-driving           Include wind inputs and fallback reasons

Write one JSON object per packet on stdout. Each packet is independent.
Exit 0 when all forecasts were issued and 2 if any were withheld. Invalid
input stops processing before the affected result and exits 1.
"""

function options(args)
    seen = Set{String}()
    folder = StormSnapshots.DEFAULT_STORM
    stations = StormSnapshots.DEFAULT_STATIONS
    on_missing = :error
    stream = false
    report_driving = false
    path = nothing
    k = 1
    while k <= length(args)
        name = args[k]
        if name == "-" || !startswith(name,"-")
            isnothing(path) && !isempty(strip(name)) || throw(ArgumentError("supply one input file or -"))
            path = name
        else
            name in seen && throw(ArgumentError("repeated option $name"))
            push!(seen,name)
            if name in ("--model","--stations")
                k += 1
                k <= length(args) && !isempty(strip(args[k])) && !startswith(args[k],"--") ||
                    throw(ArgumentError("$name needs a path"))
                name == "--model" ? (folder=args[k]) : (stations=args[k])
            elseif name == "--equation"
                folder = nothing
            elseif name == "--no-stations"
                stations = nothing
            elseif name == "--stream"
                stream = true
            elseif name == "--report-driving"
                report_driving = true
            elseif name == "--fallback"
                on_missing = :fallback
            else
                throw(ArgumentError("unknown option $name"))
            end
        end
        k += 1
    end
    ("--equation" in seen && "--model" in seen) && throw(ArgumentError("choose one forecast model"))
    ("--no-stations" in seen && "--stations" in seen) && throw(ArgumentError("conflicting station options"))
    isnothing(path) && throw(ArgumentError("supply one input file or -"))
    return (; path, folder, stations, on_missing, stream, report_driving)
end

function execute(args; input=stdin, output=stdout)
    if args == ["--help"]
        print(output,USAGE)
        return 0
    end
    opt = options(args)
    model = load_snapshot_model(opt.folder; stations=opt.stations, on_missing=opt.on_missing,
                                report_driving=opt.report_driving)
    consume(io) = process_packets(io,output,model,opt.stream)
    return opt.path == "-" ? consume(input) : open(consume,opt.path,"r")
end

function emit_packet(output, model, text)
    line, issued = StormSnapshots.encode_packet(model,text)
    println(output,line)
    flush(output)
    return issued ? 0 : 2
end

function process_packets(input, output, model, stream)
    stream || return emit_packet(output, model, read(input,String))
    status = 0
    count = 0
    for line in eachline(input)
        count += 1
        status = max(status, emit_packet(output, model, line))
    end
    count > 0 || throw(ArgumentError("expected at least one forecast packet"))
    return status
end

function main(args)
    try
        return execute(args)
    catch err
        err isa InterruptException && rethrow()
        print(stderr,"Snapshot failed. ")
        showerror(stderr,err)
        println(stderr)
        return 1
    end
end

end

abspath(PROGRAM_FILE) == @__FILE__() && exit(StormSnapshotCLI.main(ARGS))
