"""
Issue the seven-hour development forecast from time-stamped wind, Dst and
station snapshots. No feed, model refresh or alert is started by this module.
"""
module StormSnapshots

using Dates, SHA
import JSON
import ..StormForecaster as S
import ..DstNow as D

export SnapshotModel, load_snapshot_model, prepare_wind_cache, prepare_snapshot, forecast_snapshot
export capture_receipt, receipt_request, forecast_receipts, RangeReplay
export save_replay_checkpoint, restore_replay

const DEPLOY = normpath(joinpath(@__DIR__, "..", "..", "deploy"))
const DEFAULT_STORM = joinpath(DEPLOY, "storm_forecaster")
const DEFAULT_STATIONS = joinpath(DEPLOY, "dst_now", "dstnow_parameters.txt")
const HISTORY_DAYS = 46
const SCHEMA = "SolarSINDy.snapshot.v1"

"""
    SnapshotModel

A checked set of forecast and observatory parameters for reuse across
requests. Construct it with [`load_snapshot_model`](@ref). Treat the
returned model and parameter arrays as read-only.
"""
struct SnapshotModel
    model::S.StormModel
    parameters::Union{Nothing,D.Parameters}
    model_sha256::Union{Nothing,String}
    parameters_sha256::Union{Nothing,String}
    model_content::String
    station_content::Union{Nothing,String}
    report_driving::Bool
    function SnapshotModel(model,parameters,model_sha256,parameters_sha256; report_driving::Bool=false)
        new(model,parameters,model_sha256,parameters_sha256,
            model_digest(model),station_digest(parameters),report_driving)
    end
end

"""
    load_snapshot_model(folder=DEFAULT_STORM; stations=DEFAULT_STATIONS,
                        on_missing=:error, wind_gap=nothing, report_driving=false)

Check and load a fixed forecast model and station estimator. Pass `nothing` for
the model folder to use the equations alone, or for `stations` to omit stations.
Missing files fail by default. Explicit `on_missing=:fallback` uses the equations
when model files are absent, and hourly Dst when station parameters are absent.
Invalid files fail in either mode. An optional `wind_gap` path requires the
corresponding fitted model even with fallback. Reload after a model update.

With `report_driving=true`, every issued forecast includes the source,
reason and seven solar wind inputs to the primary equation in
`forecast.driving`. Use the same choice to restart a range replay.
"""
function load_snapshot_model(folder=DEFAULT_STORM; stations=DEFAULT_STATIONS, on_missing=:error,
                             wind_gap=nothing, report_driving::Bool=false)
    on_missing in (:error, :fallback) || throw(ArgumentError("unknown missing-file policy"))
    fallback = on_missing == :fallback
    digest = nothing
    if isnothing(folder)
        isnothing(wind_gap) || throw(ArgumentError("a wind gap fit requires its original storm model"))
        model = S.equation_only_model()
    else
        folder isa AbstractString && !isempty(strip(folder)) || throw(ArgumentError("invalid model path"))
        files, absent = S.checked_model_files(folder, fallback ? :equation : :error)
        if isempty(absent)
            # Bind the identity to the bytes parsed, regardless of manifest order.
            lines = [bytes2hex(sha256(files[name])) * "  " * name * "\n" for name in sort!(collect(keys(files)))]
            digest = bytes2hex(sha256(join(lines)))
            model = S.parse_storm_model!(files;wind_gap)
            if !isnothing(model.wind_gap)
                digest = bytes2hex(sha256(digest * "\n" * model.wind_gap.checksum))
            end
        else
            isnothing(wind_gap) || throw(ArgumentError("a wind gap fit requires its original storm model"))
            model = S.missing_model_fallback(folder, absent)
        end
    end
    pars, checksum = nothing, nothing
    if !isnothing(stations)
        stations isa AbstractString && !isempty(strip(stations)) || throw(ArgumentError("invalid station path"))
        if fallback && !ispath(stations) && !islink(stations)
            @warn "Missing station parameters, using quick-look Dst only"
        else
            isfile(stations) || throw(ArgumentError("expected a station parameter file"))
            bytes = read(stations)
            checksum = bytes2hex(sha256(bytes))
            pars = D.load_parameters(IOBuffer(bytes))
        end
    end
    return SnapshotModel(model, pars, digest, checksum; report_driving)
end

include("pages.jl")
include("positions.jl")
include("cache.jl")
include("ground.jl")
include("forecast.jl")
include("receipts.jl")
include("receipt_replay.jl")
include("cache_integrity.jl")
include("range_replay.jl")
include("checkpoint.jl")

# The command and embedding applications use the same JSON path. Keep
# serialization here so the package can compile the success and withheld
# cases before the first packet, without opening any observation files.
function encode_packet(model::SnapshotModel, text::String)
    isvalid(text) || throw(ArgumentError("expected UTF-8 JSON"))
    request = JSON.parse(text; duplicate_keys=:error)
    request isa JSON.Object{String,Any} || throw(ArgumentError("expected a JSON object"))
    answer = forecast_snapshot(model,request)
    return JSON.json(answer), answer.status == "issued"
end

if Base.generating_output()
    precompile(D.load_parameters, (IOBuffer,))
    precompile(utc, (String,))
    precompile(utc, (DateTime,))
    precompile(S.tag_milliseconds, (String,))
    precompile(S.feed_value, (JSON.Object{String,Any},Symbol,String))
    precompile(S.SensorRecords, fieldtypes(S.SensorRecords))
    for pages in (Tuple{}, Vector{Any})
        precompile(earliest_time, (pages,DateTime,DateTime))
        precompile(quicklook, (pages,DateTime,DateTime))
        precompile(station_start, (SnapshotModel,pages,DateTime,DateTime,D.QuickLookStore))
        precompile(merged_wind, (pages,DateTime,DateTime,S.KnownUntil,Nothing))
    end
    for current in (Nothing,StationStart)
        precompile(ground_history, (SnapshotModel,D.QuickLookStore,DateTime,DateTime,S.KnownUntil,current,Tuple{}))
    end
    for flag in (true,false)
        precompile(S.read_product!, (S.FeedBatch,Vector{Any},Tuple{Int,Int},
                                     Val{flag},Vector{Tuple{Vector{UInt8},Int}}))
        precompile(S.read_feed_row!, (S.FeedBatch,JSON.Object{String,Any},Tuple{Int,Int},
                                      Val{flag},Vector{Tuple{Vector{UInt8},Int}}))
    end
    precompile(load_snapshot_model, ())
    for folder in (String,Nothing), stations in (String,Nothing)
        options = NamedTuple{(:stations,:on_missing),Tuple{stations,Symbol}}
        precompile(Core.kwcall, (options,typeof(load_snapshot_model),folder))
    end
    precompile(prepare_snapshot, (SnapshotModel,JSON.Object{String,Any}))
    precompile(forecast_snapshot, (SnapshotModel,Snapshot))
    precompile(forecast_snapshot, (SnapshotModel,JSON.Object{String,Any}))
    precompile(encode_packet, (SnapshotModel,String))
    # Replay saved responses through the same call signatures as the live
    # collector. Compile both cache layouts without doing any file I/O.
    precompile(receipt_rows, (Symbol,String))
    precompile(receipt_request, (String,DateTime))
    precompile(forecast_receipts, (SnapshotModel,String,DateTime))
    let fields=(S.SNAPSHOT_WIND_COLUMNS...,S.SNAPSHOT_WIND_SOURCES...,:p,:names)
        vectors = (ntuple(_->Vector{Float64},length(S.SNAPSHOT_WIND_COLUMNS))...,
                   ntuple(_->Vector{Int},length(S.SNAPSHOT_WIND_SOURCES))...,
                   Vector{Float64},Vector{String})
        prefix = NamedTuple{fields,Tuple{vectors...}}
        for layout in (Nothing,ReceiptCache{WindCache{prefix,RecordMap}},
                       ReceiptCache{WindCache{prefix,RecentRecords}})
            options = NamedTuple{(:cache,),Tuple{layout}}
            precompile(Core.kwcall, (options,typeof(forecast_receipts),SnapshotModel,String,DateTime))
        end
    end
end

end
