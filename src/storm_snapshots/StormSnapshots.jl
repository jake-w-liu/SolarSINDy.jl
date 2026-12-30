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
end

"""
    load_snapshot_model(folder=DEFAULT_STORM; stations=DEFAULT_STATIONS, on_missing=:error)

Check and load a fixed forecast model and station estimator. Pass `nothing` for
the model folder to use the equations alone, or for `stations` to omit stations.
Missing files fail by default. Explicit `on_missing=:fallback` uses the equations
when model files are absent, and hourly Dst when station parameters are absent.
Invalid files fail in either mode. Reload after a model update.
"""
function load_snapshot_model(folder=DEFAULT_STORM; stations=DEFAULT_STATIONS, on_missing=:error)
    on_missing in (:error, :fallback) || throw(ArgumentError("unknown missing-file policy"))
    fallback = on_missing == :fallback
    digest = nothing
    if isnothing(folder)
        model = S.equation_only_model()
    else
        folder isa AbstractString && !isempty(strip(folder)) || throw(ArgumentError("invalid model path"))
        files, absent = S.checked_model_files(folder, fallback ? :equation : :error)
        if isempty(absent)
            # Bind the identity to the bytes parsed, regardless of manifest order.
            lines = [bytes2hex(sha256(files[name])) * "  " * name * "\n" for name in sort!(collect(keys(files)))]
            digest = bytes2hex(sha256(join(lines)))
            model = S.parse_storm_model!(files)
        else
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
    return SnapshotModel(model, pars, digest, checksum)
end

include("pages.jl")
include("positions.jl")
include("cache.jl")
include("ground.jl")
include("forecast.jl")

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
    for pages in (Tuple{}, Vector{Any})
        precompile(quicklook, (pages,DateTime,DateTime))
        precompile(station_start, (SnapshotModel,pages,DateTime,DateTime,D.QuickLookStore))
        precompile(merged_wind, (pages,DateTime,DateTime,S.KnownUntil,Nothing))
    end
    for current in (Nothing,StationStart)
        precompile(ground_history, (SnapshotModel,D.QuickLookStore,DateTime,DateTime,S.KnownUntil,current,Tuple{}))
    end
    for flag in (true,false)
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
end

end
