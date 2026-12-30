struct Snapshot
    history::S.StormHistory
    minute::Int
    known::S.KnownUntil
    station::Union{Nothing,StationStart}
    level_station::Union{Nothing,StationStart}
    index_station::Union{Nothing,StationStart}
    parameters_sha256::Union{Nothing,String}
    status::String
    field_source::Union{Nothing,String}
    plasma_source::Union{Nothing,String}
    density_source::Union{Nothing,String}
    ace_rotation::Union{Nothing,Rotation}
    accepted::Int
    skipped::Int
end

function source_of(names, ids, k)
    k == S.NO_DATA && return nothing
    i = ids[k]
    i == S.SEVERAL_SPACECRAFT && return "multiple"
    return iszero(i) ? nothing : names[i]
end

"""
    prepare_snapshot(config, request; previous=(), wind_cache=nothing)

Turn a packet of UTC pages into the history actually visible at its issue
time. Use five-minute issue boundaries. `previous` may contain station
estimates from earlier snapshots, omitting any `nothing`. Keep estimates
in UTC and recompute them after changing the station parameters. When
using a `wind_cache`, include only the pages after its receipt boundary.

Wind pages contain `received`, `mag` and/or `plasma`. Optional
`ace_positions` contain `received`, `hour` and `latitude_deg`. Dst pages contain
`received`, `hours` and `values`. Ground pages contain `received`, `station`,
`first` and one minute per entry in `values`. See the storm forecaster
manual for units, receipt rules and the exact JSON schema.
"""
function prepare_snapshot(config::SnapshotModel, request; previous=(), wind_cache=nothing)
    item(request,:schema) == SCHEMA || throw(ArgumentError("unknown storm snapshot schema"))
    issue = utc(item(request,:issued))
    minute(issue) % S.STEP_MINUTES == 0 && floor(issue,Minute) == issue ||
        throw(ArgumentError("issue must lie on a five-minute boundary"))
    origin = floor(issue,Day) - Day(HISTORY_DAYS)
    1 <= year(origin) && year(issue + Hour(S.FORECAST_HOURS)) <= 9999 ||
        throw(ArgumentError("forecast window outside the timestamp range"))
    n = minutes(issue,origin)
    known = S.known_at(n)
    store = quicklook(column(request,:dst; optional=true),origin,issue)
    now, status = station_start(config,column(request,:stations; optional=true),origin,issue,store)
    index, dst, estimated, ordered = ground_history(config,store,origin,issue,known,now,previous)
    pages = column(request,:wind; optional=true)
    rows = column(request,:ace_positions; optional=true)
    after = isnothing(wind_cache) ? nothing : wind_cache.through
    positions = read_positions(rows,origin,issue; after)
    if !isnothing(wind_cache)
        positions = vcat(wind_cache.positions,positions)
    end
    track = position_track(positions,origin,known.field)
    w, counts = merged_wind(pages,origin,issue,known,wind_cache,latitudes(track))
    history = S.StormHistory(origin,w.bx,w.by,w.bz,w.b,w.v,w.n,w.t,w.p,index,0,dst)
    k = S.newest_known(history,known,n)
    # Preserve the older values for baseline estimation. Once the hourly
    # level expires it cannot contribute a current measurement error.
    level = k.hour == S.NO_HOUR ? nothing : estimated
    active = station_for_bin(ordered,origin,k.index)
    sd = isnothing(level) ? 0. : level.sd
    limits = S.KnownUntil(known.field,known.plasma,known.index,known.hour,sd)
    field = source_of(w.names,w.field_from,k.field)
    orbit = field in ("ACE","multiple") && "ACE" in w.names ? rotation(track,origin,k.field) : nothing
    return Snapshot(history,n,limits,now,level,active,config.parameters_sha256,status,
        field,source_of(w.names,w.plasma_from,k.plasma),
        source_of(w.names,w.density_from,k.plasma),orbit,counts.accepted,counts.skipped)
end

# Fix the field types even when a sensor goes offline. This avoids
# compiling a new JSON writer for each pattern of missing observations.
const Ages = @NamedTuple{field::Union{Nothing,Int}, plasma::Union{Nothing,Int},
                         index::Union{Nothing,Int}, dst::Union{Nothing,Int}}
const Sources = @NamedTuple{field::Union{Nothing,String}, plasma::Union{Nothing,String},
                            density::Union{Nothing,String}}
const Receipts = @NamedTuple{index::Union{Nothing,String}, dst::Union{Nothing,String}}
const Digests = @NamedTuple{model_sha256::Union{Nothing,String}, station_sha256::Union{Nothing,String}}

function provenance(s::Snapshot)
    k = S.newest_known(s.history,s.known,s.minute)
    age = S.elapsed_minutes(s.minute,k)
    available(j,a) = j == S.NO_DATA ? nothing : a
    ages = Ages((available(k.field,age[1]), available(k.plasma,age[2]),
                 available(k.index,age[3]), k.hour == S.NO_HOUR ? nothing : age[4]))
    sources = Sources((s.field_source,s.plasma_source,s.density_source))
    names(x) = isnothing(x) ? String[] : x.stations
    received(x) = isnothing(x) ? nothing : stamp(x.received)
    stations = union(names(s.index_station),names(s.level_station))
    station_receipts = Receipts((received(s.index_station),received(s.level_station)))
    return (; ages_minutes=ages, sources, stations, station_status=s.status, station_receipts,
            level_error_nt=k.level_error, ace_rotation=s.ace_rotation, wind_used=s.accepted, wind_skipped=s.skipped)
end

function results(f)
    # JSON has no representation for NaN. An invalid calculation must
    # fail here, before a consumer can mistake its nulls for quiet weather.
    n = S.FORECAST_HOURS
    length(f.hourly) == n && length(f.low) == length(f.median) == length(f.high) == n+1 &&
        size(f.odds) == (length(S.STORM_LEVELS_NT),n+1) &&
        all(isfinite,(f.level,f.lowest)) && all(isfinite,f.hourly) &&
        f.lowest <= minimum(f.hourly) &&
        all(isfinite,f.low) && all(isfinite,f.median) && all(isfinite,f.high) &&
        all(f.low .<= f.median .<= f.high) && all(x->0 <= x <= 1,f.odds) &&
        all(diff(f.odds; dims=1) .<= 0) &&
        all(a -> a[end] <= minimum(a), (f.low,f.median,f.high)) &&
        all(row -> row[end] >= maximum(row), eachrow(f.odds)) || error("invalid storm prediction")
    at(k,point) = (mean_nt=point, q05_nt=f.low[k], q50_nt=f.median[k],
                   q95_nt=f.high[k], probabilities=f.odds[:,k])
    hourly = [merge((start=stamp(f.time + Hour(k-1)), stop=stamp(f.time + Hour(k))),
                    at(k,f.hourly[k])) for k in eachindex(f.hourly)]
    return (start_level_nt=f.level, levels_nt=collect(S.STORM_LEVELS_NT),
            hourly=hourly, lowest=at(length(f.low),f.lowest))
end

"""
    forecast_snapshot(config, request; previous=(), wind_cache=nothing)
    forecast_snapshot(config, snapshot::Snapshot)

Evaluate a seven-hour development forecast without network access or
automatic notifications. A withheld result has no predictions. Probabilities
refer to Dst at or below each listed level. For the minimum, the reported
chance is at least the largest individual hourly probability.
"""
function forecast_snapshot(config::SnapshotModel, s::Snapshot)
    config.parameters_sha256 == s.parameters_sha256 || throw(ArgumentError("station parameters changed"))
    model = config.model
    issued = s.history.origin + Minute(s.minute)
    f = S.forecast_if_current(model,s.history,s.minute; known=s.known)
    method = isempty(model.corrections) ? "equation" : "fitted"
    digests = Digests((config.model_sha256,config.parameters_sha256))
    header = merge((schema="SolarSINDy.forecast.v1", issued=stamp(issued), development=true,
                    method=method, identity=model.identity), digests, (input=provenance(s),))
    if isnothing(f)
        return merge(header,(status="withheld",reason="no current field or ground level",forecast=nothing))
    end
    f.time == issued || error("forecast issue does not match the snapshot")
    return merge(header,(status="issued",reason=nothing,forecast=results(f)))
end
forecast_snapshot(config::SnapshotModel, request; previous=(), wind_cache=nothing) =
    forecast_snapshot(config, prepare_snapshot(config,request; previous,wind_cache))
