# The file inventory describes receipts on disk. Check the mutable data
# derived from them separately, before reusing a cache. These digests are
# local to one process. They never enter the receipt or checkpoint format.
# A fixed field order and explicit lengths distinguish column boundaries.
function cache_part!(ctx,x::Union{Int,Int64})
    # Reuse the same eight bytes even for inventories of many thousands
    # of pages. SHA consumes each input before the next call.
    ctx.scalar[1] = x
    SHA.update!(ctx.state,reinterpret(UInt8,ctx.scalar))
end
cache_part!(ctx,x::Float64) = cache_part!(ctx,reinterpret(Int64,x))
cache_part!(ctx,x::DateTime) = cache_part!(ctx,Dates.value(x))

function cache_part!(ctx,s::String)
    cache_part!(ctx,ncodeunits(s))
    SHA.update!(ctx.state,codeunits(s))
end

function cache_part!(ctx,x::Array{T}) where {T<:Union{Int,Int32,Int64,Float32,Float64,Bool}}
    cache_part!(ctx,size(x))
    SHA.update!(ctx.state,reinterpret(UInt8,vec(x)))
end

function cache_part!(ctx,x::Array)
    cache_part!(ctx,size(x))
    for value in x
        cache_part!(ctx,value)
    end
end

function cache_part!(ctx,x::Union{NamedTuple,Tuple,S.SensorRecords,S.SnapshotSensor,
                                 S.SensorChecks,Position,DailyCounts,S.TreeEnsemble,
                                 S.WindSpread,S.StormHistory,S.WindGapModel})
    for k in 1:fieldcount(typeof(x))
        cache_part!(ctx,getfield(x,k))
    end
end

function cache_part!(ctx,d::Dict)
    cache_part!(ctx,length(d))
    for k in sort!(collect(keys(d)))
        cache_part!(ctx,k)
        cache_part!(ctx,d[k])
    end
end

function cache_part!(ctx,a::RecentRecords)
    # Iterating the concatenated records would copy weeks of sensor data.
    cache_part!(ctx,a.prefix)
    cache_part!(ctx,a.tail)
end

function cache_part!(ctx,p::ReceiptPage)
    cache_part!(ctx,p.path)
    cache_part!(ctx,String(p.product))
    cache_part!(ctx,p.received)
    cache_part!(ctx,p.digest)
end

function cache_part!(ctx,p::RecentWind)
    cache_part!(ctx,p.file)
    cache_part!(ctx,p.bytes)
    cache_json!(ctx,p.rows,0)
end

# Re-encoding JSON loses type information. For example, :ACE would
# serialize exactly like "ACE" but is not a valid feed source. Visit
# only types produced by the receipt parser, including nonfinite numbers.
# Bound recursion in case a caller has introduced a cycle in the rows.
function cache_json!(ctx,x,depth)
    depth<=512 || changed_receipt_cache()
    if x isa AbstractDict{String}
        cache_part!(ctx,1)
        cache_part!(ctx,length(x))
        for (k,v) in x
            cache_part!(ctx,k)
            cache_json!(ctx,v,depth+1)
        end
    elseif x isa Vector
        cache_part!(ctx,2)
        cache_part!(ctx,length(x))
        for v in x
            cache_json!(ctx,v,depth+1)
        end
    elseif x isa String
        cache_part!(ctx,3)
        cache_part!(ctx,x)
    elseif x isa Int64
        cache_part!(ctx,4)
        cache_part!(ctx,x)
    elseif x isa Float64
        cache_part!(ctx,5)
        cache_part!(ctx,x)
    elseif x isa Union{BigInt,BigFloat}
        cache_part!(ctx,x isa BigInt ? 6 : 7)
        cache_part!(ctx,string(x))
    elseif x isa Bool
        cache_part!(ctx,x ? 8 : 9)
    elseif isnothing(x)
        cache_part!(ctx,10)
    else
        changed_receipt_cache()
    end
    return nothing
end

function cache_digest(parts...)
    ctx = (state=SHA.SHA256_CTX(),scalar=zeros(Int64,1))
    for part in parts
        cache_part!(ctx,part)
    end
    return bytes2hex(SHA.digest!(ctx.state))
end

wind_digest(records,positions,prefix,state) = cache_digest(records,positions,prefix,state.sensors)
receipt_digest(dst,daily,files,pending) = cache_digest(dst.values,dst.received,daily,files,pending)

function verify_wind_cache(w::WindCache)
    wind_digest(w.records,w.positions,w.prefix,w.state)==w.content_sha256 ||
        throw(ArgumentError("wind cache changed in memory, rebuild from receipts"))
    return nothing
end

changed_receipt_cache() = throw(ArgumentError("receipt cache changed in memory, rebuild from receipts"))

function verify_receipt_cache(c::ReceiptCache)
    receipt_digest(c.dst,c.daily,c.files,c.pending)==c.content_sha256 ||
        changed_receipt_cache()
    verify_wind_cache(c.wind)
end

# Only the data can change in a wind series. Its revision counter is
# internal bookkeeping and can advance when a value is restored.
cache_part!(ctx,x::S.WindSeries) = cache_part!(ctx,x.data)
cache_part!(ctx,::Nothing) = cache_part!(ctx,0)

# A model's file checksums identify the original fit. Guard the arrays
# actually used for tree traversal and the station solution separately.
# Coefficients of the equations and the scalar fields are immutable.
function model_digest(m)
    cache_digest(m.wind,m.pressure,m.spread,m.corrections,m.quantiles,
                 m.probabilities,m.widening,m.wind_gap)
end

station_digest(::Nothing) = nothing
station_digest(p) = cache_digest(p.stations,p.core,p.glat,p.lon,p.scalar,p.array)

function verify_stations(config)
    station_digest(config.parameters)==config.station_content ||
        throw(ArgumentError("station parameters changed in memory, reload the snapshot model"))
end

function verify_model(config)
    verify_stations(config)
    model_digest(config.model)==config.model_content ||
        throw(ArgumentError("storm model changed in memory, reload the snapshot model"))
end

function verify_start(x)
    isnothing(x) && return
    cache_digest(x.bins,x.stations)==x.content_sha256 ||
        throw(ArgumentError("station estimate changed in memory, rebuild the station history"))
end

function verify_snapshot(s)
    cache_digest(s.history)==s.content_sha256 ||
        throw(ArgumentError("storm snapshot changed in memory, prepare a new snapshot"))
    verify_start(s.station)
    verify_start(s.level_station)
    verify_start(s.index_station)
end
