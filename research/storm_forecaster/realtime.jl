# The solar wind as it was received in real time, on the time axis of the measurement: five-minute means of ACE, DSCOVR and SOLAR1 with
# the checks, the density scale and the merging rules of the live service, each as it stands at the time of the value.
#
#   realtime.jl L1_FOLDER OUT [--through=YYYY-MM-DD] [--archive-orbit] [SPACECRAFT ...]
#
# L1_FOLDER holds one folder per spacecraft. Use ingest.jl to make the minute series and the hourly latitude of ACE.
#
# The field of ACE is turned back by the angle that follows its orbit, as in the live service; see `ace_turn` in the package.
#
# In two points the record follows the feed of today and not that of the time:
# 1. Until 23 August 2004 the provider gave the field of ACE with a wrong direction about the Sun-Earth line. Against the definitive field of the same
#    spacecraft it was turned by a constant 32.4 +- 0.5 degrees more than in the years after, with the same strength. It is turned back by this
#    angle too. The provider's notices (https://soho.nascom.nasa.gov/sdb/ace/daily/README) name a change of the processing at 00:00 UTC on 24 August 2004. Single weeks in 2012, 2015, 2017 and 2025 with a turn of up to 180 degrees stay as they were.
# 2. The daily files of ACE carry a status. The live feed of October to December 2026 passed on plasma records with the status 0, 1 and 6 and field records
#    with the status 0 and 2 as good and left out all others.
# Exclude the 24 hours of unreliable ACE time tags beginning at 13:00 UTC
# on 12 May 2006 before any sensor checks. See SF.omit_early_ace!.
include(joinpath(@__DIR__, "build_table_core.jl"))

const NAMES = (:bx, :by, :bz, :b, :v, :n, :t)
const FIRST_MINUTE = Dict("ACE" => DateTime(2001, 8, 1), "DSCOVR" => DateTime(2016, 7, 1), "SOLAR1" => DateTime(2016, 7, 1))
const TURN_BACK_DEG, TURNED_BEFORE = 32.4, DateTime(2004, 8, 24)

"Records of one spacecraft in the form of the live service. The first minute begins at UTC midnight."
struct Minutes; first::DateTime; series::Vector{Vector{Float32}}; field_good::BitVector; plasma_good::BitVector; plasma_sent::BitVector; latitude::Vector{Float32}; end      # latitude: hourly, for ACE only
function minute_column(dir,name,::Type{T},count,limit) where T
    path = joinpath(dir,name)
    isfile(path) && filesize(path)==count*sizeof(T) || error("missing or misaligned column $path")
    return open(path,"r") do io
        read!(io,Vector{T}(undef,limit))
    end
end

function read_orbit(dir,available_minutes,minutes;archive_orbit=false,bounded=false)
    file = "latitude.f32"
    source, receipt = "latitude_source.i64", "latitude_available.i64"
    count, limit = available_minutes÷60, minutes÷60
    if bounded
        # The requested prefix can end before either product. Require
        # whole UTC days and verify both sidecars against the entire orbit.
        path = joinpath(dir,file)
        isfile(path) || error("missing or misaligned column $path")
        count, extra = divrem(filesize(path),sizeof(Float32))
        iszero(extra) && count>0 && iszero(count%24) && count>=limit ||
            error("missing or misaligned column $path")
    end
    col(name,T) = minute_column(dir,name,T,count,limit)
    latitude = col(file,Float32)
    if archive_orbit
        any(name->InputStore.exists(joinpath(dir,name)),(source,receipt)) &&
            error("cannot treat a dated orbit as an archive orbit")
        all(x->isfinite(x) && abs(x)<=90,latitude) || error("invalid archive latitude")
    else
        origin, released = col(source,Int64), col(receipt,Int64)
        maximum_angle = Float32(rad2deg(atan(40,200)))
        for i in eachindex(latitude)
            if isnan(latitude[i])
                origin[i]==released[i]==0 || error("inconsistent missing ACE position")
            else
                abs(latitude[i])<=maximum_angle && 1<=origin[i]<=released[i]<=i &&
                    i-origin[i]<=24*200 || error("invalid or premature ACE position at hour $i")
            end
        end
    end
    return latitude
end

function read_minutes(folder,name;through=nothing,archive_orbit=false)
    dir = joinpath(folder,name)
    InputStore.ready(dir)
    first = FIRST_MINUTE[name]
    available = filesize(joinpath(dir,"bx.f32"))÷sizeof(Float32)
    available>0 && iszero(available%1440) || error("expected complete UTC days in $dir")
    limit = isnothing(through) ? available :
            clamp(1440Dates.value(through-Date(first)+Day(1)),0,available)
    col(key,T) = minute_column(dir,key,T,available,limit)
    series = [col("$k.f32",Float32) for k in NAMES]
    has_field = isfinite.(series[3])
    mark(key) = col("$key.u8",UInt8)
    if name=="ACE"
        field, plasma = mark("field_status"), mark("plasma_status")
        all(x->x<=9,field) && all(x->x<=9,plasma) || error("invalid ACE status")
        return Minutes(first,series,in.(field,Ref(SF.ACE_GOOD_STATUS.field)),
                       in.(plasma,Ref(SF.ACE_GOOD_STATUS.plasma)),has_field .| (plasma .< 0x09),
                       read_orbit(dir,available,limit;archive_orbit,bounded=!isnothing(through)))
    end
    function flag(key)
        data = mark(key)
        all(x->x<=1,data) || error("invalid $key flag in $dir")
        return data .== 0x01
    end
    return Minutes(first,series,flag("field_good"),flag("plasma_good"),
                   has_field .| flag("plasma_sent"),Float32[])
end

const BLOCK_DAYS, DAYS_BEFORE = 60, 5
"Checks one block of days and stores its five-minute means. All variables of a block live here, so that the threads share nothing but the arrays they write."
function checked_block!(out, m::Minutes, name, first_day::Int, offset::Int, bins::Int)
    count = length(m.plasma_sent); start = 1440 * (first_day - DAYS_BEFORE) - offset; (start + 1440 * (BLOCK_DAYS + DAYS_BEFORE) <= 0 || start >= count) && return nothing
    r = SF.SensorRecords(1440 * (BLOCK_DAYS + DAYS_BEFORE))
    for i in max(1, 1 - start):min(length(r.v), count - start)
        for (k, values) in zip(NAMES, m.series); getfield(r, k)[i] = values[start+i]; end
        r.field_good[i] = m.field_good[start+i]; r.plasma_good[i] = m.plasma_good[start+i] && isfinite(m.series[5][start+i]); r.plasma_sent[i] = m.plasma_sent[start+i]
    end
    name == "ACE" && SF.omit_early_ace!(r,m.first+Minute(start))
    means = SF.checked_means(r; restore_confirmed=false, temperature_scale=get(SF.TEMPERATURE_SCALE, name, 1.0), speed_scale=get(SF.SPEED_SCALE, name, 1.0))
    for k in NAMES, j in 1:min(288 * BLOCK_DAYS, bins - 288 * first_day); getfield(out, k)[288*first_day+j] = getfield(means, k)[288*DAYS_BEFORE+j]; end
    return nothing
end

"Angles [degrees] by which the received field of ACE is turned in the five-minute bins from `origin` on."
function ace_turns(m::Minutes, origin::DateTime, bins::Int)
    hour = Dates.value(m.first - origin) ÷ 3_600_000; last = Dates.value(TURNED_BEFORE - origin) ÷ 300_000
    return [SF.ace_turn(get(m.latitude, (j - 1) ÷ 12 - hour + 1, NaN)) + (j <= last ? TURN_BACK_DEG : 0.0) for j in 1:bins]
end

"Checked five-minute means of one spacecraft from `origin` on, in blocks of days with some days before them for the memory of the checks."
function checked_series(m::Minutes, name, origin::DateTime, bins::Int)
    out = (; (k => fill(NaN, bins) for k in NAMES)...); offset = Dates.value(m.first - origin) ÷ 60_000
    Threads.@threads for first_day in 0:BLOCK_DAYS:bins÷288-1; checked_block!(out, m, name, first_day, offset, bins); end
    name == "ACE" && SF.turn_back!(out.by, out.bz, ace_turns(m, origin, bins))
    medians = SF.flux_medians(out.v, out.n; usual=get(SF.USUAL_MEDIAN_FLUX, name, NaN))
    return merge(out, (; n=SF.calibrated_density.(out.v, out.n, medians))), medians
end

const WINDOW_DAYS = 27                # days that the live service looks at, with the present one
"Merges the spacecraft day by day, each day with the days before it, as the live service does. Nothing that came after a bin is used for it."
function merged(names, series, medians, bins::Int)
    out = (; (k => fill(NaN, bins) for k in NAMES)..., (k => zeros(UInt8, bins) for k in (:field_from, :plasma_from, :density_from))...)
    Threads.@threads for day in 0:bins÷288-1; merge_day!(out, names, series, medians, day); end
    return out
end
function merge_day!(out, names, series, medians, day::Int)
    window = max(288(day - WINDOW_DAYS + 1), 0)+1:288day+288; part = [map(x -> x[window], s) for s in series]
    here = length(window)-287:length(window); m = SF.merge_spacecraft(names, part; density_misfits=[SF.density_misfit(x[last(window)]) for x in medians], look_ahead=false)
    for k in keys(out); getfield(out, k)[288day+1:288day+288] .= view(getfield(m, k), here); end
    return nothing
end

function raw_interval(m::Minutes,first,days)
    n = 1440days
    offset = Dates.value(first-m.first)÷60_000
    from = max(1,1-offset)
    last = min(n,length(m.plasma_sent)-offset)
    from>last && return SF.SensorRecords(0)
    data = SF.SensorRecords(n)
    span = from:last
    window = (from+offset):(last+offset)
    for (key,column) in zip(NAMES,m.series)
        @views getfield(data,key)[span] .= column[window]
    end
    @views data.field_good[span] .= m.field_good[window]
    @views data.plasma_good[span] .= m.plasma_good[window] .& isfinite.(data.v[span])
    @views data.plasma_sent[span] .= m.plasma_sent[window]
    return data
end

# Carry pending checks and calibration across UTC-day chunks, just as
# for live snapshots. A cold restart every block can reset a sensor
# that sent few usable readings in the preceding five days.
function received_wind(measurements,names,origin,bins,days;block=BLOCK_DAYS)
    0 < block <= SF.SNAPSHOT_MAX_DAYS || error("invalid number of days per wind chunk")
    length(names)==length(measurements)>0 && issorted(names) && allunique(names) ||
        error("expected distinct spacecraft in name order")
    0 < 288days <= bins || error("wind cutoff outside archive")
    fields = (NAMES...,:p)
    sources = (:field_from,:plasma_from,:density_from)
    data = NamedTuple{fields}(ntuple(_->fill(NaN,bins),length(fields)))
    used = NamedTuple{sources}(ntuple(_->zeros(UInt8,bins),length(sources)))
    state = nothing
    ace = findfirst(==("ACE"),names)
    for day in 0:block:days-1
        first = origin+Day(day)
        span = min(block,days-day)
        until = first+Day(span)
        records = Dict(name=>raw_interval(m,first,span) for (name,m) in zip(names,measurements))
        # Every hour in this column is already filtered at its own
        # publication boundary. A missing position selects the mean turn.
        latitude = if !isnothing(ace)
            m = measurements[ace]
            start = Dates.value(first-m.first)÷3_600_000
            [get(m.latitude,start+i,NaN32) for i in 1:24span]
        end
        known = SF.KnownUntil(288span,288span,0,SF.NO_HOUR)
        chunk = SF.snapshot_wind(records,first,until;known,state,ace_latitude=latitude)
        chunk.names==names || error("unexpected spacecraft order")
        for (key,column) in pairs(merge(data,used))
            copyto!(column,288day+1,getfield(chunk,key),1,288span)
        end
        if day+span<days
            state = SF.snapshot_state(records,first,until;state,ace_latitude=latitude)
        end
    end
    return merge(data,used)
end

function write_wind(target,names,m)
    columns = (m.bx,m.by,m.bz,m.b,m.v,m.n,m.t,m.p)
    sources = hcat(m.field_from,m.plasma_from,m.density_from)
    size(sources,1)==length(m.bz) && all(x->length(x)==length(m.bz),columns) ||
        error("misaligned wind output")
    any(isfinite,m.bz) || any(isfinite,m.v) || error("no usable wind records")
    InputStore.exists(joinpath(target,"history.bin")) && error("$target is the store of the archive")
    InputStore.publish(target, ("$k.f64"=>x for (k,x) in enumerate(columns))...,
                       "sources.u8"=>sources,"sources.txt"=>join(names,'\n'))
end

function realtime(args)
    length(args)>=2 || error("expected MINUTES OUT [--through=YYYY-MM-DD] [--archive-orbit] [SPACECRAFT ...]")
    folder,target = args[1:2]
    archive_orbit = false
    through = nothing
    names = String[]
    for word in args[3:end]
        if word=="--archive-orbit" && !archive_orbit
            archive_orbit = true
        elseif startswith(word,"--through=") && isnothing(through)
            stamp = split(word,'=';limit=2)[2]
            occursin(r"^\d{4}-\d{2}-\d{2}$",stamp) || error("expected a UTC date")
            through = Date(stamp)
        elseif haskey(FIRST_MINUTE,word) && !(word in names)
            push!(names,word)
        else
            error("unknown or repeated wind argument $word")
        end
    end
    isempty(names) && append!(names,filter(n->isdir(joinpath(folder,n)),collect(keys(FIRST_MINUTE))))
    isempty(names) && error("no recognized spacecraft in $folder")
    sort!(names)
    archive_orbit && !("ACE" in names) && error("--archive-orbit needs ACE")
    h = stored_history()
    bins = SF.bin_count(h)
    days = isnothing(through) ? bins÷288 : Dates.value(through-Date(h.origin))+1
    0 < 288days <= bins || error("wind cutoff outside archive")
    records = [read_minutes(folder,n;through,archive_orbit) for n in names]
    m = received_wind(records,names,h.origin,bins,days)
    write_wind(target,names,m)
    @printf("%s through %s UTC, %.2f%% field, %.2f%% speed\n",join(names,", "),
            Date(h.origin)+Day(days-1),100count(isfinite,m.bz)/(288days),100count(isfinite,m.v)/(288days))
end

abspath(PROGRAM_FILE) == @__FILE__() && realtime(ARGS)
