# Read-only diagnostics for the development portions of the input stores.
# Use the ingestion project. The historical orbit check uses both sides of
# each gap and is unsuitable for reconstructing what was known at issue.
module InputQuality
using Dates, Statistics, NPZ
include(joinpath(@__DIR__,"..","ingest.jl"))
const I = StormIngest
const END = Date(2020)
const EPOCH = Date(1995)

function span(start,stop)
    EPOCH<=start<stop<=END || error("invalid development interval")
    return Dates.value(stop-start)
end

function marks(folder,names,n,limit)
    files = [joinpath(folder,name*".u8") for name in names]
    lengths = filesize.(files)
    allequal(lengths) && first(lengths)>=n || error("incomplete or misaligned minute flags")
    flags = map(files) do file
        data = open(io->read(io,n),file)
        length(data)==n && all(<=(limit),data) || error("invalid minute status in $file")
        data
    end
    return flags
end

function ace(folder;stop=END)
    days = span(I.ACE_START,stop)
    flags = marks(folder,("field_status","plasma_status"),1440days,9)
    function counts(x)
        return (;share=count(<(9),x)/length(x),status=[k=>count(==(k),x) for k in 0:9])
    end
    return (;days,field=counts(flags[1]),plasma=counts(flags[2]))
end

function spacecraft(folder;stop=END)
    names = (:field_good,:field_late,:plasma_sent,:plasma_good,:plasma_late)
    first = I.L1_START
    flags = marks(folder,String.(names),1440span(first,stop),1)
    out = NamedTuple[]
    for y in year(first):year(stop-Day(1))
        a = 1440Dates.value(max(Date(y),first)-first)+1
        b = 1440Dates.value(min(Date(y+1),stop)-first)
        shares = NamedTuple{names}(Tuple(mean(@view f[a:b]) for f in flags))
        maximum(values(shares))>0 && push!(out,(;year=y,minutes=b-a+1,shares...))
    end
    return out
end

function stations(folder;stop=END)
    names = split(read(joinpath(folder,"minutes.txt"),String))
    Tuple(names)==I.STATIONS || error("wrong station order")
    file = joinpath(folder,"minutes.f32")
    n,left = divrem(filesize(file),8sizeof(Float32))
    left==0 && n>=1440span(Date(2012),stop) && n%1440==0 || error("invalid station store")
    out = NamedTuple[]
    open(file) do io
        for (j,name) in pairs((I.STATIONS...,"DST4")), y in 2012:year(stop-Day(1))
            a = I.firstminute(y)-1
            b = 1440Dates.value(min(Date(y+1),stop)-Date(2012))
            seek(io,((j-1)*n+a)*sizeof(Float32))
            x = read!(io,Vector{Float32}(undef,b-a))
            push!(out,(;station=name,year=y,minutes=b-a,share=count(isfinite,x)/length(x)))
        end
    end
    return out
end

# Compare the two rounded versions before choosing which one a user saw
# on each day of the month. Either already projected series loses information.
function shown(kyoto,folder;stop=END)
    n = 24span(EPOCH,stop)
    offset = I.hourly_levels(joinpath(folder,"ql_offset.csv"))
    jumps = I.hourly_levels(joinpath(folder,"ql_jump.csv"))
    difference = fill(NaN,n)
    for line in eachline(kyoto)
        startswith(line,"20") || continue
        stamp,value = split(line,',')
        date = Date(stamp[1:10])
        date<stop || continue
        target = parse(Float64,value)
        abs(target)<2000 || continue
        m = firstdayofmonth(date)
        haskey(offset,m) || continue
        k = parse(Int,stamp[12:13])+1
        1<=k<=24 || error("invalid UTC hour")
        prev = m-Month(1)
        late = offset[m][k]
        early = haskey(offset,prev) && haskey(jumps,m) ? offset[prev][k]+jumps[m][k] : late
        difference[24Dates.value(date-EPOCH)+k] = round(target+early)-round(target+late)
    end
    valid = filter(isfinite,difference)
    isempty(valid) && error("no aligned Dst data")
    return (;hours=length(valid),rms_nt=sqrt(mean(abs2,valid)))
end

function wave_gaps(raw,start)
    known = findall(isfinite,raw)
    rows = NamedTuple[]
    for (a,b) in zip(known,Iterators.drop(known,1))
        b-a>48 || continue
        near = filter(i->a-4800<=i<=b+4800,known)[1:6:end]
        fit = map(165:195) do period
            design = I.waves(near.-a,period)
            estimate = design*(design\raw[near])
            (sqrt(mean(abs2,estimate.-raw[near])),period)
        end
        rms_deg,period_days = minimum(fit)
        push!(rows,(;start=DateTime(start)+Hour(a),hours=b-a-1,period_days,rms_deg))
    end
    return rows
end

function errors(raw,filled,start,check)
    p = npzread(check)
    p isa AbstractMatrix{<:Real} && size(p,2)==3 || error("expected an hourly XYZ matrix")
    first = 24Dates.value(start-EPOCH)
    n = min(size(p,1)-first,length(raw))
    n>0 || error("no overlap with reference positions")
    z = [rad2deg(atan(p[i,3],hypot(p[i,1],p[i,2]))) for i in first+1:first+n]
    function describe(direct)
        rows = findall(i->isfinite(z[i]) && isfinite(raw[i])==direct,1:n)
        isempty(rows) && return (;hours=0)
        delta = filled[rows]-z[rows]
        worst = argmax(abs.(delta))
        return (;hours=length(rows),bias_deg=mean(delta),rms_deg=sqrt(mean(abs2,delta)),
                 max_deg=abs(delta[worst]),utc=DateTime(start)+Hour(rows[worst]-1))
    end
    return (;recorded=describe(true),imputed=describe(false))
end

function latitude(folder,check=nothing;start=I.ACE_START,stop=END)
    span(start,stop)
    # Validate monthly release stamps and skip later files. Here we reproduce
    # the historical two-sided calculation on this truncated input.
    h = I.position_history(folder,start,stop;asof=true)
    full = I.interpolate_orbit(h.v)
    n = count(isfinite,h.v)
    comparison = isnothing(check) ? nothing : errors(h.v,full,start,check)
    return (;hours=length(full),available=n,share=n/length(full),
             gaps=wave_gaps(h.v,start),comparison)
end

function main(args;io=stdout)
    get(ENV,"STORM_ALLOW_POST2019","0")=="1" && error("keep the later period sealed")
    get(ENV,"HOLD_SCORES","0")=="1" && error("HOLD_SCORES=1")
    if length(args)==2 && args[1] in ("ace","spacecraft","stations")
        f = args[1]=="ace" ? ace : args[1]=="spacecraft" ? spacecraft : stations
        result = f(args[2])
    elseif length(args)==3 && args[1]=="shown"
        result = shown(args[2],args[3])
    elseif length(args) in (2,3) && args[1]=="latitude"
        result = latitude(args[2:end]...)
    else
        error("use ace|spacecraft|stations FOLDER, shown KYOTO_FILE LEVELS or latitude LOCATIONS [CHECK.npy]")
    end
    for row in (result isa AbstractVector ? result : (result,))
        println(io,row)
    end
end
end
abspath(PROGRAM_FILE)==@__FILE__() && InputQuality.main(ARGS)
