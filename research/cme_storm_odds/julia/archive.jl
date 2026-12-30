# Series start at the first stamp. The upper endpoint of every slice is excluded.
struct Series
    first::Float64
    rate::Int
    v::Vector{Float64}
end
index(s::Series,t) = clamp(ceil(Int,(t-s.first)*s.rate - 1e-9),0,length(s.v))
between(s::Series,a,b) = @view s.v[index(s,a)+1:index(s,b)]
function recent(s::Series,t,n)
    stop = max(0,floor(Int,t-1.1-s.first)+1)
    @view s.v[max(0,stop-n)+1:min(stop,length(s.v))]
end
function lastmean(x)
    total = 0.
    n = 0
    for v in Iterators.reverse(x)
        isfinite(v) || continue
        total += v
        n += 1
        n == 3 && break
    end
    n == 0 ? NaN : total/n
end
const NO_FILE = "# the source has no file for this time"
const COLUMNS = (epam=(10, (15,), (:ions,)), swepam=(7, (9,), (:speed,)), mag=(7, (9,10,11), (:by,:bz,:bt)))
ace(path,kind,d,daily;historical=false) = open(io->ace_rows(io,path,kind,d,daily;historical),path)
function ace_rows(io,path,kind,d,daily;historical=false)
    status, cols, names = COLUMNS[kind]
    daily && kind == :mag && (cols = (8,9,10))
    rate = daily ? (kind == :epam ? 12 : 60) : 1
    n = 24 * (daily ? rate : daysinmonth(d))
    lo,hi = kind==:mag ? C.PHYSICAL.bz : kind==:swepam ? C.PHYSICAL.wind_speed : C.PHYSICAL.ion_flux
    values = fill(NaN,n,length(cols))
    seen = falses(n)
    made = DateTime(d+Day(1))
    i = 0
    for (line_number,line) in enumerate(eachline(io))
        if line_number == 1 && strip(line) == NO_FILE
            return NamedTuple{names}(ntuple(_->fill(NaN,n÷rate),length(cols)))
        end
        # Do not read one instrument's columns as another's. The downloaded
        # file has a temporary path, so compare against the requested source.
        if startswith(line,":Product:") || startswith(line,":Data_list:")
            label = strip(split(line,':';limit=3)[end])
            m = match(r"^(?:\d{6}|\d{8})_ace_\w+_\d+[hm]\.txt$"i,label)
            if !isnothing(m)
                expected = basename(acepath("",kind,d,daily))
                lowercase(label)==expected || error("unexpected ACE product $label, expected $expected")
            end
        end
        if daily && startswith(line,":Created:")
            m = match(r"^:Created: +(\d{4} \w{3} \d\d \d{4}) UT",line)
            !isnothing(m) && (made = DateTime(m[1],dateformat"yyyy u dd HHMM"))
        end
        startswith(line,"20") || continue
        a = split(line)
        length(a) >= maximum(cols) || error("short ACE record in $path")
        y,m,day0,time = parse.(Int,a[1:4])
        hh,mm = divrem(time,100)
        0 <= hh < 24 && 0 <= mm < 60 || error("invalid clock in $path")
        if daily
            Date(y,m,day0)==d && rate*time_minutes(hh,mm)==60i && i<n || error("unexpected ACE minute in $path")
            i += 1
        else
            (y,m) == (year(d),month(d)) || continue
            i = 24(day0-1)+hh+1
            1 <= i <= n && mm==0 && !seen[i] || error("invalid or repeated ACE hour in $path")
        end
        seen[i] = true
        for (j,col) in pairs(cols)
            v = parse(Float64,a[col])
            isfinite(v) || error("nonfinite ACE value in $path")
            if daily && !historical
                lo<=v<=hi && (!C.is_fill(v) || (kind==:swepam && v==999)) || continue
            end
            a[status]=="0" && v >= (kind==:epam ? 0 : -899.9) && (values[i,j]=v)
        end
    end
    if !daily
        all(seen) || error("incomplete ACE month $path")
        return NamedTuple{names}(Tuple(eachcol(values) .|> collect))
    end
    whole = clamp(fld(Dates.value(made-DateTime(d)),3600000),0,24)
    i >= rate*whole && i>0 || error("truncated ACE day $path")
    averages() = [[validmean(@view(values[h*rate+1:(h+1)*rate,j]); minimum=rate÷3) for h in 0:23] for j in eachindex(cols)]
    avg = averages()
    if kind == :mag
        # Keep the individual components for southward field and diagnostics.
        # The vector magnitude requires 20 complete, simultaneous minutes.
        bx,by,bz = avg
        if !historical
            for v in eachrow(values)
                hypot(v...)<=C.PHYSICAL.field[2] || fill!(v,NaN)
            end
            bx,vy,vz = averages()
        else
            vy,vz = by,bz
        end
        return (;by,bz,bt=sqrt.(bx.^2 .+ vy.^2 .+ vz.^2))
    end
    NamedTuple{names}(Tuple(avg))
end
time_minutes(h,m) = 60h+m

symh(path,d) = open(io->symh_rows(io,path,d),path)
function symh_rows(io,path,d)
    values = Vector{Float64}(undef,1440daysinmonth(d))
    n = 0
    prefix = ""
    for line in eachline(io)
        i = n%60
        i==0 && (prefix=Dates.format(DateTime(d)+Hour(n÷60),dateformat"yyyy-mm-ddTHH:"))
        n < length(values) && ncodeunits(line)>25 && startswith(line,prefix) &&
            codeunit(line,15)==48+i÷10 && codeunit(line,16)==48+i%10 &&
            SubString(line,17,25)==":00.000Z," || error("bad SYM-H minute $(n+1) in $path")
        v = parse(Float64,SubString(line,26))
        isfinite(v) && (abs(v)>9000 || -2500<=v<=500) || error("invalid SYM-H in $path")
        values[n+=1] = abs(v)>9000 ? NaN : v
    end
    n==length(values) || error("incomplete SYM-H month $path")
    return values
end

omni(path,y,five) = open(io->omni_rows(io,path,y,five),path)
function omni_rows(io,path,y,five)
    rate = five ? 12 : 1
    cols,missing,names = five ? ((14,18,19,22),(9999,9999,9999,99999),(:bt,:by,:bz,:speed)) :
                               ((9,41),(999,99999),(:field,:dst))
    n = 24rate*daysinyear(Date(y))
    a = Matrix{Float64}(undef,n,length(cols))
    i = 0
    for line in eachline(io)
        cells = split(line; limit=last(cols)+1)
        i < n && length(cells)>=last(cols) && parse(Int,cells[1])==y &&
            parse(Int,cells[2])==i÷(24rate)+1 && parse(Int,cells[3])==i÷rate%24 &&
            (!five || parse(Int,cells[4])==5*(i%12)) || error("bad OMNI stamp $(i+1) in $path")
        i += 1
        for (j,k) in pairs(cols)
            v = parse(Float64,cells[k])
            isfinite(v) || error("invalid OMNI value in $path")
            a[i,j] = abs(v)>=.999missing[j] ? NaN : Float32(v)
        end
    end
    i==n || error("incomplete OMNI year $path")
    NamedTuple{names}(Tuple(collect(v) for v in eachcol(a)))
end

function series(parts,first,rate)
    NamedTuple{keys(parts[1])}(Tuple(Series(hours(first),rate,reduce(vcat,[x[k] for x in parts])) for k in keys(parts[1])))
end
months(first,stop) = first:Month(1):stop-Month(1)
function measurements(raw,stop;historical=false)
    check_archive(raw)
    last = year(stop-Day(1))
    hourly = series([omni(joinpath(raw,"omni","omni2_$y.dat"),y,false) for y in 2009:last],Date(2009),1)
    five = series([omni(joinpath(raw,"omni","omni_5min$y.asc"),y,true) for y in 2010:last],FIRST,12)
    ac = (;)
    for kind in keys(COLUMNS)
        parts = [ace(acepath(raw,kind,d,false),kind,d,false) for d in months(FIRST,min(stop,CHANGE))]
        for d in CHANGE:Day(1):stop-Day(1)
            push!(parts,ace(acepath(raw,kind,d,true),kind,d,true;historical))
        end
        ac = merge(ac,series(parts,FIRST,1))
    end
    v = reduce(vcat,[symh(sympath(raw,d),d) for d in months(FIRST,stop)])
    return (;hourly,five,ace=ac,symh=Series(hours(FIRST),60,v))
end
sympath(raw,d) = joinpath(raw,"symh","symh_$(Dates.format(d,"yyyymm")).csv")
function acepath(raw,kind,d,daily)
    suffix = daily ? (kind==:epam ? "5m" : "1m") : "1h"
    name = Dates.format(d,daily ? "yyyymmdd" : "yyyymm")
    joinpath(raw,daily ? "ace_daily" : "ace","$(name)_ace_$(kind)_$suffix.txt")
end
