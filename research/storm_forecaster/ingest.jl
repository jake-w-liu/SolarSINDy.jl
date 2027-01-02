"""Convert the wind archives, station series and Dst pages into Julia forecast inputs."""
module StormIngest
using Dates, LinearAlgebra, Statistics, NPZ, NCDatasets, CodecZlib
include("input_store.jl")
const ACE_START = Date(2001,8,1)
const L1_START = Date(2016,7,1)
const STOP = Date(2026,12,1)
const STATIONS = ("HON","SJG","GUA","TUC","KAK","GUI","HYB")
const VARIABLES = ("bx","by","bz","b","v","n","t")

function write_data(dir, fields, flags)
    parts = ("$name.f32"=>v for (name,v) in fields)
    status = ("$name.u8"=>v for (name,v) in flags)
    InputStore.publish(dir,parts...,status...)
end

function ace_day!(x,flags,folder,date,offset)
    prefix = Dates.format(date,"yyyymmdd")*"_ace_"
    expected = (year(date),month(date),day(date))
    mjd = Dates.value(date-Date(1858,11,17))
    for (file,key,cols,names) in (("mag","field_status",(8,9,10,11),VARIABLES[1:4]),
                                  ("swepam","plasma_status",(9,8,10),VARIABLES[5:7]))
        path = joinpath(folder,prefix*file*"_1m.txt")
        isfile(path) || continue
        header = false
        for line in eachline(path)
            if startswith(line,":Data_list:")
                strip(line[12:end])==basename(path) || error("wrong ACE product in $path")
                header = true
            end
            (isempty(line) || first(line) in (':','#')) && continue
            row = split(line)
            length(row)>=maximum(cols) || continue
            # Do not let a record from another UTC day overwrite this minute.
            all(i->tryparse(Int,row[i])==expected[i],1:3) || continue
            clock,status = tryparse(Int,row[4]),tryparse(Int,row[7])
            (isnothing(clock) || isnothing(status) || !(0<=status<9)) && continue
            hour,minute = divrem(clock,100)
            0<=hour<24 && 0<=minute<60 || continue
            slot = 60hour+minute
            # Headerless exports can use two zero placeholders.
            if header || row[5]!="0" || row[6]!="0"
                tryparse(Int,row[5])==mjd && tryparse(Int,row[6])==60slot ||
                    error("contradictory ACE clock in $path at $clock")
            end
            values = map(i->tryparse(Float64,row[i]),cols)
            any(isnothing,values) && continue
            j = offset+slot+1
            for (name,v) in zip(names,values)
                value = isfinite(v) && v > -900 ? Float32(v) : NaN32
                if flags[key][j]!=9 && (flags[key][j]!=status || !isequal(x[name][j],value))
                    error("conflicting ACE records in $path at $clock")
                end
                x[name][j] = value
            end
            flags[key][j] = status
        end
    end
end
function ace(folder,out; start=ACE_START, stop=STOP)
    days = Dates.value(stop-start)
    data = Dict(k=>fill(NaN32,1440days) for k in VARIABLES)
    flags = Dict(k=>fill(UInt8(9),1440days) for k in ("field_status","plasma_status"))
    Threads.@threads for i in 0:days-1
        ace_day!(data,flags,folder,start+Day(i),1440i)
    end
    any(x->any(!=(9),x),values(flags)) || error("no readable ACE minutes")
    write_data(out,data,flags)
end

include(joinpath(@__DIR__,"..","..","src","storm_forecaster","ace_orbit.jl"))
using .ACEOrbit: waves, past_wave, orbit_asof, ORBIT_DAYS, ORBIT_MAX_DEG

function interpolate_orbit(v)
    valid = findall(isfinite,v)
    isempty(valid) && error("no valid ACE positions")
    out = copy(v)
    out[1:first(valid)] .= v[first(valid)]
    out[last(valid):end] .= v[last(valid)]
    for (a,b) in zip(valid,Iterators.drop(valid,1))
        b==a+1 && continue
        offset = collect(1:b-a-1)
        span = b-a
        if span<=48
            out[a+1:b-1] = v[a] .+ offset .* ((v[b]-v[a])/span)
        else
            near = filter(k->a-4800<=k<=b+4800,valid)[1:6:end]
            length(near)>=4 || error("insufficient positions for long ACE gap")
            function fit(period)
                x = waves(near .- a,period)
                coeff = x \ v[near]
                return (mean(abs2,x*coeff-v[near]),period,coeff)
            end
            _,period,coeff = argmin(first,fit.(165:195))
            ends = waves([0,span],period)*coeff .- v[[a,b]]
            out[a+1:b-1] = waves(offset,period)*coeff .- ends[1] .- (ends[2]-ends[1]).*offset./span
        end
    end
    return out
end
# The archived monthly page carries a single :Issued: timestamp. A position
# can be used only after both that publication and its own UTC hour. This
# conservative reconstruction does not certify the time of network receipt.
function position_issue(line)
    x = split(line)
    length(x)==6 && x[1]==":Issued:" && x[6]=="UT" &&
        occursin(r"^\d{4}$",x[5]) || error("invalid ACE position issue time")
    date = Date(join(x[2:4]," "),"yyyy u dd")
    h,m = divrem(parse(Int,x[5]),100)
    h<24 && m<60 || error("invalid ACE position issue time")
    return DateTime(date)+Hour(h)+Minute(m)
end

function position_history(folder,start,stop;asof=false)
    start<stop || error("empty ACE position period")
    v = fill(NaN,24Dates.value(stop-start))
    available = zeros(Int,length(v))
    for file in readdir(folder)
        occursin(r"^[12]\d{5}_ace_loc_1h\.txt$",file) || continue
        issued = nothing
        if asof
            month_start = Date(file[1:6],"yyyymm")
            firstdayofmonth(start)<=month_start<stop || continue
        end
        for line in eachline(joinpath(folder,file))
            if asof && startswith(line,":Issued:")
                isnothing(issued) || error("ambiguous issue time in $file")
                issued = position_issue(line)
                firstdayofmonth(Date(issued))==month_start || error("wrong publication month in $file")
                continue
            end
            f = split(line)
            length(f)==9 && all(isdigit,f[1]) || continue
            date = tryparse(Date,join(f[1:3],'-'))
            stamp = tryparse(Int,f[4])
            xyz = tryparse.(Float64,f[7:9])
            (isnothing(date) || isnothing(stamp) || any(isnothing,xyz)) && continue
            0<=stamp<=2300 && stamp%100==0 || continue
            i = 24Dates.value(date-start)+stamp÷100+1
            x,y,z = xyz
            1<=i<=length(v) && 200<=x<=270 && abs(y)<60 && abs(z)<40 || continue
            if asof
                isnothing(issued) && error("missing ACE position issue time in $file")
                firstdayofmonth(date)==month_start || error("wrong position month in $file")
                isfinite(v[i]) && error("duplicate ACE position in $file")
                release = cld(Dates.value(issued-DateTime(start)),3_600_000)+1
                available[i] = max(i,release)
            end
            v[i] = rad2deg(atan(z,hypot(x,y)))
        end
    end
    return (;v,available)
end

function latitude_asof(folder,out;start=ACE_START,stop=STOP)
    destination = joinpath(out,"latitude.f32")
    (ispath(destination) || islink(destination)) && error("use a new ACE latitude file")
    h = position_history(folder,start,stop;asof=true)
    result = orbit_asof(h.v,h.available)
    # Unknown positions remain NaN. The service then uses its mean angle.
    any(isfinite,result.values) || error("no released ACE positions")
    released = [j==0 ? 0 : h.available[j] for j in result.source]
    InputStore.publish(out,"latitude.f32"=>Float32.(result.values),
                       "latitude_source.i64"=>Int64.(result.source),
                       "latitude_available.i64"=>Int64.(released);fresh=true)
end

function latitude(folder,out;start=ACE_START,stop=STOP)
    any(f->InputStore.exists(joinpath(out,f)),
        ("latitude.f32","latitude_source.i64","latitude_available.i64")) &&
        error("use a new ACE latitude file")
    v = position_history(folder,start,stop).v
    values = interpolate_orbit(v)
    InputStore.publish(out,"latitude.f32"=>Float32.(values);fresh=true)
end

const PRODUCTS = Dict("DSCOVR" => ("oe_m1m_dscovr","oe_f1m_dscovr"),
                      "SOLAR1" => ("oe_mag-l3_solar1","oe_swips-l2_solar1","oe_swips-l3_solar1"))
function raw_record(ds,prefix)
    # The operational products use unpacked arrays and several incompatible
    # clocks, including raw and leap-corrected times in the same file.
    function raw(name)
        v = NCDatasets.variable(ds,name)
        a = v.attrib
        get(a,"scale_factor",1)==1 && get(a,"add_offset",0)==0 ||
            error("unsupported packed $name in $prefix")
        x = Float64.(Array(v))
        for attr in ("missing_value","_FillValue")
            haskey(a,attr) && replace!(x,a[attr]=>NaN)
        end
        return x
    end
    function vector(name)
        x = raw(name)
        ndims(x)==1 || error("expected one-dimensional $name")
        return x
    end
    function triples(name)
        x = raw(name)
        ndims(x)==2 && size(x,1)==3 || error("expected three components for $name")
        return x
    end
    function clock(name,units)
        v = NCDatasets.variable(ds,name)
        eltype(v)==Float32 && error("insufficient precision in $name")
        get(v.attrib,"units",units)==units || error("unexpected units for $name in $prefix")
        x = vector(name)
        all(t->!isfinite(t) || t<=maxintfloat(Float64),x) ||
            error("invalid $name in $prefix")
        return [isfinite(t) && t>0 ? t : -1.0 for t in x]
    end
    function grid(t,step)
        all(x->x<0 || x%step==0,t) || error("off-minute clock in $prefix")
        return [x<0 ? -1 : 60*(Int(x)÷step) for x in t]
    end
    utc = "microseconds since 1958-01-01T00:00:00, corrected for leap seconds"
    finished = nothing
    if endswith(prefix,"dscovr")
        field = startswith(prefix,"oe_m1m")
        t = grid(clock("time","milliseconds since 1970-01-01T00:00:00Z"),60_000)
        vals = field ? map(vector,("bx_gsm","by_gsm","bz_gsm","bt")) :
                       map(vector,("proton_speed","proton_density","proton_temperature"))
        ok = vector("overall_quality") .== 0
        late = vector("backfill_flag") .!= 0
        if haskey(ds,"future_packet_time_flag")
            future = vector("future_packet_time_flag")
            length(future)==length(late) || error("mismatched packet flags")
            late .|= future .!= 0
        end
        sent = field && !haskey(ds,"sample_count") ? trues(length(t)) : vector("sample_count") .> 0
        filled = haskey(ds,"fill_flag") ? vector("fill_flag") .!= 0 : falses(length(t))
        length(filled)==length(sent)==length(t) || error("mismatched sample flags")
        filled .|= .!sent
        for x in vals
            length(x)==length(t) || error("mismatched spacecraft records")
            x[filled] .= NaN
        end
        origin = Date(1970)
    else
        field = startswith(prefix,"oe_mag")
        origin = Date(1958)
        minute = 60_000_000
        if field
            t = grid(clock("time_min","microseconds since 1958-01-01T00:00:00.000"),minute)
            xyz = triples("b_gsm_min")
            vals = (xyz[1,:],xyz[2,:],xyz[3,:],triples("b_gsm_sphr_min")[1,:])
            # MAG flags have one-second support. There is no minute flag.
            ok,late = trues(length(t)),falses(length(t))
        elseif occursin("-l2_",prefix)
            for k in ("sweep_end_time","final_packet_time")
                haskey(ds,k) && get(NCDatasets.variable(ds,k).attrib,"units","")==utc || return nothing
            end
            a,b = clock("sweep_end_time",utc),clock("final_packet_time",utc)
            length(a)==length(b) || error("mismatched SWiPS endpoints")
            finished = [min(x,y)>0 ? max(x,y) : -1 for (x,y) in zip(a,b)]
            for (name,last) in (("sweep_start_time",a),("initial_packet_time",b))
                haskey(ds,name) || continue
                first = clock(name,utc)
                length(first)==length(last) || error("mismatched $name")
                for j in eachindex(first)
                    0<first[j]<=last[j] || (finished[j]=-1)
                end
            end
            any(>(0),finished) || return nothing
            # Label by the first minute whose end includes the full sweep
            # and its final packet. An exact end belongs to the previous bin.
            t = [x<0 ? -1 : 60*((ceil(Int,x)-1)÷minute) for x in finished]
            speed = [maximum(abs,v)<3000 ? sqrt(sum(abs2,v)) : NaN for v in eachcol(triples("proton_v_uncorr_gse"))]
            vals = (speed,vector("proton_n_uncorr"),vector("proton_t_uncorr"))
            ok,late = trues(length(t)),vector("backfill") .!= 0
        else
            t = grid(clock("time_utc",utc),minute)
            vals = map(vector,("speed_proton","n_proton","T_proton"))
            ok = haskey(ds,"flags") ? in.(vector("flags"),Ref((0,8,16))) : trues(length(t))
            late = vector("backfill") .!= 0
            if haskey(ds,"final_packet_time_utc")
                last = clock("final_packet_time_utc",utc)
                length(last)==length(t)==length(late) || error("mismatched final packet times")
                for j in eachindex(t)
                    0<last[j]<=(t[j]+60)*1_000_000 || (late[j]=true)
                end
            end
        end
        sent = trues(length(t))
    end
    all(v->length(v)==length(t),(vals...,ok,late,sent)) || error("mismatched spacecraft records")
    coverage = map(("time_coverage_start","time_coverage_end")) do k
        haskey(ds.attrib,k) ? DateTime(chopsuffix(ds.attrib[k],"Z")) : nothing
    end
    return (;t,origin,field,vals,ok,late,sent,finished,coverage)
end
function read_product(file,prefix)
    data = open(file) do stream
        gz = GzipDecompressorStream(stream)
        try
            read(gz)
        finally
            close(gz)
        end
    end
    return NCDataset("product.nc","r";memory=data) do ds
        raw_record(ds,prefix)
    end
end
function merge_product!(data,flags,r,start,day=start)
    a,b = r.coverage
    (isnothing(a) || a==DateTime(day)) &&
        (isnothing(b) || floor(b,Second)==DateTime(day+Day(1))-Second(1)) ||
        error("wrong UTC coverage for $day")
    offset = 86400Dates.value(day-r.origin)
    base = 1440Dates.value(day-start)
    part = r.field ? "field" : "plasma"
    names = r.field ? VARIABLES[1:4] : VARIABLES[5:7]
    # Daily products own only their UTC slots. Count distinct minutes, even
    # for irregular L2 products with more than one sweep in the same slot.
    chosen = Dict{Int,Int}()
    delayed = Set{Int}()
    stamp = isnothing(r.finished) ? r.t : r.finished
    seen = Dict{eltype(stamp),Int}()
    # Nothing shows which of two different records with the same time is right.
    # This time stays without a reading, as in the live reader.
    conflicts = Set{eltype(stamp)}()
    for (j,t) in pairs(r.t)
        t<0 && continue
        prev = get!(seen,stamp[j],j)
        all(v->isequal(v[prev],v[j]),(r.vals...,r.late,r.ok,r.sent)) || push!(conflicts,stamp[j])
    end
    empty!(seen)
    priority(j) = (!r.late[j] && all(v->isfinite(v[j]) && v[j]>0,r.vals),!r.late[j],stamp[j])
    spill = 0
    for (j,t) in pairs(r.t)
        t<0 && continue
        if !(offset<=t<offset+86400)
            spill += 1
            continue
        end
        i = base+(t-offset)÷60+1
        stamp[j] in conflicts && continue
        get!(seen,stamp[j],j)==j || continue
        r.late[j] && push!(delayed,i)
        old = get!(chosen,i,j)
        old!=j && priority(j)>priority(old) && (chosen[i]=j)
    end
    spill>0 && @warn "Ignored spacecraft records outside their UTC day" day part spill
    isempty(conflicts) || @warn "Ignored different spacecraft records with the same time" day part times=length(conflicts)
    length(chosen)>=10 || return false
    for i in delayed
        flags[part*"_late"][i] = 1
    end
    for (i,j) in chosen
        r.late[j] && continue
        for (key,val) in zip(names,r.vals)
            x = val[j]
            data[key][i] = isfinite(x) && x > -9000 ? x : NaN32
        end
        flags[part*"_good"][i] = r.ok[j]
        r.field || (flags["plasma_sent"][i]=r.sent[j])
    end
    return true
end

function spacecraft(craft,folder,out; start=L1_START,stop=STOP)
    n = 1440Dates.value(stop-start)
    data = Dict(k=>fill(NaN32,n) for k in VARIABLES)
    flags = Dict(k=>zeros(UInt8,n) for k in ("field_good","plasma_good","plasma_sent","field_late","plasma_late"))
    total = 0
    plasma = false
    for prefix in PRODUCTS[craft]
        firstfile = Dict{Date,Tuple{DateTime,String}}()
        for file in readdir(folder)
            startswith(file,prefix*"_s") && endswith(file,".nc.gz") || continue
            m = match(r"^_s(\d{8})T?(\d{6})Z?_e(\d{8})T?(\d{6})Z?_p(\d{8})T?(\d{6})Z?(?:_[\w.-]+)?\.nc\.gz$",chopprefix(file,prefix))
            isnothing(m) && error("unknown product name $file")
            d,h,e,last,p,made = m.captures
            day = Date(d,"yyyymmdd")
            start<=day<stop || continue
            created = DateTime(p*made,"yyyymmddHHMMSS")
            h=="000000" && e==d && last=="235959" && created>=DateTime(day+Day(1))-Second(1) ||
                error("invalid daily product clock $file")
            prior = get(firstfile,day,nothing)
            if isnothing(prior) || created<prior[1]
                firstfile[day] = (created,file)
            elseif created==prior[1]
                firstfile[day] = (created,"")
            end
        end
        for day in sort!(collect(keys(firstfile)))
            file = firstfile[day][2]
            isempty(file) && error("ambiguous earliest $prefix product for $day")
            plasma |= startswith(prefix,"oe_swips") || startswith(prefix,"oe_f1m")
            r = read_product(joinpath(folder,file),prefix)
            if isnothing(r)
                @warn "Skipped SWiPS L2 without valid UTC sweep_end_time and final_packet_time" file
                continue
            end
            total += merge_product!(data,flags,r,start,day)
        end
    end
    if plasma
        usable(i) = flags["plasma_sent"][i]!=0 && flags["plasma_good"][i]!=0 &&
                    all(x->isfinite(x) && x>0,(data["v"][i],data["n"][i],data["t"][i]))
        any(usable,1:n) || error("no usable plasma in the requested $craft products")
    end
    total>0 || error("no usable spacecraft products")
    write_data(out,data,flags)
    println(craft," daily products ",total)
end

function hourly_levels(path)
    out = Dict{Date,Vector{Float64}}()
    open(path) do io
        header = split(strip(chopprefix(readline(io),"\ufeff")),',')
        # A single heading leaves the UTC order implicit. A numbered
        # header specifies the hour of every column.
        width = length(header)==1 ? 25 : length(header)
        all(isletter,first(header)) && !isempty(first(header)) &&
            (length(header)==1 || (width>=25 && strip.(header[2:25])==string.(0:23))) ||
            error("invalid monthly UTC header in $path")
        for line in eachline(io)
            isempty(strip(line)) && continue
            s = split(line,',')
            length(s)==width || error("wrong monthly record length in $path")
            occursin(r"^[0-9]{4}-[0-9]{2}\z",s[1]) || error("invalid month in $path")
            month = Date(s[1]*"-01")
            y = [isempty(k) ? NaN : parse(Float64,k) for k in s[2:25]]
            any(isinf,y) && error("infinite monthly level in $path")
            haskey(out,month) && !isequal(out[month],y) &&
                error("conflicting monthly levels for $month in $path")
            out[month] = y
        end
    end
    isempty(out) && error("no monthly records in $path")
    # Without a complete version the historical fallback is the archive.
    filter!(p->all(isfinite,last(p)),out)
    return out
end

# The Kyoto series labels an hour at :29:30Z. The historical converter
# also accepts whole-hour UTC labels. Always deduplicate by UTC hour,
# before applying or rounding any monthly correction.
function kyoto_hours(f,path;stop=nothing)
    epoch = Date(1995)
    seen = fill(NaN,24Dates.value(Date(2027)-epoch))
    open(path) do io
        first_record = true
        for line in eachline(io)
            line = strip(chopprefix(line,"\ufeff"))
            (isempty(line) || startswith(line,"#")) && continue
            fields = split(line,',')
            length(fields)>=2 || error("incomplete Kyoto record")
            stamp,value = strip(fields[1]),strip(fields[2])
            if first_record && lowercase(stamp) in ("time","timestamp","datetime","time_utc") &&
                    lowercase(value) in ("dst","dst_nt")
                first_record = false
                continue
            end
            first_record = false
            # A different minute can denote another sampling interval.
            # Do not turn it into an apparently ordinary hourly label.
            occursin(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T(?:[01][0-9]|2[0-3])(?::00|:(?:00:00|29:30)(?:\.0+)?)?Z?\z",stamp) ||
                error("invalid Kyoto UTC hour")
            date,h = Date(stamp[1:10]),parse(Int,stamp[12:13])
            year(date)>=2000 || continue
            isnothing(stop) || date<stop || continue
            date<Date(2027) || error("invalid Kyoto UTC hour")
            target = parse(Float64,value)
            isinf(target) && error("infinite Kyoto value")
            abs(target)<2000 || continue
            j = 24Dates.value(date-epoch)+h+1
            if isfinite(seen[j])
                seen[j]==target || error("conflicting Kyoto values for $date at hour $h")
                continue
            end
            seen[j] = target
            f(date,h,target)
        end
    end
    return nothing
end

function shown(kyoto,folder,out)
    offset = hourly_levels(joinpath(folder,"ql_offset.csv"))
    jumps = hourly_levels(joinpath(folder,"ql_jump.csv"))
    epoch = Date(1995)
    late = fill(NaN,24Dates.value(Date(2027)-epoch))
    early = copy(late)
    kyoto_hours(kyoto) do date,h,target
        m = firstdayofmonth(date)
        haskey(offset,m) || return
        before = m-Month(1)
        new = offset[m][h+1]
        previous = haskey(offset,before) && haskey(jumps,m) ? offset[before][h+1]+jumps[m][h+1] : new
        j = 24Dates.value(date-epoch)+h+1
        early[j] = round(target+(day(date)<=8 ? previous : new))
        late[j] = day(date)==1 ? early[j] : round(target+new)
    end
    any(isfinite,late) || error("no aligned Dst data")
    InputStore.publish(out,"shown_late.f64"=>late,"shown_early.f64"=>early)
end

firstminute(y,m=1) = 1440Dates.value(Date(y,m)-Date(2012))+1
function station_file(folder,s,y)
    if s=="DST4"
        y>=2022 || return nothing
        file = joinpath(folder,"usgs","USGS_Dst4_var_$y.npz")
    elseif y<=2020
        file = joinpath(folder,"kmin","$(s)_$y.npz")
    else
        path = joinpath(folder,"gin")
        isdir(path) || return nothing
        files = filter(f->startswith(f,s*"_") && endswith(f,"_$y.npz"),readdir(path))
        isempty(files) && return nothing
        file = joinpath(path,maximum(files))
    end
    return isfile(file) ? file : nothing
end

function adjust_minutes!(series,record)
    b = firstminute(2021)
    sent = @view series[b:b+44639]
    diff = Float64[]
    if isfile(record)
        archive = npzread(record,["h"])["h"]
        n = min(length(archive),length(sent))
        diff = filter(isfinite,sent[1:n] .- archive[1:n])
    end
    if length(diff)<1440
        previous = filter(isfinite,@view series[1:b-1])
        isempty(previous) && return
        diff = filter(isfinite,sent[1:2880] .- median(last(previous,2880)))
    end
    isempty(diff) && error("no reliable station offset for $record")
    series[1:b-1] .+= Float32(median(diff))
end
# For a causal replay, preserve the native levels. In particular,
# a 2021 station level must never affect any input through 2019.
function station_minutes(folder,out; stop_year=2027, align_archive=false)
    2013<=stop_year<=2027 || throw(ArgumentError("invalid end of station data"))
    align_archive && stop_year<2022 && throw(ArgumentError("archive alignment requires 2021 data"))
    x = fill(NaN32,firstminute(stop_year)-1,8)
    for (i,s) in pairs((STATIONS...,"DST4"))
        for y in 2012:stop_year-1
            file = station_file(folder,s,y)
            isnothing(file) && continue
            values = npzread(file,["h","x"])
            v = haskey(values,"h") ? values["h"] : s=="DST4" ? values["x"] : values["x"][1,:]
            a = firstminute(y)
            n = min(length(v),firstminute(y+1)-a)
            x[a:a+n-1,i] = v[1:n]
        end
        if align_archive && s!="DST4"
            adjust_minutes!(@view(x[:,i]),joinpath(folder,"kmin","$(s)_2021.npz"))
        end
    end
    x[1:min(firstminute(2022,12)-1,size(x,1)),8] .= NaN32
    any(isfinite,x) || error("no station minutes")
    InputStore.publish(out,"minutes.f32"=>x,"minutes.txt"=>join(STATIONS,' ')*"\n")
end

function cli(args)
    action,params = first(args),args[2:end]
    action=="ace" && return ace(params...)
    action=="latitude-archive" && return latitude(params...)
    action in ("latitude","latitude-asof") && return latitude_asof(params...)
    action=="spacecraft" && return spacecraft(params...)
    action=="shown" && return shown(params...)
    action=="stations" && return station_minutes(params...)
    action=="stations-dev" && return station_minutes(params...; stop_year=2020)
    action=="stations-archive" && return station_minutes(params...; align_archive=true)
    error("expected ace, latitude, latitude-archive, latitude-asof, spacecraft, shown, stations, stations-dev or stations-archive")
end
end
abspath(PROGRAM_FILE) == @__FILE__() && StormIngest.cli(ARGS)
