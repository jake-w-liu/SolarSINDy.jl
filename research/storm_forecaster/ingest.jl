"""Convert the wind archives, station series and Dst pages into Julia forecast inputs."""
module StormIngest
using Dates, LinearAlgebra, Statistics, NPZ, NCDatasets, CodecZlib
const ACE_START = Date(2001,8,1)
const L1_START = Date(2016,7,1)
const STOP = Date(2026,12,1)
const STATIONS = ("HON","SJG","GUA","TUC","KAK","GUI","HYB")
const VARIABLES = ("bx","by","bz","b","v","n","t")

function write_data(dir, fields, flags)
    mkpath(dir)
    for (name,v) in fields
        write(joinpath(dir,"$name.f32"),v)
    end
    for (name,v) in flags
        write(joinpath(dir,"$name.u8"),v)
    end
end

function ace_day!(x,flags,folder,date,offset)
    prefix = Dates.format(date,"yyyymmdd")*"_ace_"
    expected = (year(date),month(date),day(date))
    for (file,key,cols,names) in (("mag","field_status",(8,9,10,11),VARIABLES[1:4]),
                                  ("swepam","plasma_status",(9,8,10),VARIABLES[5:7]))
        path = joinpath(folder,prefix*file*"_1m.txt")
        isfile(path) || continue
        for line in readlines(path)
            (isempty(line) || first(line) in (':','#')) && continue
            row = split(line)
            length(row)>=maximum(cols) || continue
            # Do not let a record from another UTC day overwrite this minute.
            all(i->tryparse(Int,row[i])==expected[i],1:3) || continue
            clock,status = tryparse(Int,row[4]),tryparse(Int,row[7])
            (isnothing(clock) || isnothing(status) || !(0<=status<9)) && continue
            hour,minute = divrem(clock,100)
            0<=hour<24 && 0<=minute<60 || continue
            values = map(i->tryparse(Float64,row[i]),cols)
            any(isnothing,values) && continue
            j = offset+60hour+minute+1
            flags[key][j] = status
            for (name,v) in zip(names,values)
                x[name][j] = isfinite(v) && v > -900 ? v : NaN32
            end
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

function waves(h,period)
    angle = 2pi .* h ./ 24 ./ period
    hcat(ones(length(h)),h ./ 1000,cos.(angle),sin.(angle))
end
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
            _,period,coeff = argmin(first,fit.(165:196))
            ends = waves([0,span],period)*coeff .- v[[a,b]]
            out[a+1:b-1] = waves(offset,period)*coeff .- ends[1] .- (ends[2]-ends[1]).*offset./span
        end
    end
    return out
end
function latitude(folder,out;start=ACE_START,stop=STOP)
    v = fill(NaN,24Dates.value(stop-start))
    for file in readdir(folder)
        occursin(r"^[12]\d{5}_ace_loc_1h\.txt$",file) || continue
        for line in readlines(joinpath(folder,file))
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
            v[i] = rad2deg(atan(z,hypot(x,y)))
        end
    end
    values = interpolate_orbit(v)
    mkpath(out)
    write(joinpath(out,"latitude.f32"),Float32.(values))
end

const PRODUCTS = Dict("DSCOVR" => ("oe_m1m_dscovr","oe_f1m_dscovr"),
                      "SOLAR1" => ("oe_mag-l3_solar1","oe_swips-l2_solar1","oe_swips-l3_solar1"))
function raw_record(ds,prefix)
    # Read underlying numbers without applying CF dates, fill values or scale factors.
    raw(name) = Array(NCDatasets.variable(ds,name))
    numeric(name) = vec(raw(name))
    if endswith(prefix,"dscovr")
        field = startswith(prefix,"oe_m1m")
        t = numeric("time") ./ 1e3
        vals = field ? map(numeric,("bx_gsm","by_gsm","bz_gsm","bt")) :
                       map(numeric,("proton_speed","proton_density","proton_temperature"))
        ok = numeric("overall_quality") .== 0
        late = numeric("backfill_flag") .!= 0
        sent = field ? trues(length(t)) : numeric("sample_count") .> 0
        origin = Date(1970)
    else
        field = startswith(prefix,"oe_mag")
        origin = Date(1958)
        if field
            t = numeric("time_min") ./ 1e6
            xyz = raw("b_gsm_min")
            vals = (xyz[1,:],xyz[2,:],xyz[3,:],raw("b_gsm_sphr_min")[1,:])
            ok,late = trues(length(t)),falses(length(t))
        elseif occursin("-l2_",prefix)
            t = floor.(numeric("initial_packet_time") ./ 6e7) .* 60
            speed = [maximum(abs,v)<3000 ? sqrt(sum(abs2,Float64.(v))) : NaN for v in eachcol(raw("proton_v_uncorr_gse"))]
            vals = (speed,numeric("proton_n_uncorr"),numeric("proton_t_uncorr"))
            ok,late = trues(length(t)),numeric("backfill") .!= 0
        else
            t = numeric("time_utc") ./ 1e6
            vals = map(numeric,("speed_proton","n_proton","T_proton"))
            ok = haskey(ds,"flags") ? in.(numeric("flags"),Ref((0,8,16))) : trues(length(t))
            late = numeric("backfill") .!= 0
        end
        sent = trues(length(t))
    end
    all(v->length(v)==length(t),(vals...,ok,late,sent)) || error("mismatched spacecraft records")
    return (;t,origin,field,vals,ok,late,sent)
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
function merge_product!(data,flags,r,start)
    offset = 86400Dates.value(start-r.origin)
    n = length(data["bx"])
    minutes = [isfinite(t) && abs(t-offset) <= 60(n+1) ? round(Int,(t-offset)/60)+1 : 0 for t in r.t]
    count(i->1<=i<=n,minutes)>=10 || return false
    part = r.field ? "field" : "plasma"
    names = r.field ? VARIABLES[1:4] : VARIABLES[5:7]
    for (j,i) in pairs(minutes)
        1<=i<=n || continue
        if r.late[j]
            flags[part*"_late"][i]=1
            continue
        end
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
    for prefix in PRODUCTS[craft]
        firstfile = Dict{String,Tuple{String,String}}()
        for file in readdir(folder)
            startswith(file,prefix*"_s") && endswith(file,".nc.gz") || continue
            m = match(r"_s(\d{8})\d*T?\d*Z?_e[0-9TZ]+_p([0-9T]+)",file)
            isnothing(m) && error("unknown product name $file")
            day,made = m.captures
            firstfile[day] = min(get(firstfile,day,(made,file)),(made,file))
        end
        for day in sort!(collect(keys(firstfile)))
            file = last(firstfile[day])
            total += merge_product!(data,flags,read_product(joinpath(folder,file),prefix),start)
        end
    end
    total>0 || error("no usable spacecraft products")
    write_data(out,data,flags)
    println(craft," daily products ",total)
end

function hourly_levels(path)
    out = Dict{Date,Vector{Float64}}()
    for line in Iterators.drop(readlines(path),1)
        s = split(line,',')
        length(s)>=25 || continue
        y = [isempty(k) ? NaN : parse(Float64,k) for k in s[2:25]]
        all(isfinite,y) && (out[Date(s[1]*"-01")]=y)
    end
    return out
end

function shown(kyoto,folder,out)
    offset = hourly_levels(joinpath(folder,"ql_offset.csv"))
    jumps = hourly_levels(joinpath(folder,"ql_jump.csv"))
    epoch = Date(1995)
    late = fill(NaN,24Dates.value(Date(2027)-epoch))
    early = copy(late)
    open(kyoto) do io
        for line in eachline(io)
            startswith(line,"20") || continue
            stamp,value = split(line,',')
            target = parse(Float64,value)
            abs(target)<2000 || continue
            date,h = Date(stamp[1:10]),parse(Int,stamp[12:13])
            0<=h<=23 && date<Date(2027) || error("invalid UTC hour")
            m = firstdayofmonth(date)
            haskey(offset,m) || continue
            before = m-Month(1)
            new = offset[m][h+1]
            previous = haskey(offset,before) && haskey(jumps,m) ? offset[before][h+1]+jumps[m][h+1] : new
            j = 24Dates.value(date-epoch)+h+1
            early[j] = round(target+(day(date)<=8 ? previous : new))
            late[j] = day(date)==1 ? early[j] : round(target+new)
        end
    end
    any(isfinite,late) || error("no aligned Dst data")
    mkpath(out)
    write(joinpath(out,"shown_late.f64"),late)
    write(joinpath(out,"shown_early.f64"),early)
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
function station_minutes(folder,out)
    x = fill(NaN32,firstminute(2027)-1,8)
    for (i,s) in pairs((STATIONS...,"DST4"))
        for y in 2012:2026
            file = station_file(folder,s,y)
            isnothing(file) && continue
            values = npzread(file,["h","x"])
            v = haskey(values,"h") ? values["h"] : s=="DST4" ? values["x"] : values["x"][1,:]
            a = firstminute(y)
            n = min(length(v),firstminute(y+1)-a)
            x[a:a+n-1,i] = v[1:n]
        end
        if s!="DST4"
            adjust_minutes!(@view(x[:,i]),joinpath(folder,"kmin","$(s)_2021.npz"))
        end
    end
    x[1:firstminute(2022,12)-1,8] .= NaN32
    any(isfinite,x) || error("no station minutes")
    mkpath(out)
    write(joinpath(out,"minutes.f32"),x)
    write(joinpath(out,"minutes.txt"),join(STATIONS,' ')*"\n")
end

function cli(args)
    action,params = first(args),args[2:end]
    action=="ace" && return ace(params...)
    action=="latitude" && return latitude(params...)
    action=="spacecraft" && return spacecraft(params...)
    action=="shown" && return shown(params...)
    action=="stations" && return station_minutes(params...)
    error("expected ace, latitude, spacecraft, shown or stations")
end
end
abspath(PROGRAM_FILE) == @__FILE__() && StormIngest.cli(ARGS)
