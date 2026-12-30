const REQUIRED = (
    cmes=(:activityID,:startTime,:versionId,:linkedEvents),
    cmes_latest=(:activityID,:startTime,:cmeAnalyses),
    analyses=(:associatedCMEID,:link,:versionId,:submissionTime,:time21_5,:speed,:latitude,:longitude,:halfAngle,:featureCode,:isMostAccurate),
    simulations=(:simulationID,:modelCompletionTime,:estimatedShockArrivalTime,:isEarthGB,:cmeInputs),
    shocks=(:activityID,:versionId,:location,:eventTime))
catalogpath(raw,kind,d) = joinpath(raw,"donki",String(kind),Dates.format(d,"yyyy-mm")*".json")
function entries(path,kind;incoming=false)
    data = JSON.parse(read(path,String);dicttype=Dict{String,Any})
    data isa AbstractVector || error("expected a catalogue list in $path")
    for x in data
        x isa AbstractDict && all(k->haskey(x,String(k)),REQUIRED[kind]) || error("missing $kind field in $path")
        incoming && check_filing(x,kind,path)
    end
    data
end
completion(s) = completion(timestamp(s))
function completion(t::DateTime)
    if t < DateTime(2014,5)
        sunday(m) = Dates.tonext(DateTime(year(t),m),Dates.Sunday;same=true)
        t += Hour(sunday(3)+Day(7) <= t < sunday(11) ? 4 : 5)
    end
    t+Hour(1)
end
finitevalue(v) = v isa Real && !(v isa Bool) && isfinite(v)
function cone(x,t,number=0)
    v = ntuple(i->get(x,("speed","latitude","longitude","halfAngle")[i],nothing),4)
    all(finitevalue,v) && !isnothing(get(x,"time21_5",nothing)) || return nothing
    50<=v[1]<=6000 && abs(v[2])<=90 && abs(v[3])<=360 && 2<=v[4]<=180 || return nothing
    C.ConeFit(t,v...,timestamp(x["time21_5"]);marked=get(x,"isMostAccurate",false)===true,
        shock_front=get(x,"featureCode",nothing)=="SH",analysis=number,
        version=number==0 ? 0 : something(x["versionId"],0))
end

# A service record can contain runs without a simulation ID. The log
# identifies each distinct entry independently, as in the live reader.
record_label(x) = x isa AbstractString && !isempty(strip(x)) ? String(strip(x)) : nothing
function simulation_input_id(x;logged=false)
    id = get(x,"CMEID",nothing)
    logged && (id=record_label(id))
    isnothing(id) && (id=get(x,"cmeid",nothing))
    logged ? record_label(id) : id
end

# Historical DONKI archives can contain individual entries without usable
# identifiers or timestamps. Count them, without discarding valid neighbours.
# A service log has to describe a complete snapshot and is checked strictly.
entry_time(s) = s isa AbstractString ? tryparse(DateTime,chopsuffix(s,"Z")) : nothing
function bad_cone_clock(x)
    t = get(x,"time21_5",nothing)
    !isnothing(t) && isnothing(entry_time(t))
end

function analysis_number(s)
    link = s isa AbstractString ? split(s,'/') : ()
    length(link)>1 ? tryparse(Int,link[end-1]) : nothing
end
function shock_location(x,path)
    location = x["location"]
    isnothing(record_label(location)) && error("invalid location in $path")
    location
end

# Validate new replies before they can replace a local catalogue. Older
# archives retain the omission rules below. Filing times can be much later
# than the month of an event. Missing optional times are legitimate.
function check_filing(x,kind,path)
    name,clock = kind==:analyses ? ("associatedCMEID","submissionTime") :
                 kind==:simulations ? ("simulationID","modelCompletionTime") :
                 kind==:shocks ? ("activityID","eventTime") : ("activityID","startTime")
    isnothing(record_label(x[name])) && error("invalid $name in $path")
    isnothing(entry_time(x[clock])) && error("invalid $clock in $path")
    if kind in (:cmes,:analyses,:shocks)
        version = something(x["versionId"],0)
        version isa Integer && !(version isa Bool) && 0<=version<=typemax(Int) ||
            error("invalid versionId in $path")
    end
    if kind==:cmes
        links = x["linkedEvents"]
        if !isnothing(links)
            valid(e) = e isa AbstractDict && !isnothing(record_label(get(e,"activityID",nothing)))
            links isa AbstractVector && all(valid,links) || error("invalid linkedEvents in $path")
        end
    elseif kind==:shocks
        shock_location(x,path)
    elseif kind==:analyses
        something(analysis_number(x["link"]),0)>0 || error("invalid link in $path")
        bad_cone_clock(x) && error("invalid time21_5 in $path")
    elseif kind in (:simulations,:cmes_latest)
        key = kind==:simulations ? "cmeInputs" : "cmeAnalyses"
        cones = x[key]
        if !isnothing(cones)
            cones isa AbstractVector && all(c->c isa AbstractDict && !bad_cone_clock(c),cones) ||
                error("invalid $key in $path")
        end
        if kind==:simulations
            eta = x["estimatedShockArrivalTime"]
            !isnothing(eta) && isnothing(entry_time(eta)) && error("invalid estimatedShockArrivalTime in $path")
        end
    end
end

function catalogue(starts,analyses,simulations; seen=DateTime(9999),logged=false)
    cones = Dict(k=>C.ConeFit[] for (k,_) in starts)
    runs = Dict(k=>C.Simulation[] for (k,_) in starts)
    skipped = 0
    for x in analyses
        name = logged ? record_label(x["associatedCMEID"]) : x["associatedCMEID"]
        haskey(cones,name) || continue
        k = analysis_number(x["link"])
        filed = entry_time(x["submissionTime"])
        if isnothing(k) || k<=0 || isnothing(filed) || bad_cone_clock(x)
            logged && error("unreadable analysis in service log")
            skipped += 1
            continue
        end
        c = cone(x,min(seen,filed),k)
        !isnothing(c) && push!(cones[name],c)
    end
    ids = Set{String}()
    for x in simulations
        id = logged ? record_label(get(x,"simulationID",nothing)) : x["simulationID"]
        if !logged || !isnothing(id)
            id in ids && continue
            push!(ids,id)
        end
        ended = entry_time(x["modelCompletionTime"])
        a = x["estimatedShockArrivalTime"]
        arrived = entry_time(a)
        inputs = something(x["cmeInputs"],())
        # Validate the whole run before adding its first cone.
        if isnothing(ended) || (!isnothing(a) && isnothing(arrived)) ||
           !(inputs isa Union{AbstractVector,Tuple}) || any(v->!(v isa AbstractDict) || bad_cone_clock(v),inputs)
            logged && error("unreadable simulation in service log")
            skipped += 1
            continue
        end
        t = min(seen,completion(ended))
        r = C.Simulation(t,arrived,x["isEarthGB"]===true)
        for v in inputs
            name = simulation_input_id(v;logged)
            haskey(cones,name) || continue
            c = cone(v,t)
            isnothing(c) && continue
            push!(cones[name],c)
            push!(runs[name],r)
        end
    end
    events = [C.CME(k,t,cones[k],runs[k]) for (k,t) in starts]
    order = sort(filter(c->!isempty(c.cones),events);by=c->(c.start,c.id))
    return (;events,order,byname=Dict(c.id=>c for c in events),times=[C.hours(c.start) for c in order],skipped)
end
function read_catalogue(raw,stop)
    check_archive(raw)
    getall(k) = [x for d in months(FIRST,stop) for x in entries(catalogpath(raw,k,d),k)]
    starts = Pair{String,DateTime}[]
    names = Set{String}()
    for x in getall(:cmes)
        id = x["activityID"]
        id in names && continue
        push!(names,id)
        push!(starts,id=>timestamp(x["startTime"]))
    end
    cat = catalogue(starts,getall(:analyses),getall(:simulations))
    cat.skipped>0 && @warn "Omitted unreadable DONKI catalogue entries" count=cat.skipped
    (;cat...,latest=getall(:cmes_latest))
end

const WindState = NamedTuple{(:dst,:storm_share,:yearly_field,:field,:speed,:electric,:ions),NTuple{7,Float64}}
yearly(m,t) = validmean(between(m.hourly.field,t-45*24-YEAR,t-45*24);minimum=4381)
# Five-minute OMNI values are stamped at the start of the averaging interval.
# At a fractional issue time, exclude the bin still in progress. Hourly Dst
# needs another hour after the bin ends. Do not change SYM-H target indexing.
function completed(s,t,back;lag=0)
    elapsed = Dates.value(cutoff(t)-C.datetime(s.first)) - lag*3_600_000
    stop = clamp(fld(elapsed*s.rate,3_600_000),0,length(s.v))
    @view s.v[index(s,t-back)+1:stop]
end
function windstate(m,t;historical=false)
    fallback(s) = historical ? between(s,t-3,t) : completed(s,t,3)
    dst = m.hourly.dst
    past = between(dst,t-180*24,t-24)
    bz = recent(m.ace.bz,t,3)
    field = count(isfinite,bz)>=2 ? bz : fallback(m.five.bz)
    south = validmean(max(-x,0.) for x in field)
    function current(k)
        x = lastmean(recent(m.ace[k],t,4))
        isfinite(x) ? x : validmean(fallback(m.five[k]))
    end
    speed = current(:speed)
    recent_dst = historical ? between(dst,t-5,t-2+1e-6) : completed(dst,t,5;lag=1)
    WindState((-validmean(recent_dst), count(<(-50.),past)/count(isfinite,past),
        yearly(m,t),current(:bt),speed,speed*south*1e-3,lastmean(log10.(max.(recent(m.ace.ions,t,9),1e-4)))))
end
struct Cloud
    arrival_speed::Float64
    arrival_run::Float64
    speed::Float64
    margin::Float64
    longitude::Float64
    half_angle::Float64
    run::Bool
    hit::Bool
    glancing::Bool
    start::Float64
    age::Float64
    own::Bool
end
struct Window
    t::Float64
    opens::Float64
    closes::Float64
    depth::Float64
    season::Float64
    recurrence::Float64
    in_progress::Float64
    state::WindState
    clouds::Vector{Cloud}
    issue::String
    id::String
    start::Float64
end
by_speed(c) = C.hours(c.time21)+exp(4.239)*(c.speed/600)^(-.314)
simulated(r) = isnothing(r) || isnothing(r.arrival) ? NaN : C.hours(r.arrival)
arrival(x,y) = isfinite(y) ? .65*(y+4.3) + (1-.65)*x : x
# Preserve an exact filing time after converting it to fractional hours.
# Rounding every issue upward would also admit filings from the future.
function cutoff(t)
    dt = C.datetime(t)
    C.hours(dt)>t ? dt-Millisecond(1) : dt
end
function underway(cat,t)
    out = Pair{String,Cloud}[]
    for i in searchsortedfirst(cat.times,t-144):searchsortedlast(cat.times,t)
        e = cat.order[i]
        dt = cutoff(t)
        c = C.cone_at(e,dt)
        isnothing(c) && continue
        r = C.simulation_at(e,dt)
        hit = isfinite(simulated(r))
        margin = C.margin(c)
        margin>=-40 || hit || continue
        push!(out,e.id=>Cloud(by_speed(c),simulated(r),c.speed,margin,c.longitude,c.half_angle,
            !isnothing(r),hit,!isnothing(r) && r.glancing,cat.times[i],t-cat.times[i],false))
    end
    out
end
function window(m,t,a,b,state,clouds,issue="",id="",start=NaN;archived=true)
    t<=a<b || error("invalid forecast window")
    day = dayofyear(C.datetime((a+b)/2))
    rot = C.ROTATION
    recurrence = b-rot+24<=t-2 ? -validmean(between(m.hourly.dst,a-rot-24,b-rot+24);minimum=6) : NaN
    depth = maximum((isfinite(x) ? -x : -Inf for x in between(m.symh,a,b));init=-Inf)
    p = C.decaying_storm(known(state.dst,15.),known(state.electric),a-t,b-a)
    nearby = Cloud[]
    for (name,c) in clouds
        name==id || a-60<=known(c.arrival_run,c.arrival_speed)<=b+48 || continue
        push!(nearby,Cloud(c.arrival_speed,c.arrival_run,c.speed,c.margin,c.longitude,c.half_angle,
                           c.run,c.hit,c.glancing,c.start,c.age,name==id))
    end
    sort!(nearby;by=c->(!c.own,!(c.margin>=0 || c.hit),-c.speed))
    # Only the annual tables have a fixed number of columns. Service replay
    # must count every eligible CME at full precision, as the live model does.
    if archived
        length(nearby)>20 && resize!(nearby,20)
        for (i,c) in pairs(nearby)
            nearby[i] = Cloud(ntuple(j->Float32(getfield(c,j)),6)...,c.run,c.hit,c.glancing,
                              Float32(c.start),Float32(c.age),c.own)
        end
    end
    Window(t,a,b,known(depth,NaN),cos(4pi*(day-81)/365.25),recurrence,p,state,nearby,issue,id,start)
end

# Initial PCG64 states for seeds 3, 11 and 20261223 in the published design.
mutable struct Stream
    state::UInt128
    increment::UInt128
end
randomstream() = Stream(323726261719206589602543583274561722519,222003063171874261427395693950637096479)
dailystream() = Stream(142231634183583599241308901332361415022,7937318808080196428804369945471644491)
blockstream() = Stream(296469088584767644710741878438489850102,259782701654927319670995664676838163347)
function bits!(s)
    x = s.state = s.state * 0x2360ed051fc65da44385df649fccf645 + s.increment
    bitrotate((x ⊻ (x>>64)) % UInt64,-Int(x>>122))
end
uniform!(s) = (bits!(s)>>11)*0x1.0p-53
function durations!(s)
    a,b = bits!(s),bits!(s)
    choices = (24.,36.,36.,48.)
    ntuple(k->choices[1+Int(((k<=2 ? a : b)>>(iseven(k) ? 62 : 30)) & 3)],4)
end
function drag(speed)
    excess = speed-400
    place(t) = 21.5RS + 400t + (abs(excess)<1e-9 ? 0 : sign(excess)/2e-8*log1p(2e-8*abs(excess)*t))
    lo,hi = 0.,864000.
    place(hi)>=AU || return NaN
    for _ in 1:80
        mid = (lo+hi)/2
        place(mid)>AU ? (hi=mid) : (lo=mid)
    end
    (lo+hi)/7200
end
const ORIGIN = hours("2010-03-01")
const EVENT_ISSUES = ("launch","day before","opening")
function events!(rows,m,cat,stop,id,start,a,b,first,advance;historical=false)
    (start<ORIGIN || b>=stop || start<CHOICES<=b) && return
    for (name,issue) in zip(EVENT_ISSUES,(first,max(first,a-advance),a))
        t = min(issue,a)
        turned(t) && continue
        push!(rows,window(m,t,a,b,windstate(m,t;historical),underway(cat,t),name,id,start))
    end
end
function realtime!(rows,m,cat,stop;historical=false)
    kept = Set(x["activityID"] for x in cat.latest)
    for e in cat.events
        e.id in kept || continue
        start = C.hours(e.start)
        times = sort!(unique([max(x.known,e.start+Minute(30)) for x in Iterators.flatten((e.cones,e.runs))]))
        for dt in times
            t = C.hours(dt)
            t>start+96 && break
            c = C.cone_at(e,dt)
            isnothing(c) && continue
            y = simulated(C.simulation_at(e,dt))
            C.margin(c)>=0 || isfinite(y) || continue
            a = arrival(by_speed(c),y)
            a-12>t && events!(rows,m,cat,stop,e.id,start,a-12,a+36,t,12;historical)
            break
        end
    end
end
function selected!(rows,m,cat,stop;historical=false)
    seen = Set{String}()
    for x in cat.latest
        id = x["activityID"]
        id in seen && continue
        choices = [c for c in something(x["cmeAnalyses"],()) if finitevalue(c["speed"]) && c["speed"]>0]
        isempty(choices) && continue
        c = choices[something(findfirst(v->v["isMostAccurate"]===true,choices),1)]
        any(isnothing,(c["latitude"],c["longitude"],c["halfAngle"])) && continue
        t0 = timestamp(x["startTime"])
        start = C.hours(t0)
        t21 = isnothing(c["time21_5"]) ? t0 : timestamp(c["time21_5"])
        C.earth_angle(c["latitude"],c["longitude"],t21)<=c["halfAngle"] || continue
        duration = drag(c["speed"])
        isfinite(duration) || continue
        push!(seen,id)
        a = C.hours(t21)+duration+(isnothing(c["time21_5"]) ? 19.5RS/c["speed"]/3600 : 0.)
        e = cat.byname[id]
        launch = C.hours(e.start)
        first = minimum((C.hours(y.known) for y in e.cones if y.analysis>0);init=Inf)
        first-launch>=96 && (first=launch+12)
        !isempty(e.runs) && (first=max(C.hours(e.runs[1].known),launch+1))
        events!(rows,m,cat,stop,id,start,a-6,a+30,first,18;historical)
    end
end
function build(m,cat,stop;historical=false)
    data = (;random=Window[],catalogue=Window[],realtime=Window[],daily=Window[])
    prev = -Inf
    for (a,b) in ((ORIGIN,CHOICES),(CHOICES,hours("2026-07-15")),
                  (hours("2026-06-30"),hours("2026-12-01")),(hours("2026-12-01"),stop))
        rng = randomstream()
        newest = prev
        for t in a:12:min(b,stop)-127
            issue = t+12uniform!(rng)
            lengths = durations!(rng)
            issue<=prev && continue
            newest = issue
            turned(issue) && continue
            state,clouds = windstate(m,issue;historical),underway(cat,issue)
            for (lead,duration) in zip((0,18,42,66),lengths)
                push!(data.random,window(m,issue,issue+lead,issue+lead+duration,state,clouds))
            end
        end
        prev = newest
    end
    rng = dailystream()
    for t in hours("2010-04-01"):24:stop-101
        issue = t+24uniform!(rng)
        turned(issue) && continue
        state,clouds = windstate(m,issue;historical),underway(cat,issue)
        for day in 1:3
            push!(data.daily,window(m,issue,issue+24(day-1),issue+24day,state,clouds,"day $day"))
        end
    end
    selected!(data.catalogue,m,cat,stop;historical)
    realtime!(data.realtime,m,cat,stop;historical)
    data
end
function prepare(raw,stop::Date;historical=false)
    day(stop)==1 && stop>=Date(2023) || error("choose a month boundary from January 2023 onward")
    cat = read_catalogue(raw,stop)
    m = measurements(raw,stop;historical)
    data = build(m,cat,hours(stop);historical)
    for k in keys(data)
        w = data[k]
        isempty(w) && error("no $k windows")
        println(k," windows ",length(w),", CMEs ",sum(x->length(x.clouds),w),", missing outcomes ",count(x->!isfinite(x.depth),w))
    end
    (;m,cat,data)
end
