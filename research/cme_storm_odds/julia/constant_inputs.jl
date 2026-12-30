# Historical data sources for the one-time estimation of the frozen constants.
# In particular, an IPS can be reassigned to a different spacecraft by a later
# version. Resolve both sides of the link before matching an Earth shock.
const FIRST = Date(2010)
const END = Date(2023)
const FILE_END = Date(2023,2)  # includes late listings of the last 2022 CMEs

function read_icme(path;incoming=false)
    # The Richardson–Cane table uses Latin-1. The disturbance is in the first
    # cell and a matching coronagraph time can be in any of the last three.
    text = join(Char.(read(path)))
    function clock(cell)
        clean = strip(replace(cell,r"<[^>]+>"=>" ","&nbsp;"=>" "))
        m = match(r"^(\d{4})/(\d\d)/(\d\d)\s+(\d\d)(\d\d)",clean)
        isnothing(m) ? NaN : C.hours(DateTime(parse.(Int,m.captures)...))
    end
    records = Tuple{Float64,Float64}[]
    for row in eachmatch(r"<tr\b[^>]*>(.*?)</tr>"is,text)
        cells = [m[1] for m in eachmatch(r"<td\b[^>]*>(.*?)(?=<td\b|$)"is,row[1])]
        isempty(cells) && continue
        arrival = clock(first(cells))
        for cell in cells[max(1,end-2):end]
            seen = clock(cell)
            seen<arrival && push!(records,(seen,arrival))
        end
    end
    length(records)>=100 || error("too few paired ICME times in $path")
    if incoming
        # The source sometimes omits row end tags. Only require complete
        # outer tables so a partial download cannot pass on row count alone.
        openings = count(r"<table\b"i,text)
        openings>0 && openings==count(r"</table\s*>"i,text) || error("incomplete ICME table in $path")
    end
    sort!(records)
end

function entries(raw,kind,stop)
    [x for d in R.months(FIRST,stop) for x in R.entries(R.catalogpath(raw,kind,d),kind)]
end
function newest(rows)
    found = Dict{String,R.Entry}()
    for x in rows
        id = x["activityID"]
        old = get(found,id,x)
        something(x["versionId"],0)>=something(old["versionId"],0) && (found[id]=x)
    end
    found
end
function linked_shocks(cmes,shocks)
    earth = Dict(id=>R.hours(x["eventTime"]) for (id,x) in newest(shocks) if x["location"]=="Earth")
    Dict(id=>Float64[earth[e["activityID"]] for e in something(x["linkedEvents"],()) if haskey(earth,e["activityID"])]
         for (id,x) in newest(cmes))
end

# The published reconstruction preceded the physical-range repairs. Keep its
# cone values local to this calculation. They cannot enter a service forecast.
struct ListedCone
    known::DateTime
    time21::DateTime
    speed::Float64
    margin::Float64
    marked::Bool
    shock::Bool
    number::Int
    version::Int
end
struct ListedCME
    start::DateTime
    cones::Vector{ListedCone}
    runs::Vector{C.Simulation}
end
function listed_cone(x,known,number=-1,version=0)
    values = ntuple(j->get(x,("speed","latitude","longitude","halfAngle")[j],nothing),4)
    all(R.finitevalue,values) || return nothing
    speed,lat,lon,width = values
    number>=0 && speed<=0 && return nothing
    t = R.entry_time(get(x,"time21_5",nothing))
    isnothing(t) && return nothing
    ListedCone(known,t,speed,width-C.earth_angle(lat,lon,t),get(x,"isMostAccurate",false)===true,
               get(x,"featureCode",nothing)=="SH",number,version)
end
function listed_events(cmes,analyses,simulations)
    events = Dict{String,ListedCME}()
    for x in cmes
        id = x["activityID"]
        haskey(events,id) || (events[id]=ListedCME(R.timestamp(x["startTime"]),ListedCone[],C.Simulation[]))
    end
    skipped = 0
    for a in analyses
        id = a["associatedCMEID"]
        haskey(events,id) || continue
        link = a["link"] isa AbstractString ? split(a["link"],'/') : ()
        number = length(link)>1 ? tryparse(Int,link[end-1]) : nothing
        known = R.entry_time(a["submissionTime"])
        if isnothing(number) || number<0 || isnothing(known) || R.bad_cone_clock(a)
            skipped += 1
            continue
        end
        c = listed_cone(a,known,number,something(a["versionId"],0))
        !isnothing(c) && push!(events[id].cones,c)
    end
    done = Set{Union{Nothing,String}}()
    for x in simulations
        id = x["simulationID"]
        id in done && continue
        push!(done,id)
        ended = R.entry_time(x["modelCompletionTime"])
        eta = x["estimatedShockArrivalTime"]
        arrival = R.entry_time(eta)
        inputs = something(x["cmeInputs"],())
        if isnothing(ended) || (!isnothing(eta) && isnothing(arrival)) ||
           !(inputs isa Union{Tuple,AbstractVector}) || any(v->!(v isa AbstractDict) || R.bad_cone_clock(v),inputs)
            skipped+=1
            continue
        end
        run = C.Simulation(R.completion(ended),arrival,x["isEarthGB"]===true)
        for v in inputs
            name = R.simulation_input_id(v;logged=true)
            haskey(events,name) || continue
            cone = listed_cone(v,run.known)
            isnothing(cone) && continue
            push!(events[name].cones,cone)
            push!(events[name].runs,run)
        end
    end
    for e in values(events)
        sort!(e.cones;by=c->(c.known,c.version),alg=MergeSort)
        sort!(e.runs;by=r->r.known,alg=MergeSort)
    end
    skipped>0 && @warn "Omitted unreadable DONKI catalogue entries" count=skipped
    events
end

function first_forecast(event)
    if !isempty(event.runs)
        t = max(event.start+Hour(1),first(event.runs).known)
    else
        t = minimum((c.known for c in event.cones if c.number>=0);init=DateTime(9999))
        t>=event.start+Hour(96) && (t=event.start+Hour(12))
    end
    latest = Dict{Int,ListedCone}()
    fallback = first(event.cones)
    for c in event.cones
        c.known>t && break
        if c.number>=0
            c.version>=get(latest,c.number,c).version && (latest[c.number]=c)
        elseif c.known>fallback.known
            fallback=c
        end
    end
    cone = isempty(latest) ? fallback : argmax(c->(c.marked,!c.shock,c.known,c.number),values(latest))
    idx = findlast(r->r.known<=t,event.runs)
    cone,isnothing(idx) ? nothing : event.runs[idx]
end

function rows_of(events,linked,listed;stop=END)
    issorted(listed) || error("unsorted ICME table")
    times = first.(listed)
    travel,spread = NTuple{3,Float64}[],NTuple{3,Float64}[]
    reach,waiting = NTuple{7,Float64}[],NTuple{4,Float64}[]
    geometry(c) = (x=clamp(c.margin,-40,40)/20; (x,max(x,0)))
    for name in sort!(collect(keys(events)))
        event = events[name]
        t = C.hours(event.start)
        (t>=R.hours(stop) || isempty(event.cones)) && continue
        shocks = linked[name]
        i = searchsortedfirst(times,t-1)
        near = [d for (seen,d) in @view(listed[i:min(i+3,end)]) if abs(seen-t)<1]
        disturbed = !isempty(shocks) || !isempty(near)
        c,run = first_forecast(event)
        eta = R.simulated(run)
        hit = isfinite(eta)
        later = filter(x->x>t+10,shocks)
        if !isempty(later)
            shock = minimum(later)
            push!(travel,(c.speed,shock-C.hours(c.time21),shock-eta))
        end
        if event.start>=DateTime(2012) && c.margin>=-60
            push!(reach,(geometry(c)...,hit,!isnothing(run)&&!hit,hit&&run.glancing,log(c.speed/600),disturbed))
        end
        first_hit = !isempty(shocks) ? minimum(shocks) : !isempty(near) ? minimum(near) : -Inf
        if event.start>=DateTime(2010,3) && t+10<first_hit<t+160 && (c.margin>=-40 || hit)
            push!(spread,(first_hit,R.by_speed(c),eta))
        end
        first_cone = first(event.cones)
        if event.start>=DateTime(2012) && first_cone.margin>=-60
            push!(waiting,(geometry(first_cone)...,log(max(first_cone.speed,50)/600),disturbed))
        end
    end
    (;travel,reach,waiting,spread)
end
function catalogue_rows(raw;extra=raw)
    cmes = entries(raw,:cmes,FILE_END)
    events = listed_events(cmes,entries(raw,:analyses,FILE_END),entries(raw,:simulations,FILE_END))
    linked = linked_shocks(cmes,entries(extra,:shocks,FILE_END))
    rows_of(events,linked,read_icme(joinpath(extra,"icme","icmetable2.htm")))
end
