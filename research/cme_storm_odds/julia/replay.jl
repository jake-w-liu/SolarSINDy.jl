# Replay a copy of the service record. Catalogue snapshots are deltas after
# the first complete answer of each list in a month. A record of several years
# holds lines that were cut when the computer stopped. Lines that cannot be
# read are left out, counted and reported.
const LOG_FIELDS = "issued,window,opens,closes,odds_50,odds_100,odds_200,odds_300,low_nt,median_nt,high_nt,catalogue,speed_km_s,degrees_inside_cone,chance_to_reach,arrival"
const STATE_FIELDS = "issued,model,dst,field,wind_speed,southward,ions,yearly_field,storm_share"
const LISTS = ("analyses","simulations","analyses_60","simulations_60")
const Entry = Dict{String,Any}
struct Logged
    a::Float64
    b::Float64
    probabilities::NTuple{4,Float64}
end
struct Outlook
    t::Float64
    status::String
    names::Vector{String}
    windows::Dict{String,Logged}
end
struct Selection
    kind::Symbol
    id::String
    issue::String
    source::Outlook
    window::Logged
    announced::Bool
end
function files_in(log,pattern;optional=false)
    paths = filter(p->occursin(pattern,basename(p)),readdir(log;join=true))
    !optional && isempty(paths) && error("missing $pattern in $log")
    all(p->isfile(p) && !islink(p),paths) || error("invalid log file")
    paths
end
# The result of `f`, or nothing for data that cannot be read.
function attempt(f)
    try
        f()
    catch e
        e isa Union{ArgumentError,ErrorException,KeyError,MethodError,TypeError} || rethrow()
        nothing
    end
end
function logrows(f,path,header)
    lines = readlines(path)
    !isempty(lines) && first(lines)==header || error("unexpected header in $path")
    n = count(==(','),header)+1
    rows = map(@view lines[2:end]) do line
        x = split(line,',')
        length(x)==n ? attempt(()->f(x)) : nothing
    end
    filter(!isnothing,rows),count(isnothing,rows)
end
function record_time(path,s)
    dt = timestamp(s)
    endswith(first(splitext(path)),Dates.format(dt,"yyyy-mm")) || error("timestamp outside the month of $path")
    C.hours(dt)
end
function valid_window(t,name,w)
    issued,a,b = C.datetime.((t,w.a,w.b))
    issued<=a && Hour(24)-Minute(1)<=b-a<=Hour(48)+Minute(1) || return false
    if startswith(name,"day ")
        i = findfirst(==(name),ISSUES.daily)
        return !isnothing(i) && a==issued+Day(i-1) && b==issued+Day(i)
    end
    !isempty(name) && starttime(name)<=issued
end
# One line of an outlook, the time of issue, the name of the window, the
# state of the catalogue and the window with its odds.
function outlook_row(path,x)
    t,name,status = record_time(path,x[1]),String(x[2]),String(x[12])
    status in ("ok","quiet","stale","partial","unavailable") || return nothing
    p = Tuple(parse.(Float64,x[5:8]))
    all(v->0<=v<=1,p) && issorted(p;rev=true) || return nothing
    w = Logged(hours(x[3]),hours(x[4]),p)
    valid_window(t,name,w) ? (;t,name,status,w) : nothing
end
function state_row(path,x)
    dst,field,speed,south,ions,y,r = map(v->isempty(v) ? NaN : parse(Float64,v),x[3:9])
    C.EarthState(;dst,field,wind_speed=speed,southward=south,ions,yearly_field=y,storm_share=r)
    record_time(path,x[1]) => WindState((-dst,r,y,field,speed,speed*south*1e-3,ions))
end
# All outlooks in the order of their issue, the states behind them and the
# numbers of unreadable lines. A service that was started again can issue an
# outlook twice for the same time. The later one counts.
function outlooks(log)
    data = Dict{Float64,Outlook}()
    states = Dict{Float64,WindState}()
    lost = [0,0]
    for path in files_in(log,r"^outlooks_\d{4}-\d\d\.csv$")
        rows,n = logrows(x->outlook_row(path,x),path,LOG_FIELDS)
        lost[1] += n
        for (;t,name,status,w) in rows
            o = get!(()->Outlook(t,status,String[],Dict{String,Logged}()),data,t)
            haskey(o.windows,name) || push!(o.names,name)
            o.windows[name] = w
        end
    end
    for path in files_in(log,r"^outlook_states_\d{4}-\d\d\.csv$";optional=true)
        rows,n = logrows(x->state_row(path,x),path,STATE_FIELDS)
        lost[2] += n
        foreach(((t,s),)->(states[t]=s),rows)
    end
    (;offers=sort!(collect(values(data));by=o->o.t),states,lost=(;outlooks=lost[1],states=lost[2]))
end
starttime(name) = timestamp(first(name,19))
function select_windows(outlooks,first,stop)
    times = [o.t for o in outlooks]
    issorted(times) && allunique(times) || error("unordered issue times")
    prior(t) = outlooks[searchsortedlast(times,t)]
    chosen = Selection[]
    launches,days = Set{String}(),Set{Date}()
    for o in outlooks
        o.t>=stop && break
        for name in o.names
            startswith(name,"day ") && continue
            t = C.hours(starttime(name))
            t<=o.t || error("launch postdates its outlook")
            (t<first || name in launches) && continue
            push!(launches,name)
            w = o.windows[name]
            w.a>o.t && w.b<stop || continue
            # Day before includes exactly twelve hours. Opening is strictly earlier.
            opening = outlooks[searchsortedfirst(times,w.a)-1]
            for (issue,source) in zip(EVENT_ISSUES,(o,prior(max(o.t,w.a-12)),opening))
                push!(chosen,Selection(:realtime,name,issue,source,w,issue=="launch"))
            end
        end
        d = Date(C.datetime(o.t))
        (d in days || o.t<first) && continue
        push!(days,d)
        for issue in ISSUES.daily
            w = get(o.windows,issue,nothing)
            !isnothing(w) && w.b<stop && push!(chosen,Selection(:daily,string(d),issue,o,w,true))
        end
    end
    chosen
end

struct Change
    t::Float64
    list::String
    name::String
    entry::Union{Nothing,Entry}
    reset::Bool
end
# The changes of the catalogue in the order of time, the number of unreadable
# lines, and remarks about lists that were missing when a month began. Lines
# with the same time keep their order, so that the later one counts.
function changes(log)
    rows,lost,remarks = Change[],0,String[]
    for path in files_in(log,r"^catalogue_\d{4}-\d\d\.jsonl$")
        earlier = Set(x.list for x in rows if !x.reset)
        begun = Dict{String,Float64}()
        start = latest = -Inf
        setback = false
        for line in readlines(path)
            x = attempt(()->JSON.parse(line;dicttype=Entry))
            head = x isa Entry ? attempt(()->(x["list"],record_time(path,x["asked"]))) : nothing
            if isnothing(head) || !(first(head) in LISTS)
                lost += 1
                continue
            end
            k,t = head
            start = isfinite(start) ? start : t
            setback |= t<latest
            latest = max(latest,t)
            # The first answer of a month is written in full for each list.
            # What it does not repeat is not on file any more.
            if !haskey(begun,k)
                begun[k] = t
                push!(rows,Change(t,k,"",nothing,true))
            end
            get(x,"empty",false)===true && continue
            id,entry = get(x,"id",nothing),get(x,"entry",nothing)
            if id isa String && !isempty(strip(id)) && (isnothing(entry) || usable(k,entry))
                push!(rows,Change(t,k,id,entry,false))
            else
                lost += 1
            end
        end
        for k in LISTS[1:2]
            get(begun,k,Inf)>start || continue
            stop = haskey(begun,k) ? "until $(Dates.format(C.datetime(begun[k]),"yyyy-mm-dd HH:MM"))" : "in the whole month"
            known = k in earlier ? "the entries of the month before are used" : "its entries are unknown"
            push!(remarks,"$(basename(path)): the list of $k could not be read $stop; $known")
        end
        setback && push!(remarks,"$(basename(path)): the clock of the service was set back")
    end
    !isempty(rows) || error("empty catalogue record")
    sort!(rows;by=x->x.t,alg=MergeSort),lost,remarks
end
# Whether names, times and numbers of a recorded entry can be read.
function usable(list,entry)
    entry isa Entry || return false
    lists = startswith(list,"analyses") ? ([entry],Entry[]) : (Entry[],[entry])
    !isnothing(attempt(()->catalogue([id=>starttime(id) for id in ids_of(entry)],lists...;logged=true)))
end
function ids_of(x)
    if haskey(x,"associatedCMEID")
        id = record_label(x["associatedCMEID"])
        isnothing(id) && error("unidentified CME analysis in service log")
        return [id]
    end
    ids = String[]
    for c in something(x["cmeInputs"],())
        id = simulation_input_id(c;logged=true)
        !isnothing(id) && push!(ids,id)
    end
    ids
end
function snapshot(lists,t)
    function readlists(a,b)
        names = unique([id for entries in (a,b) for x in values(entries) for id in ids_of(x)])
        starts = [id=>starttime(id) for id in names]
        # Match the live reader's order for repeated simulation IDs.
        runs = [r for r in values(b) if !isempty(ids_of(r))]
        sort!(runs;by=r->completion(r["modelCompletionTime"]),alg=MergeSort)
        cat = catalogue(starts,collect(values(a)),runs;seen=cutoff(t),logged=true)
        cat.skipped==0 || error("unreadable analysis in service log")
        cat
    end
    a,b = lists["analyses"],lists["simulations"]
    nearby = readlists(a,b)
    if isempty(nearby.order) || isempty(a) || (isempty(b) && C.simulations_down(nearby.events,cutoff(t)))
        function complete(k)
            far = filter(pair->any(id->C.hours(starttime(id))>=t-216,ids_of(last(pair))),lists[k*"_60"])
            merge(far,lists[k])
        end
        return readlists(complete("analyses"),complete("simulations"))
    end
    nearby
end
function replay_inputs(chosen,states,events,m)
    held = Dict(k=>Dict{String,Entry}() for k in LISTS)
    prepared = Dict{Float64,Tuple{WindState,Vector{Pair{String,Cloud}},Bool}}()
    j = 1
    for t in sort(unique(f.source.t for f in chosen))
        while j<=length(events) && events[j].t<=t
            e = events[j]
            records = held[e.list]
            if e.reset
                empty!(records)
            elseif isnothing(e.entry)
                delete!(records,e.name)
            else
                records[e.name] = e.entry
            end
            j+=1
        end
        cat = snapshot(held,t)
        archived = windstate(m,t)
        values = get(states,t,archived)
        state = merge(values,(;yearly_field=known(values.yearly_field,archived.yearly_field),
                             storm_share=known(values.storm_share,archived.storm_share)))
        prepared[t] = (state,underway(cat,t),C.simulations_down(cat.events,cutoff(t)))
    end
    out,down = Window[],Bool[]
    for f in chosen
        t = f.source.t
        state,cmes,missing = prepared[t]
        push!(out,window(m,t,f.window.a,f.window.b,state,cmes,f.issue,f.id;archived=false))
        push!(down,missing)
    end
    out,down
end

function replay(m,log,first,stop)
    (;offers,states,lost) = outlooks(log)
    chosen = select_windows(offers,hours(first),hours(stop))
    !isempty(chosen) || error("no eligible forecast windows")
    events,unread,remarks = changes(log)
    rows,down = replay_inputs(chosen,states,events,m)
    ok = findall(w->isfinite(w.depth),rows)
    # What the reader of the results has to know about the record
    account = ["outlooks"=>length(offers), "unreadable_lines_of_outlooks"=>lost.outlooks,
        "unreadable_lines_of_states"=>lost.states, "unreadable_lines_of_the_catalogue"=>unread,
        "windows"=>length(rows), "windows_without_outcome"=>length(rows)-length(ok),
        "windows_with_recorded_state"=>count(f->haskey(states,f.source.t),chosen),
        "windows_with_incomplete_catalogue"=>count(f->f.source.status in ("partial","unavailable"),chosen),
        "openings_with_an_outlook_older_than_3_hours"=>count(f->f.issue=="opening" && f.window.a-f.source.t>3,chosen),
        ("windows_without_$k"=>count(w->isnan(w.state[k]),rows) for k in (:dst,:field,:speed,:electric,:ions,:yearly_field))...]
    foreach(((k,n),)->println(rpad(replace(k,'_'=>' '),46),n),account)
    foreach(println,remarks)
    !isempty(ok) || error("no SYM-H outcomes")
    rows,chosen,down = rows[ok],chosen[ok],down[ok]
    predictions = Dict{String,Matrix{Float64}}()
    for version in ("1","2","2.1")
        p = parameters(frozen(version),version)
        predictions["version $version"] = stack(i->odds(p,design(rows[i];version,down=down[i],live=true)),eachindex(rows);dims=1)
    end
    (;rows,chosen,down,predictions,record=merge(Dict{String,Any}(account),Dict("remarks"=>remarks)))
end
function save_replay(result,folder)
    (;rows,chosen,down,predictions) = result
    open(joinpath(folder,"replay.csv"),"w") do io
        println(io,"kind,id,issue,t,opens,closes,depth,status,simulations_down,announced50,announced100,version,p30,p50,p75,p100,p150,p200,p300")
        for (i,f) in pairs(chosen),v in ("1","2","2.1")
            x = rows[i]
            announced = f.announced ? f.window.probabilities[1:2] : ("","")
            id = replace(f.id,"\""=>"\"\"")
            println(io,join((f.kind,"\"$id\"",f.issue,x.t,x.opens,x.closes,x.depth,f.source.status,down[i],
                             announced...,v,predictions["version $v"][i,:]...),','))
        end
    end
    for (j,k) in ((1,2),(2,4))
        a = [100abs(f.window.probabilities[j]-predictions["version 2.1"][i,k]) for (i,f) in pairs(chosen) if f.announced]
        isempty(a) || @printf("computed minus announced odds at %3d nT: median %.2f, 95 %% below %.2f, largest %.2f points in %d windows\n",
                              DEPTHS[k],median(a),quantile(a,.95),maximum(a),length(a))
    end
end

# Write a synthetic service record from the historical catalogue. Corrections
# made after issue cannot be undone in this exercise. It tests the readers only.
stamp(t) = Dates.format(C.datetime(t),dateformat"yyyy-mm-ddTHH:MM:SS.sss")
function logline(path,fields,values)
    new = !ispath(path)
    open(path,"a") do io
        new && println(io,fields)
        println(io,join(values,','))
    end
end
# Build an exact half-open schedule in the service's millisecond units.
# In particular a half-hour rehearsal includes the last 23:30 issue.
function rehearsal_times(first,stop,step)
    first<stop || error("rehearsal dates must increase")
    step isa Real && !(step isa Bool) || error("invalid rehearsal step")
    ms = Float64(step)*3_600_000
    isfinite(ms) && 1<=ms<=2.0^53 && abs(ms-round(ms))<=2eps(ms) ||
        error("rehearsal step must be a positive whole number of milliseconds")
    start = DateTime(first)
    last = Dates.value(DateTime(stop)-start)-1
    (C.hours(start+Millisecond(t)) for t in 0:round(Int,ms):last)
end
function rehearse(raw,m,first,stop,folder;step=1)
    schedule = rehearsal_times(first,stop,step)
    records = Tuple{String,String,Float64,Float64,Entry}[]
    for k in ("analyses","simulations"),d in months(max(FIRST,first-Month(1)),stop)
        for x in entries(catalogpath(raw,Symbol(k),d),Symbol(k))
            ids = ids_of(x)
            isempty(ids) && continue
            t = k=="analyses" ? hours(x["submissionTime"]) : C.hours(completion(x["modelCompletionTime"]))
            start = maximum(id->C.hours(starttime(id)),ids)
            push!(records,(k,bytes2hex(sha256(JSON.json(x;sort_keys=true))),t,start,x))
        end
    end
    p = parameters(frozen("2.1"))
    previous = Set{Tuple{String,String}}()
    mkpath(folder)
    for t in schedule
        held = Dict(k=>Dict{String,Entry}() for k in LISTS)
        for (k,id,when,start,x) in records
            when<=t && start>=24*(floor(t/24)-9) && (held[k][id]=x)
        end
        tname = stamp(t)
        month = tname[1:7]
        path = joinpath(folder,"catalogue_$month.jsonl")
        fresh = !ispath(path)
        fresh && empty!(previous)
        current = Set((k,name) for k in LISTS for name in keys(held[k]))
        open(path,"a") do io
            for k in LISTS[1:2]
                fresh && isempty(held[k]) && println(io,JSON.json((asked=tname,list=k,empty=true)))
            end
            for (k,name) in sort!(collect(symdiff(current,previous)))
                x = (asked=tname,list=k,id=name,entry=get(held[k],name,nothing))
                println(io,JSON.json(x;sort_keys=true))
            end
        end
        previous = current
        cat = snapshot(held,t)
        s = windstate(m,t)
        cmes = underway(cat,t)
        down = C.simulations_down(cat.events,cutoff(t))
        windows = [("day $k",t+24(k-1),t+24k) for k in 1:3]
        for (name,c) in cmes
            (c.margin>=0 || c.hit) || continue
            eta = arrival(c.arrival_speed,c.arrival_run)
            eta+36>t || continue
            a = max(t,eta-12)
            push!(windows,(name,a,max(eta+36,a+24)))
        end
        for (name,a,b) in windows
            w = window(m,t,a,b,s,cmes,"",name;archived=false)
            values = odds(p,design(w;down),(50.,100.,200.,300.))
            text = map(v->@sprintf("%.4f",v),values)
            logline(joinpath(folder,"outlooks_$month.csv"),LOG_FIELDS,
                    (tname,name,stamp(a),stamp(b),text...,"","","","ok","","","",""))
        end
        state = (-s.dst,s.field,s.speed,s.electric/s.speed*1000,s.ions,s.yearly_field,s.storm_share)
        text = map(v->isfinite(v) ? @sprintf("%.6g",v) : "",state)
        logline(joinpath(folder,"outlook_states_$month.csv"),STATE_FIELDS,(tname,"",text...))
    end
end

function log_inventory(log)
    Dict(name=>filehash(joinpath(log,name)) for name in readdir(log)
         if occursin(r"^(catalogue|outlooks|outlook_states)_\d{4}-\d\d\.(jsonl|csv)$",name))
end
function audit_record(raw,first,stop,out;log=nothing,step=1)
    FIRST<=first<stop && day(first)==day(stop)==1 || error("choose increasing month boundaries")
    if isnothing(log)
        rehearsal_times(first,stop,step)
    else
        step==1 || error("step applies to a rehearsal only")
    end
    files = inventory(raw,stop)
    publish(out) do tmp
        m = measurements(raw,stop)
        record = isnothing(log) ? joinpath(tmp,"log") : log
        if isnothing(log)
            rehearse(raw,m,first,stop,record;step)
        end
        before = log_inventory(record)
        result = replay(m,record,first,stop)
        save_replay(result,tmp)
        before==log_inventory(record) && files==inventory(raw,stop) || error("changed sources during replay")
        checksums(joinpath(tmp,"record.sha256"),before)
        checksums(joinpath(tmp,"inputs.sha256"),files)
        open(joinpath(tmp,"run.toml"),"w") do io
            settings = Dict{String,Any}("first"=>string(first),"through_exclusive"=>string(stop),
                    "command"=>(isnothing(log) ? "rehearse" : "replay"),"julia"=>string(VERSION),"record"=>result.record)
            step!=1 && (settings["rehearsal_step_hours"]=Float64(step))
            TOML.print(io,settings;sorted=true)
        end
    end
end
