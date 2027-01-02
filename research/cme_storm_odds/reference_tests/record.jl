const OUTLOOK_HEADER = "issued,window,opens,closes,odds_50,odds_100,odds_200,odds_300,low_nt,median_nt,high_nt,catalogue,speed_km_s,degrees_inside_cone,chance_to_reach,arrival"
const STATE_HEADER = "issued,model,dst,field,wind_speed,southward,ions,yearly_field,storm_share"
change(asked,list,id,entry) = (;asked,list,id,entry)
change(asked,list,id) = (;asked,list,id)
function log_events(folder,lines,month="2010-05")
    open(joinpath(folder,"catalogue_$month.jsonl"),"w") do io
        for x in lines
            println(io,JSON.json(x))
        end
    end
end
function write_outlook(io,t,name,a,b)
    println(io,"$t,$name,$a,$b,0.4,0.2,0.1,0.05,-90,-40,-10,ok,,,,")
end
function write_daily(io,t)
    for k in 1:3
        write_outlook(io,t,"day $k",t+Day(k-1),t+Day(k))
    end
end

# Inspect the raw snapshot even for CMEs that are too old to enter a window.
# At the first answer of each list in a month its old contents expire.
function asof(events,stamp)
    t = R.hours(stamp)
    held = Dict(k=>Dict{String,R.Entry}() for k in R.LISTS)
    for event in events
        event.t>t && break
        list = held[event.list]
        if event.reset
            empty!(list)
        elseif isnothing(event.entry)
            delete!(list,event.name)
        else
            list[event.name] = event.entry
        end
    end
    R.snapshot(held,t)
end

function catalogue_checks()
    @testset "record_of_the_catalogue" begin
        mktempdir() do folder
            a = analysis(1,1,"2010-05-08T09:00Z",600.,40.)
            b = analysis(1,1,"2010-05-08T09:00Z",800.,40.)
            run = simulation(1,"2014-06-08T10:00Z","2010-05-11T01:42Z")
            may = Any[change("2010-05-08T09:30:00","analyses","a",a),
                      change("2010-05-08T15:30:00","simulations","r",run),
                      change("2010-05-09T10:00:00","analyses","b",b),
                      change("2010-05-09T10:00:00","analyses","a")]
            log_events(folder,may)
            # June begins with an answer for the analyses. The simulations can
            # be read again only at noon, and there are none.
            log_events(folder,[change("2010-06-01T00:00:00","analyses","b",b),
                               (asked="2010-06-01T12:00:00",list="simulations",empty=true)],"2010-06")
            events,lost,remarks = R.changes(folder)
            notes = ["catalogue_2010-05.jsonl: the list of simulations could not be read until 2010-05-08 15:30; its entries are unknown",
                     "catalogue_2010-06.jsonl: the list of simulations could not be read until 2010-06-01 12:00; the entries of the month before are used"]
            @test lost==0 && remarks==notes
            function known(text)
                t = DateTime(text)
                c = get(asof(events,text).byname,NAME,nothing)
                isnothing(c) && return nothing,nothing
                cone,sim = C.cone_at(c,t),C.simulation_at(c,t)
                (isnothing(cone) ? nothing : cone.speed,isnothing(sim) ? nothing : sim.arrival)
            end
            arrival = DateTime(2010,5,11,1,42)
            @test known("2010-05-08T09:29") == (nothing,nothing)
            @test known("2010-05-08T09:30") == (600,nothing)
            @test known("2010-05-08T15:30") == (600,arrival)
            @test known("2010-05-09T10:00") == (800,arrival)
            @test known("2010-06-01T11:59") == (800,arrival)
            @test known("2010-06-01T12:00") == (800,nothing)
            @test [C.datetime(x.t) for x in events if x.list=="simulations" && x.reset] ==
                [DateTime(2010,5,8,15,30),DateTime(2010,6,1,12)]
            # An entry without a number or a time cannot be used. It is counted,
            # and the record stays as it was without this entry.
            bad = Any[merge(a,R.Entry("speed"=>"fast","link"=>nothing)),merge(a,R.Entry("submissionTime"=>"soon")),
                      merge(a,R.Entry("associatedCMEID"=>"CME-001")),R.Entry(),"text",
                      merge(run,R.Entry("modelCompletionTime"=>nothing)),merge(run,R.Entry("cmeInputs"=>5))]
            for (i,x) in pairs(bad)
                push!(may,change("2010-05-09T12:00:00",i<6 ? "analyses" : "simulations","x$i",x))
            end
            log_events(folder,may)
            path = joinpath(folder,"catalogue_2010-05.jsonl")
            # Lines that were cut, and a line of an unknown list
            whole = read(path,String)
            write(path,whole*first(split(whole,'\n'))[1:end-1]*"\n\n{\"asked\":\"2010-05-09T12:\n"*
                       JSON.json(change("2010-05-09T12:00:00","shocks","s",run))*"\n"*
                       JSON.json(change("2010-06-09T12:00:00","analyses","later",a))*"\n")
            damaged,lost,remarks = R.changes(folder)
            @test lost==length(bad)+5 && remarks==notes
            @test length(damaged)==length(events) && all(((x,y),)->isequal((x.t,x.list,x.name,x.entry,x.reset),
                (y.t,y.list,y.name,y.entry,y.reset)),zip(damaged,events))
        end
    end
    @testset "second_search_of_the_catalogue" begin
        mktempdir() do folder
            old = "2010-04-20T00:00:00-CME-001"
            a = analysis(1,1,"2010-05-08T09:00Z",600.,40.)
            b = analysis(1,1,"2010-05-08T09:00Z",900.,40.)
            run = simulation(1,"2010-05-08T10:00Z","2010-05-11T01:42Z")
            late = merge(analysis(1,1,"2010-04-20T09:00Z",700.,40.),R.Entry("associatedCMEID"=>old))
            t = "2010-05-08T09:30:00"
            # The first answer is empty only on the two primary channels.
            lines = [(asked=t,list="analyses",empty=true),(asked=t,list="simulations",empty=true),
                     change(t,"analyses_60","a",a),change(t,"analyses_60","o",late),change(t,"simulations_60","r",run),
                     change("2010-05-08T12:00:00","analyses","b",b),change("2010-05-08T15:00:00","simulations","r",run),
                     change("2010-05-09T12:00:00","analyses","b"),change("2010-05-09T12:00:00","simulations","r"),
                     change("2010-05-09T18:00:00","analyses_60","a"),change("2010-05-09T18:00:00","simulations_60","r")]
            log_events(folder,lines)
            events,lost,remarks = R.changes(folder)
            @test lost==0 && isempty(remarks)
            function known(text)
                found = asof(events,text).byname
                @test all(==(NAME),keys(found))
                isempty(found) && return nothing
                c = found[NAME]
                (sort(getfield.(c.cones,:speed)),length(c.runs))
            end
            @test isnothing(known("2010-05-08T09:29"))
            @test known("2010-05-08T09:30")==([600.,600.],1)
            @test known("2010-05-08T12:00")==([900.],0)
            @test known("2010-05-08T15:00")==([600.,900.],1)
            @test known("2010-05-09T12:00")==([600.,600.],1)
            @test isnothing(known("2010-05-09T18:00"))
            # A service that was started again can ask twice for the same time.
            # The later answer counts. An empty one before it changes nothing.
            log_events(folder,[(asked=t,list="analyses_60",empty=true);lines])
            repeated,lost,_ = R.changes(folder)
            @test lost==0 && isequal(asof(repeated,"2010-05-08T09:30").byname[NAME].cones,asof(events,"2010-05-08T09:30").byname[NAME].cones)
            log_events(folder,[change(t,"analyses","a",a),change(t,"analyses","a"),change(t,"analyses","b",b),(asked=t,list="simulations",empty=true)])
            @test only(asof(first(R.changes(folder)),"2010-05-08T09:30").byname[NAME].cones).speed==900.
            # A clock that is set back leaves the lines in the order of their times.
            log_events(folder,[change(t,"analyses","b",b),(asked=t,list="simulations",empty=true),
                               change("2010-05-08T18:00:00","analyses","b"),change("2010-05-08T12:00:00","analyses","a",a)])
            events,lost,remarks = R.changes(folder)
            @test lost==0 && issorted(getfield.(events,:t))
            @test only(remarks)=="catalogue_2010-05.jsonl: the clock of the service was set back"
            @test sort(getfield.(asof(events,"2010-05-08T12:00").byname[NAME].cones,:speed))==[600.,900.]
            @test only(asof(events,"2010-05-08T18:00").byname[NAME].cones).speed==600.
        end
    end
end

function outlook_checks(m,cat)
    @testset "choice_of_the_forecasts" begin
        mktempdir() do folder
            path = joinpath(folder,"outlooks_2010-05.csv")
            late = "2010-05-08T02:00:00-CME-001"
            a = DateTime(2010,5,10,20,15)
            open(path,"w") do io
                println(io,OUTLOOK_HEADER)
                for i in 0:99
                    t = DateTime(2010,5,8,10)+Hour(i)
                    write_daily(io,t)
                    moved = a+Second(72i)
                    t<=moved && write_outlook(io,t,NAME,moved,moved+Day(2))
                    i>20 && write_outlook(io,t,late,t,t+Day(1))
                end
            end
            # The computer stopped while it wrote the last line.
            open(io->write(io,"2010-05-12T16:00:00,day"),path,"a")
            offers,_,lost = R.outlooks(folder)
            @test lost.outlooks==1 && length(offers)==100
            chosen = R.select_windows(offers,R.hours(MAY),R.hours(STOP))
            rows = filter(f->f.kind==:realtime,chosen)
            @test length(rows)==3
            @test all(f->f.id==NAME && f.window.a==C.hours(a) && f.window.b==C.hours(a)+48,rows)
            @test [f.issue for f in rows]==["launch","day before","opening"]
            @test [C.datetime(f.source.t) for f in rows]==[DateTime(2010,5,8,10),DateTime(2010,5,10,8),DateTime(2010,5,10,20)]
            @test [f.announced for f in rows]==[true,false,false]
            @test rows[1].window.probabilities==(.4,.2,.1,.05)
            days = filter(f->f.kind==:daily,chosen)
            @test length(days)==15
            @test [C.datetime(f.source.t) for f in days if f.issue=="day 1"]==
                [DateTime(2010,5,8,10);DateTime.(Date(2010,5,9):Day(1):Date(2010,5,12))]
            # An outlook that lost one of its lines keeps the others.
            lines = readlines(path)
            k = findfirst(startswith("2010-05-10T00:00:00,day 2,"),lines)
            lines[k] = lines[k][1:40]
            write(path,join(lines,'\n'))
            offers,_,lost = R.outlooks(folder)
            @test lost.outlooks==2
            torn = R.select_windows(offers,R.hours(MAY),R.hours(STOP))
            @test [f.issue for f in torn if f.id=="2010-05-10"]==["day 1","day 3"]
            @test length(torn)==length(chosen)-1
        end
    end
    @testset "window_from_the_record" begin
        mktempdir() do folder
            log_events(folder,[change("2010-05-08T09:30:00","analyses","a",analysis(1,1,"2010-05-08T09:00Z",600.,40.)),
                               change("2010-05-08T15:30:00","simulations","r",simulation(1,"2010-05-08T10:00Z","2010-05-11T01:42Z"))])
            w = R.Logged(OPENS,CLOSES,(.4,.2,.1,.05))
            source = R.Outlook(ISSUE,"ok",String[],Dict{String,R.Logged}())
            chosen = [R.Selection(:realtime,NAME,"opening",source,w,false)]
            replay,down = R.replay_inputs(chosen,Dict(),first(R.changes(folder)),m)
            raw = R.window(m,ISSUE,OPENS,CLOSES,R.windstate(m,ISSUE),R.underway(cat,ISSUE),"opening",NAME;archived=false)
            @test same_inputs(raw,only(replay)) && raw.depth==only(replay).depth
            @test only(raw.clouds).own
            @test !only(down)
        end
    end
    @testset "state_from_the_record" begin
        mktempdir() do folder
            times = [DateTime(2010,5,9,18)+Minute(i) for i in (0,30,60)]
            open(joinpath(folder,"outlooks_2010-05.csv"),"w") do io
                println(io,OUTLOOK_HEADER)
                foreach(t->write_daily(io,t),times)
            end
            offers,states = R.outlooks(folder)
            @test isempty(states)
            path = joinpath(folder,"outlook_states_2010-05.csv")
            text = STATE_HEADER*"\n"*
                   "2010-05-09T18:00:00,0f78c5bc38,-35.5,9.25,500,4,0.75,,\n"*
                   "2010-05-09T18:30:00,0f78c5bc38,-36,,510,,,5.25,0.04\n"
            write(path,replace(text,"southward"=>"bz"))
            @test_throws "unexpected header" R.outlooks(folder)
            # A cut line, a time and a number that cannot be read, an impossible field
            write(path,text*"2010-05-09T19:00:00,0f78c5bc38,-36,9\nyesterday,0f78c5bc38,-36,9,500,4,.75,5.5,.04\n"*
                       "2010-05-09T19:00:00,0f78c5bc38,-36,9,fast,4,.75,5.5,.04\n2010-05-09T19:00:00,0f78c5bc38,-36,900,500,4,.75,5.5,.04\n")
            _,states,lost = R.outlooks(folder)
            @test length(states)==2 && lost==(;outlooks=0,states=4)
            chosen = [R.Selection(:daily,"2010-05-09","day 1",o,o.windows["day 1"],true) for o in offers]
            replay,_ = R.replay_inputs(chosen,states,R.Change[],m)
            archive = [R.windstate(m,C.hours(t)) for t in times]
            @test abs(archive[1].field-9.25)>.1
            @test replay[1].state == R.WindState((35.5,archive[1].storm_share,archive[1].yearly_field,9.25,500.,2.,.75))
            @test isequal(replay[2].state,R.WindState((36.,.04,5.25,NaN,510.,NaN,NaN)))
            @test isequal(replay[3].state,archive[3])
        end
    end
end
