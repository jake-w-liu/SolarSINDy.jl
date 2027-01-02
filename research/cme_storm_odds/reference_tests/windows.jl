# The cases keep the names of the first tests of this fit. They exercise the readers and
# window builders on files prepared independently from their indexing code.
function window_checks(raw,m,cat,data)
    @testset "window_by_hand" begin
        w = forecast_window(m,cat)
        s = w.state
        @test (s.dst,s.field,s.speed,s.electric,s.ions) == (60.,8.,600.,2.4,1.)
        @test s.yearly_field ≈ (6731*5+2029*7)/8760 atol=1e-6
        @test s.storm_share ≈ 100/4296 atol=1e-9
        @test w.recurrence == 40
        @test w.depth == 123   # excludes both the minute before opening and the closing minute
        @test w.season ≈ cos(4pi*(132-81)/365.25) atol=1e-9
        c = only(w.clouds)
        @test c.arrival_speed ≈ C.hours(DateTime(2010,5,8,6))+69.3385 atol=.001
        @test c.arrival_run == C.hours(DateTime(2010,5,11,1,42))
        @test (c.speed,c.run,c.hit,c.glancing,c.own,c.age) == (600.,true,true,false,false,60.5)
        @test c.margin ≈ 30 atol=.05
        packed = only(forecast_window(m,cat;archived=true).clouds)
        @test packed.arrival_speed == Float32(c.arrival_speed)
        @test packed.arrival_run == Float32(c.arrival_run)
    end
    mktempdir() do folder
        other = invent(folder;wild=true)
        @testset "later_values_do_not_matter" begin
            future = R.measurements(other,STOP)
            changed = R.read_catalogue(other,STOP)
            @test same_inputs(forecast_window(m,cat),forecast_window(future,changed))
            # Confirm that the counterfactual really did change the sources.
            @test R.windstate(m,ISSUE+2) != R.windstate(future,ISSUE+2)
            @test R.underway(cat,ISSUE+2) != R.underway(changed,ISSUE+2)
        end
        @testset "stand_ins" begin
            for kind in ("mag","swepam","epam")
                write(joinpath(other,"ace","201005_ace_$(kind)_1h.txt"),R.NO_FILE)
            end
            s = R.windstate(R.measurements(other,STOP),ISSUE)
            @test (s.field,s.speed,s.dst) == (7.,450.,60.)
            @test s.electric ≈ 1.35
            @test isnan(s.ions)
        end
    end
    @testset "later_entries_are_not_seen" begin
        c = cat.byname[NAME]
        at(d) = DateTime("2010-05-"*d)
        @test isnothing(C.cone_at(c,at("08T08:59")))
        @test [C.cone_at(c,at(x)).speed for x in ("08T09:00","11T23:59","12T00:00")] == [600,600,1500]
        @test isnothing(C.simulation_at(c,at("08T14:59")))
        @test [C.simulation_at(c,at(x)).arrival for x in ("08T15:00","10T12:30","10T12:31")] ==
            at.(["11T01:42","11T01:42","11T20:00"])
        @test R.completion("2014-05-02T10:00Z") == DateTime(2014,5,2,11)
        @test R.completion("2014-01-02T10:00Z") == DateTime(2014,1,2,16)
    end
    @testset "choice_of_the_cone" begin
        entries = [(1,1,1,true,false),(2,1,2,false,false),(3,2,1,true,false),(4,3,1,true,true),(5,4,1,false,false)]
        fits = [C.ConeFit(ISSUE_DT+Hour(t),100n+v,0.,0.,40.,ISSUE_DT+Hour(5);
                          marked,shock_front=shock,analysis=n,version=v) for (t,n,v,marked,shock) in entries]
        e = C.CME("x",ISSUE_DT,fits)
        @test [C.cone_at(e,ISSUE_DT+Hour(i)).speed for i in 1:5] == [101,102,201,201,201]
    end
    @testset "odd_entries_are_left_out" begin
        x = catalogue_rows()
        a,r = x.analyses,x.simulations
        append!(a,[merge(a[1],Dict(k=>v)) for (k,v) in (("submissionTime",nothing),("submissionTime","soon"),("link",nothing))])
        push!(r,merge(r[1],Dict("simulationID"=>"odd","modelCompletionTime"=>nothing)),
                merge(r[1],Dict("simulationID"=>"odd 2","cmeInputs"=>[nothing])))
        paths = R.catalogpath.(raw,(:analyses,:simulations),MAY)
        original = read.(paths)
        try
            write.(paths,JSON.json.((a,r)))
            changed = @test_logs (:warn,r"Omitted unreadable DONKI") R.read_catalogue(raw,STOP)
            @test changed.skipped == 5
            before,after = forecast_window(m,cat),forecast_window(m,changed)
            @test same_inputs(before,after) && before.depth == after.depth
        finally
            write.(paths,original)
        end
        starts = [NAME=>DateTime(2010,5,8)]
        # A malformed member must invalidate the run before any member is inserted.
        mixed = merge(r[1],Dict("cmeInputs"=>[only(r[1]["cmeInputs"]),nothing]))
        bad = R.catalogue(starts,[],[mixed])
        @test bad.skipped==1 && isempty(bad.order) && isempty(bad.byname[NAME].runs)
        @test_throws ErrorException R.catalogue(starts,[a[4]],[];logged=true)
        @test_throws ErrorException R.catalogue(starts,[],[mixed];logged=true)
    end
    @testset "cmes_that_count" begin
        events = C.CME[]
        for (name,age,margin) in (("near",50,-39),("far",51,-41),("simulated",52,-41),("old",145,30))
            start = ISSUE_DT-Hour(age)
            t21 = start+Hour(5)
            angle = C.earth_angle(0.,60.,t21)
            fit = C.ConeFit(start+Hour(1),600.,0.,60.,angle+margin,t21)
            runs = name=="simulated" ? [C.Simulation(ISSUE_DT-Hour(40),ISSUE_DT+Hour(20))] : C.Simulation[]
            push!(events,C.CME(name,start,[fit],runs))
        end
        sort!(events;by=e->e.start)
        found = R.underway((order=events,times=[C.hours(e.start) for e in events]),ISSUE)
        @test first.(found) == ["simulated","near"]
        c = last(found[2])
        for (a,n) in ((OPENS-60.1,0),(OPENS-60,1),(OPENS-59.9,1),(CLOSES+47.9,1),(CLOSES+48,1),(CLOSES+48.1,0))
            moved = ["a CME"=>R.Cloud(a,(getfield(c,j) for j in 2:fieldcount(R.Cloud))...)]
            window(id) = R.window(m,ISSUE,OPENS,CLOSES,R.windstate(m,ISSUE),moved,"",id)
            @test length(window("").clouds) == n
            @test only(window("a CME").clouds).own
        end
    end
    @testset "first_forecast_of_a_cme" begin
        t = DateTime(2010,5,8)
        fit(h,n=1) = C.ConeFit(t+Minute(round(Int,60h)),600.,0.,0.,30.,t+Hour(2);analysis=n)
        runs = [C.Simulation(t+Hour(20)),C.Simulation(t+Hour(30),t+Hour(50))]
        for (cones,sim,delay) in (([fit(5),fit(200,2)],C.Simulation[],5),([fit(96.5)],C.Simulation[],12),
                                  ([fit(96.5)],reverse(runs),20),([fit(5)],[C.Simulation(t)],1))
            fixture = merge(cat,(byname=Dict(NAME=>C.CME(NAME,t,cones,sim)),))
            rows = R.Window[]
            R.selected!(rows,m,fixture,R.hours(STOP))
            @test first(rows).t == C.hours(t)+delay
        end
    end
    @testset "events_across_a_border" begin
        rows = R.Window[]
        # The native function has a fixed lower bound of 1 March 2010.
        for (name,start,opening) in (("early",Date(2010,2,27),Date(2010,3)),
                                     ("good",Date(2010,5,8),Date(2010,5,10)),
                                     ("across",Date(2022,12,28),Date(2022,12,31)))
            t,a = R.hours(start),R.hours(opening)
            R.events!(rows,m,cat,R.hours(Date(2024)),name,t,a,a+48,t+2,12)
        end
        @test getfield.(rows,:id) == fill("good",3)
        @test getfield.(rows,:t) == C.hours.([DateTime(2010,5,8,2),DateTime(2010,5,9,12),DateTime(2010,5,10)])
    end
    @testset "events_by_hand" begin
        t = C.hours(DateTime(2010,5,8,6))
        a = t+69.3385
        rt = data.realtime
        @test getfield.(rt,:issue) == ["launch","day before","opening"]
        @test all(w->abs(w.opens-(a-12))<=1e-3 && abs(w.closes-(a+36))<=1e-3,rt)
        @test maximum(abs.(getfield.(rt,:t) .- [t+3,a-24,a-12])) < 1e-3
        @test getfield.(rt,:depth) == fill(400.,3)
        # Ten-second numerical integration checks the analytic drag solution.
        distance,v,seconds = 21.5*695700.,600.,0
        while distance < 1.495978707e8
            v -= 2e-8*(v-400)*abs(v-400)*10
            distance += 10v
            seconds += 10
        end
        eta = t+seconds/3600
        @test length(data.catalogue)==3
        @test all(w->abs(w.opens-(eta-6))<=.02 && abs(w.closes-(eta+30))<=.02,data.catalogue)
        @test getfield.(data.daily[1:3],:issue)==["day 1","day 2","day 3"]
        @test all(w->w.closes<R.hours(STOP),data.daily)
        @test all(==(1),diff([floor((w.t-R.hours("2010-04-01"))/24) for w in data.daily[1:3:end]]))
    end
    @testset "windows_without_an_outcome" begin
        # Native training operates on unrounded windows in memory. The exported
        # table must still retain the two missing targets for the annual audit.
        rows = copy(data.random)
        for i in (4,5)
            w = rows[i]
            rows[i] = R.Window(w.t,w.opens,w.closes,NaN,w.season,w.recurrence,w.in_progress,
                               w.state,w.clouds,w.issue,w.id,w.start)
        end
        d = merge(data,(random=rows,))
        mktempdir() do folder
            R.tables(d,folder)
            saved = CSV.File(joinpath(folder,"random_windows.csv");ntasks=1)
            @test length(saved)==length(rows)
            @test findall(isnan,saved.depth) == [4,5]
            @test saved.t == getfield.(rows,:t)
        end
        retained = [w for w in rows if isfinite(w.depth)]
        training = R.training(d,R.CHOICES)
        @test length(training)==length(rows)-2+length(data.realtime)+length(data.catalogue)
        @test all(isfinite(o.u) for o in training)
        @test getfield.(training[eachindex(retained)],:u) == [log(max(w.depth,20)) for w in retained]
        @test R.shares(rows,"",R.CHOICES) == map(y->count(w->w.depth>y,retained)/length(retained),R.DEPTHS)
        # The annual refusal is checked with a complete synthetic year below.
    end
    @testset "periods" begin
        @test all(w->R.hours(Date(2010,3))<=w.t<w.closes<R.hours(STOP),data.random)
        # Exercise the overlap and extension of the schedule using only
        # synthetic timestamps. No archive or fitted model is used here.
        border = R.hours("2026-12-01")
        extended = R.build(m,cat,border+744).random
        times = [w.t for w in extended[1:4:end]]
        @test all(>(0),diff(times))
        @test count(>=(border),times) == length(0:12:744-127)
        @test first(filter(>=(border),times)) ≈ border+12*.08564916714362436 atol=1e-9
        @test first(filter(>=(R.CHOICES),times)) ≈ R.CHOICES+12*.08564916714362436 atol=1e-9
        @test isequal(getfield.(data.random,:t),getfield.(extended[eachindex(data.random)],:t))
    end
    @testset "small_formulas" begin
        @test C.decaying_storm(100.,0.,24.,24.) ≈ 100*(1-.5/(2.4exp(9.74/4.69)))^48 atol=1e-9
        @test C.decaying_storm(100.,0.,0.,24.) == 100
        @test C.decaying_storm(20.,8.,0.,24.) > 60
        d = 100.
        for e in (8.,7.36035)
            d += .5*(4.4*(e-.49)-d/(2.4exp(9.74/(4.69+e))))
        end
        @test C.decaying_storm(100.,8.,1.,0.) ≈ d atol=1e-4
        @test R.drag(400.) ≈ (1.495978707e8-21.5*695700)/400/3600 atol=1e-6
        @test R.drag(1500.) < R.drag(800.) < R.drag(400.)
        dates = DateTime.(["2010-03-06","2010-06-06","2010-09-08","2010-12-07"])
        @test maximum(abs.(C.sub_earth_latitude.(dates).-[-7.25,0,7.25,0])) < .2
        @test C.earth_angle(0.,90.,dates[2]) ≈ 90 atol=.1
        @test C.bent.([10.,20.,50.],Ref((20.,50.))) ≈ [10,20,20+30*(1-exp(-1))]
        @test R.hours(Date(2000,2)) == 744
    end
end
