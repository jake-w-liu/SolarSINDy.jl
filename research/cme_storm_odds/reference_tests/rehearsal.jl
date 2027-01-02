function service_odds(model,m,cat,w,down)
    s = w.state
    past = C.HourlySeries(C.datetime(m.hourly.dst.first),m.hourly.dst.v)
    state = C.EarthState(;dst=-s.dst,field=s.field,wind_speed=s.speed,southward=s.electric/s.speed*1000,
                         ions=s.ions,yearly_field=s.yearly_field,storm_share=s.storm_share,past_dst=past)
    f = C.forecast(model,state,cat.events,C.datetime(w.t),C.datetime(w.opens),C.datetime(w.closes);
                   about=w.id==NAME ? NAME : nothing,simulations_running=!down)
    [C.storm_odds(f,y) for y in (30.,50.,75.,100.,150.,200.,300.)]
end
function rehearsal_checks(raw,m,cat)
    @testset "rehearsal" begin
        mktempdir() do folder
            log = joinpath(folder,"log")
            R.rehearse(raw,m,MAY,STOP,log;step=3)
            offers,states,lost = R.outlooks(log)
            @test length(offers)==31*8 && lost==(;outlooks=0,states=0)
            @test sort(collect(keys(states)))==[o.t for o in offers]
            events,unread,remarks = R.changes(log)
            @test unread==0 && isempty(remarks)
            @test Set(x.list for x in events if x.reset)==Set(["analyses","simulations"])
            @test all(x->x.t==R.hours(MAY),filter(x->x.reset,events))
            result = R.replay(m,log,MAY,STOP)
            (;rows,chosen,down,predictions,record) = result
            @test length(rows)==3+30+29+28
            @test record["outlooks"]==248 && record["windows"]==record["windows_with_recorded_state"]==90
            @test all(k->record[k]==0,("unreadable_lines_of_outlooks","unreadable_lines_of_states","unreadable_lines_of_the_catalogue",
                                       "windows_without_outcome","windows_with_incomplete_catalogue","windows_without_field"))
            @test [count(w->w.issue=="day $k",rows) for k in 1:3]==[30,29,28]
            own = filter(w->w.id==NAME,rows)
            @test getfield.(own,:issue)==["launch","day before","opening"]
            @test [C.datetime(w.t) for w in own]==[DateTime(2010,5,8,9),DateTime(2010,5,10,3),DateTime(2010,5,10,15)]
            @test count(f->f.announced,chosen)==length(rows)-2
            discrepancy = [abs(f.window.probabilities[j]-predictions["version 2.1"][i,k])
                           for (i,f) in pairs(chosen) if f.announced for (j,k) in enumerate((2,4,6,7))]
            @test maximum(discrepancy) <= 5.1e-5
            # Independent check against the executable service with the raw
            # catalogue. Comparing just writer and reader could hide a common
            # error in the research probability formula.
            for v in FORMS
                model = C.load_model(R.frozen(v))
                expected = stack(i->service_odds(model,m,cat,rows[i],down[i]),eachindex(rows);dims=1)
                @test maximum(abs.(expected.-predictions["version $v"])) < 1e-10
            end
            R.save_replay(result,folder)
            saved = CSV.File(joinpath(folder,"replay.csv");ntasks=1)
            @test length(saved)==3length(rows)
            @test count(ismissing,saved.announced50)==6
            @test count(ismissing,saved.announced100)==6
        end
    end
    @testset "missing_simulations_are_noticed" begin
        function down(n,margin,age,last)
            events = C.CME[]
            for i in 1:n+1
                start = ISSUE_DT-Hour(i>n ? 240 : age)
                t21 = start+Hour(5)
                width = C.earth_angle(0.,40.,t21)+margin
                fit = C.ConeFit(start+Hour(1),500.,0.,40.,width,t21)
                runs = i>n ? [C.Simulation(ISSUE_DT+Hour(last))] : C.Simulation[]
                push!(events,C.CME(string(i),start,[fit],runs))
            end
            C.simulations_down(events,ISSUE_DT)
        end
        @test down(1,5,25,-26)
        @test !down(1,5,25,-24)
        @test !down(1,5,23,-26)
        @test !down(1,-5,25,-26)
        @test down(5,-5,25,-97)
        @test !down(5,-5,25,-95)
        @test !down(4,-5,25,-97)
        @test down(5,-5,24,-96)
        @test !down(5,-5,96,-97)
        @test !down(1,5,25,-25)
    end
end
