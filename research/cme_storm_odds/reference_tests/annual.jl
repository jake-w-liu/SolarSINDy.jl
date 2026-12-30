function score_checks()
    @testset "scores" begin
        storms = repeat([1.,0.,0.,0.],50)
        ref = (.25 .- storms).^2
        time = collect(0:100:19900)
        for (loss,expected) in ((zero(ref),100.),(ref,0.),((0.5 .* storms .+ .125 .- storms).^2,75.))
            result = R.block_score(time,loss,ref,ref)
            @test result.skill==expected
            @test result.skill_interval==[expected,expected]
        end
        groups = reshape(repeat([0.,1.];inner=5000),:,1)
        outcome = Float64.([mod.(0:4999,10).==0;mod.(0:4999,5).==0])
        A,B = R.standardized(groups,reshape([0.,1.],:,1))
        @test maximum(abs.(R.logistic.(B*R.logistic_fit(A,outcome)).-[.1,.2])) < 1e-3

        # Native reports export the probabilities instead of printing a bin
        # table. Reconstruct the old bins from the CSV, then check the reported
        # skill by hand. Exactly 100 nT is not an exceedance.
        odds = [.04,.05,.3,.7,.9]
        depths = [120.,90.,101.,100.,200.]
        report = Dict{Symbol,Any}()
        for (kind,issues) in pairs(R.ISSUES)
            rows = R.Window[]
            for label in issues, y in depths
                w = situation(;depth=y)
                push!(rows,R.Window(w.t,w.opens,w.closes,y,w.season,w.recurrence,w.in_progress,w.state,w.clouds,label,"",0.))
            end
            scores = Dict(name=>fill(.5,length(rows),7) for name in R.METHODS)
            scores["version 2.1"] .= repeat(odds,3)
            report[kind] = (;rows,scores)
        end
        mktempdir() do folder
            R.save_scores(report,folder)
            function matching(r)
                r.kind=="realtime" && r.issue=="launch" && r.method=="version 2.1"
            end
            records = filter(matching,collect(CSV.File(joinpath(folder,"probabilities.csv");ntasks=1)))
            @test [r.p100 for r in records]==odds && [r.depth for r in records]==depths
            starts = [0.,.05,.1,.2,.3,.4,.5]
            bins = [filter(r->searchsortedlast(starts,r.p100)==i,records) for i in eachindex(starts)]
            @test [(length(v),count(r->r.depth>100,v)) for v in bins]==[(1,1),(1,0),(0,0),(0,0),(1,1),(0,0),(2,1)]
            skill = only(r for r in CSV.File(joinpath(folder,"skill.csv");ntasks=1) if matching(r) && r.depth=="100")
            @test skill.skill_percent ≈ 100*(1-sum(abs2,odds.-[1,0,1,0,1])/1.25)
        end
    end
end

# Everything below is synthetic. The long calendar exercises the full annual
# guard, including the original leap years and exclusions, without fitting.
const CHECK_DATE = Date(2026,12,1)
function make_field(turns)
    rng = Xoshiro(3)
    first = R.hours(CHECK_DATE)-365*24
    truth = cispi.(2 .* rand(rng,365*24))
    seen = truth.*cispi.(repeat(turns;inner=24)./180)
    shifted = [fill(ComplexF64(NaN,NaN),9);repeat(truth;inner=12);fill(ComplexF64(NaN,NaN),3)]
    field(x,rate) = (bz=R.Series(first,rate,real.(x)),by=R.Series(first,rate,imag.(x)))
    (ace=field(seen,1),five=field(shifted,12))
end
function direction_checks()
    @testset "turned_field" begin
        times = R.hours.(["2017-07-31T01:05","2017-07-31T01:07","2017-09-15T03:05","2017-09-15T03:07"])
        @test R.turned.(times) == [false,true,true,false]
        m = make_field([8<=i<11 ? 60. : 0. for i in 0:364])
        # Independent three-day dot products for the injected 60-degree turn.
        for (d,angle_deg) in ((3,0.),(9,60.),(15,0.))
            h = 24(d-1)+1:24(d+2)
            x = complex.(m.ace.bz.v[h],m.ace.by.v[h])
            bins = 10+12(first(h)-1):12:10+12(last(h)-1)
            y = complex.(m.five.bz.v[bins],m.five.by.v[bins])
            z = dot(y,x)/(norm(y)*norm(x))
            @test rad2deg(angle(z)) ≈ angle_deg atol=1e-6
            @test abs(z) ≈ 1. atol=1e-9
        end
        usual,wrong = R.field_direction(m,R.hours(CHECK_DATE))
        @test usual ≈ 1.
        @test wrong == collect(Date(2025,12,9):Day(1):Date(2025,12,11))
        for degrees in (0.,15.,35.)
            field = make_field([100<=i<140 ? degrees : 0. for i in 0:364])
            median_agreement,bad = R.field_direction(field,R.hours(CHECK_DATE))
            @test median_agreement ≈ 1.
            if degrees==35
                @test bad==collect(Date(2026,3,11):Day(1):Date(2026,4,19))
                @test (first(bad)-Day(1),last(bad)+Day(1))==(Date(2026,3,10),Date(2026,4,20))
            else
                @test isempty(bad)
            end
        end
    end
end

function year_measurements()
    t,stop = R.hours("2010-01-01"),R.hours(CHECK_DATE)
    hourly = [Float64(mod(i,55)-50) for i in 1:Int(stop-t)]
    merge(make_field(zeros(365)),(hourly=(dst=R.Series(t,1,hourly),),symh=R.Series(t,60,repeat(hourly;inner=60))))
end
function year_rows(;field=5.,ions=-.6,missing=false)
    rows = R.Window[]
    for d in Date(2010,12,10):Day(1):CHECK_DATE-Day(1)
        t = R.hours(d)
        s = R.WindState((15.,.03,6.,year(d)==2015 ? field : 5.,420.,0.,year(d)==2018 ? ions : -.6))
        y = missing && d==Date(2014,4,4) ? NaN : 35.
        push!(rows,R.Window(t,t,t+24,y,0.,10.,15.,s,[R.strong(t)],"","",NaN))
    end
    (;random=rows,daily=rows)
end
function year_catalogue(;lost=nothing,busy=nothing,number=11,unit=nothing)
    events = C.CME[]
    for d in Date(2010,6):Month(1):CHECK_DATE-Month(1)
        d==lost && continue
        for i in 1:(d==busy ? number : 3)
            t = DateTime(d)+Day(i-1)
            fit = C.ConeFit(t,500.,0.,0.,30.,t)
            runs = d==busy ? C.Simulation[] : [C.Simulation(t,t+Hour(66))]
            push!(events,C.CME("$d $i",t,[fit],runs))
        end
    end
    if !isnothing(unit)
        for i in 0:39
            t = DateTime(2026,3)+Hour(i)
            speed = 400. + 20i
            arrival = t+Millisecond(round(Int,1.495978707e8/speed*1000))
            fit = C.ConeFit(t,speed/unit,0.,0.,30.,t)
            push!(events,C.CME("travel $i",t,[fit],[C.Simulation(t,arrival)]))
        end
    end
    sort!(events;by=e->e.start)
    (order=events,times=[C.hours(e.start) for e in events])
end
function annual_checks()
    m = year_measurements()
    ordinary = year_rows()
    complete = year_catalogue()
    function judge(;cat=complete,data=ordinary)
        issues = String[]
        R.check_data!(issues,(;m,cat,data),CHECK_DATE)
        issues
    end
    @testset "unit_of_the_speeds" begin
        @test isempty(judge(;cat=year_catalogue(;unit=1.)))
        @test only(judge(;cat=year_catalogue(;unit=1.609))) == "implausible travel or widths from 2025-12-01"
    end
    @testset "gaps_of_the_catalogue" begin
        @test length(complete.order)==198*3
        @test isempty(judge())
        @test only(judge(;cat=year_catalogue(;lost=Date(2026,7))))=="no CME with an analysis in 2026-07-01"
        @test only(judge(;cat=year_catalogue(;busy=Date(2026,8))))=="missing simulations in 2026-08-01"
        @test isempty(judge(;cat=year_catalogue(;busy=Date(2026,8),number=10)))
    end
    @testset "inputs_of_every_year" begin
        @test only(judge(;data=year_rows(;field=15.)))=="field annual median outside range from 2014-12-04"
        @test only(judge(;data=year_rows(;ions=NaN)))=="ions missing too often from 2017-12-03"
        @test only(judge(;data=year_rows(;missing=true)))=="one or more outcomes missing"
    end
    @testset "date_of_the_refit" begin
        # Nothing can be fit here. The preconditions must be checked first.
        @test R.seen_until(R.frozen("2.1"))==CHECK_DATE
        @test_throws "served model already includes later windows" R.refit(nothing,Date(2025,12),R.frozen("2.1"))
        @test_throws "wrong other_activity parameters" R.refit(nothing,CHECK_DATE,R.frozen("1"))
    end
end
