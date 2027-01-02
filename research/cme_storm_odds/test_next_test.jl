using Test, Dates, CSV, JSON, TOML
include("next_test.jl")
const N = NextTest
const R = N.R
const C = R.C
include("reference_tests/fixtures.jl")

# Odds of the regression for the invented archive and record below. They come
# from next_test.py of commit e58aa95, the first program of this test. The
# second class of lead times has an input that did not vary in its training,
# so that rounding can change these odds by some parts in a billion.
const EXPECTED = Dict(
    (NAME,"launch")           => (0.4832934355,0.1874490873,0.058565378,0.0281447467,0.008032064,0.0037813534,0.0005075263),
    (NAME,"day before")       => (0.4489764146,0.1286934307,0.0352455992,0.0156297726,0.0029704297,0.0019032383,2.91787e-05),
    (NAME,"opening")          => (0.8816216027,0.44673256,0.1012658627,0.0237677451,0.0029813004,0.0013347444,1.84178e-05),
    ("2010-05-10","day 1")    => (0.1474200402,0.0328045335,0.0099122645,0.0037586415,0.0005439686,0.0002849567,1.6837e-06),
    ("2010-05-10","day 2")    => (0.278192262,0.0791724902,0.0231317637,0.0086004322,0.000881281,0.0002953717,1.19234e-05),
    ("2010-05-10","day 3")    => (0.2300985872,0.0708432367,0.0190004852,0.0066575475,0.0014891155,0.0004680346,3.60371e-05),
    ("2010-05-11","day 1")    => (0.1459792883,0.032413176,0.0098116498,0.0037364243,0.0005443347,0.0002859971,1.6851e-06),
    ("2010-05-11","day 2")    => (0.2756911864,0.0781688421,0.0228910163,0.0085298281,0.0008750238,0.0002962037,1.18759e-05),
    ("2010-05-11","day 3")    => (0.2279148536,0.0699583246,0.0187907594,0.0066082613,0.0014837559,0.0004698833,3.56351e-05))
const COLUMNS = (:p30,:p50,:p75,:p100,:p150,:p200,:p300)
table(folder,name) = collect(CSV.File(joinpath(folder,name*".csv");ntasks=1))

@testset "Fixed comparison methods" begin
    @test [f["windows"] for f in N.SIMPLE["regression"]]==[12218,12218,36654]
    @test sort(reduce(vcat,[f["issues"] for f in N.SIMPLE["regression"]]))==sort([R.ISSUES.realtime...,R.ISSUES.daily...])
    for f in N.SIMPLE["regression"]
        @test length(f["centre"])==length(f["scale"])==length(N.SIMPLE["inputs"])==17
        @test length(f["weights"])==7 && all(w->length(w)==18,f["weights"])
    end
    for k in (:realtime,:daily), issue in R.ISSUES[k]
        p = N.past_average(k,issue)
        @test length(p)==7 && issorted(p;rev=true) && 0<last(p)<first(p)<1
    end
    # Every one of these files has to stay as it is until the test is over.
    @test sort(readdir(joinpath(@__DIR__,"versions")))==sort(collect(keys(R.FROZEN)))
    foreach(name->(@test isfile(R.frozen_file(name))),keys(R.FROZEN))
end

@testset "The registered test on an invented record" begin
    mktempdir() do folder
        raw = invent(joinpath(folder,"raw"))
        log = joinpath(folder,"log")
        R.rehearse(raw,R.measurements(raw,STOP),MAY,STOP,log;step=6)
        candidate = joinpath(folder,"extra.toml")
        z = TOML.parsefile(R.frozen("2.1"))
        z["note"]="test windows of 2009-01 to 2009-12"
        open(io->TOML.print(io,z),candidate,"w")
        args = ["2010-05-01","2010-06-01",log]
        base,extra = joinpath(folder,"base"),joinpath(folder,"extra")
        N.main([args;base];raw)
        replay = table(base,"replay")
        @test length(replay)==3*90
        row(id,issue) = only(r for r in replay if (r.id,r.issue,r.version)==(id,issue,2.1))
        windows = [(r.id,r.issue) for r in replay if r.version==1]
        controls = table(base,"controls")
        @test length(controls)==2*90
        for (key,odds) in EXPECTED
            i = only(findall(==(key),windows))
            found = only(r for r in controls if r.row==i && r.method=="regression")
            @test collect(getproperty.(Ref(found),COLUMNS))≈collect(odds) atol=1e-8
            past = only(r for r in controls if r.row==i && r.method=="past average")
            @test collect(getproperty.(Ref(past),COLUMNS))==N.past_average(key[1]==NAME ? :realtime : :daily,key[2])
        end
        # One window alone gives the scores of a line of arithmetic, with an
        # interval of no width. The rounded ones come from next_test.py.
        scores = table(base,"scores")
        score(method,depth) = only(r for r in scores if r.issue=="launch" && r.method==method && string(r.depth)==depth)
        p,a = row(NAME,"launch").p100,N.past_average(:realtime,"launch")[4]
        s = score("version 2.1","100")
        @test row(NAME,"launch").depth==400. && s.n==s.observed==1
        @test s.expected==p && s.ratio≈1/p && s.skill≈100*(1-(1-p)^2/(1-a)^2)
        @test s.skill_low≈s.skill≈s.skill_high && s.ratio_low≈s.ratio≈s.ratio_high
        for (method,printed) in ("version 1"=>(-8.3,-15.8,-6.8),"version 2"=>(29.7,-2.9,3.7),"version 2.1"=>(33.0,-.8,5.0),
                                 "regression"=>(-70.3,-21.3,-19.2))
            @test [round(score(method,d).skill;digits=1) for d in ("50","100","ranked")]==collect(printed)
        end
        @test [round(score("as announced",d).skill;digits=1) for d in ("50","100")]==[33.0,-.8]
        gains = [r for r in table(base,"differences") if r.issue=="launch"]
        @test [(r.method,r.minus,round(r.ranked_gain;digits=1)) for r in gains]==
            [("version 2","version 1",10.5),("version 2.1","version 1",11.8),("version 2.1","version 2",1.3),("version 2.1","regression",24.1)]
        @test count(r->r.method=="as announced",scores)==2*4     # the launch and the three days
        run = TOML.parsefile(joinpath(base,"run.toml"))
        @test run["record"]["outlooks"]==124 && run["record"]["windows"]==90 && isempty(run["record"]["remarks"])
        @test run["record"]["openings_with_an_outlook_older_than_3_hours"]==1

        # A refitted file leaves the test itself as it was.
        N.main([args;extra;"--parameters";candidate];raw)
        for name in filter(!=("SHA256SUMS"),readdir(base))
            @test read(joinpath(base,name))==read(joinpath(extra,name))
        end
        @test !any(startswith("additional"),readdir(base))
        info = TOML.parsefile(joinpath(extra,"additional.toml"))
        @test info["version"]=="2.1" && info["sha256"]==R.filehash(candidate)
        @test info["issued_before_training_end"]==0 && info["training_end_exclusive"]=="2010-01-01"
        own = [r for r in replay if r.version==2.1]
        values = table(extra,"additional_probabilities")
        @test getproperty.(values,:row)==1:90
        @test all(k->getproperty.(values,k)==getproperty.(own,k),COLUMNS)
        additional = table(extra,"additional_scores")
        @test length(additional)==18 && all(r->r.v21_minus_additional==r.low==r.high==0,additional)
        launch = only(r for r in additional if r.issue=="launch" && string(r.depth)=="100")
        @test (launch.observed,launch.expected,launch.skill)==(s.observed,s.expected,s.skill)

        # The computer stopped while it wrote an outlook.
        open(io->write(io,"2010-05-31T18:00:00.000,day 1,2010-05-31T18"),joinpath(log,"outlooks_2010-05.csv"),"a")
        cut = joinpath(folder,"cut")
        N.main([args;cut];raw)
        @test TOML.parsefile(joinpath(cut,"run.toml"))["record"]["unreadable_lines_of_outlooks"]==1
        @test read(joinpath(cut,"scores.csv"))==read(joinpath(base,"scores.csv"))

        rejected = joinpath(folder,"rejected")
        @test_throws "next_test.jl FIRST STOP" N.main([args;rejected;"--other";candidate];raw)
        @test_throws "month boundaries" N.main(["2010-05-02","2010-06-01",log,rejected];raw)
        @test_throws "no eligible" N.main(["2010-04-01","2010-05-01",log,rejected];raw)
        z["cme_arrival"]["softness"]=1.
        open(io->TOML.print(io,z),candidate,"w")
        @test_throws "different cme_arrival" N.main([args;rejected;"--parameters";candidate];raw)
        @test !ispath(rejected)
    end
end

@testset "Supplementary gain and recorded gaps" begin
    mktempdir() do folder
        # One positive 100 nT outcome. Raise the quiet-time median only, and
        # verify the sign and units of the difference in percentage points.
        t = R.hours("2010-05-10")
        state = R.WindState((15.,.03,NaN,5.,420.,0.,-.6))
        cloud = R.Cloud(t+24,NaN,1000.,15.,0.,40.,false,false,false,t-42,42.,true)
        make(s) = R.Window(t,t+12,t+36,120.,.2,0.,15.,s,[cloud],"launch","event",t-42)
        w = make(state)
        base = R.parameters(R.frozen("2.1"))
        original = collect(R.odds(base,R.design(w;live=true,down=true)))
        result = (;rows=[w],chosen=[(;kind=:realtime,issue="launch")],down=[true],
                   predictions=Dict("version 2.1"=>permutedims(original)))
        z = TOML.parsefile(R.frozen("2.1"))
        z["other_activity"]["log_median"] += .4
        z["note"]="test windows of 2010-03 to 2010-05"
        path = joinpath(folder,"different.toml")
        open(io->TOML.print(io,z),path,"w")
        candidate = N.checked_file(path)
        N.additional(result,folder,candidate)
        metadata = TOML.parsefile(joinpath(folder,"additional.toml"))
        @test metadata["issued_before_training_end"]==1
        p = only(table(folder,"additional_probabilities")).p100
        neutral = make(merge(state,(;yearly_field=5.5)))
        @test p==R.odds(candidate.p,R.design(neutral;live=true,down=true))[4]
        @test p!=R.odds(candidate.p,R.design(neutral;live=true,down=false))[4]
        @test original[4]<p
        row = only(r for r in table(folder,"additional_scores") if string(r.depth)=="100")
        expected = 100*((1-p)^2-(1-original[4])^2)/(1-N.past_average(:realtime,"launch")[4])^2
        @test row.v21_minus_additional≈expected && row.low≈expected && row.high≈expected
        @test expected<0
    end
end
