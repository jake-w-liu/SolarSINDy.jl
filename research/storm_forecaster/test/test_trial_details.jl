module TrialDetailTests
using Test
include(joinpath(@__DIR__,"..","diagnostics","trial_details.jl"))
include("diagnostic_rows.jl")
const R = StormResearch
const D = TrialDetails

@testset "Paired trial forecasts, controls and onset windows" begin
    for args in (String[],["trial","2"],["clock"],["default","0"],
                 ["blocked","0","pairs","baseline"],["blocked","1","pairs"])
        @test_throws "PAIRS_CSV" D.main(args)
    end
    withenv("HOLD_SCORES"=>"1") do
        @test_throws "HOLD_SCORES" D.main(["adaptive","1"])
        @test_throws "HOLD_SCORES" D.main(["blocked","1","pairs","baseline"])
    end

    curve(m) = R.SF.ErrorDistribution(R.ZSCORE,m .+ 12 .* R.ZSCORE,0.)
    old = fill(curve(-80.),8)
    new = fill(curve(-90.),8)
    burton = fill(-120.,7)
    for threshold in (-50.,-200.,-300.)
        result = D.windows(old,new,burton,threshold)
        @test result.original==result.historical==R.SF.probability_below(old[1],threshold)
        @test result.current==R.SF.probability_below(new[1],threshold)
    end
    c(m,x) = R.normal_cdf((x-m)/12)
    frac = (c(-120.,-100.)-c(-120.,-200.))/(c(-120.,-50.)-c(-120.,-200.))
    alt = c(-90.,-200.) + frac*(c(-90.,-50.)-c(-90.,-200.))
    p = D.windows(old,new,burton,-100.)
    @test p.historical≈(c(-80.,-100.)+2alt)/3 atol=1e-8
    @test p.current≈(c(-90.,-100.)+2alt)/3 atol=1e-8
    @test p.current>p.historical>p.original
    @test D.windows(old,new,fill(-5.,7),-100.).historical==p.original
    @test D.windows(old,old,burton,-100.).historical≈R.StormTrial.chance(old,burton,-100.)

    b = diagnostic_rows(21:120)
    b.kind[2] = 6
    b.ages[2] = (5,5,120,120)
    issue = collect(b.issue)
    issue[3] += 5
    d = (;b...,issue,full=[1;4:100])
    trial = (;d...,point=copy(b.point),mode=:trial)
    trial.point[1,1:3] .+= 5
    out = IOBuffer()
    D.comparison(out,d,trial,d.level[d.full];adaptive=d)
    output = String(take!(out))
    @test count("part = :hourly",output)==6
    @test count("part = :between",output)==6
    @test count("part = :outage",output)==6
    @test count("storm level silent",output)==2
    @test count("changed = 1, issues = 1, blocks = 1",output)==3
    @test count("before_onset =",output)==4
    @test_throws "unpaired forecasts" D.comparison(out,d,(;trial...,issue=issue.+5),d.level)
    @test_throws "unpaired targets" D.comparison(out,d,(;trial...,y=trial.y.+1),d.level)
    @test_throws "unpaired Dst" D.comparison(out,d,trial,d.level)
end

function frame(n)
    ages = ((5,5,5),(900,900,5),(7200,7200,5),(5,900,5),(5,5,7200),(5,5,185))
    out = IOBuffer()
    println(out,"issue_min,scenario,lead_h,level_nt,field_min,plasma_min,index_min,",
                "trial_nt,observed_nt,original_nt,last_nt,obrien_pred_nt,burton_pred_nt,obrien_nt,burton_nt")
    # The first storm lasts one hour. All remaining hours belong to the
    # second storm and therefore share the first storm's single estimate.
    for i in 1:n
        minute = 10080000 + 60*(i-1+(i>1 ? 480 : 0))
        for (s,(f,p,x)) in pairs(ages), h in 1:7
            println(out,"$minute,$s,$h,-60,$f,$p,$x,-60,-50,-50,-60,-60,-60,-55,-53")
        end
    end
    take!(out)
end

@testset "Six-scenario paired storm grid" begin
    model = (;ready=[500],weights=zeros(4,7,6,2))
    model.weights[1,4,:,2] .= .5
    p(t,s;level=-50,h=4) = D.blocked_point(model,t,s,h,level,-60.,(-50.,0.,0.,0.))
    @test p(499,1)==-60 && p(500,1)==-55 && p(500,5)==-55
    @test p(679,6)==-60 && p(680,6)==-55
    @test p(500,1;level=-49)==-60 && p(500,1;h=3)==-60
    @test_throws "1131" D.paired(devnull,frame(2))
    buf = IOBuffer()
    D.paired(buf,frame(1131))
    text = String(take!(buf))
    @test occursin("groups = 2, issues = 1131",text)
    @test count("original = 0.0, trial = 10.0",text)==42
    @test count("best = 3.0",text)==42
    # One 10 nT trial error and 1130 errors with the ridge share 100/1100.
    expected = sqrt((100+1130*(100/11)^2)/1131)
    blocked = [parse(Float64,m[1]) for m in eachmatch(r"blocked = ([0-9.]+)",text)]
    @test length(blocked)==42 && all(≈(expected;atol=2e-12),blocked)
end
end
