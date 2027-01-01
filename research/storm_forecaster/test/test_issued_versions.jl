using Test, Dates
if !isdefined(@__MODULE__,:StormResearch)
    include(joinpath(@__DIR__,"..","storm.jl"))
end
if !isdefined(@__MODULE__,:R)
    const R = StormResearch
end

# Clock boundaries for the operational interval feedback.
@testset "Outcome must settle in the same Dst version" begin
    function prior(t,h,v,truth; next=t+Day(1))
        issue = [Dates.value(x-DateTime(1995))÷60000 for x in (t,next)]
        q = repeat(reshape(collect(-3.:3.),7,1,1),1,7,2)
        d = (;issue,full=[1,2],view=v,y=fill(truth,7,2),error_sd=zeros(2),
             nominal=q,gap=fill(.25,7,2))
        out = R.interval_replay(d,h)
        @test d.y[h,1] == truth
        return last(out)[2]
    end
    for (year,month) in ((2011,2),(2016,2),(2019,12))
        change = DateTime(year,month,9)
        for (h,ahead) in ((7,8),(7,7),(6,7))
            t = change-Hour(ahead)
            @test prior(t,h,1,20.) == prior(t,h,1,0.) == 1.
            @test prior(t,h,0,20.) ≈ exp(.009)
            @test prior(t,h,0,0.) ≈ exp(-.001)
        end
        @test prior(change-Hour(9),7,1,20.) ≈ exp(.009)
        @test prior(change-Hour(7),5,1,0.) ≈ exp(-.001)
        @test prior(change,7,1,20.) ≈ exp(.009)
    end
    # New Year's Day is not the modeled Dst revision. Before February
    # 2011 the received series uses the single archive version.
    for t in (DateTime(2016,12,31,17), DateTime(2011,1,8,17))
        @test prior(t,7,1,0.) ≈ exp(-.001)
        @test prior(t,7,1,20.) ≈ exp(.009)
        @test prior(t,7,1,20.; next=t+Minute(484)) == 1.
        @test prior(t,7,1,20.; next=t+Minute(485)) ≈ exp(.009)
    end
end

@testset "The daily adjustment and the interval use the same versions" begin
    for t in (DateTime(2011,2,8,17),DateTime(2012,2,8,16),
              DateTime(2016,2,29,17),DateTime(2019,12,8,15)), view in (0,1)
        minute = Dates.value(t-DateTime(1995))÷60000
        y = collect(1.:7.)
        e = R.prior_errors(minute,view,y,zeros(8))
        start = R.StormTrial.Start(0.,.5,1.,(5,5,5,0))
        known = minute+1440
        result = R.StormTrial.correction(Dict(minute÷60=>e),known,start,known,view==1)
        for h in 1:7
            blocked = view==1 && day(t)==8 && hour(t)+h>=23
            @test isnan(e[h])==blocked
            @test result[h] ≈ (blocked ? 0. : h/31)
        end
        @test y==collect(1.:7.)
    end
    # The first revision takes effect at 00:00 on 9 February.
    last = Dates.value(DateTime(2011,2,9)-DateTime(1995))÷60000
    for h in 1:7
        t = last-125-(h-1)*60
        @test R.feedback_available(t-5,h,1)
        @test !R.feedback_available(t,h,1)
        @test R.feedback_available(t,h,0)
        @test R.feedback_available(last,h,1)
    end
end
