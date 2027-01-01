@testset "Point warnings and fixed-class lower bounds" begin
    # Equality belongs to the lower (more severe) class.
    p = [-100. -110. -99. -80. -80.]
    y = [-100. -90. -100. -90. NaN]
    z = R.warning_counts((;point=p,y),1:5,1:1,-100.)
    @test z == (;n=4,unavailable=1,hits=1,misses=1,false_alarms=1,quiet=1,
                 detection=.5,false_alarm_ratio=.5,threat_score=1/3,true_skill=0.)
    zero = R.warning_counts((;point=p,y),1:5,1:1,-300.)
    @test zero.quiet==4
    @test all(ismissing,(zero.detection,zero.false_alarm_ratio,zero.threat_score,zero.true_skill))
    all_on = R.warning_counts((;point=p,y),1:5,1:1,-50.)
    @test all_on.detection==1 && all_on.false_alarm_ratio==0 && ismissing(all_on.true_skill)
    @test R.warning_counts((;point=p,y),[5],1:1,-100.).n==0
    @test_throws "invalid point" R.warning_counts((;point=p,y=fill(Inf,1,5)),1:5,1:1,-100.)
    @test_throws "invalid point" R.warning_counts((;point=fill(NaN,1,5),y),1:5,1:1,-100.)

    for t in R.WARNING_LIMITS
        for a in (prevfloat(t),t,nextfloat(t)), b in (t-35,t,t+35.)
            # A second construction uses the farthest separating threshold.
            e = maximum((abs(b-s) for s in R.WARNING_LIMITS if (a<=s)!=(b<=s));init=0.)
            @test abs(R.warning_projection(a,b,R.WARNING_LIMITS)-b)==e
        end
    end
    @test R.warning_projection(-50.,-10.,R.WARNING_LIMITS)==-50.
    @test R.warning_projection(nextfloat(-50.),-100.,R.WARNING_LIMITS)==-50.
    @test R.warning_projection(-140.,-175.,R.WARNING_LIMITS)==-150.
    @test R.warning_projection(-140.,-175.,R.SF.STORM_LEVELS_NT)==-175.
    # Exercise the exact comparison with scores that differ by one ulp.
    pair = (;point=fill(-45.,1,1),y=fill(-75.,1,1))
    for (ref,locked) in ((-50.,false),(prevfloat(-50.),true),(nextfloat(-50.),false))
        best = abs(ref+75)
        @test R.warning_bound(pair,1,[1],R.WARNING_LIMITS,[ref],best)==(25.,locked)
    end

    # Ten rows per subhourly group give exact 90% interval coverage.
    # Every outage class is present, with one row each. Quarter rows
    # affect the original check but never enter the point-warning table.
    issue = [6000+60j+m for m in (5,15,30,45) for j in 1:10]
    append!(issue,7200:60:7560)
    kind = [zeros(Int,40);1:7]
    n = length(kind)
    ages = fill((5,5,5,0),n)
    ages[41] = (90,90,5,0)
    ages[42] = (5,90,5,0)
    ages[45] = (5,5,5,60)
    ages[46] = (5,5,60,60)
    target = fill(-65.,7,n)
    target[:,1:10:40] .= 10.
    point = [target;minimum(target;dims=1)]
    q = repeat(reshape([-190.,-150.,-120.,-80.,-55.,-10.,10.],7,1,1),1,8,n)
    d = (;view=0,mode=:default,kind,issue,arrived=issue.-60,ages,
          level=fill(-70.,n),last_level=fill(-60.,n),y=target,
          refs=fill(-45.,7,4,n),point,q)
    io = IOBuffer()
    good = R.outage_warnings(d;io)
    @test good.passed && good.original.passed
    @test good.study==good.service==(;losses=0,blocked=0,storm_blocked=0)
    report = String(take!(io))
    @test occursin("outage = \"all outages\", lead = 0, limit = -50.0, n = 49",report)
    @test occursin("outage = \"wind late\", lead = 1, limit = -100.0, n = 1",report)
    @test count(line->occursin("outage = ",line),split(report,'\n'))==8*8*7

    # One failure at the extra service hour appears twice (overall
    # condition and age bin), in the all and storm-start comparisons.
    d.point[5,41] = -45.
    bad = R.outage_warnings(d;io)
    @test !bad.passed && !bad.original.passed
    @test bad.service==(;losses=4,blocked=4,storm_blocked=4)
    @test bad.study==good.study
    @test occursin("warning_bound = 15.0",String(take!(io)))
    d.point[5,41] = -65.
    # A non-storm warning at -150 can block the original point even
    # though no change in the four operational classes is required.
    d.point[1,41] = -140.
    d.y[1,41] = -175.
    d.refs[1,1,41] = -174.
    mixed = R.outage_warnings(d;io=devnull)
    @test mixed.service==mixed.study==(;losses=6,blocked=6,storm_blocked=0)
    d.point[1,41] = NaN
    @test_throws "invalid outage" R.outage_warnings(d;io=devnull)
    @test_throws "duplicate --dst-offset" R.cli(["outage-warnings","absent","2014","2019","0",
                                                   "recovery","--dst-offset","--dst-offset"])
end
