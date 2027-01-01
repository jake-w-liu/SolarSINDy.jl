@testset "Outage watches compare the whole window" begin
    # Of two observed crossings, the second has missing hours. The fourth
    # window has a missing hour but no known crossing. Five starts, three
    # complete windows, one already at the threshold.
    l = only(findall(==(-100.),R.WARNING_LIMITS))
    p = [.2,.1,.4,.7,.6]
    chance = repeat(p,1,length(R.WARNING_LIMITS))
    on = chance .>= reshape(collect(R.WATCH_PROBS),1,1,:)
    mock = (;chance,on,level=[-20.,-20.,-20.,-20.,-100.],
            hourly=[-90.,-100.,-50.,-80.,-50.],
            lowest=[-95.,-100.,-70.,-105.,-70.],
            observed=[-100.,-110.,-85.,Inf,-90.],
            complete=Bool[1,0,1,0,1],issued=Bool[1,1,1,0,1])
    out = R.outage_crossings(mock,1:5,l)
    s = out.summary
    @test (s.n,s.withheld,s.resolved,s.unknown,s.events)==(5,1,4,1,2)
    @test (s.complete,s.complete_events)==(3,1)
    @test s.expected≈1.2
    @test s.brier≈(.8^2+.4^2+.6^2)/3
    @test out.fixed.hourly==(;hits=1,misses=1,false_alarms=0,quiet=2,unknown_alerts=0)
    @test out.fixed.lowest==(;hits=1,misses=1,false_alarms=0,quiet=2,unknown_alerts=1)
    @test out.fixed.point==(;hits=1,misses=1,false_alarms=1,quiet=1,unknown_alerts=1)
    decision = only(filter(r->r.threshold==.2,out.by_probability))
    @test decision.watch==(;hits=1,misses=1,false_alarms=2,quiet=0,unknown_alerts=1)
    @test decision.combined==(;hits=2,misses=0,false_alarms=2,quiet=0,unknown_alerts=1)
    @test ismissing(R.outage_crossings(mock,[2,4],l).summary.brier)
    @test R.outage_crossings(mock,Int[],l).summary.n==0
    @test ismissing(R.outage_crossings(mock,Int[],l).summary.brier)

    # Reconstruct the watch using exactly the distribution available at
    # issue. The raw eighth curve alone cannot bypass the hourly bound.
    q = repeat(reshape([-45.,-40.,-30.,-20.,-15.,-10.,0.],7,1,1),1,8,3)
    q[:,8,:] .-= 10
    y = fill(-20.,7,3)
    y[:,1] .= NaN
    y[3,1] = -50.
    y[:,2] .= NaN
    sample = (;q,y,tail=1.,kind=[1,2,7],level=[-10.,-50.,-20.],
              point=zeros(8,3),error_sd=[0.,0.,NaN],
              ages=[(90,90,5,0),(5,90,5,0),(7200,7200,7200,7200)])
    a = R.outage_watch_table(sample,[1,2,3])
    k = only(findall(==(-50.),R.WARNING_LIMITS))
    @test a.chance[1,k]<.05 && !a.on[1,k,1]
    @test a.observed==[-50.,Inf,-20.] && a.complete==[false,false,true]
    @test a.issued==[true,true,false]
    @test R.outage_crossings(a,1:3,k).summary.resolved==2
    q[1,1:7,:] .= -52.
    q[2,1:7,:] .= -46.
    for (x,wanted) in ((-50.,true),(prevfloat(-50.),true),(nextfloat(-50.),false))
        q[2,8,1] = x
        b = R.outage_watch_table(sample,[1])
        @test b.on[1,k,1]==wanted
    end
    @test_throws "index uncertainty" R.outage_watch_table(merge(sample,(;error_sd=[Inf,0.,0.])),[1])
end

@testset "Outage watches retain the strict service check" begin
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
    d = merge(d,(;tail=1.,error_sd=zeros(n)))
    ages[47] = (7200,7200,7200,7200)
    io = IOBuffer()
    good = R.outage_watches(d;io)
    @test good.passed && good.original.passed
    report = String(take!(io))
    @test occursin("limit = -100.0, population = :all, start = :above, n = 7, withheld = 1",report)
    @test occursin("limit = -100.0, population = :issued, start = :above, n = 6, withheld = 0",report)
    @test occursin("limit = -50.0, population = :issued, start = :above, n = 0",report)
    lines = split(report,'\n')
    @test count(z->startswith(z,"(outage = "),lines)==8*7*2*2
    @test count(z->startswith(z,"(rule = "),lines)==8*7*2*2*(3+2*length(R.WATCH_PROBS))
    d.point[5,41] = -45.
    bad = R.outage_watches(d;io=devnull)
    @test !bad.passed && bad.original.small_lost==4
    @test_throws "misaligned" R.outage_watches(merge(d,(;error_sd=zeros(n-1)));io=devnull)
    @test_throws "default or recovery" R.outage_watches(merge(d,(;mode=:trial));io=devnull)
    @test_throws "duplicate --dst-offset" R.cli(["outage-watches","absent","2014","2019","0",
                                                   "recovery","--dst-offset","--dst-offset"])
end
