@testset "Only distinct ordinary hours can enter a full-hour score" begin
    edge = R.FIRST_TEST_HOUR-7
    e = (;full=[1,2],kind=[0,0],issue=[60,60edge])
    @test R.ordinary_hours(e)==[0,edge-1]
    @test_throws "sealed" R.ordinary_hours(merge(e,(;issue=[60,60edge+60])))
    for m in ([60,65],[60,60edge+5],[0,120],[60,60],[120,60])
        d = merge(e,(;issue=m))
        @test_throws ErrorException R.ordinary_hours(d)
        @test_throws "hour" R.controls(d,nothing)
    end
    @test_throws "ordinary full" R.controls(merge(e,(;kind=[0,4])),nothing)
    @test_throws "control hours" R.check_control_hours(e,(;t=[0,1]))
    @test_throws "chronological" R.check_assessment_hours([-1,1])
    @test_throws "chronological" R.check_assessment_hours([0,typemax(Int)])
    @test_throws "chronological" R.check_assessment_hours([false,true])
end

@testset "No scores on hold or on a malformed series" begin
    n = 50
    t = collect(0:n-1)
    idx = collect(1:n)
    obs = Float64[k%17==14 ? -120 : -5 for k in 0:n+6]
    y = [obs[i+h] for h in 1:7,i in idx]
    d = (;full=idx,y,issue=60 .* idx,kind=zeros(Int,n))
    c = (;t,now=obs[idx],grid=zeros(n,15,7),decide=1:1)
    odds = zeros(8,n,2)
    for (k,limit) in enumerate((-50.,-100.))
        odds[1:7,:,k] .= y .<= limit
        odds[8,:,k] .= vec(minimum(y;dims=1)) .<= limit
    end
    output = IOBuffer()
    @test R.warning_checks(output,d,c,odds)==0
    before = take!(output)
    @test !isempty(before)
    withenv("HOLD_SCORES"=>"1") do
        @test_throws "disables assessment" R.controls(d,nothing)
        @test_throws "disables assessment" R.warning_checks(output,d,c,odds)
        @test_throws "disables assessment" R.point_checks(output,1,y[1,:],y[1,:],zeros(n,1),["all"=>trues(n)],t)
        @test_throws "disables assessment" R.range_checks(output,d,c,1,y[1,:],idx,[])
        @test_throws "disables assessment" R.odds_checks(output,d,c,1,y[1,:],idx,odds)
        @test_throws "disables assessment" R.sparse_groups(output,d,zeros(8,n),Dict())
        @test position(output)==0
    end
    # Bare comparison arrays carry their clock on the control side.
    bare = (;full=idx,y)
    for hours in ([0;t[1:end-1]],reverse(t),t.-1,t.+(R.FIRST_TEST_HOUR-7-last(t)))
        @test_throws ErrorException R.warning_checks(output,bare,merge(c,(;t=hours)),odds)
        @test position(output)==0
    end
    for rows in ([1;idx[1:end-1]],idx.+1)
        @test_throws "misaligned" R.warning_checks(output,merge(bare,(;full=rows)),c,odds)
    end
    for decide in (Int[],[1,1],[0],[true],[length(R.CONTROLS)+1])
        @test_throws "warning controls" R.warning_checks(output,d,merge(c,(;decide)),odds)
    end
    two = merge(c,(;decide=1:2))
    @test_throws "control grid" R.warning_checks(output,d,merge(two,(;grid=c.grid[:,1:1,:])),odds)
    c.grid[end,2,7] = Inf
    @test_throws "control grid" R.warning_checks(output,d,two,odds)
    c.grid[end,2,7] = 0.
    @test_throws "missing warning" R.warning_checks(output,d,c,nothing)
    @test position(output)==0
    for p in (NaN,Inf,-Inf,-eps(),nextfloat(1.))
        bad = copy(odds)
        bad[end,end,end] = p
        @test_throws "invalid warning" R.warning_checks(output,d,c,bad)
        @test position(output)==0
        @test_throws "probability" R.paired_alerts([p,.1],[0.,0.],[0.,-60.],trues(2),-50.)
    end
    @test_throws "misaligned" R.paired_alerts([.2,.3],[0.],[0.,-60.],trues(2),-50.)
    @test_throws "invalid" R.paired_alerts([.2,.3],[0.,Inf],[0.,-60.],trues(2),-50.)
    @test R.paired_alerts([.2,.3],[0.,NaN],[0.,-60.],trues(2),-50.).pairs==1
    @test R.warning_checks(output,d,c,odds)==0
    @test take!(output)==before
end

@testset "Stored errors before squaring, rounding and resampling" begin
    for n in (50,1000), T in (Int16,Float64)
        output = IOBuffer()
        @test R.point_checks(output,1,zeros(T,n),fill(T(-256),n),ones(T,n,1),
                             ["all"=>trues(n)],collect(0:n-1))==1
        @test occursin("RMSE 256.000000 best 1.000000 FAIL",String(take!(output)))
    end
    n = 50
    t = collect(0:n-1)
    g = ["all"=>trues(n)]
    for T in (Float32,Float64)
        point = ones(T,n)
        @test R.point_checks(devnull,1,zeros(T,n),point,ones(T,n,1),g,t)==0
        point[end] = nextfloat(one(T))
        @test R.point_checks(devnull,1,zeros(T,n),point,ones(T,n,1),g,t)==1
    end
    io = IOBuffer()
    @test_throws "nonfinite point" R.point_checks(io,1,zeros(n),fill(1.e200,n),fill(1.e200,n,1),g,t)
    @test position(io)==0
    @test R.score_difference(Int64(2)^60+1,Int64(2)^60)==1
    @test R.score_rmse([1.e-200],[0.])≈1.e-200
    @test R.score_order([1.e-200],[0.],[0.],1.e-200,0.)==1

    # The interval [-120,60] has width 180, which cannot fit in Int8.
    for T in (Int8,Float64)
        y = zeros(T,n)
        y[1:5] .= -5
        old = zeros(T,3,2,7,n)
        old[2,:,:,:] .= -120
        old[3,:,:,:] .= 60
        d = (;full=1:n,issue=60 .* (1:n),kind=zeros(Int,n),view=1,y=repeat(y',7,1),
             nominal=repeat(reshape(-1.5:.5:1.5,7,1,1),1,7,n),gap=zeros(7,n),error_sd=zeros(n))
        @test R.range_checks(devnull,d,(;t,old),1,y,1:n,g)==0
    end
end

@testset "Close weekly comparisons before and after resampling" begin
    n = 6*168
    t,y,g = collect(0:n-1),zeros(n),["all"=>trues(n)]
    check(a,b) = R.point_checks(devnull,1,y,a,reshape(b,n,1),g,t)
    @test check(ones(n),fill(nextfloat(1.),n))==0
    @test check(fill(1.e-200,n),fill(2.e-200,n))==0
    # Each week has identical squared errors in opposite orders.
    a = repeat(vcat(4.,fill(1.e-8,167)),6)
    @test check(a,reverse(a))==1
    @test check(reverse(a),a)==1
    @test R.score_order([0.],[1.e-200],[0.],0.,1.e-200)==-1

    # Three nonempty draws at rank 2.95, a zero endpoint for gaps
    # (-24,-19,1), and the two adjacent representable outcomes.
    w = (;wk=[1,2,3],count=[1 0 0; 0 1 0; 0 0 1])
    below(x) = R.exact_upper_negative([0.,0.,1.],[24.,x,0.],zeros(3),w,1:3,1:3)
    @test !below(19.)
    @test !below(prevfloat(19.))
    @test below(nextfloat(19.))
end

@testset "Matched outcomes at every lead" begin
    n = 50
    t = collect(0:n-1)
    y = Float64.(1:n)
    d = (;full=1:n,y=repeat(y',7,1))
    c = (;t)
    g = ["all"=>trues(n)]
    refs = zeros(n,1)
    out = IOBuffer()
    odds = zeros(8,n,3)
    @test isnothing(R.check_targets(d,c,1,y,1:n))
    @test isnothing(R.check_probability_rows(d,c,1,y,1:n,odds))
    for pick in (fill(1,n),n:-1:1,1:n-1,2:n+1)
        @test_throws "misaligned" R.range_checks(out,d,c,1,y,pick,g)
        @test_throws "misaligned" R.odds_checks(out,d,c,1,y,pick,odds)
    end
    @test_throws "misaligned" R.range_checks(out,d,c,1,reverse(y),1:n,g)
    @test_throws "misaligned" R.odds_checks(out,d,c,1,reverse(y),1:n,odds)
    @test_throws "misaligned" R.point_checks(out,1,y[1:1],y,refs,g,t)
    @test_throws "misaligned" R.point_checks(out,1,y,y,refs,g,t[1:1])
    @test_throws "misaligned" R.point_checks(out,1,y,y,refs,["all"=>[true]],t)
    @test_throws "eligible" R.point_checks(out,1,y,y,refs,[],t)
    @test_throws "eligible" R.point_checks(out,1,y,y,refs,["few"=>t.>0],t)
    @test_throws "invalid point" R.point_checks(out,1,y,y,fill(Inf,n,1),g,t)
    @test isnothing(R.ordered_interval(y,y,n))
    @test_throws "forecast interval" R.ordered_interval(y,y.-1,n)
    @test_throws "forecast interval" R.ordered_interval(y,fill(Inf,n),n)
    @test_throws "forecast interval" R.ordered_interval(y,y[1:1],n)
    @test_throws "forecast probabilities" R.odds_checks(out,d,c,1,y,1:n,odds[:,:,1:2])
    for p in (NaN,Inf,-Inf,-eps(),nextfloat(1.))
        # The last threshold has no events, but its odds must still be valid.
        odds[1,end,3] = p
        @test_throws "forecast probabilities" R.odds_checks(out,d,c,1,y,1:n,odds)
    end
    @test position(out)==0
    @test iszero(R.point_checks(out,1,y,y,refs,g,t))
end

@testset "No partial watch results" begin
    q = repeat(reshape([-45.,-40.,-30.,-20.,-15.,-10.,0.],7,1,1),1,8,2)
    d = (;mode=:default,view=0,full=[1,2],kind=[0,0],issue=[60,120],
         y=zeros(7,2),level=[0.,-55.],point=zeros(8,2),q,tail=1.)
    io = IOBuffer()
    @test isnothing(R.watch_rates(d;io))
    before = take!(io)
    @test_throws "ordinary full" R.watch_rates(Base.structdiff(d,(;kind=d.kind));io)
    for kind in ([0],[0,0,4],[0,4])
        @test_throws "ordinary full" R.watch_rates(merge(d,(;kind));io)
    end
    @test position(io)==0
    for x in (d.point,d.level)
        old = first(x)
        x[1] = Inf
        @test_throws "point alert" R.watch_rates(d;io)
        @test position(io)==0
        x[1] = old
    end
    # The same hour agrees at the first two thresholds. The third one conflicts.
    d.y[3,1],d.y[2,2] = -155.,-65.
    @test_throws "inconsistent observations" R.watch_rates(d;io)
    @test position(io)==0
    fill!(d.y,0.)
    @test isnothing(R.watch_rates(d;io))
    @test take!(io)==before
end

@testset "An outage comparison gives each scenario one vote per issue" begin
    kind = [zeros(Int,40);1:7;1]
    n = length(kind)
    issue = 60 .* (1:n) .+ [repeat([5,15,30,45];inner=10);zeros(Int,8)]
    arrived = copy(issue)
    arrived[45] -= 60
    q = repeat(reshape(-3.:3.,7,1,1),1,8,n)
    q[:,:,1:10:40] .+= 3
    d = (;view=1,mode=:default,issue,kind,arrived,ages=fill((5,5,5,5),n),
          level=zeros(n),point=zeros(8,n),last_level=ones(n),refs=ones(7,4,n),
          y=zeros(7,n),q,tail=1.,error_sd=zeros(n))
    function subset(i)
        (;d...,issue=d.issue[i],kind=d.kind[i],arrived=d.arrived[i],ages=d.ages[i],
          level=d.level[i],last_level=d.last_level[i],point=d.point[:,i],
          refs=d.refs[:,:,i],q=d.q[:,:,i],y=d.y[:,i],error_sd=d.error_sd[i])
    end
    service(s;io=devnull) = R.outage_check(s;io,all_leads=true)
    # An ordinary row and an interruption can share the same timestamp.
    issue[41] = arrived[41] = issue[1]
    @test service(d).passed
    @test service(subset(n:-1:1)).passed

    # Each scenario at a single clock must use the same observations,
    # including the last lead and the mask of unavailable targets.
    for value in (-0.125,NaN)
        bad = deepcopy(d)
        bad.y[7,41] = value
        for report in (service,R.outage_check,R.outage_warnings,R.outage_watches)
            io = IOBuffer()
            @test_throws "inconsistent outage" report(bad;io)
            @test position(io)==0
        end
    end
    same = deepcopy(d.y)
    same[1,41] = -0.
    same[7,1] = same[7,41] = NaN
    @test isnothing(R.check_outage_observations(issue,same))

    # Squaring 256 in Int16 gives zero. The correct seventh-hour RMSE
    # includes eight outages. The same error loses in two groups.
    for T in (Int16,Float32,Float64)
        x = (;d...,issue=copy(d.issue),arrived=copy(d.arrived),y=T.(d.y),point=T.(d.point),
             refs=T.(d.refs),last_level=T.(d.last_level))
        x.issue[end] += 7*1440
        x.arrived[end] = x.issue[end]
        x.point[7:8,41] .= -256
        a = service(x)
        @test !a.passed && a.small_lost==2 && a.stability[:reverses]==2
        @test a.score7≈256/sqrt(8)
        @test R.warning_limits(x,R.outage_groups(x),1:7,devnull).losses==2
        T==Int16 && continue
        x.point[7:8,41] .= 0
        x.point[1,41] = 1
        x.point[1,end] = nextfloat(one(T))
        @test service(x).small_lost==2
        x.point[1,end] = 1
        @test service(x).passed
    end
    # No partial report if a late comparison overflows.
    huge = deepcopy(d)
    huge.point[7,end] = 1.e200
    io = IOBuffer()
    @test_throws "nonfinite comparison" service(huge;io)
    @test position(io)==0

    # The two errors 1.6 and 0 lose to a reference RMSE of 1.
    # Counting the zero twice would make that same comparison pass.
    d.point[1,41] = 1.6
    @test !service(d).passed
    repeated = subset([1:n;n])
    io = IOBuffer()
    for report in (service,R.outage_check,R.outage_warnings,R.outage_watches,R.service_counts)
        @test_throws "duplicate outage" report(repeated;io)
        @test position(io)==0
    end
    @test_throws "misaligned" service(merge(d,(;issue=reshape(issue,1,:))))
    @test_throws "outage" service(merge(d,(;view=true)))
    @test_throws "outage" service(merge(d,(;issue=[0;issue[2:end]])))
    @test_throws "outage" service(merge(d,(;kind=Float64.(kind))))

    g = R.outage_groups(d)
    @test !R.score_outage_groups(d,g;io=devnull).passed
    label = R.LOSS_NAMES[1]
    for (k,rows) in ((label,[41,n,n]),(label,[n+1]),(label,[n]),("quarter 1",[2,3]))
        changed = copy(g)
        changed[k] = rows
        @test_throws "outage" R.score_outage_groups(d,changed;io)
        @test position(io)==0
    end
    for (k,rows) in (("unassigned",[n]),("second assignment",[46]))
        @test_throws "joint outage" R.score_outage_groups(d,merge(g,Dict(k=>rows));io)
        @test position(io)==0
    end
    for sd in (-0.5,Inf)
        @test_throws "uncertainty" R.outage_watches(merge(d,(;error_sd=[zeros(n-1);sd]));io)
        @test position(io)==0
    end
    for tail in (-1.,NaN)
        @test_throws "tail" R.outage_watches(merge(d,(;tail));io)
        @test position(io)==0
    end
end
