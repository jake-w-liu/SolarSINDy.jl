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
