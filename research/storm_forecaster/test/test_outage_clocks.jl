module OutageClockTests
using Test, Random
include(joinpath(@__DIR__,"..","storm.jl"))
const R = StormResearch
const T = R.TableRows
const S = R.SF
const epoch = 60*3200

# Simulate a natural wind gap after a ground interruption and, separately,
# the same gap after all feeds were stopped at the same instant.
function generate(view,delays,joint)
    n = length(delays)
    issue = epoch .+ 60 .* collect(1:n)
    arrived = issue .- delays
    rows = map(1:n) do i
        a = S.known_at(arrived[i])
        k = S.known_at(issue[i])
        limits = joint[i] ? a : S.KnownUntil(k.field,k.plasma,a.index,a.hour)
        R.TableRow(issue[i],T.dst_and_index_late,Int8(view),limits,arrived[i],0,0)
    end
    ages = [(t+5,t+5,t+5,60cld(t,60)) for t in delays]
    q = repeat(reshape(Float64.(-3:3),7,1,1),1,8,n)
    d = (;view,mode=:default,issue,arrived,ages,kind=fill(6,n),r=collect(1:n),
          y=zeros(7,n),point=zeros(8,n),refs=zeros(7,4,n),level=zeros(n),
          last_level=zeros(n),q)
    return d,rows
end

@testset "Natural gaps cannot identify the assigned intervention" begin
    for v in (0,1)
        d,rows = generate(v,[60,60,360,425,490,560],[true,false,true,false,false,false])
        d.ages[1]=d.ages[2]=(65,65,65,120)
        d.ages[3]=(365,365,365,420)
        d.ages[4]=(50,50,430,480)
        d.ages[5]=(30,45,495,540)
        d.ages[6]=(60,55,565,600)
        original = R.outage_groups(d)
        @test original["all data silent through 720 min"]==[3,4,5,6]
        @test original["all data silent through 180 min"]==[1,2]
        result = R.interruption_groups(d,rows)
        @test result.comparison==[0 4;0 2]
        @test result.byage["wind and ground withheld, ground age through 720 min"]==[3]
        @test result.byage["only ground withheld, ground age through 720 min"]==[4,5,6]
        @test result.byage["only ground withheld, ground age through 180 min"]==[2]
        @test result.bydelay["only ground withheld, delay through 60 min"]==[2]
        @test result.bydelay["wind and ground withheld, delay through 360 min"]==[3]
        for g in (result.byage,result.bydelay)
            @test g[R.LOSS_NAMES[6]]==collect(1:6)
            @test length(g)==5
            @test sort!(reduce(vcat,[x for (k,x) in g if k!=R.LOSS_NAMES[6]]))==collect(1:6)
            @test !R.score_outage_groups(d,g;io=devnull).passed
        end
        @test R.outage_groups(d)==original
        @test !R.outage_check(d;io=devnull).passed
        d.ages[2]=(5,5,65,60)
        @test R.interruption_groups(d,rows).comparison==[1 3;0 2]
        @test_throws "newer" R.interruption_groups(merge(d,(ages=fill((5,5,65,60),6),)),rows)
        @test_throws "row" R.interruption_groups(merge(d,(r=reverse(d.r),)),rows)
        @test_throws "duplicate" R.interruption_groups(merge(d,(r=fill(1,6),)),rows)
        @test_throws "outside" R.interruption_groups(merge(d,(r=collect(0:5),)),rows)
        @test_throws "metadata" R.interruption_groups(merge(d,(r=[1],)),rows)
        @test_throws "row" R.interruption_groups(merge(d,(view=1-v,)),rows)
        @test_throws "receipt" R.interruption_groups(merge(d,(arrived=d.arrived .- 5,)),rows)
        @test_throws "row" R.interruption_groups(merge(d,(kind=zeros(Int,6),)),rows)
    end
end

@testset "Clock edges, floor of the hour and simultaneous cutoffs" begin
    for delta in (5,55,60,65,175,180,355,360,365,720,1380), joint in (false,true)
        d,rows = generate(1,[delta],[joint])
        if joint && delta>360
            @test_throws "six hours" R.interruption_groups(d,rows)
            continue
        end
        k = R.interruption(only(rows),only(d.issue),only(d.arrived),only(d.ages),1)
        @test k.joint==joint && k.delta==delta
        @test k.age==min(delta+5,60cld(delta,60))
    end
    d,rows = generate(1,[5],[true])
    r = only(rows)
    for v in (S.KnownUntil(r.known.field+1,r.known.plasma,r.known.index,r.known.hour),
              S.KnownUntil(r.known.field,r.known.plasma,r.known.index+1,r.known.hour))
        wrong = R.TableRow(r.issue,r.kind,r.view,v,r.moment,0,0)
        @test_throws "cutoff" R.interruption_groups(d,[wrong])
    end
    # Inputs have to respect all four age cutoffs, including the condition
    # that an hourly observation can end exactly at the cutoff.
    for a in ((5,10,10,60),(10,5,10,60),(10,10,5,60),(10,10,10,0))
        @test_throws "newer" R.interruption_groups(merge(d,(ages=[a],)),rows)
    end
    for v in (0,1), m in 0:5:55, delta in (5,55,60,65,180,355,360)
        t = epoch+60+m
        receipt = t-delta
        cut = S.known_at(receipt)
        row = R.TableRow(t,T.dst_and_index_late,Int8(v),cut,receipt,0,0)
        # Independent enumeration of completed Dst hours.
        hours = t-600-m:60:t
        age = t-maximum(filter(<=(receipt),hours))
        check(d) = R.interruption(row,t,receipt,(delta+5,delta+5,delta+5,d),v)
        @test check(age).age==min(age,delta+5)
        @test check(5*S.AGE_LIMIT_BINS).age==delta+5
        @test_throws "newer" check(age-5)
        @test_throws "hourly" check(age+5)
    end
end

@testset "Service availability and assessment use different denominators" begin
    # Compare the replay decision with the service itself. A recent
    # index without a usable hourly anchor cannot make an issue current.
    n = 432
    t = n*5
    z = zeros(n)
    for offset in (0.,NaN), field in (360,365,7200), plasma in (5,7200),
        index in (5,360,365,7200), dst in (360,420,7200)
        h = S.StormHistory(R.EPOCH,z,z,z,fill(5.,n),fill(420.,n),fill(2.,n),
            fill(1e5,n),fill(2.,n),z,0,fill(offset,div(n,12)))
        k = S.KnownUntil(div(t-field,5),div(t-plasma,5),div(t-index,5),div(t-dst,60)-1)
        latest = S.newest_known(h,k,t)
        ages = S.elapsed_minutes(t,latest)
        sd = isfinite(S.storm_level(h,latest).level) ? 0. : NaN
        @test R.available_at_issue(ages,sd) == S.current_inputs(h,t,k)
    end
    d,_ = generate(1,[355,360],[true,true])
    d.ages[1] = (360,360,360,360)
    d.ages[2] = (365,365,365,420)
    d = merge(d,(;error_sd=[0.,0.]))
    # A miss on a withheld issue still counts in the unchanged strict score.
    d.point[1,2] = 1.
    saved = deepcopy(d)
    counts = R.service_counts(d;io=devnull)
    @test sum(counts.total)==2 && counts.total[7]==2
    @test sum(counts.withheld)==1 && counts.withheld[7]==1
    @test isequal(d,saved)
    @test R.outage_check(d;io=devnull).small_lost > 0
    @test_throws "uncertainty" R.available_at_issue(d.ages[1],-1.)
    @test_throws "uncertainty" R.available_at_issue(d.ages[1],Inf)
    @test_throws "ages" R.available_at_issue((360,0,-5,0),0.)
    @test_throws "aligned" R.service_counts(merge(d,(;issue=d.issue .+ 1));io=devnull)
    @test_throws "aligned" R.service_counts(merge(d,(;error_sd=[0.]));io=devnull)
    @test_throws "type" R.service_counts(merge(d,(;kind=[1,8]));io=devnull)
end
end
