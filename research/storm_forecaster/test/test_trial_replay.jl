using Test
isdefined(@__MODULE__,:StormResearch) || include(joinpath(@__DIR__,"..","storm.jl"))

# Synthetic training record with a partial hour followed by eight full hours.
# The two views exercise the lag and station rules separately.
function trial_replay_fixture(R,dir,tab,view;stale=false, inputs=())
    hours = [170000; 170279:170287]
    issues = 60 .* (hours .+ 1)
    issues[2] += 5
    arrived = copy(issues)
    stale && (arrived[4:end] .= issues[3])
    known = hours .- 2
    n = length(hours)
    splitfile = joinpath(dir,"split.json")
    write(splitfile,"""{"train":[170000,170025],"test":[170279,170295]}""")
    y = zeros(Float32,7,n)
    y[1,3] = view==0 ? 3 : 2.5
    for (name,data) in (("issues.i64",issues),("kinds.i8",zeros(Int8,n)),("views.i8",fill(Int8(view),n)),
                        ("arrived.i64",arrived),("known_hours.i64",known),("targets.f32",y))
        write(joinpath(tab,name),data)
    end
    for file in ("left_out.u8","left_out_targets.u8")
        write(joinpath(dir,file),zeros(UInt8,last(hours)+200))
    end
    names = String[R.AGE_NAMES...,"driver_now","level_error","dst_change_1",R.StormTrial.ADAPTIVE_INPUTS...,"v_60b","p_max180"]
    append!(names,["spread_$k" for k in 1:7])
    x = zeros(Float32,length(names),n)
    x[1:3,:] .= 1
    x[4,:] .= 24
    if view==1
        x[3,:] .= 24
        x[R.feature(names,"level_error"),:] .= 2
    end
    x[R.feature(names,"mean_offset"),4:end] .= 5
    write(joinpath(dir,"names.txt"),join(names,"\n")*"\n")
    for (feature,value) in inputs
        x[R.feature(names,feature),3] = value
    end
    write(joinpath(dir,"inputs.f32"),x)
    for (name,k) in (("level",1),("persistence",1),("references",28),("base",8),("final",8))
        write(joinpath(dir,name*".f32"),zeros(Float32,k,n))
    end
    rows = collect(1:n-1)
    q = [Float32(k-4) for j in rows,h in 1:8,k in 1:7]
    z = Dict{String,Any}("rows"=>rows,"probabilities"=>R.PROBS,"q"=>q,"tail"=>.2,"widening"=>ones(7),
                         "replay_rows"=>rows[2:end],"nominal_nt"=>Float64.(q[2:end,1:7,:]),"gap_nt"=>fill(.01,n-2,7))
    R.NPZ.npzwrite(joinpath(dir,"range.npz"),z)
    inputs = Dict(path=>R.digest(path) for path in [splitfile; readdir(tab;join=true)])
    steps = map(R.STAGES) do (stage,files)
        for f in split(files)
            path = joinpath(dir,f)
            isfile(path) || write(path,"unused")
        end
        Dict("stage"=>stage,"outputs"=>R.stage_files(dir,files))
    end
    write(joinpath(dir,".julia-completed.json"),R.JSON.json(Dict("inputs"=>Dict("files"=>inputs),"steps"=>steps)))
end

@testset "Slow correction learns from the development trial intervals" begin
    R = StormResearch
    for view in 0:1
        mktempdir() do root
            dir = mkdir(joinpath(root,"run"))
            tab = mkdir(joinpath(root,"table"))
            trial_replay_fixture(R,dir,tab,view)
            withenv("STORM_TABLE"=>tab) do
                # A short split cannot supply a complete issue day.
                plain = R.replay(dir,2014,2014,view,:default)
                quiet = R.replay(dir,2014,2014,view,:default;quiet_bias=true)
                @test quiet.point==plain.point && quiet.q==plain.q
                @test_throws "chronological" R.replay(dir,2014,2014,view,:default;quiet_bias=true,use_clock=false)
                @test_throws "quiet feedback" R.replay(dir,2014,2014,view,:trial;quiet_bias=true)
                for mode in (:default,:recovery,:clock,:adaptive,:trial)
                    d = R.replay(dir,2014,2014,view,mode)
                    lag = view==0 && mode in (:adaptive,:trial)
                    margin = view==1 && mode in (:clock,:adaptive,:trial)
                    lower,upper,width = R.interval_replay(d,1)
                    lo,hi,_ = R.interval_replay(d,1;step=0.)
                    @test d.full==collect(2:9)
                    @test lo ≈ d.q[2,1,d.full]
                    @test hi ≈ d.q[6,1,d.full]
                    # Once the first outcome arrives, only the changed limits
                    # contain it. Drift starts with the following full hour.
                    j = view==0 ? 2 : 4
                    w = exp(lag || margin ? -.001 : .009)
                    @test all(isone,width[1:j-1])
                    @test width[j] ≈ w
                    spread = sqrt((2w)^2 + (lag ? 2*1.6448536269514722^2 : 0.))
                    @test lower[j] ≈ (lag ? .5 : 0.)-spread
                    @test upper[j] ≈ (lag ? .5 : margin ? 1. : 0.)+spread
                    @test R.interval_replay(d,2;step=0.)[2] == fill(2.,8)
                end
            end
        end
    end
end

@testset "Replay rejects invalid clocks and measured inputs" begin
    R = StormResearch
    function assess(;kwargs...)
        mktempdir() do root
            dir = mkdir(joinpath(root,"run"))
            tab = mkdir(joinpath(root,"table"))
            trial_replay_fixture(R,dir,tab,1;kwargs...)
            withenv("STORM_TABLE"=>tab) do
                R.replay(dir,2014,2014,1,:default)
            end
        end
    end
    # The first outcome is still 125 minutes away at the recorded receipt.
    # It must not affect the fourth full hour on that stale clock.
    @test_throws "wrong receipt clock" assess(stale=true)
    for value in (-8.,Inf)
        @test_throws "invalid starting standard error" assess(inputs=["level_error"=>value])
    end
    for value in (NaN,-1.,Inf)
        @test_throws "invalid current driver" assess(inputs=["driver_now"=>value])
    end
    for field in ("v_60b","p_max180"), value in (Inf,-1.)
        @test_throws "invalid speed or pressure" assess(inputs=[field=>value])
    end
    # NaN denotes an unavailable index, speed window or pressure window.
    absent = assess(inputs=["level_error"=>NaN,"v_60b"=>NaN,"p_max180"=>NaN])
    lo,hi,_ = R.interval_replay(absent,1)
    @test (lo[1],hi[1])==(-2.,2.)
end

@testset "Quiet feedback respects the receipt clock and the day-nine reference" begin
    R = StormResearch
    minute(t) = div(R.Dates.value(t-R.EPOCH),60_000)
    a = minute(R.DateTime(2014,3,8,21))
    b = minute(R.DateTime(2014,3,14,9))
    @test R.feedback_available(a,1,1) && !R.feedback_available(a,2,1)
    times = [a,a+5,b,b]
    # Compare two rows at the same issue. The first has a page cutoff
    # that excludes March 8. The other can use the entire day.
    arrived = [a,a+5,b-5*1440-5,b]
    raw = zeros(Float32,7,4)
    raw[1,1] = 5
    reference = zeros(7,4)
    ages = fill((5,5,5,5),4)
    function adjust(v, future)
        y = fill(future,7,4)
        y[:,1] .= [10.,-13.,0.,NaN,0.,0.,0.]
        point = zeros(8,4)
        R.replay_quiet!(point,raw,reference,reference,zeros(4),zeros(4),ages,times,
                        arrived,[1,4],y,v)
        point
    end
    for v in 0:1
        p = adjust(v,500.)
        @test p==adjust(v,-500.)
        @test all(iszero,p[:,1:3])
        @test p[1,4]==5/505
        @test p[2,4]==p[8,4]==(v==1 ? 0. : -13/505)
        @test all(iszero,p[3:7,4])
    end
end

@testset "Hourly station start when the minute index is unavailable" begin
    R = StormResearch
    S,T = R.SF,R.TableRows
    n = 60
    hourly = fill(NaN32,14,n)
    hourly[13:14,4:end] .= [-12,5]
    hourly[14,26] = 8
    hourly[13:14,27] .= NaN
    rows = fill(NaN32,26,1)
    rows[25:26,1] .= [-14,7]
    late = fill(NaN32,14,2)
    late[13:14,1] .= [-16,10]
    late[13:14,2] .= [-18,11]
    t = 60*29+5
    e = R.Estimates(hourly,rows,3,reshape(Int64[t,3],2,1),late,[0,2],"fixture")
    ordinary = R.Estimates(hourly,rows,3,e.moments,late,e.before)
    request(now,cut;v=1,index=0,sd=0.,delay=0,own=0) =
        R.TableRow(now,delay==0 ? T.index_lost : T.dst_late,Int8(v),
                   S.KnownUntil(300,300,index,cut,sd),now,delay,own)
    r = request(t,26)
    m = request(t,28;delay=3,own=1)
    # No substitution for the archive, displayed Dst, a pre-station hour
    # or an hour whose midpoint precedes the 24-hour carry limit.
    @test isnothing(R.station_hour_error(e,request(t,26;v=0),25))
    @test isnothing(R.station_hour_error(ordinary,r,25))
    @test isnothing(R.station_hour_error(e,request(300,2),2))
    @test R.station_hour_error(e,request(60*49+30,25),25)==8
    @test isnothing(R.station_hour_error(e,request(60*49+35,25),25))
    @test R.station_hour_error(e,m,28)==7
    @test R.station_hour_error(e,m,27)==11
    @test R.station_hour_error(e,m,26)==10
    @test R.station_hour_error(e,m,25)==8
    @test_throws "unavailable" R.station_hour_error(e,r,27)
    @test_throws "unavailable" R.station_hour_error(e,r,26)

    # The latest admissible hour has no reading. Move back to the
    # actual start, but retain the issue cutoffs supplied to forecast.
    series(x) = fill(Float64(x),12n)
    h = R.StormHistory(R.EPOCH,(series(x) for x in (1,1,1,2,400,4,1e5,2,-14))...,
                       0,hourly[13,:])
    chosen = R.station_forecast_options(e,r,h)
    @test chosen.estimated_dst && chosen.known==S.KnownUntil(300,300,0,26,8)
    @test R.station_forecast_options(ordinary,r,h)==(;known=r.known,estimated_dst=false)
    active = request(t,28;index=348,sd=6.)
    @test R.station_forecast_options(e,active,h)==(;known=active.known,estimated_dst=false)
    @test !R.station_forecast_options(e,request(t,S.NO_HOUR),h).estimated_dst

    # The learned 4 nT enters the nominal spread once. Add only the
    # excess variance, retain the median and keep index availability.
    v = [-11.,-8.,-5.,-3.,-2.,3.,9.]
    q = repeat(reshape(v,7,1,1),1,8,4)
    a = [(5,5,7200,185),(5,5,7200,7200),(5,5,5,5),(5,5,7200,5)]
    sd = [NaN,NaN,6.,NaN]
    records = [r,request(t,S.NO_HOUR),active,m]
    errors(ages) = R.station_range_errors!(q,sd,ages,1:4,records,e,.25)
    @test_throws "whole hour" errors([(5,5,7200,180);a[2:4]])
    @test_throws "unavailable" errors([(5,5,7200,125);a[2:4]])
    range_sd = errors(a)
    @test isequal(range_sd,[8.,NaN,6.,7.]) && isequal(sd,[NaN,NaN,6.,NaN])
    @test q[:,1,2]==q[:,1,3]==v
    for (j,sigma) in ((1,8.),(4,7.))
        width = hypot(1.,2*1.6448536269514717*sqrt(sigma^2-16)/11)
        expected = -3 .+ width .* (v .+ 3)
        @test all(k->q[:,k,j]≈expected,1:8)
        @test all(==(-3.),q[4,:,j])
        d = (;full=[j],issue=fill(t,4),nominal=repeat(reshape(v,7,1,1),1,8,1),
             gap=fill(.01,8,1),error_sd=sd,range_sd,view=1)
        lo,hi,w = R.interval_replay(d,1)
        @test w==[1.] && [only(lo),only(hi)]≈expected[[2,6]]
    end
end
