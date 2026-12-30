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
