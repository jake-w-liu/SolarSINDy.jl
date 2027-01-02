# Complete, isolated inputs to the replay reader. Unused training files
# contain labels only. No model training or external export is involved.
function record_example(dir)
    @assert dirname(dir)==RUNS && dirname(TABLE)==HOME && dirname(R.STORE)==HOME
    paths = [joinpath(dir,"split.json"); readdir(TABLE;join=true); readdir(R.STORE;join=true)]
    inputs = Dict("files"=>Dict(path=>R.digest(path) for path in paths))
    steps = map(R.STAGES) do (stage,files)
        for name in split(files)
            path = joinpath(dir,name)
            isfile(path) || write(path,"synthetic placeholder for $name")
        end
        (;stage,outputs=R.stage_files(dir,files))
    end
    write(joinpath(dir,".julia-completed.json"),R.JSON.json((;inputs,steps)))
end

function example_run(name,bounds,delta,tail,t,data,y;train=[720,1100],kwargs...)
    dir = write_split(name,train,bounds;kwargs...)
    s = R.split_rows(dir)
    names = ["driver_now","v_60b","p_max180","level_error","dst_change_1",
             R.AGE_NAMES...,"p_15","p_30b","p_60b","offset","mean_offset"]
    write(joinpath(dir,"names.txt"),join(names,'\n'))
    write(joinpath(dir,"inputs.f32"),ones(Float32,length(names),length(t)))
    values = [data[i+1]+k for k in 0:7,i in t]
    for file in ("final","base")
        write(joinpath(dir,"$file.f32"),Float32.(values))
    end
    for file in ("level","persistence")
        write(joinpath(dir,"$file.f32"),Float32.(values[1,:]))
    end
    refs = [data[i+1]+k for k in 0:6,j in 1:4,i in t]
    refs[:,2,s.train] = y[:,s.train] .- delta
    write(joinpath(dir,"references.f32"),Float32.(refs))
    for (filename,mask) in (("range",s.test),("range_training",s.train))
        rows = findall(mask)
        q = [values[k,i]+offset for i in rows,k in 1:8,offset in (-60.,-30.,-9.,0.,9.,30.,60.)]
        z = Dict{String,Any}("rows"=>rows.-1,"q"=>q,"probabilities"=>R.PROBS,"tail"=>tail,
              "widening"=>ones(7),"replay_rows"=>rows.-1,"nominal_nt"=>q[:,1:7,:],
              "gap_nt"=>fill(.02,length(rows),7))
        R.NPZ.npzwrite(joinpath(dir,"$filename.npz"),z)
    end
    record_example(dir)
    return dir
end

function example_controls(t,data)
    root = mkdir(joinpath(HOME,"baselines"))
    for run in ("A","C")
        dir = mkpath(joinpath(root,run,"operational","superlearner_rolling"))
        open(joinpath(dir,"learn_year_1995.csv"),"w") do io
            println(io,"issue_time_utc,model_step_hours,",join(R.OLD_COLUMNS,','))
            for k in R.LEADS, hour in t
                x = data[hour+1]
                row = fill(x,10)
                row[2] -= 20
                row[3] += 20
                println(io,R.EPOCH+Hour(hour),"Z,",k,",",join(row,','))
            end
        end
    end
    return root
end

function paired_runs(dirs)
    rows = [R.replay(dir,1995,1995,0,:default) for dir in dirs]
    allunique(reduce(vcat,(d.issue[d.full] for d in rows))) || error("duplicate full hours")
    return rows
end

# Every test below starts from invented Float32 columns and NPZ files.
@testset "Two runs retain their own tails and training errors" begin
    t = write_rows(60 .* collect(721:3000))
    data = [(k%23==0 ? -160. : -12.)+sin(k) for k in 0:3049]
    write(joinpath(R.STORE,"10.f64"),data)
    write(joinpath(R.STORE,"history.bin"),"0")
    y = [data[i+j+1] for j in 1:7,i in t]
    write(joinpath(TABLE,"targets.f32"),Float32.(y))
    a = example_run("a",[1300,2050],2.,0.,t,data,y)
    b = example_run("b",[2051,2999],19.,1.,t,data,y)
    controls = example_controls(t,data)
    runs = paired_runs([b,a])
    @test sum(d->length(d.full),runs)==1699-13
    @test runs[1].tail==1. && runs[2].tail==0.
    @test all(d->all(d.q[:,8,:].>d.q[:,1,:]),runs)
    ref = map(runs) do d
        errors = R.past_errors(d,1)
        get(errors,R.error_class(0.,0.),errors[-1])[51]
    end
    @test ref[[1,2,1]] ≈ [19.,2.,19.] atol=2e-5 rtol=0
    @test_throws "duplicate full hours" paired_runs([a,a])
    @test_throws "wrong split" R.exclusion_errors(a)
    @test_throws "no assessment rows" R.replay(a,1995,1995,1,:default)
    for d in runs
        out = IOBuffer()
        R.full_check(d,controls;io=out)
        lines = split(String(take!(out)),'\n')
        @test count(x->startswith(x,"C5 ") && occursin("coverage =",x),lines)==6
        @test count(x->startswith(x,"C4 ") && occursin("CRPS ",x),lines)==6
        @test count(x->any(startswith("C3 ($x,"),lines),(-50.,-100.))==2
    end
    # Run A's monthly coverage diagnostic over all six historical step sizes.
    d = runs[2]
    months = yearmonth.(R.EPOCH .+ Hour.(d.issue[d.full].÷60 .- 1))
    at_default = 0
    for h in R.LEADS, step in (0.,.002,.005,.01,.02,.04)
        lo,hi,w = R.interval_replay(d,h;step)
        target = d.y[h,d.full]
        covered = lo .<= target .<= hi
        @test all(isfinite,w) && all(lo .<= hi)
        for m in unique(months)
            use = (months .== Ref(m)) .& isfinite.(target)
            count(use)>=400 || continue
            @test 0<=mean(covered[use])<=1
        end
        if step==.01
            at_default += 1
            @test (lo,hi,w)==R.interval_replay(d,h)
        end
    end
    @test at_default==6

    # Rebuild each synthetic record with invalid bytes to reach numerical
    # validation beyond the ordinary training-file digest checks.
    firstrow = first(d.r)
    for (field,width,idx,value) in (("final",8,1,NaN32),("base",8,1,Inf32),
                                    ("references",28,1,NaN32))
        path = joinpath(a,field*".f32")
        original = read(path)
        altered = copy(reinterpret(Float32,original))
        altered[width*(firstrow-1)+idx] = value
        write(path,altered)
        record_example(a)
        @test_throws "missing forecast or reference" R.replay(a,1995,1995,0,:default)
        write(path,original)
    end
    file = joinpath(a,"range.npz")
    original = read(file)
    for (idx,value) in (((1,1,2),Inf),((2,7,6),1.))
        z = R.NPZ.npzread(file)
        # Center this one row on zero for the original non-increasing test.
        z["q"][2,7,:] = collect(-3.:3.)
        z["q"][idx...] = value
        R.NPZ.npzwrite(file,z)
        record_example(a)
        @test_throws "invalid quantiles" R.replay(a,1995,1995,0,:default)
        write(file,original)
    end
    record_example(a)
    @test R.replay(a,1995,1995,0,:default).issue==d.issue

    # A four-dimensional reference array cannot stand in for a single
    # run's four columns of seven leads, even on otherwise inactive rows.
    refsfile = joinpath(a,"references.f32")
    refs = read(refsfile)
    write(refsfile,repeat(refs,6))
    record_example(a)
    @test_throws "wrong size" R.replay(a,1995,1995,0,:default)
    write(refsfile,refs)
    record_example(a)

    # A view without rows of its own and a partial hour change the sample
    # only in the expected places.
    views = joinpath(TABLE,"views.i8")
    flags = read(views)
    flags[firstrow] = 1
    write(views,flags)
    record_example(a)
    mixed = R.replay(a,1995,1995,0,:default)
    @test mixed.issue==d.issue[2:end] && mixed.point==d.point[:,2:end]
    @test R.replay(a,1995,1995,1,:default).issue==d.issue[1:1]
    flags[firstrow] = 0
    write(views,flags)
    issues = joinpath(TABLE,"issues.i64")
    times = copy(reinterpret(Int64,read(issues)))
    times[firstrow] += 5
    write(issues,times)
    z = R.NPZ.npzread(file)
    z["replay_rows"] = z["replay_rows"][2:end]
    z["nominal_nt"] = z["nominal_nt"][2:end,:,:]
    z["gap_nt"] = z["gap_nt"][2:end,:]
    R.NPZ.npzwrite(file,z)
    record_example(a)
    between = R.replay(a,1995,1995,0,:default)
    @test between.issue[1]==d.issue[1]+5
    @test between.full==2:length(d.issue) && between.point==d.point
    times[firstrow] -= 5
    write(issues,times)
    write(file,original)
    record_example(a)
end

@testset "Native command requires the annual baseline root" begin
    args = ["full","a","1995","1995","0","default"]
    @test_throws "provide the baseline CSV root" R.cli(args)
    @test_throws "takes no baseline CSV root" R.cli(["outages";args[2:end];HOME])
    @test_throws "Usage" R.cli(["full","a","1995","1995","0","other",HOME])
    @test_throws "missing full-hour baseline" R.cli([args;joinpath(HOME,"absent")])

    root = joinpath(HOME,"baselines")
    @test_throws "missing full-hour baseline" R.cli([args;joinpath(root,"A","operational")])
    incomplete = joinpath(HOME,"missing_leads")
    dir = mkpath(joinpath(incomplete,"A","operational","superlearner_rolling"))
    open(joinpath(dir,"learn_year_1995.csv"),"w") do io
        println(io,"issue_time_utc,model_step_hours,",join(R.OLD_COLUMNS,','))
        println(io,R.EPOCH+Hour(1300),"Z,1",repeat(",1.0",length(R.OLD_COLUMNS)))
    end
    @test_throws "missing baseline lead" R.cli([args;incomplete])

    # A syntactically valid request must still fail when the forecast
    # loses. The seventh hour adds 6 nT to persistence in this fixture.
    d = R.replay(joinpath(RUNS,"a"),1995,1995,0,:default)
    @test sum(abs2,d.point[7,:]-d.y[7,:]) > sum(abs2,d.last_level-d.y[7,:])
    @test !redirect_stdout(()->R.cli([args;root]),devnull)

    # Positive control for the executable only. Supply perfect synthetic
    # outcomes and one interval miss per ten starts on the same fixed split.
    # This oracle is never a fitted model or an estimate of forecast skill.
    oracle = joinpath(RUNS,"oracle")
    cp(joinpath(RUNS,"a"),oracle)
    target = vcat(d.y,minimum(d.y;dims=1))
    values = R.matrix(oracle,"final",8,d.s.n)
    values[:,d.r] = target
    write(joinpath(oracle,"final.f32"),values)
    file = joinpath(oracle,"range.npz")
    z = R.NPZ.npzread(file)
    z["q"] = [target[k,j]+u+(j%10==1 ? 5 : 0) for j in axes(target,2),k in 1:8,u in -3.:3.]
    z["nominal_nt"] = z["q"][:,1:7,:]
    R.NPZ.npzwrite(file,z)
    record_example(oracle)

    script = normpath(joinpath(@__DIR__,"..","..","storm.jl"))
    project = joinpath(dirname(script),"native")
    args[2] = "oracle"
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$project --threads=1 --check-bounds=yes $script $args $root`
    out = IOBuffer()
    proc = run(pipeline(ignorestatus(cmd);stdout=out))
    report = String(take!(out))
    @test proc.exitcode==0
    @test occursin(r"C2 7h all n=744 .* pass",report)
    @test count(contains(" h (coverage = "),split(report,'\n'))==6
    @test occursin("(c2 = 0, c3 = 0, c4 = 0, c5 = 0, passed = true)",report)
end

@testset "Errors on left-out storms in both views" begin
    # One storm of a single hour. The run leaves out three days on each side.
    t = write_rows(60 .* repeat(721:3000,2))
    n = length(t)÷2
    write(joinpath(TABLE,"views.i8"),[zeros(Int8,n);ones(Int8,n)])
    data = [-12. + sin(k) for k in 0:3049]
    data[1500+1] = -210.
    write(joinpath(R.STORE,"10.f64"),data)
    y = [data[i+j+1] for j in 1:7,i in t]
    write(joinpath(TABLE,"targets.f32"),Float32.(y))
    bounds = [720,2900]
    dir = example_run("storm",bounds,0.,.2,t,data,y;train=bounds,leave_out=-200)
    out = IOBuffer()
    R.exclusion_errors(dir;io=out)
    lines = split(strip(String(take!(out))),'\n')
    @test length(lines)==14
    # The point rises by 1 nT an hour. The best reference is that line or
    # the last level.
    stored(x) = Float64(Float32(x))
    rms(h,rise) = sqrt(mean(abs2(stored(data[i+1]+rise)-stored(data[i+h+1])) for i in 1500-72:1500+72))
    for (line,(view,h)) in zip(lines,((v,h) for v in 0:1 for h in 1:7))
        @test startswith(line,"(fit = \"storm\", view = $view, h = $h, n = 145, ")
        model,best = parse.(Float64,match(r"model = (\S+), best = (\S+)\)",line).captures)
        @test model ≈ rms(h,h-1) && best ≈ min(rms(h,0),rms(h,h-1))
    end
end
