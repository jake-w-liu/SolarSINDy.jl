using Test, Random, Dates, Libdl
include(joinpath(@__DIR__,"..","storm.jl"))
const R = StormResearch
include("check_outage_speed.jl")
include("test_outage_wind_fit.jl")
include("test_onset_priority.jl")

@testset "Wind gap training and replay options" begin
    mktempdir() do dir
        path = joinpath(dir,"fit")
        @test R.wind_gap_option(String[],"assess")== (nothing,String[])
        @test R.wind_gap_option(["--station","a","--wind-gap",path,"--dst-lag"],"assess")==
              (path,["--station","a","--dst-lag"])
        for args in (["--wind-gap"],["--wind-gap",""],["--wind-gap","--dst-lag"],
                     ["--wind-gap","a","--wind-gap","b"])
            @test_throws ErrorException R.wind_gap_option(args,"assess")
        end
        for stage in ("onset-priority","watches")
            @test_throws ErrorException R.wind_gap_option(["--wind-gap",path],stage)
        end
        for mode in setdiff(collect(R.MODES),[:default,:recovery])
            @test_throws "default or recovery" R.replay("absent",2014,2019,1,mode;wind_gap=path)
        end
        withenv("STORM_ALLOW_POST2019"=>"1") do
            @test_throws "sealed" R.fit_wind_gap("absent",path)
            @test_throws "sealed" R.replay("absent",2014,2019,1,:default;wind_gap=path)
        end
        write(path,"existing")
        @test_throws "new wind gap" R.fit_wind_gap("absent",path)
        @test read(path,String)=="existing"
        # A second writer wins between validation and publication.
        mktemp(dir) do tmp,io
            write(io,"second")
            close(io)
            @test_throws Base.IOError R.publish_wind_gap(tmp,path)
            @test read(path,String)=="existing"
            @test R.publish_wind_gap(tmp,path*".new")==path*".new"
        end
        @test read(path*".new",String)=="second"
    end
end

@testset "Normal scores at the stored calibration knots" begin
    fitted = R.calibration_score.(R.PROBS)
    @test isequal(R.ZSCORE,fitted)
    @test isequal(fitted,[-2.326347874040846,-1.6448536269514729,
        -0.6744897501960818,-0.0,0.6744897501960818,1.6448536269514717,2.326347874040846])
    @test all(>(0),diff(collect(first.(R.CALIBRATION_SCORES))))
    @test all(>(0),diff(collect(last.(R.CALIBRATION_SCORES))))
    @test all(p -> p in first.(R.CALIBRATION_SCORES), (R.PROBS..., R.WATCH_PROBS..., .999))
    for (p,z) in R.CALIBRATION_SCORES
        # Recompute the inverse at higher precision. Historical scores
        # fix the rounding of the grid, with no change to its probabilities.
        exact = -sqrt(big(2))*R.SpecialFunctions.erfcinv(2BigFloat(p))
        @test abs(exact-z) <= 16eps(z)
        @test R.calibration_score(p) === z
    end
    @test R.calibration_score(.317) == R.normal_z(.317)
end

@testset "Wind-speed replay is paired and visible only through the cutoff" begin
    S = R.SF
    n = 100*288
    origin = DateTime(1995)
    h = S.StormHistory(origin,fill(1.,n),fill(-2.,n),fill(5.,n),fill(6.,n),
        fill(400.,n),fill(5.,n),fill(1e5,n),fill(1.,n),fill(NaN,n),0,fill(NaN,n÷12))
    a,b = origin+Day(30),origin+Day(82)
    firstbin = 30*288
    h.v[firstbin+1:firstbin+4] .= NaN
    h.b[firstbin+144-12:firstbin+144] .= NaN
    d = OutageSpeedCheck.paired(h,a,b,48)
    @test length(d.issues)==103
    @test d.incomplete == d.missing_field == 1
    stats = OutageSpeedCheck.compare(d)
    @test stats.paired == 103 && stats.blocks == 3
    @test stats.revised < stats.baseline && all(<(0),stats.by_lead)
    @test stats == OutageSpeedCheck.compare(d)
    @test_throws ErrorException OutageSpeedCheck.paired(h,a,DateTime(2020),48)
end

@testset "Persistence uses ten days ending at issue and respects the receipt cutoff" begin
    S = R.SF
    n = 20*288
    t = 18*1440 + 55
    dst = fill(NaN,n÷12)
    h = S.StormHistory(DateTime(2015),fill(1.,n),fill(-2.,n),fill(5.,n),fill(6.,n),
        fill(400.,n),fill(5.,n),fill(1e5,n),fill(1.,n),fill(NaN,n),0,dst)
    ws = S.Workspace()
    wind = S.WindRun(S.DEFAULT_EQUATION,h)
    function control(cutoff)
        k = S.known_at(t;index_delay=12*1440,dst_delay_hours=cutoff)
        refs, last = zeros(7,4,1), zeros(1)
        R.reference_row!(refs,last,1,ws,h,S.DEFAULT_EQUATION,wind,t,k,fill(NaN,7,1))
        return only(last),refs
    end
    for age in (119,120,121,144,239,240)
        fill!(h.dst,NaN)
        j = fld(t,60)-age
        h.dst[j] = -68.
        expected = age < 240 ? -68. : -11.
        # Withholding later reports and leaving them blank must agree.
        blank = control(0)
        @test blank[1] == expected
        h.dst[j+1:end] .= -250.
        @test control(age) == blank
        @test control(age+1)[1] == -11.
        @test control(age-1)[1] == -250.
    end
end

@testset "Published sampling streams and percentile edges" begin
    @test R.uniforms(1,3) == [.5118216247002567,.9504636963259353,.14415961271963373]
    @test R.uniforms(2,2) == [.2616121342493164,.2984911434141233]
    @test R.uniforms(3,2) == [.08564916714362436,.2368105065960997]
    @test R.draws(10,1,1)[:,1] == [5,6,8,10,1,2,9,10,3,4]
    @test R.percentile([1.,2.,3.],.75)==2.5
    @test R.percentile([4.],.7)==4
    @test R.threshold32(1-1e-9) == prevfloat(1f0)
    @test R.threshold32(-1-1e-9) == prevfloat(-1f0)
    # Loss 1 at slope 3 after the first component saturates. At 2 the loss is 2.
    @test R.slope_fit([(2.,1.,1.,1.),(4.,1.,3.,1.)])≈3.
    @test R.slope_fit([(2.,1.,4.,4.),(5.,1.,4.,1.)])≈4.
end

include("test_receipt.jl")

include("test_wind_clocks.jl")
include("test_outage_warnings.jl")
include("test_outage_watches.jl")
include("test_score_guards.jl")

@testset "Calendar folds, holdouts and embargo" begin
    mktempdir() do d
        function setbounds(data)
            write(joinpath(d,"split.json"),data)
        end
        setbounds("""{"train":[0,100],"test":[276,400]}""")
        @test !R.held(R.specification(d,(0,100)))
        @test_throws ErrorException R.specification(d,(0,99))
        for bad in ("""{"train":[0,100],"test":[275,400]}""",
                    """{"train":[0,true],"test":[276,400]}""",
                    """{"train":[0,100],"test":[0,100],"leave_out":-100,"leave_out_wind":10}""",
                    """{"train":[0,100],"test":[276,219144]}""")
            setbounds(bad)
            withenv("STORM_ALLOW_POST2019"=>nothing) do
                @test_throws ErrorException R.specification(d)
            end
        end
        withenv("STORM_TABLE"=>d) do
            setbounds("""{"train":[0,300],"test":[0,300],"leave_out":-150}""")
            t = 60 .* collect(1:301)
            t[46] += 5
            for (key,val) in (("issues.i64",t),("arrived.i64",t),("known_hours.i64",t.÷60 .- 1),
                              ("views.i8",zeros(Int8,301)),("kinds.i8",zeros(Int8,301)))
                write(joinpath(d,key),val)
            end
            y = zeros(Float32,7,301)
            y[1,151] = -150
            write(joinpath(d,"targets.f32"),y)
            s = R.split_rows(d)
            @test findall(s.test) == collect(80:224)
            @test !any(s.train[74:230])
            @test s.train[73] && s.train[231]
            @test all(s.protected[81:231]) && !s.protected[80] && !s.protected[232]
            @test s.final[46] == 53
            write(joinpath(d,"left_out_targets.u8"),zeros(UInt8,length(s.left)))
            @test_throws ErrorException R.masks_for(d)
            write(joinpath(d,"arrived.i64"),t .+ 1)
            @test_throws ErrorException R.metadata(d)
            write(joinpath(d,"arrived.i64"),t .- 1)
            @test_throws ErrorException R.metadata(d)
            write(joinpath(d,"arrived.i64"),t)
            write(joinpath(d,"known_hours.i64"),t.÷60)
            @test_throws ErrorException R.metadata(d)
        end
        withenv("HOLD_SCORES"=>"1") do
            @test_throws ErrorException R.replay(d,2014,2019,1,:default)
        end
        @test_throws ErrorException R.replay(d,2014,2019,2,:default)
        @test_throws ErrorException R.checked_run("../norm")
    end
end

include("test_stage_transactions.jl")

# Synthetic archives have no measured arrival-time column. Keep
# their convention local even when testing from a measured run.
virtual_archive_fixture(f) = withenv("STORM_ARCHIVE_AXIS"=>"virtual_l1") do
    mktempdir(f)
end

@testset "Offline assessment checks the training record" begin
    virtual_archive_fixture() do root
        dir = mkdir(joinpath(root,"relocated"))
        tab = mkdir(joinpath(root,"table"))
        withenv("STORM_TABLE"=>tab) do
            inputs = Dict{String,String}()
            for name in ("split.json","issues.i64","kinds.i8","views.i8","arrived.i64",
                         "known_hours.i64","targets.f32")
                path = joinpath(name=="split.json" ? dir : tab, name)
                write(path, name=="split.json" ?
                      """{"train":[720,43608],"test":[43824,49368]}""" : name)
                inputs["C:\\old\\"*name] = R.digest(path)
            end
            steps = map(R.STAGES) do (stage,files)
                for name in split(files)
                    write(joinpath(dir,name),name)
                end
                Dict("stage"=>stage, "outputs"=>R.stage_files(dir,files))
            end
            record = joinpath(dir,".julia-completed.json")
            old = joinpath(dir,".completed.json")
            save(file,seq) = write(file,R.JSON.json(Dict("inputs"=>Dict("files"=>inputs),"steps"=>seq)))
            @test_throws "training record" R.verify_replay_files(dir)
            save(record,steps)
            withenv("STORM_ARCHIVE_AXIS"=>"measured") do
                @test_throws "wrong archive axis" R.verify_replay_files(dir)
            end
            @test isnothing(R.verify_replay_files(dir))
            pending = mkdir(joinpath(tab,R.InputStore.MARKER))
            @test_throws "busy or interrupted" R.verify_replay_files(dir)
            rm(pending)
            @test_throws "ground input history.bin" R.verify_replay_files(dir;ground=true)
            lockdir = mkdir(joinpath(dir,".chain.lock"))
            @test_throws "lock" R.verify_replay_files(dir)
            rm(lockdir)
            write(record*".tmp","")
            @test_throws "incomplete" R.verify_replay_files(dir)
            rm(record*".tmp")
            file = joinpath(dir,"final.f32")
            write(file,Float32[1.,2.,3.])
            @test_throws "final.f32" R.replay(dir,1999,1999,0,:default)
            write(file,"final.f32")
            for (base,name) in ((dir,"final.f32"),(dir,"references.f32"),(dir,"range.npz"),
                                (tab,"targets.f32"),(tab,"issues.i64"),(dir,"split.json"))
                path = joinpath(base,name)
                bytes = read(path)
                try
                    write(path, name=="split.json" ? replace(String(copy(bytes)),"720"=>"721") : reverse(bytes))
                    @test_throws ErrorException R.verify_replay_files(dir)
                finally
                    write(path,bytes)
                end
            end
            save(record,steps[1:6])
            @test isnothing(R.verify_replay_files(dir,"main"))
            @test_throws "incomplete" R.verify_replay_files(dir)
            save(record,reverse(steps))
            @test_throws "stage order" R.verify_replay_files(dir)
            save(record,steps)
            save(old,Dict(s["stage"]=>s["outputs"] for s in steps))
            @test_throws "training record" R.verify_replay_files(dir)
            rm(record)
            @test isnothing(R.verify_replay_files(dir))
            write(file,"final.f33")
            @test_throws "final.f32" R.verify_replay_files(dir)
            write(file,"final.f32")
            inputs["elsewhere/targets.f32"] = repeat("a",64)
            save(old,Dict(s["stage"]=>s["outputs"] for s in steps))
            @test_throws "targets.f32" R.verify_replay_files(dir)
            delete!(inputs,"elsewhere/targets.f32")
            delete!(inputs,"C:\\old\\issues.i64")
            save(old,Dict(s["stage"]=>s["outputs"] for s in steps))
            @test_throws "issues.i64" R.verify_replay_files(dir)
        end
    end
end

@testset "Strict outage and quarter comparisons" begin
    n = 48
    kind = [zeros(Int,40); 1:7; 1]
    issue = 60 .* (1:n) .+ [repeat([5,15,30,45];inner=10);zeros(Int,8)]
    q = repeat(reshape(-3.:3.,7,1,1),1,8,n)
    q[:,:,1:10:40] .+= 3
    arrived = copy(issue)
    arrived[45] -= 60  # kind 5 has a delayed page and a fresh station estimate
    d = (;view=1,mode=:default,issue,kind,arrived,ages=fill((5,5,5,5),n),
         level=zeros(n),point=zeros(8,n),last_level=ones(n),refs=ones(7,4,n),y=zeros(7,n),q)
    check() = R.outage_check(d;io=devnull)
    @test check().passed
    # The historical protocol scores six leads. A loss only at the fifth
    # hour must still fail the separate check of the entire service.
    service(data=d;io=devnull) = R.outage_check(data;io,all_leads=true)
    @test service().passed
    @test 6 * service().small == 7 * check().small

    # A cached replay must respect the current assessment setting.
    # A late row can be anywhere in the input, and five more minutes
    # would use the first sealed hour to interpolate the last target.
    reports = (R.outage_check,R.outage_warnings,R.outage_clocks,R.outage_watches)
    withenv("STORM_ALLOW_POST2019"=>nothing) do
        last_ok = 60*(R.FIRST_TEST_HOUR-7)
        edge = deepcopy(d)
        edge.issue[41] = last_ok
        edge.arrived[41] = last_ok
        @test service(edge).passed
        edge.issue[41] += 5
        for report in reports
            sink = IOBuffer()
            @test_throws "post-2019 assessment is sealed" report(edge;io=sink)
            @test position(sink)==0
            withenv("HOLD_SCORES"=>"1") do
                @test_throws "disables assessment" report(d;io=sink)
                @test position(sink)==0
            end
        end
        @test_throws "post-2019 assessment is sealed" R.score_outage_groups(edge,Dict();io=devnull)
    end
    points = copy(d.point)
    points[5,43] = 10
    issue5 = merge(d,(point=points,))
    @test R.outage_check(issue5;io=devnull).passed
    output = IOBuffer()
    loss = service(issue5;io=output)
    @test !loss.passed && loss.small_lost==1 && loss.stability[:single]==1
    @test occursin("wind lost all 5h n=1 RMSE 10.0000000 best 1.0000000 hits=1 LOSS",String(take!(output)))
    @test service(merge(d,(y=fill(NaN,7,n),))).missing == 7*(length(R.LOSS_NAMES)+4)
    points[5,43] = 0
    points[5,1:10] .= 1
    @test service(issue5).quarters==1
    # Add 199 wind outages to the one at row 43. Exactly 170 of 200
    # ranges must cover the target at hour five to meet the 85% floor.
    extra = 60 .* (n+1:n+199)
    sustained = merge(d,(issue=[issue;extra],arrived=[arrived;extra],kind=[kind;fill(3,199)],
        ages=fill((5,5,5,5),n+199),level=zeros(n+199),last_level=ones(n+199),
        refs=ones(7,4,n+199),point=zeros(8,n+199),y=zeros(7,n+199),
        q=cat(q,repeat(q[:,:,43:43],1,1,199);dims=3)))
    sustained.q[:,5,n+1:n+30] .+= 3
    @test service(sustained).passed
    sustained.q[:,5,n+31] .+= 3
    below = service(sustained)
    @test !below.passed && below.coverage==1
    @test R.outage_check(sustained;io=devnull).passed
    @test_throws ErrorException R.outage_check(merge(d,(;arrived=issue));io=devnull)
    for (field,index,value) in ((d.point,8,Inf),(d.refs,2,Inf),(d.q,3,-100.),(d.level,1,NaN),(d.y,5,Inf))
        saved=field[index]
        field[index]=value
        @test_throws ErrorException check()
        field[index]=saved
    end
    @test_throws ErrorException R.outage_check(merge(d,(;kind=kind[1:end-1]));io=devnull)
    d.ages[end]=(240,5,5,5)
    d.point[2,end]=1.3
    @test check().small_lost==1
    @test !check().passed
    report = R.sparse_groups(devnull,d,zeros(8,n),R.outage_groups(d))
    @test vec(sum(report.counts;dims=2)) == [check().small,0,1]
    @test report.stability == [1 0 0; 0 0 0; 0 0 0]
    d.ages[end]=(0,5,5,5)
    @test_throws ErrorException check()
    d.ages[end]=(240,5,5,0)
    d.ages[46]=(5,5,1445,1445)
    @test_throws ErrorException check()
    d.ages[46]=(5,5,1440,1440)
    d.y[1,47]=NaN
    @test check().missing==1
    d.point[1,1:10] .= 1
    @test check().quarters==1
    a = R.paired_alerts([.5,.5],[0.,-51.],[0.,0.],trues(2),-50.)
    @test !a.matched
end

include("test_package_verification.jl")

@testset "Causal calibration with delayed observations" begin
    for v in (0,1), h in 1:7
        n = 25
        d = (;full=collect(1:n),issue=60 .* (1:n),view=v,y=fill(50.,7,n),gap=fill(.01,7,n),
             nominal=repeat(reshape(-3.:3.,7,1,1),1,7,n),error_sd=zeros(n))
        lo,hi,w = R.interval_replay(d,h)
        delay = h+2v
        @test all(isone,w[1:delay])
        @test w[delay+1] ≈ exp(.009)
        d.y[h,end] = 0
        @test R.interval_replay(d,h) == (lo,hi,w)
        @test all(==(-2.),R.interval_replay(d,h;step=0)[1])
    end
end

@testset "Replay stretches repaired knots about their nominal median" begin
    for v in (0,1)
        # The first outcome is inside and the second outside. Space the
        # clocks so each update has matured before the next forecast.
        issue = (v==0 ? 60 : 180) .* [1,2,3]
        d = (;full=1:3, issue, view=v, y=reshape([3.,100.,0.],1,3),
             gap=ones(1,3), nominal=zeros(7,1,3), error_sd=zeros(3))
        lo,hi,w = R.interval_replay(d,1)
        @test w ≈ exp.([0.,-.001,.008])
        # Tied nominal knots become 0:6, with median 3 and half-width 2.
        @test lo ≈ 3 .- 2w
        @test hi ≈ 3 .+ 2w
        @test all(iszero,d.nominal)
    end
end

include("test_continuation_knots.jl")
include("test_interval_features.jl")
include("test_issued_versions.jl")
include("test_fit_reproducibility.jl")

if R.tree_engine() === :julia
    include("test_julia_boost.jl")
    @test !any(p->occursin(r"(?i)(libpython|numpy|lightgbm)",p),Libdl.dllist())
else
    include("test_lightgbm.jl")
end

@testset "Storm weights and weekly sensitivity" begin
    # Both integer and exact decimal CSV encodings of a whole hour are valid.
    @test R.block_hour(R.BLOCK_FIRST)
    @test R.block_hour(Float64(R.BLOCK_LAST))
    for t in (R.BLOCK_FIRST-60,R.BLOCK_LAST+60,R.BLOCK_FIRST+1,R.BLOCK_FIRST+.5,
              NaN,Inf,true,missing,"invalid")
        @test !R.block_hour(t)
    end
    gram = Matrix{Float64}(R.I,4,4)
    @test R.simplex(gram,[-1.,.5,.1,-1.]) ≈ [0.,.5,.1,0.]
    @test R.simplex(gram,[.9,.9,.3,-1.]) ≈ [.5,.5,0.,0.]
    @test R.simplex(gram,fill(-1.,4)) == zeros(4)
    @test R.regime(7200,10,7200)==5
    @test R.regime(7200,10,70)==6
    @test R.regime(5,480,5)==4
    @test_throws ErrorException R.regime(10,7300,0)
    d = (;issue=60 .* [1,2,169], y=zeros(7,3), point=fill(2.,8,3), refs=ones(7,4,3), last_level=ones(3))
    @test R.weekly_loss(d,1,[1,2])==:single
    @test R.weekly_loss(d,1,[1,2,3])==:persists
    d.point[1,3] = 0.
    @test R.weekly_loss(d,1,[1,2,3])==:reverses
end

@testset "Full-hour safeguards and reference pairing" begin
    @test R.utc_hour("1995-01-01T00:00:00.0")==0
    @test_throws ErrorException R.utc_hour("1995-01-01T00:01:00Z")
    @test R.crps_normal(0.,1.,0.) ≈ (sqrt(2)-1)/sqrt(pi)
    @test R.error_class(-100.,-100.)==13
    n = 2100
    groups = ["all"=>trues(n)]
    t = collect(1:n)
    refs = ones(n,2)
    @test R.point_checks(devnull,1,zeros(n),zeros(n),refs,groups,t)==0
    @test R.point_checks(devnull,1,zeros(n),ones(n),refs,groups,t)==1
    @test R.point_checks(devnull,1,zeros(n),fill(1.2,n),refs,groups,t)==1
    @test R.point_checks(devnull,1,zeros(n),ones(n),refs,["few"=>t.<=50],t)==0
    @test_throws ErrorException R.older_forecasts(mktempdir(),2014:2014,t)
end

@testset "Hourly control levels must match the training record" begin
    virtual_archive_fixture() do root
        store = mkdir(joinpath(root,"archive"))
        shown = mkdir(joinpath(root,"shown"))
        inputs = Dict{String,String}()
        firsthour = "history.bin"
        for (folder,name) in ((store,firsthour),(store,"10.f64"),
                              (shown,"shown_early.f64"),(shown,"shown_late.f64"))
            path = joinpath(folder,name)
            write(path, name==firsthour ? "0" : Float64[-8,-10])
            inputs["D:\\old\\"*basename(folder)*"\\"*name] = R.digest(path)
        end
        # A real-time column with the same name must not override the archive.
        inputs["elsewhere/10.f64"] = repeat("0",64)
        file = joinpath(root,".julia-completed.json")
        save() = write(file,R.JSON.json(Dict("inputs"=>Dict("files"=>inputs))))
        save()
        check(view) = R.verify_control_inputs(root,view,store,shown)
        for source in (store,shown)
            pending = mkdir(joinpath(source,R.InputStore.MARKER))
            if source==store
                @test_throws "busy or interrupted" check(0)
            else
                @test isnothing(check(0))
            end
            @test_throws "busy or interrupted" check(1)
            rm(pending)
        end
        @test isnothing(check(0))
        @test isnothing(check(1))
        for name in (firsthour,"10.f64","shown_early.f64","shown_late.f64")
            archive = name in (firsthour,"10.f64")
            path = joinpath(archive ? store : shown,name)
            original = read(path)
            try
                write(path, name==firsthour ? "1" : Float64[-8,-110])
                @test_throws name check(1)
                if archive
                    @test_throws name check(0)
                else
                    @test isnothing(check(0))
                end
            finally
                write(path,original)
            end
        end
        inputs["new/shown_early.f64"] = R.digest(joinpath(shown,"shown_early.f64"))
        save()
        @test_throws "shown_early.f64" check(1)
        @test isnothing(check(0))
        # Confirm the scorer checks the level files before it pairs any CSVs.
        inputs["new/history.bin"] = R.digest(joinpath(store,firsthour))
        save()
        d = (;issue=[60],full=[1],view=0,dir=root)
        @test_throws "history.bin" R.controls(d,root)
    end
end

@testset "Annual baseline keys and forecasts" begin
    mktempdir() do root
        years = 2014:2015
        t = [R.utc_hour("$(y)-01-01T00:00:00Z") for y in years]
        function annual(; swapped=false, extra=nothing, first=false, value=-30.)
            for run in ("A","C"), y in years
                dir = mkpath(joinpath(root,run,"operational","superlearner_rolling"))
                stamp = swapped ? sum(years)-y : y
                open(joinpath(dir,"learn_year_$y.csv"),"w") do io
                    println(io,join((:issue_time_utc,:model_step_hours,R.OLD_COLUMNS...),','))
                    for h in R.LEADS
                        special = run=="C" && y==2014 && h==2
                        function record(x,suffix)
                            # Vary the last selected column, using two UTC spellings.
                            fields = (string(stamp,"-01-01T00:00:00",suffix),h,
                                      -25,-40,-10,fill(-20,6)...,x)
                            println(io,join(fields,','))
                        end
                        duplicate = special && !isnothing(extra)
                        duplicate && first && record(extra,"Z")
                        record(special ? value : -24.,".0")
                        duplicate && !first && record(extra,"Z")
                    end
                end
            end
            R.older_forecasts(root,years,t)
        end
        original = annual()
        @test original[end,2,2,:]==[-30.,-24.]
        @test isequal(original,annual(extra=-30.))
        @test isnan(annual(extra="",value="")[end,2,2,1])
        @test_throws ErrorException annual(swapped=true)
        for first in (true,false)
            @test_throws ErrorException annual(;extra=-22.,first)
            @test_throws ErrorException annual(;extra="",first)
        end
        for value in (Inf,-Inf)
            @test_throws ErrorException annual(;value)
        end
    end
end

@testset "Verify available annual export checksums before pairing" begin
    mktempdir() do root
        name = "learn_year_2014.csv"
        t = [R.utc_hour("2014-01-01T00:00:00Z")]
        rows() = R.older_forecasts(root,2014:2014,t)
        for run in ("A","C")
            dir = mkpath(joinpath(root,run,"operational","superlearner_rolling"))
            open(joinpath(dir,name),"w") do io
                println(io,join((:issue_time_utc,:model_step_hours,R.OLD_COLUMNS...),','))
                for h in R.LEADS
                    fields = ("2014-01-01T00:00:00Z",h,-19,-33,-5,-14,fill(-20,6)...)
                    println(io,join(fields,','))
                end
            end
        end
        bare = rows()
        @test bare[4,1,1,1]==-14
        for run in ("A","C")
            file = joinpath(root,run,"operational","superlearner_rolling",name)
            path = joinpath(root,run,"SHA256SUMS")
            hash = R.digest(file)
            entry = hash*"  ./superlearner_rolling/$name\n"
            binary = uppercase(hash)*" *superlearner_rolling\\$name\r\n"
            for line in (entry,binary)
                write(path,line)
                @test isequal(bare,rows())
            end
            write(path,entry*binary)
            @test_throws "duplicate annual checksum" rows()
            write(path,entry*replace(entry,hash=>repeat("0",64)))
            @test_throws "duplicate annual checksum" rows()
            write(path,hash*"  ./other/$name\n")
            @test_throws "missing annual checksum" rows()
            write(path,entry[2:end])
            @test_throws "invalid annual checksum" rows()
            write(path,entry)
            original = read(file,String)
            write(file,replace(original,",-14,"=>",86,"))
            @test_throws "changed annual baseline" rows()
            write(file,original)
        end
        @test isequal(bare,rows())
    end
end

@testset "Each annual run uses its own persistence level" begin
    old = fill(NaN,10,2,7,4)
    for h in R.LEADS
        old[:,1,h,1] .= -12.
        old[:,2,h,1:2] .= -20.
        old[:,2,h,3] .= h==1 ? NaN : -16.
    end
    old[1,2,1,2] = -25.
    old[7,2,2,3] = NaN
    now = [-11.,-22.,-10.,NaN]
    moved = R.align_baselines!(copy(old),now)
    @test moved[7,:,1,1]==[-11.,-11.]
    @test moved[1,2,1,2]==-27.
    @test all(isnan,moved[:,1,:,2])
    @test moved[1,2,2,3]==-10.
    @test isnan(moved[7,2,2,3])
    @test all(isnan,moved[:,:,5,:])
    @test all(isnan,moved[:,:,:,4])
    @test_throws "missing scored start" R.align_baselines!(copy(old),fill(NaN,4))
    old[7,2,2,3] = -20.
    @test_throws "conflicting persistence" R.align_baselines!(copy(old),now)
    old[7,2,:,3] .= NaN
    @test_throws "missing persistence" R.align_baselines!(copy(old),now)
end

@testset "Paired storm and outage sensitivity" begin
    # Replicating a two-row week must keep both rows. The winning reference
    # changes when either week is removed.
    e = [4. 2 5; 3 4 2; 1 1 7; 8 8 0]
    labels = [20,20,24]
    before = copy(e)
    r = R.group_sensitivity(e,labels;samples=200)
    @test r.omit ≈ [2.,sqrt(12.5)-1]
    @test r == R.group_sensitivity(e[:,[3,2,1]],reverse(labels);samples=200)
    @test e == before
    @test R.error_summary(e).best ≈ sqrt(17)
    @test R.group_sensitivity(ones(3,4),[1,1,2,3];samples=30).interval == [0.,0.]
    @test_throws ErrorException R.group_sensitivity(e,[1,1,1])
    @test_throws ErrorException R.group_sensitivity(e,labels[1:2])
    @test_throws ErrorException R.group_sensitivity(e[1:2,:],labels)
    @test_throws ErrorException R.group_sensitivity(e.*Inf,labels)
    @test_throws ErrorException R.group_sensitivity(e,labels;samples=0)
    @test R.clock_history(Dict(),true)
    @test !R.clock_history(Dict(),false)
    @test !R.clock_history(Dict("leave_out"=>-200),true)
    @test !R.clock_history(Dict("leave_out_wind"=>10),true)
    d = (;r=1:2,issue=[120,180],view=1,point=e)
    @test R.aligned_points(d,d)===e
    @test_throws ErrorException R.aligned_points(d,merge(d,(;issue=[180,120])))
    @test_throws ErrorException R.aligned_points(d,merge(d,(;view=0)))
    dist = [R.SF.ErrorDistribution(R.ZSCORE,collect(-130.:10.:-70.),.2) for _ in 1:8]
    burton = fill(-140.,7)
    raw = R.SF.chance_of_lowest(dist,-100.)
    @test R.StormTrial.chance(dist,burton,-100.;weight=0.)==raw
    @test raw<=R.StormTrial.chance(dist,burton,-100.)<=R.StormTrial.chance(dist,burton,-100.;weight=1.)<=1
    @test R.StormTrial.chance(dist,burton,-200.;weight=1.)==R.SF.chance_of_lowest(dist,-200.)
    for w in (-.1,1.1,NaN)
        @test_throws ArgumentError R.StormTrial.chance(dist,burton,-100.;weight=w)
    end
    withenv("STORM_ALLOW_POST2019"=>"1") do
        @test_throws "sealed assessment" R.sensitivity("absent",:trial,"absent")
        @test_throws "sealed assessment" R.exclusion_errors("absent",:clock)
    end
end

@testset "Raw predictions and diagnostic inputs fail before censoring" begin
    mktempdir() do dir
        points = fill(-12f0,8,3)
        points[3,1] = -2050
        points[2,2] = 120
        points[:,3] .= NaN32  # Rows beyond the study are not populated.
        put() = write(joinpath(dir,"final.f32"),points)
        put()
        a = R.point_array(dir,3)
        @test a[3,1]==a[8,1]==-2000
        @test a[2,2]==100
        @test all(isnan,a[:,3])
        for bad in (Inf32,-Inf32)
            points[3,1] = bad
            put()
            @test_throws ErrorException R.point_array(dir,3)
        end
    end
    groups = Dict{String,Vector{Int}}()
    add(v,arrived,ages) = R.groups_for!(groups,5,600,arrived,ages,v,7)
    # Received station estimates can be current while the Dst page is late.
    add(1,540,(5,5,5,0))
    add(0,600,(5,5,5,65))
    @test groups["hourly Dst late 60 min"]==[7,7]
    for args in ((1,600,(5,5,5,0)),(1,595,(5,5,5,60)),(0,600,(5,5,5,55)),
                 (1,605,(5,5,5,60)),(0,600,(5,5,5,7205)))
        @test_throws ErrorException add(args...)
    end
    @test length(groups["hourly Dst late"])==2
end

include("check_dst_lag.jl")
include("check_station_response.jl")
@testset "Paired station errors are sampled by whole week" begin
    @test_throws ErrorException StationResponseCheck.paired([0,1],[1.,2.],[2.,3.])
    @test_throws ErrorException StationResponseCheck.paired([0,10080],[NaN,1.],[2.,1.])
    result = StationResponseCheck.paired([0,10080],[2.,2.],[1.,1.])
    @test result.n==2 && result.weeks==2 && result.before==2 && result.after==1
    @test all(isapprox.([-1.,-1.],result.interval))
    withenv("STORM_ALLOW_POST2019"=>"1") do
        @test_throws "sealed" StationResponseCheck.check("absent","absent")
    end
end

@testset "Pressure response matches the independent offline storm calculation" begin
    start = R.StormTrial.Start(-85.,3.,2.,(5,5,5,60))
    points = collect(-95.:-1.:-102.)
    curve = [-132.,-122.,-107.,-98.,-82.,-71.,-55.]
    q = repeat(curve,1,8)
    for inputs in ((1.,2.,1.),(3.,2.,3.),(2.,2.,NaN))
        reference, first = R.StormTrial.adaptive(start,points,q,zeros(7),(inputs...,0.,0.))
        expected = copy(points)
        weight = R.SF.station_pressure_weight(inputs...)
        for h in 5:7
            R.SF.station_pressure!(expected,h,weight,q[4,h],q[2,h])
        end
        @test reference ≈ expected atol=1e-12
        @test first==curve
    end
    # A large reported error can widen a range without becoming a driver.
    inputs = (2.,2.,2.,0.,0.)
    for sd in (18.541033f0,nextfloat(18.541033f0),50000.)
        s = R.StormTrial.Start(-85.,3.,sd,(5,5,5,60))
        reference, first = R.StormTrial.adaptive(s,points,q,zeros(7),inputs)
        expected = copy(points)
        if sd==18.541033f0
            for h in 5:7
                R.SF.station_pressure!(expected,h,7/25,q[4,h],q[2,h])
            end
        end
        @test reference ≈ expected atol=1e-12
        @test first==curve
    end
end

@testset "Delayed Dst quantiles retain the lower tail in replay" begin
    stats, score = DstLagCheck.interval([1.,1.,1.],[3.,3.,3.],[0.,2.,4.])
    @test stats.hits==1 && stats.width==2 && score==[22.,2.,22.]
    @test_throws ErrorException DstLagCheck.interval([3.],[2.],[4.])
    @test_throws ErrorException DstLagCheck.interval([1.],[2.],[NaN])
    @test_throws ErrorException DstLagCheck.week_interval([0,1],[1.,1.])
    check = DstLagCheck.week_interval([0,1,10080],[-2.,-2.,-2.])
    @test check.weeks==2 && check.change == -2 && check.interval==[-2.,-2.]
    withenv("STORM_ALLOW_POST2019"=>"1") do
        @test_throws "sealed" DstLagCheck.check("absent")
    end
    v = [-28.,-22.,-18.,-16.,-14.,-11.,-9.]
    raw = R.SF.ErrorDistribution(R.ZSCORE,v,.2)
    lag = (5,0.,5.)
    adjusted = R.SF.dst_lag_distribution(raw,lag...)
    @test adjusted.values[4] ≈ -14.
    @test adjusted.values[2] ≈ -14. - sqrt(36+5*R.ZSCORE[2]^2)
    @test adjusted.values[6] ≈ -14. + sqrt(25+5*R.ZSCORE[6]^2)
    d = (;full=[1],issue=[60],view=0,tail=.2,nominal=reshape(v,7,1,1),gap=fill(.001,1,1),
         q=reshape(adjusted.values,7,1,1),error_sd=[0.],lag_inputs=Dict(1=>lag),
         lag_slopes=Dict(1=>raw.lower_slope))
    f = R.replay_distribution(d,1,1)
    @test f.values==adjusted.values
    for level in R.SF.STORM_LEVELS_NT
        @test R.SF.probability_below(f,level)==R.SF.probability_below(raw,level)
    end
    lo,hi,width = R.interval_replay(d,1)
    @test width==[1.] && lo[1]≈f.values[2] && hi[1]≈f.values[6]
    # An older replay without either optional record keeps its ordinary interval.
    old = (;full=d.full,issue=d.issue,view=0,tail=.2,nominal=d.nominal,gap=d.gap,q=d.nominal,error_sd=[0.])
    @test R.interval_replay(old,1)==([v[2]],[v[6]],[1.])
    @test R.replay_distribution(old,1,1).lower_slope == raw.lower_slope
end

@testset "Archive columns with overlapping real-time file names" begin
    virtual_archive_fixture() do dir
        inputs = Dict{String,String}()
        for name in ["history.bin"; ["$i.f64" for i in 1:10]]
            path = joinpath(dir,name)
            write(path,"archive "*name)
            inputs["C:\\original\\store\\"*name] = R.digest(path)
        end
        wrong = joinpath(dir,"other")
        write(wrong,"real-time")
        inputs["/another/store/1.f64"] = R.digest(wrong)
        @test isnothing(R.verify_archive_inputs(inputs,dir,true))
        write(joinpath(dir,"1.f64"),read(wrong))
        @test isnothing(R.verify_archive_inputs(inputs,dir,false))
        @test_throws "ground input 1.f64" R.verify_archive_inputs(inputs,dir,true)
        inputs["/another/store/history.bin"] = R.digest(joinpath(dir,"history.bin"))
        @test_throws "ground input history.bin" R.verify_archive_inputs(inputs,dir,true)
    end
end

@testset "Second-hour fit and uncertainty from leaving out weeks" begin
    rng = Xoshiro(375)
    n = 108
    x = rand(rng,n,7)
    y = x*randn(rng,7)+randn(rng,n)
    issues = repeat(1:18,inner=6).*10080 .+ collect(1:n)
    m = R.fit_activity(x,y,issues)
    # An augmented least squares system, independent of the normal
    # equations, followed by a direct jackknife on the prediction.
    function predict(idx,blocks)
        z = x[idx,:]
        scale = sqrt.(R.mean(abs2,z;dims=1))
        w = 1 ./ hypot.(1.,R.mean(z[:,[1,2,4,5]];dims=2))
        penalty = sqrt(sum(abs2,w)/sqrt(blocks))
        a = [z .* w; R.diagm(penalty .* vec(scale))]
        b = a \ [y[idx] .* vec(w);zeros(7)]
        return x[3,:]'*b
    end
    full = predict(1:n,18)
    predictions = [predict(findall(!=(week),issues .÷ 10080),17) for week in 1:18]
    se = sqrt(17*R.var(predictions;corrected=false))
    @test R.dot(collect(m.coefficients),x[3,:]) ≈ full
    @test R.SF.activity_change(m,x[3,:]) ≈ sign(full)*max(0.,abs(full)-1.96se) atol=1e-11
    @test_throws ErrorException R.fit_activity(x,y,ones(Int,n))
    @test_throws ErrorException R.fit_activity(x,fill(Inf,n),issues)
    @test_throws ErrorException R.fit_activity(x[:,1:6],y,issues)
    @test_throws ErrorException R.fit_activity(x,y[1:end-1],issues)
    mktempdir() do dir
        file = joinpath(dir,"ground2")
        g = R.SF.GroundModel(DateTime(2014),n,ones(26),m)
        @test R.write_ground(g,file)==file
        @test R.SF.load_ground_model(file)==g
        @test R.replay_options(["--ground",file,"--plasma-relaxation"])==(nothing,true,false,false,g,false,false)
        content = readlines(file)
        @test first(content)=="DstGround2"
        @test_throws "plasma relaxation" R.replay("absent",2014,2019,0,:default;ground_model=g)
        for k in (5,6,7)
            bad = copy(content)
            bad[k] = "0"
            write(file,join(bad,'\n')*"\n")
            @test_throws Union{ArgumentError,DimensionMismatch} R.SF.load_ground_model(file)
        end
        withenv("STORM_ALLOW_POST2019"=>"1") do
            @test_throws "sealed" R.fit_ground(dir;activity=true)
        end
    end
    a = R.SF.TreeEnsemble("roots",Int32.(-(1:10)),Int32[],Float32[],Bool[],Bool[],
                          Int32[],Int32[],Float32.(1:10),0.)
    @test R.SF.evaluate(R.held_forest(a,1,2),Float32[1])==5*(3+4)
    @test_throws ErrorException R.held_forest(a,1,3)
    @test_throws ErrorException R.held_forest(a,5,2)
end

@testset "Ground fold inputs use the saved training precision" begin
    # Two values that round to adjacent Float32 numbers route opposite
    # ways at a split. The training continuation is exactly one.
    ws = R.SF.Workspace()
    driver = ones(Float32,7)
    pressure = fill(2f0,7)
    fill!(ws.hours,Float64(nextfloat(1f0)))
    fill!(ws.pressures,Float64(prevfloat(2f0)))
    stump = R.SF.TreeEnsemble("split",Int32[1],Int32[1],Float32[1],Bool[true],
        Bool[false],Int32[-1],Int32[-2],Float32[3,7],0.)
    @test stump(Float32.(ws.hours)) == 7
    # Check both predictions before replacing either. An altered or
    # nonfinite fold must fail even if its final point would be close.
    for (v,p) in ((2f0,2f0),(1f0,3f0),(1f0,NaN32),(Inf32,2f0))
        before = copy(ws.hours),copy(ws.pressures)
        @test_throws "wind fold mismatch" R.activity_wind!(ws,fill(v,7),fill(p,7),1.,2.,15)
        @test (ws.hours,ws.pressures) == before
    end
    R.activity_wind!(ws,driver,pressure,1.,2.,15)
    @test ws.hours == driver && ws.pressures == pressure
    @test stump(Float32.(ws.hours)) == 3
    fill!(ws.hours,NaN)
    fill!(ws.pressures,0.)
    R.activity_wind!(ws,fill(NaN32,7),zeros(Float32,7),NaN,0.,17)
    @test all(isnan,ws.hours) && all(iszero,ws.pressures)
end

@testset "First-hour ground residual model" begin
    # A one-column regression with two contributing weeks. Standardising
    # the constant column gives a closed form including the ridge penalty.
    t = [collect(1:15); (7*24*60) .+ collect(1:15)]
    x = zeros(30,26)
    x[:,21] .= 2
    y = fill(3.,30)
    b = R.ground_ridge(x,y,t)
    @test b[21] ≈ 1.5/(1+1/sqrt(2))
    @test count(!iszero,b)==1
    @test R.ground_ridge(x,-y,t) ≈ -b
    @test R.ground_ridge(x,zeros(30),t) == zeros(26)
    @test_throws ErrorException R.ground_ridge(x,y,1:30)
    @test_throws ErrorException R.ground_ridge(x,y[1:29],t)
    @test_throws ErrorException R.ground_ridge(x,fill(Inf,30),t)
    @test_throws ErrorException R.ground_ridge(x[:,1:25],y,t)
    mktempdir() do dir
        file = joinpath(dir,"ground")
        m = R.SF.GroundModel(DateTime(2014),30,b)
        @test R.write_ground(m,file)==file
        @test R.SF.load_ground_model(file)==m
        @test_throws ErrorException R.write_ground(m,file)
        @test R.replay_options(["--ground",file])==(nothing,false,false,false,m,false,false)
        @test R.replay_options(["--dst-lag","--ground",file,"--station-response"])==(nothing,false,true,true,m,false,false)
        @test_throws ErrorException R.replay_options(["--ground"])
        @test_throws ErrorException R.replay_options(["--ground",file,"--ground",file])
        withenv("STORM_ALLOW_POST2019"=>"1") do
            @test_throws "sealed" R.fit_ground("absent")
            @test_throws "sealed assessment" R.replay("absent",2014,2019,0,:default;ground_model=m)
        end
        @test_throws "archive" R.replay("absent",2014,2019,1,:default;ground_model=m)
        @test_throws "archive" R.replay("absent",2014,2019,0,:trial;ground_model=m)
        text = read(file,String)
        for bad in (replace(text,"DstGround1"=>"DstGround2"),replace(text,"2014"=>"2012"),
                    replace(text,"0.0,"=>"1.0,"),text*"extra\n","",repeat("1",4097))
            write(file,bad)
            @test_throws ArgumentError R.SF.load_ground_model(file)
        end
    end
end

@testset "Delayed wind chronology and reference trajectories" begin
    S = R.SF
    for mode in setdiff(collect(R.MODES),[:default,:recovery])
        @test_throws "default or recovery" R.replay("absent",2014,2019,0,mode;delay_consensus=true)
    end
    @test_throws "before 2014" R.replay("absent",2013,2019,0,:default;delay_consensus=true)
    withenv("STORM_ALLOW_POST2019"=>"1") do
        @test_throws "sealed" R.replay("absent",2014,2019,1,:recovery;delay_consensus=true)
    end
    bad = ["absent","2014","2019","0","default"]
    flag = "--delay-consensus"
    @test_throws "duplicate --delay-consensus" R.cli(["outages";bad;flag;flag])
    @test_throws "forecast scores" R.cli(["watches";bad;flag])
    @test_throws "forecast scores" R.cli(["onset-priority";bad;"no_file";flag])

    n = 40*288
    t = 39*1440+15
    h = S.StormHistory(DateTime(2015), fill(1.,n),fill(-2.,n),
        [8sin(i/10) for i in 1:n],fill(10.,n),fill(400.,n),fill(5.,n),fill(1e5,n),
        [2+sin(i/8) for i in 1:n],[sin(i/10)-78 for i in 1:n],0,fill(-75.,n÷12))
    ws = S.Workspace()
    ref = S.WindRun(S.DEFAULT_EQUATION,h)
    out,last = zeros(Float32,7,4,1),zeros(Float32,1)
    drivers = Float32[3,1,0,4,5,1,0]
    _,names = S.input_name_lists()
    columns = map(k->only(findall(==(k),names)),S.DELAY_CHANGES)
    for age in (15,65,120,125,300,900,1200,2880)
        limits = S.known_at(t;wind_delay=age)
        s = S.prepare!(ws,h,S.DEFAULT_EQUATION,ref,t,limits)
        R.reference_row!(out,last,1,S.Workspace(),h,S.DEFAULT_EQUATION,ref,t,limits,
                         reshape(drivers,:,1))
        @test S.delayed_wind(t,limits,S.elapsed_minutes(t,s.known),s.level,s.known.level_error)
        @test last[1]==Float32(s.level)
        @test S.delay_trajectories(ws.window,s.now,s.level,drivers)==out[1:3,:,1]
        o = S.naming_writer()
        S.index_inputs!(o,h,s.storm,s.level,S.zero_at(s.zero,s.issue),s.issue,s.known)
        @test S.delay_changes(h,s)==map(j->o.values[j],columns)
    end
end

@testset "Receipt alignment requires the matching model on a sealed replay" begin
    flags = (;silence_model="missing-model")
    for mode in setdiff(collect(R.MODES),[:default,:recovery])
        @test_throws "default or recovery" R.replay("absent",2014,2019,0,mode;flags...)
    end
    @test_throws "before 2014" R.replay("absent",2013,2019,1,:recovery;flags...)
    withenv("STORM_ALLOW_POST2019"=>"1") do
        @test_throws "sealed" R.replay("absent",2014,2019,0,:default;flags...)
    end
    flag = "--silence-alignment"
    absent = ["absent","2014","2019","0","default"]
    for suffix in (String[],[""],["   "],["--index-gap"])
        @test_throws "model directory" R.cli(["outages";absent;flag;suffix])
    end
    @test_throws "duplicate --silence-alignment" R.cli(["outages";absent;flag;"m";flag;"m"])
    @test_throws "forecast scores" R.cli(["watches";absent;flag;"m"])
    @test_throws "forecast scores" R.cli(["onset-priority";absent;"no_file";flag;"m"])
    for stage in ("outages","outages-all","outage-warnings","outage-watches","outage-clocks","outage-clocks-all","full","assess")
        opts = ["--index-gap",flag,"model folder","--wind-gap","gap","--delay-consensus"]
        wind, rest = R.wind_gap_option(opts,stage)
        model, rest = R.score_path(rest,stage,flag,"silence alignment","a storm model directory")
        @test model==abspath("model folder") && wind==abspath("gap")
        @test rest==["--index-gap","--delay-consensus"]
        @test R.score_path(rest,stage,flag,"silence alignment","a storm model directory")== (nothing,rest)
    end
end

@testset "Delayed Dst point correction remains a development option" begin
    for mode in setdiff(collect(R.MODES),[:default,:recovery])
        @test_throws "default or recovery" R.replay("absent",2014,2019,0,mode;dst_offset=true)
    end
    @test_throws "before 2014" R.replay("absent",2013,2019,0,:default;dst_offset=true)
    withenv("STORM_ALLOW_POST2019"=>"1") do
        @test_throws "sealed" R.replay("absent",2014,2019,1,:recovery;dst_offset=true)
    end
    bad = ["absent","2014","2019","0","default"]
    flag = "--dst-offset"
    @test_throws "duplicate --dst-offset" R.cli(["outages";bad;flag;flag])
    @test_throws "forecast scores" R.cli(["watches";bad;flag])
    @test_throws "forecast scores" R.cli(["onset-priority";bad;"no_file";flag])
    for stage in ("outages","outages-all","outage-warnings","outage-watches","outage-clocks","outage-clocks-all","full","assess")
        opts = ["--dst-lag",flag,"--index-gap","--delay-consensus"]
        selected,rest = R.score_flag(opts,stage,flag,"Dst offset correction")
        @test selected && rest==["--dst-lag","--index-gap","--delay-consensus"]
    end
    @test R.StormTrial.ADAPTIVE_INPUTS[4]=="offset"
    @test R.StormTrial.ADAPTIVE_INPUTS[5]=="mean_offset"
    estimates = fill(-70.,8,2)
    @test R.SF.dst_offset_point!(@view(estimates[:,1]),-70.,(5,5,5,180),0.,1.,6.,-2.)
    @test estimates[:,1]==[fill(-72.,3);fill(-70.,4);-72.]
    @test all(==(-70.),estimates[:,2])
end

@testset "Falling ground trend in chronological outage replays" begin
    for mode in setdiff(collect(R.MODES),[:default,:recovery])
        @test_throws "default or recovery" R.replay("absent",2014,2019,1,mode;ground_decline=true)
    end
    @test_throws "before 2014" R.replay("absent",2013,2019,0,:default;ground_decline=true)
    withenv("STORM_ALLOW_POST2019"=>"1") do
        @test_throws "sealed" R.replay("absent",2014,2019,1,:recovery;ground_decline=true)
    end
    bad = ["absent","2014","2019","0","default"]
    flag = "--ground-decline"
    @test_throws "duplicate --ground-decline" R.cli(["outages";bad;flag;flag])
    @test_throws "forecast scores" R.cli(["watches";bad;flag])
    @test_throws "forecast scores" R.cli(["onset-priority";bad;"no_file";flag])
    for stage in ("outages","outages-all","outage-warnings","outage-watches","outage-clocks","outage-clocks-all","full","assess")
        opts = ["--dst-offset",flag,"--dst-lag","--index-gap"]
        active,rest = R.score_flag(opts,stage,flag,"ground decline")
        @test active && rest==["--dst-offset","--dst-lag","--index-gap"]
    end
    buffer = fill(-60.,8,2)
    @test R.SF.ground_decline_point!(@view(buffer[:,1]),-58.,(-3f0,-6f0,-12f0,-8f0,0f0))
    @test all(buffer[1:3,1].< -60.) && buffer[8,1]==buffer[1,1]
    @test all(==(-60.),buffer[:,2])
end

@testset "Short decline in chronological outage replays" begin
    for mode in setdiff(collect(R.MODES),[:default,:recovery])
        @test_throws "default or recovery" R.replay("absent",2014,2019,1,mode;short_decline=true)
    end
    @test_throws "before 2014" R.replay("absent",2013,2019,1,:default;short_decline=true)
    withenv("STORM_ALLOW_POST2019"=>"1") do
        @test_throws "sealed assessment" R.replay("absent",2014,2019,1,:recovery;short_decline=true)
    end
    bad = ["absent","2014","2019","0","default"]
    flag = "--short-decline"
    @test_throws "duplicate --short-decline" R.cli(["outages";bad;flag;flag])
    @test_throws "forecast scores" R.cli(["watches";bad;flag])
    @test_throws "forecast scores" R.cli(["onset-priority";bad;"no_file";flag])
    for stage in ("outages","outages-all","outage-warnings","outage-watches","outage-clocks","outage-clocks-all","full","assess")
        opts = ["--ground-decline",flag,"--dst-lag"]
        active,rest = R.score_flag(opts,stage,flag,"short decline")
        @test active && rest==["--ground-decline","--dst-lag"]
    end
end

@testset "Missing minute index and trend timing" begin
    S = R.SF
    flags = (;index_gap=true,index_trend=true)
    for mode in setdiff(collect(R.MODES),[:default,:recovery])
        @test_throws "default or recovery" R.replay("absent",2014,2019,1,mode;flags...)
    end
    @test_throws "before 2014" R.replay("absent",2013,2019,0,:default;flags...)
    @test_throws "minute-index correction" R.replay("absent",2014,2019,0,:default;index_trend=true)
    withenv("STORM_ALLOW_POST2019"=>"1") do
        @test_throws "sealed" R.replay("absent",2014,2019,1,:recovery;flags...)
    end
    bad = ["absent","2014","2019","0","default"]
    flag = "--index-trend"
    @test_throws "duplicate --index-trend" R.cli(["outages";bad;flag;flag])
    @test_throws "forecast scores" R.cli(["watches";bad;flag])
    @test_throws "forecast scores" R.cli(["onset-priority";bad;"no_file";flag])
    for stage in ("outages","outages-all","outage-warnings","outage-watches","outage-clocks","outage-clocks-all","full","assess")
        opts = ["--plasma-injection",flag,"--index-gap","--delay-consensus"]
        active,rest = R.score_flag(opts,stage,flag,"index trend")
        @test active && rest==["--plasma-injection","--index-gap","--delay-consensus"]
    end
    names = reverse(last(S.input_name_lists()))
    cols = S.index_trend_columns(names)
    @test map(i->names[i],cols)==("equation_error_1","dst_change_3")
    @test_throws ArgumentError S.index_trend_columns([names;"equation_error_1"])
    @test_throws ArgumentError S.index_trend_columns(filter(!=("dst_change_3"),names))
    # Replay reads feature columns by name. Neither an unused NaN
    # nor a reordered input may change the two leads.
    x = fill(NaN32,length(names),1)
    x[cols[1],1],x[cols[2],1] = -2f0,-6f0
    point = fill(-80.,8,1)
    run = fill(-80.,7,1)
    @test S.index_trend_point!(@view(point[:,1]),@view(run[:,1]),-80.,
                               (5,5,7200,65),x[cols[1],1],x[cols[2],1])
    @test point[8,1]==point[5,1]<point[6,1]<-80.
    @test all(==(-80.),point[[1:4;7],1])
end

@testset "Severe plasma chronology and matched input columns" begin
    S = R.SF
    for mode in setdiff(collect(R.MODES),[:default,:recovery])
        @test_throws "default or recovery" R.replay("absent",2014,2019,0,mode;plasma_injection=true)
    end
    @test_throws "before 2014" R.replay("absent",2013,2019,0,:default;plasma_injection=true)
    withenv("STORM_ALLOW_POST2019"=>"1") do
        @test_throws "sealed" R.replay("absent",2014,2019,1,:recovery;plasma_injection=true)
    end
    bad = ["absent","2014","2019","0","default"]
    flag = "--plasma-injection"
    @test_throws "duplicate --plasma-injection" R.cli(["outages";bad;flag;flag])
    @test_throws "forecast scores" R.cli(["watches";bad;flag])
    @test_throws "forecast scores" R.cli(["onset-priority";bad;"no_file";flag])

    options = ["--station","station.txt",flag,"--quiet-bias","--delay-consensus"]
    active,rest = R.score_flag(options,"outages",flag,"plasma injection")
    @test active && rest==["--station","station.txt","--quiet-bias","--delay-consensus"]
    @test R.score_flag(rest,"outages",flag,"plasma injection")==(false,rest)
    @test length(options)==5

    names = last(S.input_name_lists())
    cols = S.injection_columns(names)
    @test S.INJECTION_COLUMNS()==cols
    inputs = Float32[-18,3,20,-13,-10,60,-50,-70,-8,-20,-36,10]
    row = fill(NaN32,length(names))
    for (key,value) in zip(S.INJECTION_FIELDS,inputs)
        row[R.feature(names,key)] = value
    end
    @test map(i->row[i],cols)==Tuple(inputs)
    shifted = reverse(names)
    @test map(i->row[end+1-i],S.injection_columns(shifted))==Tuple(inputs)
    output = fill(-190.,8,2)
    output[8,:] .= -200.
    refs = fill(-244.,7,4,2)
    @test S.plasma_injection!(@view(output[:,1]),@view(refs[:,:,1]),-195.,map(i->row[i],cols))
    @test output[:,1]==[-190.,-204.,-200.,-190.,-190.,-190.,-190.,-204.]
    @test output[:,2]==[fill(-190.,7);-200.]
end

@testset "Wind-independent station fit and artifact" begin
    # Two equal weeks, with constant 3 nT change and an intercept only.
    x = zeros(30,15)
    x[:,1] .= 1
    y = fill(3.,30)
    t = [collect(1:15); (7*24*60) .+ collect(1:15)]
    b = R.station_ridge(x,y,t)
    @test b[1] ≈ 3/(1+1/sqrt(2))
    @test all(iszero,b[2:end])
    @test R.station_ridge(x,-y,t) ≈ -b
    @test R.station_ridge(x,zeros(30),t) == zeros(15)
    @test_throws ErrorException R.station_ridge(x,y,1:30)
    @test_throws ErrorException R.station_ridge(x,y[1:29],t)
    @test_throws ErrorException R.station_ridge(x,fill(Inf,30),t)
    @test_throws ErrorException R.station_ridge(x[:,1:12],y,t)
    mktempdir() do dir
        file = joinpath(dir,"station")
        m = R.SF.StationModel(DateTime(2014),30,b)
        @test R.write_station(m,file)==file
        @test R.SF.load_station_model(file)==m
        withenv("STORM_ALLOW_POST2019"=>"1") do
            @test_throws "sealed" R.fit_station("absent")
            @test_throws "sealed assessment" R.replay("absent",2014,2019,1,:default;plasma_relaxation=true)
            @test_throws "sealed assessment" R.replay("absent",2014,2019,1,:default;dst_lag=true)
            @test_throws "sealed assessment" R.replay("absent",2014,2019,1,:recovery;station_response=true)
            @test_throws "sealed assessment" R.replay("absent",2014,2019,1,:recovery;index_gap=true)
            for mode in R.MODES
                @test_throws "sealed assessment" R.replay("absent",2014,2019,1,mode;station_model=m)
            end
        end
        @test_throws ErrorException R.write_station(m,file)
        @test R.replay_options(String[])==(nothing,false,false,false,nothing,false,false)
        @test R.replay_options(["--plasma-relaxation"])==(nothing,true,false,false,nothing,false,false)
        @test R.replay_options(["--station",file])==(m,false,false,false,nothing,false,false)
        @test R.replay_options(["--dst-lag"])==(nothing,false,true,false,nothing,false,false)
        @test R.replay_options(["--dst-lag","--station",file,"--plasma-relaxation"])==(m,true,true,false,nothing,false,false)
        @test_throws ErrorException R.replay_options(["--dst-lag","--dst-lag"])
        @test R.replay_options(["--station-response"])==(nothing,false,false,true,nothing,false,false)
        @test R.replay_options(["--station-response","--dst-lag","--station",file])==(m,false,true,true,nothing,false,false)
        @test_throws ErrorException R.replay_options(["--station-response","--station-response"])
        @test R.replay_options(["--index-gap"])==(nothing,false,false,false,nothing,true,false)
        @test R.replay_options(["--index-gap","--station",file,"--dst-lag"])==(m,false,true,false,nothing,true,false)
        @test_throws ErrorException R.replay_options(["--index-gap","--index-gap"])
        @test R.replay_options(["--plasma-partition","--plasma-relaxation"]) ==
              (nothing,true,false,false,nothing,false,true)
        @test_throws ErrorException R.replay_options(["--plasma-partition","--plasma-partition"])
        @test_throws ErrorException R.replay("",2014,2019,0,:recovery;plasma_partition=true)
        for (view,mode) in ((1,:default),(0,:trial),(0,:adaptive),(0,:clock))
            @test_throws ErrorException R.replay("",2014,2019,view,mode;
                plasma_partition=true,plasma_relaxation=true)
        end
        for mode in (:clock,:adaptive,:trial)
            @test_throws "default or recovery" R.replay("absent",2014,2019,1,mode;index_gap=true)
        end
        for mode in (:clock,:adaptive,:trial)
            @test_throws "default or recovery" R.replay("absent",2014,2019,1,mode;station_response=true)
        end
        for mode in (:adaptive,:trial)
            @test_throws "already adjust" R.replay("absent",2014,2019,0,mode;dst_lag=true)
        end
        for args in (["--station",file,"--plasma-relaxation"],["--plasma-relaxation","--station",file])
            @test R.replay_options(args)==(m,true,false,false,nothing,false,false)
        end
        for args in (["--station"],["--extra"],["--station",file,"--station",file],
                     ["--plasma-relaxation","--plasma-relaxation"])
            @test_throws ErrorException R.replay_options(args)
        end
        text=read(file,String)
        for bad in (replace(text,"DstStation1"=>"DstStation2"),replace(text,"2014"=>"2012"),
                    replace(text,"dst_change_1"=>"unknown"),text*"extra\n","",repeat("1",4097))
            write(file,bad)
            @test_throws ArgumentError R.SF.load_station_model(file)
        end
        @test readdir(dir)==["station"]
    end
    mktempdir() do dir
        v1 = R.SF.StationModel(DateTime(2014),30,b)
        v2 = R.SF.StationModel(DateTime(2014),30,b;carry=true)
        path = R.write_station(v2,joinpath(dir,"carry"))
        @test R.SF.load_station_model(path)==v2
        @test R.replay_options(["--station",path])[1]==v2
        @test v1.checksum != v2.checksum && v2.carry && !v1.carry
        @test readline(path)=="DstStation2"
        text = read(path,String)
        for tag in ("DstStation1","DstStation3")
            write(path,replace(text,"DstStation2"=>tag))
            @test_throws ArgumentError R.SF.load_station_model(path)
        end
        withenv("STORM_ALLOW_POST2019"=>"1") do
            @test_throws "sealed" R.fit_station("absent";carry=true)
            @test_throws "sealed assessment" R.replay("absent",2014,2019,1,:default;station_model=v2)
        end
    end
end

include("check_plasma_partition.jl")

@testset "Calibrate only on the declared partition training rows" begin
    P = PartitionCheck
    # Range rows are paired by year, using three distinct 150-tree folds.
    forest=R.SF.TreeEnsemble("range",Int32.(-(1:450)),Int32[],Float32[],
        Bool[],Bool[],Int32[],Int32[],repeat(Float32[1,2,3];inner=150),0.)
    @test [P.held_range(forest,f)(Float32[]) for f in 0:2]==[450.,900.,1350.]
    @test forest(Float32[])==900.
    @test_throws ErrorException P.held_range(forest,3)
    @test_throws ErrorException P.held_range(P.held_range(forest,1),0)
    @test_throws "through 2013" R.replay("",2013,2019,0,:recovery;plasma_partition=true,plasma_relaxation=true)
    # The optimum exactly matches each target on a different branch.
    a = (issue=[P.minute(1996),P.minute(1997)],train=trues(2),y=[-68.,-122.],
         p=[-70.,-120.],main=[8.,0.],tail=[0.,-64.])
    @test P.fit(a,1:2)==(best=(.25,4/128),worst=-1.)
    @test P.fit((;a...,tail=[0.,64.]),1:2).best==(0.,0.)
    @test P.corrected(-99.,-1.)==-99.
    @test P.corrected(-100.,-1.)==-101.
    @test_throws ErrorException P.fit((;a...,train=[true,false]),1:2)
    @test_throws ErrorException P.fit((;a...,tail=[1.,-64.]),1:2)
    @test_throws ErrorException P.fit(a,1:1)
    withenv("HOLD_SCORES"=>"1") do
        @test_throws "HOLD_SCORES" P.check("absent","absent")
    end
end

include("check_relaxation.jl")
@testset "Chronological plasma relaxation comparison" begin
    # The minimizer for point 0, control 4 and target 1 is one quarter.
    # Coincident forecasts get no weight and the fit stays on the segment.
    a = zeros(7,4)
    b = fill(4.,7,4)
    y = ones(7,4)
    y[2,:] .= -1
    y[3,:] .= 5
    b[4,:] .= 0
    @test RelaxationCheck.fit_share(a,b,y)==[.25,0.,1.,0.,.25,.25,.25]
    @test_throws ErrorException RelaxationCheck.fit_share(a,b,fill(NaN,7,4))
    @test_throws ErrorException RelaxationCheck.fit_share(a,b[:,1:3],y)
    @test_throws ErrorException RelaxationCheck.fit_share(zeros(7,0),zeros(7,0),zeros(7,0))
    year_start(y) = 1440Dates.value(Date(y)-Date(1995))
    t = year_start(2001)
    train,valid = RelaxationCheck.periods([t-176*60-5,t-176*60,t-5,t,year_start(2004)],2001)
    @test train==[1] && valid==[4]
    @test_throws ErrorException RelaxationCheck.periods([t-5,t],2001)
    clock = year_start.(1998:3:2013)
    r = RelaxationCheck.compare(clock,zeros(7,6),fill(4.,7,6),ones(7,6);io=devnull)
    @test r.hours==collect(1:7) && r.average==.25 && r.rows==6
    r = RelaxationCheck.compare(clock,zeros(7,6),fill(4.,7,6),zeros(7,6);io=devnull)
    @test isempty(r.hours) && r.average==0
    withenv("STORM_ALLOW_POST2019"=>"1") do
        @test_throws "sealed" RelaxationCheck.check("absent","absent")
    end
end

@testset "Hourly storm watches and episode boundaries" begin
    hours = [0,1,3,4,5,10,12]
    y = fill(NaN,7,length(hours))
    y[1,1] = -50
    y[:,3] .= -10
    y[1,6] = -80
    events = R.watch_outcomes(hours,y,-50.)
    @test events.crossed == Bool[1,0,0,0,0,1,0]
    @test events.known == Bool[1,0,1,0,0,1,0]
    @test isempty(events.starts)
    # Episode 1 has a known hit and an incomplete window. Episode 2 is
    # conclusively quiet. A gap starts another episode even if alerts persist.
    on = Bool[1,1,1,0,1,1,0]
    @test R.watch_episodes(hours,on,events) ==
        (;hours=5,known_hours=3,hit_hours=2,episodes=4,resolved=3,hits=2)
    @test R.watch_episodes(hours,falses(7),events).episodes == 0
    @test_throws ErrorException R.watch_outcomes(reverse(hours),y,-50.)
    @test_throws ErrorException R.watch_outcomes([0,0,3,4,5,8,10],y,-50.)
    @test_throws ErrorException R.watch_outcomes(hours,y[1:6,:],-50.)
    y[2,3] = -80
    y[1,4] = -10
    @test_throws ErrorException R.watch_outcomes(hours,y,-50.)
    y[1,4] = -Inf
    @test_throws ErrorException R.watch_outcomes(hours,y,-50.)
    t = collect(0:30)
    storm = [j+h==25 ? -100. : 0. for h in 1:7, j in t]
    @test R.watch_outcomes(t,storm,-100.).starts == [25]
    storm[1,1] = NaN
    @test isempty(R.watch_outcomes(t,storm,-100.).starts)
    @test R.watch_leads(t,t.>=22,[25]) == [3]
    @test R.watch_leads(t,t.>25,[25]) == [0]
    @test isempty(R.watch_leads(t[1:24],trues(24),[25]))
    @test R.watch_leads(0:70,trues(71),[60]) == [48]
    # The eighth distribution can trigger an additional watch, and a
    # stronger present level is a point alert even if all seven points recover.
    q = repeat(reshape([-45.,-40.,-30.,-20.,-15.,-10.,0.],7,1,1),1,8,2)
    q[:,8,1] .-= 10
    d = (;mode=:default,view=1,full=[1,2],kind=[0,0],issue=[60,120],
         y=zeros(7,2),level=[0.,-55.],point=zeros(8,2),q,tail=1.)
    io = IOBuffer()
    R.watch_rates(d;io)
    lines = split(String(take!(io)),'\n')
    group = findfirst(s->startswith(s,"(limit = -50.0,"),lines)
    @test occursin("threshold = :point, hours = 1,",lines[group+1])
    # The eighth target alone gives .05 at -50, but here even the
    # sum of the seven hourly probabilities is below .05.
    probs = [R.SF.probability_below(R.replay_distribution(d,k,1),-50.) for k in 1:8]
    @test sum(probs[1:7]) < .05 && probs[8] ≈ .05
    @test occursin("threshold = 0.05, hours = 0,",lines[group+2])
    # Give the hourly curves enough mass for the eighth curve to
    # decide at the threshold, including immediately adjacent knots.
    q[1,1:7,1] .= -52.
    q[2,1:7,1] .= -46.
    R.watch_rates(d;io)
    lines = split(String(take!(io)),'\n')
    @test occursin("threshold = 0.05, hours = 1,",lines[group+2])
    @test occursin("threshold = 0.3, hours = 0,",lines[group+5])
    for (x,expected) in ((prevfloat(-50.),1),(nextfloat(-50.),0))
        q[2,8,1] = x
        R.watch_rates(d;io)
        line = split(String(take!(io)),'\n')[group+2]
        @test occursin("threshold = 0.05, hours = $expected,",line)
    end
    @test_throws ErrorException R.watch_rates(merge(d,(;mode=:trial));io=devnull)
    withenv("HOLD_SCORES"=>"1") do
        @test_throws "disables assessment" R.watch_rates(d;io=devnull)
    end
end

@testset "Reproducible equation-only range calibration" begin
    c = (4.,2.,1.,8.)
    @test R.fallback_extra(c,0.,0.) == 0
    @test R.fallback_extra(c,2.,1.) ≈ sqrt(16*(1-exp(-1))+1)
    @test R.fallback_extra(c,25.,0.) == 8
    q = (-2.,-1.,.25,1.,2.)
    @test R.fallback_bound(q,3,2.,8.) == .5
    @test R.fallback_bound(q,1,2.,8.) < -4.
    @test R.fallback_bound(q,5,2.,0.) == 4.
    @test R.fallback_loss((;hours=[0.],unseen=[0.],scale=ones(8,1),errors=zeros(8,1)),
                         [1],(-2.,-1.,0.,1.,2.),c) ≈ .14
    x = repeat(reshape(collect(1.:80.),8,10),1,3)
    d = (;errors=x,scale=ones(8,30),hours=repeat([0.,2.,25.];inner=10),unseen=zeros(30))
    fit = R.fallback_fit(d)
    @test fit.q == (4.95,20.75,40.5,60.25,76.05)
    @test R.fallback_fit(d)==fit
    @test_throws ErrorException R.fallback_fit(merge(d,(;errors=zeros(8,30))))
    @test_throws ErrorException R.fallback_fit(merge(d,(;hours=zeros(30))))
    @test_throws ErrorException R.fallback_fit(merge(d,(;scale=zeros(8,30))))
    @test_throws ErrorException R.fallback_fit(merge(d,(;unseen=ones(30))))
    @test_throws ErrorException R.fallback_fit(merge(d,(;errors=x[1:7,:])))
    mktempdir() do dir
        write(joinpath(dir,"split.json"),"""{"train":[0,100],"test":[276,400]}""")
        withenv("HOLD_SCORES"=>"1") do
            @test_throws "disables assessment" R.fallback_check(dir;io=devnull)
        end
    end
end
