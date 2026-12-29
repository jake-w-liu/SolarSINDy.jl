using Test, Random, Dates, Libdl
include(joinpath(@__DIR__,"..","storm.jl"))
const R = StormResearch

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
        end
        withenv("HOLD_SCORES"=>"1") do
            @test_throws ErrorException R.replay(d,2014,2019,1,:default)
        end
        @test_throws ErrorException R.replay(d,2014,2019,2,:default)
        @test_throws ErrorException R.checked_run("../norm")
    end
end

@testset "Strict outage and quarter comparisons" begin
    n = 48
    kind = [zeros(Int,40); 1:7; 1]
    issue = 60 .* (1:n) .+ [repeat([5,15,30,45];inner=10);zeros(Int,8)]
    q = repeat(reshape(-3.:3.,7,1,1),1,8,n)
    q[:,:,1:10:40] .+= 3
    d = (;view=1,mode=:default,issue,kind,arrived=issue,ages=fill((5,5,5,5),n),
         level=zeros(n),point=zeros(8,n),last_level=ones(n),refs=ones(7,4,n),y=zeros(7,n),q)
    check() = R.outage_check(d;io=devnull)
    @test check().passed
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

@testset "Independent tree reader against native LightGBM" begin
    R.check_engine()
    rng = Xoshiro(32)
    x = randn(rng,Float32,3,600)
    label = Float64.(x[1,:]) .+ .2 .* x[3,:]
    x[1,1:13:end] .= NaN32
    for (kind,weights) in (("quantile alpha=0.5",ones(600)),("regression",repeat([1.,2.],300)))
        params = R.COMMON * " objective=$kind num_leaves=9 min_data_in_leaf=15"
        t,expected = R.with_data(x,label,weights,params) do ds
            R.boost(ds,params,25,x,1:600)
        end
        buf = IOBuffer()
        R.write_forest(buf,"demo",[t,t])
        seekstart(buf)
        tree = R.SF.read_ensemble(buf)
        @test maximum(abs.(map(tree,eachcol(x)) .- expected)) < 1e-6
        @test all(isfinite,expected)
    end
    @test_throws ErrorException R.with_data(identity,x,label,zeros(600),"")
    @test_throws ErrorException R.write_forest(IOBuffer(),"bad",["Tree=0\nnum_leaves=1\n"])
    @test !any(p->occursin(r"(?i)(libpython|numpy)",p),Libdl.dllist())
end

@testset "Storm weights and weekly sensitivity" begin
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
