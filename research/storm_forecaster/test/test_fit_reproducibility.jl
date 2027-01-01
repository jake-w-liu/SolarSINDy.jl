@testset "The native Julia design leaves the reference engine unloaded" begin
    # Run this even when the optional library is installed for the
    # independent comparison later in the suite.
    function julia_design(engine)
        x = reshape(collect(Float32,1:1200),2,600)
        R.fitting_data(engine,x,collect(1.:600.),ones(600),"max_bin=32") do data
            data isa R.JuliaBoost.Data
        end
    end
    loaded() = any(path->occursin("lightgbm",lowercase(basename(path))),Libdl.dllist())
    @test !loaded()
    withenv("STORM_TREE_ENGINE"=>"julia") do
        @test julia_design(R.tree_engine())
    end
    @test !loaded()
end

@testset "Pressure training uses a single rounded penalty" begin
    # The halfway mean itself rounds to 1.0. Scaling before rounding
    # preserves the next bit that decides a near-tied missing branch.
    @test R.pressure_penalty([1.,nextfloat(1.)]) == nextfloat(10.)
    w = [1e-10, 3.0, 2.0^20, 1., nextfloat(1.), 2.0^-35, 17.75]
    ref = Float64(sum(BigFloat.(w)) * 10 / length(w))
    @test R.pressure_penalty(w) == R.pressure_penalty(reverse(w)) == ref
    @test R.pressure_penalty(repeat(w,257)) == ref
    @test R.pressure_penalty(fill(.125,19)) == 1.25
    @test_throws "no eligible" R.pressure_penalty(Float64[])
    for x in (-1.,0.,NaN,Inf)
        @test_throws "invalid pressure weight" R.pressure_penalty([1.,x])
    end
end

@testset "Byte-stable interval archives" begin
    mktempdir() do dir
        a,b = joinpath.(dir,["a.npz","b.npz"])
        data = Dict{String,Any}("rows"=>Int64[1,3], "tail"=>.75, "q"=>[NaN32 0f0; -0f0 1f0])
        R.write_interval_archive(a,data)
        R.write_interval_archive(b,Dict(reverse(collect(data))))
        @test read(a) == read(b)
        # The local header has a fixed date and time in DOS representation.
        @test read(a)[11:14] == UInt8[0x00,0x60,0x21,0x28]
        archive = R.ZipFile.Reader(a)
        try
            @test [f.name for f in archive.files] == ["q.npy","rows.npy","tail.npy"]
        finally
            close(archive)
        end
        recovered = R.NPZ.npzread(a)
        @test keys(data) == keys(recovered)
        for k in keys(data)
            @test typeof(recovered[k]) === typeof(data[k])
            @test isequal(recovered[k],data[k])
        end
        # A malformed value must not leave an open archive, even on Windows.
        @test_throws MethodError R.write_interval_archive(b,Dict("bad"=>Ref(:unsupported)))
        rm(b)
        @test !ispath(b)
    end
end

@testset "Pressure forecasts at zero and missing observations" begin
    S = R.SF
    function compare_pressure(models,stored,p)
        n = 1020
        q = S.DEFAULT_EQUATION
        m = S.equation_only_model(q)
        model = S.StormModel(m.identity,q,m.wind,models,nothing,m.corrections,
                             m.second,m.quantiles,m.probabilities,m.widening,m.tail)
        h = S.StormHistory(R.DateTime(1995),
            (fill(x,12n) for x in (1.,0.,-4.,5.,400.,5.,100000.,p,-15.))...,0,fill(-15.,n))
        ws = S.Workspace()
        t = 60000
        state = S.prepare!(ws,h,q,S.WindRun(q,h),t,S.known_at(t))
        S.predict_wind!(ws,model,state)
        now = S.measured_pressure(ws.window)
        @test isequal(now,p)
        return R.wind_difference(ws.pressures,stored,now)
    end
    mktempdir() do home
        tab = mkdir(joinpath(home,"table"))
        withenv("STORM_HOME"=>home,"STORM_TABLE"=>tab,"STORM_TREE_ENGINE"=>"julia") do
            # A compact synthetic pressure design over five training folds.
            anchors = [1000+y*8766+t for y in 0:4 for t in 0:60]
            held = length(anchors)+1:length(anchors)+4
            append!(anchors,46000:46003)
            issue = (anchors .+ 1)*60
            n = length(anchors)
            now = ones(Float32,n)
            empty_training = first(held)-1
            now[empty_training] = 0
            now[held] .= (0,-0.,NaN,1)
            for (name,data) in (("issues.i64",issue),("arrived.i64",issue),("known_hours.i64",anchors),
                    ("views.i8",zeros(Int8,n)),("kinds.i8",zeros(Int8,n)),("wind_bin.i64",issue .÷ 5 .- 1),
                    ("wind_names.txt","p_now"),("wind_inputs.f32",now))
                write(joinpath(tab,name),data)
            end
            function fit(name,y)
                dir = mkdir(joinpath(home,name))
                write(joinpath(dir,"split.json"),R.JSON.json(Dict("train"=>[832,40000],"test"=>[46000,46100])))
                write(joinpath(tab,"pressure_targets.f32"),y)
                masks = R.split_rows(dir)
                @test findall(masks.test)==held && masks.train[empty_training]
                R.regress(dir,:pressure)
                return dir,R.matrix(dir,"pressure",7,n)
            end
            y = fill(3.99931f0,7,n)
            dir,stored = fit("original",y)
            models = S.read_ensembles(joinpath(dir,"pressure.trees"),"pressure",7)
            @test all(iszero,stored[:,empty_training:first(held)+1])
            @test all(isnan,stored[:,held[3]])
            @test compare_pressure(models,stored[:,held[1]],0.)==0
            @test compare_pressure(models,stored[:,held[3]],NaN)==0
            # The Float64 measurement lies exactly halfway between two
            # Float32 inputs. Scaling the five folds only after summing
            # raises the verification gap above the 1e-6 limit.
            p = 1. + Float64(eps(1f0))/2
            @test Float32(p)==now[last(held)]
            @test compare_pressure(models,stored[:,last(held)],p)<1e-6
            @test stored[:,last(held)]==Float32[m(Float32[1])^2 for m in models]
            # Neither the zero-denominator row nor the held outcomes enter a fit.
            y[:,empty_training:end] .= 0
            other,repeated = fit("changed",y)
            @test isequal(stored,repeated)
            @test read(joinpath(other,"pressure.trees"))==read(joinpath(dir,"pressure.trees"))
        end
    end
    @test R.wind_difference([0.],Float32[0],0.)==0
    @test R.wind_difference([0.],Float32[1],0.)==Inf
    @test R.wind_difference([1.],Float32[1],0.)==Inf
    @test R.wind_difference([NaN],Float32[0],0.)==Inf
    @test R.wind_difference([1.],Float32[2],2.)==(1-eps(2f0))/2
end

@testset "Exported quantile predictions and leave-one-fold-out rows" begin
    S = R.SF
    withenv("STORM_TREE_ENGINE"=>"julia") do
        mktempdir() do home
            x = zeros(Float32,2,8)
            x[1,end] = NaN32
            y = repeat(reshape([-2.,.25,-1.87,1.,3.3,4.51],1,:),8,1)
            d = (;selected=collect(1:6),own=collect(1:6),test=collect(7:8),x,
                 value=zeros(8,8),zero=zeros(8),level=zeros(8),fold=[0,1,2,0,1,2,0,1],
                 z=y,wt=[1.,4.,1.,4.,1.,4.])
            dir = mkdir(joinpath(home,"original"))
            scores = R.fit_quantiles(dir,d,3)
            @test scores.qo == scores.qu
            trees = S.read_tree_file(joinpath(dir,"range.trees"))
            for i in d.test, h in 1:8
                values = [x[:,i];0f0;0f0]
                expected = sort!([trees["range_$(h)_$k"](values) for k in 1:7])
                @test scores.qt[:,h,i-6] == expected
            end
            # Replacing labels in fold 0 cannot affect its own predictions.
            changed = copy(y)
            changed[:,[1,4]] .= 8
            newer = R.fit_quantiles(mkdir(joinpath(home,"new")),merge(d,(z=changed,)),3)
            @test scores.qu[:,:,[1,4]] == newer.qu[:,:,[1,4]]
            @test scores.qt != newer.qt
        end
    end
end
