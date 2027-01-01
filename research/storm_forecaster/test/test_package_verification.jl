@testset "Wind feature order and interpolation belong to the same run" begin
    mktempdir() do d
        file = joinpath(d,"wind_names.txt")
        names = "vb_now\np_now\n"
        write(file,names)
        for modern in (false,true)
            key = modern ? "wind_inputs_v2" : "wind_inputs"
            mapped = raw"D:\data\wind_names.txt"
            files = Dict(mapped=>R.digest(file))
            policy = modern ? Dict("hourly_curve"=>"midpoints") : Dict{String,String}()
            training = Dict("files"=>files,"policy"=>policy)
            fields = Dict(key=>"vb_now,p_now")
            modern && (fields["hourly_curve"]="midpoints")
            verify() = R.verify_wind_inputs(training,fields,d)
            @test isnothing(verify())
            fields[key] = "p_now,vb_now"
            @test_throws "packaged wind inputs" verify()
            fields[key] = "vb_now,p_now"
            write(file,"p_now\nvb_now\n")
            @test_throws "changed training input" verify()
            files[mapped] = R.digest(file)
            @test_throws "packaged wind inputs" verify()
            write(file,names)
            files[mapped] = R.digest(file)
            files["other/wind_names.txt"] = files[mapped]
            @test_throws "ambiguous" verify()
            delete!(files,"other/wind_names.txt")
            delete!(files,mapped)
            @test_throws "missing" verify()
            files[mapped] = R.digest(file)
            other = modern ? "wind_inputs" : "wind_inputs_v2"
            fields[other] = fields[key]
            @test_throws "ambiguous wind interpolation" verify()
            delete!(fields,other)
            modern ? empty!(policy) : (policy["hourly_curve"]="midpoints")
            @test_throws "interpolation" verify()
        end
    end
end

@testset "Independent reconstruction of the hourly and seven-hour limits" begin
    S = R.SF
    z = R.ZSCORE
    # All seven hours have the same Gaussian margin. With the raw minimum
    # far below them, each requested crossing lies on the sum bound.
    q = hcat(repeat(-100 .+ 10z,1,7), -1000 .+ 10z)
    ranges = R.verification_limits(q,0.)
    for (p,v) in ((.05,ranges.low),(.5,ranges.median),(.95,ranges.high))
        @test v[1:7] == fill(-100+10*R.calibration_score(p),7)
        @test v[end] ≈ -100+10*R.normal_z(p/7) atol=2e-9
    end
    # A narrow fitted minimum shares the same median as all the hours.
    # At the median the overlap is 7/2-1/2=3. Above it the minimum cannot
    # gain probability faster than the sum, even when that sum exceeds one.
    q = hcat(repeat(-100 .+ 300z,1,7), -100 .+ .1z)
    ranges = R.verification_limits(q,0.)
    @test ranges.high[end] ≈ -100+300*R.normal_z((.95+3)/7) atol=2e-9
    @test ranges.odds[1,end] ≈ 7*R.normal_cdf(50/300)-3 atol=2e-14
    @test ranges.odds[2,end] == .5
    @test ranges.odds[3:4,end] == ranges.odds[3:4,1]
    for (delta,cap) in ((-4000.,S.LOWEST_DST_NT),(4000.,S.HIGHEST_DST_NT))
        trimmed = R.verification_limits(q .+ delta,.2)
        @test all(v->all(==(cap),v),(trimmed.low,trimmed.median,trimmed.high))
    end
    for bad in (q[1,1], NaN, Inf)
        broken = copy(q)
        broken[2,1] = bad
        @test_throws "invalid verification knots" R.verification_limits(broken,.2)
    end
    # The 56 raw knots can agree even if the published upper limit is the
    # uncorrected eighth target. Neither the direct nor the rounded path
    # may accept it. Check the odds separately from the limits.
    d = [S.ErrorDistribution(S.normal_quantile.(R.PROBS),q[:,k],0.) for k in 1:8]
    X = zeros(Float32,8,8,1)
    X[2:8,:,1] = q
    saved = R.verification_limits(X,1,0.)
    @test all(i->R.verification_limits(X,2i+1,1,0.)==saved[i],1:3)
    @test_throws ArgumentError R.verification_limits(X,4,1,0.)
    live = (;ranges...,distributions=d)
    @test isnothing(R.verify_reported_ranges(live,0.,1e-3))
    @test R.rounded_ranges_match(d,X,1,saved,1e-3)
    wrong = copy(ranges.high)
    wrong[end] = X[7,8,1]
    @test_throws "forecast limits" R.verify_reported_ranges(merge(live,(;high=wrong)),0.,1e-3)
    @test !R.rounded_ranges_match(d,X,1,merge(saved,(;high=wrong)),1e-3)
    odds = copy(ranges.odds)
    odds[1,end] = 1.
    @test_throws "forecast odds" R.verify_reported_ranges(merge(live,(;odds)),0.,1e-3)
    X[2,1,1] += 1
    @test !R.rounded_ranges_match(d,X,1,saved,1e-3)
end

@testset "Rounded inputs can cross a split but cannot excuse a changed limit" begin
    S = R.SF
    leaf(v) = S.TreeEnsemble("fixed",Int32[-1],Int32[],Float32[],Bool[],Bool[],
                             Int32[],Int32[],Float32[v],0.)
    split_tree(v) = S.TreeEnsemble("split",Int32[1],Int32[3],Float32[1],Bool[false],Bool[false],
                                   Int32[-1],Int32[-2],Float32[v,v+.75],0.)
    quantiles = [split_tree(z-(k==8 ? 10. : 0.)) for k in 1:8, z in R.ZSCORE]
    model = S.StormModel("fixture",S.DEFAULT_EQUATION,S.TreeEnsemble[],S.TreeEnsemble[],
        nothing,fill(leaf(0.),8),S.SecondOpinion(0.,-100.,.8,-300.),quantiles,R.PROBS,ones(7),.2)
    known = S.KnownUntil(240,240,240,19)
    raw(w) = [S.error_distribution(model,w,k,-15.,0.,-15.,S.storm_size(k,-15.,-15.,0.,0.)) for k in 1:8]
    y = Float32[0,0,1]
    x = copy(y)
    x[end] = nextfloat(x[end])
    data = fill(-15f0,8,8,1)
    for (k,d) in enumerate(raw(y))
        data[2:8,k,1] = d.values
    end
    expected = R.verification_limits(data,1,model.tail)
    d = raw(x)
    function reported(p)
        v = S.quantile_of.(d,p)
        v[end] = S.lowest_limit(d,v,p)
        return v
    end
    odds = [S.probability_below(u,v) for v in S.STORM_LEVELS_NT, u in d]
    odds[:,end] .= S.chance_of_lowest.(Ref(d),S.STORM_LEVELS_NT)
    live = (;low=reported(.05),median=reported(.5),high=reported(.95),odds,distributions=d)
    @test isnothing(R.verify_reported_ranges(live,model.tail,1e-3))
    @test maximum(R.range_differences(live,expected)) > 1
    wrong = copy(live.high)
    wrong[end] = S.quantile_of(d[end],.95)
    @test_throws "forecast limits" R.verify_reported_ranges(merge(live,(;high=wrong)),model.tail,1e-3)
    mktempdir() do dir
        write(joinpath(dir,"names.txt"),"zero_level\nlevel_error\ndriver\n")
        write(joinpath(dir,"inputs.f32"),y)
        for name in ("base","second","spread","level")
            write(joinpath(dir,name*".f32"),fill(name=="spread" ? 0f0 : -15f0,name=="level" ? 1 : 8))
        end
        matches(w,reference) = R.rounded_forecast_matches((;dir,model,data),1,1,w,fill(-15.,8),
                                                          known,reference,1e-3)
        @test matches(x,expected)
        @test !matches(Float32[0,0,1.01],expected)
        @test !matches(x,merge(expected,(;high=wrong)))
        inputs = joinpath(dir,"inputs.f32")
        for bad in (Inf32,-Inf32)
            corrupt = Float32[0,bad,1]
            @test !matches(corrupt,expected)
            write(inputs,corrupt)
            @test !matches(x,expected)
            @test !matches(corrupt,expected)
            write(inputs,y)
        end
        blank = Float32[0,NaN,1]
        @test !matches(blank,expected)
        write(inputs,blank)
        @test !matches(x,expected)
        @test matches(blank,expected)
        write(inputs,y)
        write(joinpath(dir,"second.f32"),Float32[])
        @test_throws EOFError matches(x,expected)
    end
end

@testset "Verification checks the model against its own run" begin
    mktempdir() do d
        rows = collect(Int64,1:4000)
        values = reshape(Float32.(1:32000) ./ 1000,8,:)
        values[8,:] .= values[1,:]
        z = Dict{String,Any}("rows"=>rows,"q"=>repeat(reshape(collect(1f0:7f0),1,1,:),4000,8,1),
                             "probabilities"=>R.PROBS,"tail"=>1.0,"widening"=>ones(7))
        write(joinpath(d,"final.f32"),hcat(zeros(Float32,8),values))
        write(joinpath(d,"check_rows.i64"),rows)
        check = Array{Float32}(undef,8,8,4000)
        check[1,:,:] = values
        check[2:8,:,:] = permutedims(z["q"],(3,2,1))
        write(joinpath(d,"check_values.f32"),check)
        @test R.verification_sample(d,z,4001) == (rows.+1,check)
        # The first stored row is outside the sample. A NaN there is only
        # valid while the split also excludes that row from the held set.
        unused = fill(NaN32,8)
        write(joinpath(d,"final.f32"),hcat(unused,values))
        @test R.verification_sample(d,z,4001) == (rows.+1,check)
        larger = copy(z)
        larger["rows"] = [0;rows]
        larger["q"] = cat(z["q"][1:1,:,:],z["q"];dims=1)
        @test_throws "invalid held point" R.verification_sample(d,larger,4001)
        write(joinpath(d,"final.f32"),hcat(zeros(Float32,8),values))
        for bad in (0,4001)
            write(joinpath(d,"check_rows.i64"),[bad;rows[2:end]])
            @test_throws "outside the held sample" R.verification_sample(d,z,4001)
        end
        write(joinpath(d,"check_rows.i64"),[2;rows[2:end]])
        @test_throws "distinct" R.verification_sample(d,z,4001)
        write(joinpath(d,"check_rows.i64"),rows)
        for k in 1:8
            bad = copy(check)
            bad[k,8,4000] += 1
            write(joinpath(d,"check_values.f32"),bad)
            @test_throws "verification data" R.verification_sample(d,z,4001)
        end

        files = Dict{String,Vector{UInt8}}()
        for name in R.MODEL_FILES[2:end]
            write(joinpath(d,name),name)
            files[name] = read(joinpath(d,name))
        end
        write(joinpath(d,"names.txt"),"first\nsecond\n")
        write(joinpath(d,"equation"),"1.0,2.0")
        write(joinpath(d,"second_opinion.txt"),"0.5,-100.0,0.8,-150.0")
        fields = "equation=1,2\nsecond_opinion=0.5,-100,0.8,-150\ninputs=first,second\n" *
                 "probabilities=0.01,0.05,0.25,0.5,0.75,0.95,0.99\nwidening=1,1,1,1,1,1,1\ntail=1\n"
        files["model.txt"] = collect(codeunits(fields))
        @test isnothing(R.verify_model_components(d,z,files))
        for (key,old,new) in (("tail","tail=1","tail=1.2"),("inputs","first,second","second,first"),
                              ("equation","equation=1","equation=2"),("second_opinion","0.5,-100","0.25,-100"),
                              ("probabilities","0.01,","0.02,"),("widening","widening=1","widening=2"))
            files["model.txt"] = collect(codeunits(replace(fields,old=>new)))
            @test_throws "packaged $key" R.verify_model_components(d,z,files)
        end
        files["model.txt"] = collect(codeunits(fields))
        for name in R.MODEL_FILES[2:end]
            push!(files[name],0)
            @test_throws "packaged $name" R.verify_model_components(d,z,files)
            pop!(files[name])
        end

        # Real-time and archive stores have identically named wind files.
        write(joinpath(d,"1.f64"),"received")
        write(joinpath(d,"start_values.f32"),"estimates")
        sources = ["start_values.f32","1.f64"]
        hashes = Dict("here\\$name"=>R.digest(joinpath(d,name)) for name in sources)
        hashes["elsewhere/1.f64"] = "other"
        verify() = R.verify_source_group(hashes,d,"start_values.f32",sources,"received")
        @test isnothing(verify())
        write(joinpath(d,"1.f64"),"different")
        @test_throws "received input 1.f64" verify()
        hashes["elsewhere/start_values.f32"] = "other"
        @test_throws "ambiguous" verify()
    end
end
