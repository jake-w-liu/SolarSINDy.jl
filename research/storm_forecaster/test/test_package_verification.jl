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
