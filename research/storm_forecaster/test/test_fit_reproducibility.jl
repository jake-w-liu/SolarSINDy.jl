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
