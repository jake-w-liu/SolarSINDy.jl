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
        @test occursin("[deterministic: 1]",t)
        @test occursin("[force_col_wise: 1]",t)
        t2,expected2 = R.with_data(x,label,weights,params) do ds
            R.boost(ds,params,25,x,1:600)
        end
        @test t2 == t
        @test expected2 == expected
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
