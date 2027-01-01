@testset "Interval predictors share the issue table" begin
    rng = Xoshiro(71127)
    # Reorder issues, repeat some and include missing predictors.
    n = 261
    x = randn(rng,17,n)
    x[1:43:end] .= NaN
    common = Float32.(x)
    zeroes = randn(rng,n)
    levels = 20 .* randn(rng,n)
    points = levels' .+ randn(rng,8,n)
    points[3,1] = NaN
    before = copy(common)
    for h in 1:8
        dense = vcat(common,reshape(Float32.(points[h,:] .- zeroes),1,:),
                         reshape(Float32.(points[h,:] .- levels),1,:))
        joined = R.IntervalFeatures(common,view(points,h,:),zeroes,levels)
        @test joined.common===common
        @test size(joined.offsets)==(2,n)
        @test isequal(dense,joined)
        @test isequal(Matrix(joined),dense)
        for cols in (Int[],[7,2,7,1,n],randperm(rng,n))
            @test joined[:,cols] isa Matrix{Float32}
            @test isequal(joined[:,cols],dense[:,cols])
        end
        @test isequal(view(joined,:,7),view(dense,:,7))
        @test_throws BoundsError joined[0,1]
        @test_throws BoundsError joined[20,1]
        @test_throws BoundsError joined[:,[0,n]]
        @test_throws BoundsError joined[:,[n+1]]
        if h==3
            J = R.JuliaBoost
            rows = randperm(rng,n)
            y = randn(rng,n)
            w = rand(rng,(1.,4.),n)
            m = J.fit(J.data(dense,y,w),J.Options(;min_leaf=5,leaves=7,quantile=.25),4)
            @test J.prediction(m,joined,rows)==J.prediction(m,dense,rows)
            @test R.held_prediction([m,m],joined,rows)==R.held_prediction([m,m],dense,rows)
        end
    end
    @test_throws DimensionMismatch R.IntervalFeatures(common,view(points,1,:),zeroes[2:end],levels)
    @test isequal(common,before)
end
