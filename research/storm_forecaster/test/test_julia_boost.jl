module JuliaTreeTests
using Test, Random, Statistics, SHA, Libdl
include(joinpath(@__DIR__,"..","native","julia_boost.jl"))
const J = JuliaBoost
module Portable
include(joinpath(@__DIR__,"..","..","..","src","storm_forecaster","trees.jl"))
end

# Exhaust the breakpoints and the stationary point of every finite
# derivative segment, independently of the in-place tree solver.
function oracle(r,w,a,lambda)
    candidates = sort!(unique(r))
    if lambda > 0
        base = a*sum(w)
        below = 0.
        add = Float64[base/lambda]
        for b in candidates
            below += sum(w[r.==b])
            push!(add,(base-below)/lambda)
        end
        append!(candidates,add)
    end
    loss(x) = sum(w[i]*(r[i]>=x ? a : a-1)*(r[i]-x) for i in eachindex(r)) + lambda*x*x/2
    return minimum(loss,candidates),loss
end

function portable(models)
    io = IOBuffer()
    J.write_ensemble(io,"test",models)
    bytes = take!(io)
    stream = IOBuffer(bytes)
    forest = Portable.read_ensemble(stream)
    @test eof(stream)
    return forest,bytes
end

@testset "Weighted check loss and exact leaf updates" begin
    rng = Xoshiro(6810)
    for n in (1,2,3,10,57,254), a in (.01,.2,.5,.85,.99), l in (0.,.05,1.,15.,1e5)
        for z in 1:6
            r = randn(rng,n)
            z==1 && fill!(r,2.)
            z==2 && sort!(r)
            z==3 && sort!(r;rev=true)
            z==4 && (r .= round.(r))
            z==5 && (r .= -abs.(r))
            w = z==6 ? ones(n) : .1 .+ rand(rng,n)
            v,loss = oracle(r,w,a,l)
            got = J.pinball!(collect(zip(r,w)),n,a,l)
            @test isfinite(got)
            @test isapprox(v,loss(got);atol=1e-10,rtol=5e-12)
        end
    end
    @test J.pinball!([(2.,1.),(1.,1.)],2,.5,0.) == 1.
    @test J.pinball!([(2.,1.),(-1.,1.)],2,.5,2.) == 0.
    @test J.pinball!([(-5.,1.)],1,.25,1.) == -.75
    @test J.pinball!([(5.,1.)],1,.75,1.) == .75
    @test_throws ArgumentError J.pinball!(Tuple{Float64,Float64}[],0,.5,0.)
end

@testset "Weighted branches and derivative jumps below the resolution of a total" begin
    for big in (2.0^54,2.0^66,Float64(floatmax(Float32)))
        z = [(0.,big),(1.,big),(1.,1.)]
        for pairs in (z,reverse(z),circshift(z,1))
            # The unit observation puts the median on the right. In
            # the open gap the penalized derivative is 5b - 1/2.
            @test J.pinball!(copy(pairs),3,.5,0.)==1.
            @test J.pinball!(copy(pairs),3,.5,5.)==.1
            @test J.pinball!(copy(pairs),3,.5,.01)==1.
        end
        for x in (Float32[0 1],Float32[1 0])
            d = J.data(x,[0.,1.],[big,1.])
            m = J.fit(d,J.Options(;min_leaf=1,leaves=2,eta=1.),1)
            @test J.prediction(m,x,1:2)==[0.,1.]
        end
        # After isolating the heavy first row, subtraction leaves a
        # unit-weight row in the same bin of a different feature.
        x = Float32[0 1 1 1;0 0 1 2]
        y = [0.,1.,1.125,1.25]
        d = J.data(x,y,[big,1.,1.,1.])
        m = J.fit(d,J.Options(;min_leaf=1,leaves=4,eta=1.),1)
        @test J.prediction(m,x,1:4)==y
        @test map(first(portable([m])),eachcol(x))==y
    end
    for w in (.25,1.,2.0^58,2.0^80)
        @test J.pinball!([(0.,w),(1.,nextfloat(w))],2,.5,0.)==1.
        @test J.pinball!([(0.,w),(1.,prevfloat(w))],2,.5,0.)==0.
    end
    for w in (1.,.5,.125,.75,2.0^68), k in (1,5,25,50,75,95,99)
        @test J.pinball!([(Float64(i),w) for i in 1:100],100,k/100,0.)==k
    end
    @test J.pinball!([(0.,.5),(1.,.5)],2,.5,0.)==0.
    @test_throws ArgumentError J.pinball!([(0.,1.),(1.,0.)],2,.5,0.)
    @test_throws ArgumentError J.pinball!([(0.,1.),(1.,Inf)],2,.5,0.)
end

@testset "Quantile mass at integer and penalized boundaries" begin
    for (p,q) in ((1,100),(1,20),(19,20),(99,100))
        n = 2^52+findfirst(k -> mod(p*(2^52+k),q)==1,1:q)
        k = fld(p*n,q)
        # The mass strictly below the upper observation is k. The
        # target is k+1/q and the regularized derivative is 5b-1/q.
        for low in (-1.,0.)
            pairs = [(low,Float64(k)),(1.,Float64(n-k))]
            @test J.pinball!(copy(pairs),2,p/q,0.)==1.
            @test J.pinball!(reverse(pairs),2,p/q,5.)==1/(5q)
        end
    end
    for penalty in (1e-20,nextfloat(0.))
        @test J.pinball!([(-.5,1.),(.5,1.)],2,.5,penalty)==0.
    end
    @test J.pinball!([(-1e-20,1.),(1.,1.)],2,.5,5.)==0.
    @test J.pinball!([(0.,7.),(1.,93.)],2,.07,0.)==0.
    @test J.pinball!([(0.,51.),(1.,249.)],2,.17,0.)==0.
    @test J.pinball!([(0.,1.),(1.,2.)],2,1/3,0.)==0.
    @test J.pinball!([(0.,1.),(1.,2.)],2,nextfloat(1/3),0.)==1.
    # The gap optimum is a tiny negative number at the given binary weights.
    pairs = [(-1.,.1),(-1.,.2),(1.,.3)]
    q = Rational{BigInt}
    @test J.pinball!(pairs,3,.5,5.)==Float64((q(.3)-q(.1)-q(.2))/10)
end

@testset "Nonfinite residuals rejected before selection" begin
    for x in (NaN,Inf,-Inf)
        for j=1:3
            p=[(-1.,1.),(0.,1.),(2.,1.)]
            p[j]=(x,1.)
            before = copy(p)
            @test_throws ArgumentError J.pinball!(p,3,.5,0.)
            @test isequal(before,p)
            @test_throws ArgumentError J.pinball!(copy(p),3,.05,5.)
        end
    end
    @test J.pinball!([(1.,1.),(NaN,0.)],1,.5,0.)==1.
end

# Independent sorted subgradient scan. The target weights and the
# penalty are integers. Compute intersection points as rationals.
function exact_leaf(values,weights,prob,penalty)
    p = rationalize(Int,prob;tol=eps(prob)/2)
    target = p*sum(weights)
    seen = 0
    for i in sortperm(values)
        x = values[i]
        if penalty>0
            in_gap = (target-seen)/penalty
            in_gap<=x && return Float64(in_gap)
        end
        seen+=weights[i]
        seen+penalty*x>=target && return Float64(x)
    end
    return Float64((target-seen)/penalty)
end

@testset "Large integer-weight leaves, ties and unfavourable ordering" begin
    rng = Xoshiro(7324)
    n = 4097
    ascending = collect(-2048:2048)
    # The middle element can be extreme even in a nearly monotone sample.
    triangle = vcat(0:2048,2047:-1:0)
    for sample in (ascending,reverse(ascending),triangle,shuffle(rng,ascending),mod.(ascending,17).-8)
        weights = rand(rng,(1,4),n)
        pairs = collect(zip(Float64.(sample),Float64.(weights)))
        for p in (.01,.05,.25,.5,.75,.95,.99), penalty in (0,5)
            actual = J.pinball!(copy(pairs),n,p,Float64(penalty))
            expected = exact_leaf(sample,weights,p,penalty)
            @test isapprox(actual,expected;atol=5e-13,rtol=2eps())
        end
    end
end

# Independent scan over all representable candidate partitions. Compare
# the sum of squares, including the regularization of both leaf values.
function check_stump(x,y,w,min_leaf,penalty)
    n = length(y)
    avg = sum(w.*y)/sum(w)
    r = y .- avg
    function cost(rows)
        step = sum(w[rows].*r[rows])/(sum(w[rows])+penalty)
        return sum(w[rows].*(r[rows].-step).^2) + penalty*step^2
    end
    d = J.data(x,y,w)
    best = cost(1:n)
    for j in axes(x,1), threshold in d.cuts[j], flag in (false,true)
        rows = [isnan(v) ? flag : v<=threshold for v in x[j,:]]
        min(count(rows),count(.!rows))>=min_leaf || continue
        best = min(best,cost(rows)+cost(.!rows))
    end
    o = J.Options(;leaves=2,eta=1.,min_leaf,penalty)
    model = J.fit(d,o,1)
    yhat = J.prediction(model,x,1:n)
    values = Float64.(only(model.trees).values)
    got = sum(w.*(yhat.-y).^2) + penalty*sum(abs2,values.-avg)
    @test isapprox(got,best;rtol=3e-7,atol=1e-9)
end

@testset "A positive child can be smaller than a parent's rounding error" begin
    for e in (2.0^-55,2.0^-90,2.0^-140), penalty in (0.,e/10)
        for x in (Float32[0 1 2],Float32[2 1 0],Float32[0 1 NaN])
            d = J.data(x,[0.,1.,2.],[1.,1.,e])
            o = J.Options(;min_leaf=1,leaves=3,eta=1.,penalty)
            m = J.fit(d,o,1)
            # The last two rows have a parent mean near one. Their
            # nonzero improvement is smaller than one ulp of its score.
            y = J.prediction(m,x,1:3)
            @test y[3] == Float32(.5+1.5/(1+penalty/e))
            @test map(first(portable([m])),eachcol(x)) == y
        end
    end
    # The ordinary rows have the same distribution on both sides
    # of predictor two. Only the first predictor isolates the last row.
    x = Float32[0 0 0 0 0 0 1; 0 0 0 1 1 1 0]
    y = [0.,2.,2.,0.,2.,2.,3.]
    for e in (2.0^-55,2.0^-64), i in ([1,2,3,4,5,6,7],[1,3,2,4,5,6,7],[1,2,3,4,6,5,7])
        w = [1.,e,1.,1.,1.,e,2.0^-140]
        d = J.data(x[:,i],y[i],w[i])
        m = J.fit(d,J.Options(;min_leaf=1,leaves=2,eta=1.),1)
        @test only(only(m.trees).nodes).feature == 1
        @test J.prediction(m,x,1:7) == [ones(6);3.]
    end
end

@testset "A full first update can retain a small absolute label" begin
    for scale in (2.0^56,2.0^100)
        x = Float32[0 1]
        for p in (nothing,.05,.5,.95), y in ([-scale,1.],[scale,-1.])
            d = J.data(x,y,ones(2))
            m = J.fit(d,J.Options(;min_leaf=1,leaves=2,eta=1.,quantile=p),1)
            @test J.prediction(m,x,1:2) == y
            @test map(first(portable([m])),eachcol(x)) == y
        end
        # The first predictor value has weighted mean one. A residual
        # sum in ordinary precision loses the middle observation.
        x = Float32[0 0 0 1 1]
        y = [scale,3.,-scale,0.,0.]
        for i in ([1,2,3,4,5],[1,3,2,4,5],[2,1,3,4,5])
            d = J.data(x[:,i],y[i],ones(5))
            m = J.fit(d,J.Options(;min_leaf=1,leaves=2,eta=1.),1)
            @test J.prediction(m,x,1:5) == [1.,1.,1.,0.,0.]
        end
        # Two ordinary groups have the same mean. Subtracting a
        # common intercept from the two largest labels can conceal
        # this equality and make a worse partition appear better.
        x = Float32[0 0 0 0 0 1; 0 0 0 1 1 0]
        y = [scale,3.,-scale,1.,1.,1.25]
        d = J.data(x,y,ones(6))
        m = J.fit(d,J.Options(;min_leaf=1,leaves=2,eta=1.),1)
        @test only(only(m.trees).nodes).feature == 1
        @test J.prediction(m,x,1:6) == [ones(5);1.25]
    end
end

@testset "Positive subnormal pressure weights" begin
    p = Float64(nextfloat(0f0))
    for x in (Float32[0 1],Float32[1 0]), small in (p,p/.06,prevfloat(floatmin(Float32)))
        # A selected pressure row has weight p divided by a sampling
        # probability of at least .06. Both the input and weight are
        # positive, even below the smallest normal single precision value.
        d = J.data(x,[0.,1.],[1.,small])
        @test d.w==[1.,small]
        m = J.fit(d,J.Options(;min_leaf=1,leaves=2,eta=1.),1)
        @test J.prediction(m,x,1:2)==[0.,1.]
        d.w[2] = p/2
        @test_throws ArgumentError J.fit(d,J.Options(),1)
        @test_throws ArgumentError J.data(x,[0.,1.],[1.,p/2])
    end
end

@testset "Stumps match a direct partition search" begin
    rng = Xoshiro(742)
    for j in 1:100
        n = rand(rng,8:150)
        x = randn(rng,Float32,5,n)
        for k in eachindex(x)
            rand(rng) < .2 && (x[k] = NaN32)
        end
        j%4 == 0 && fill!(view(x,1,:),NaN32)
        j%5 == 0 && (x .= round.(x))
        y = randn(rng,n)
        w = rand(rng,n) .+ .2
        check_stump(x,y,w,rand(rng,1:12),j%2==0 ? 7. : 0.)
    end
    x = Float32[1 1 NaN NaN; 0 0 0 0]
    for y in ([8.,8.,-3.,-3.],[-1.,-1.,9.,9.])
        t = J.fit(J.data(x,y,ones(4)),J.Options(;eta=1.,min_leaf=2),1)
        @test J.prediction(t,x,1:4) == y
        @test J.prediction(t,x,[4,2,1,4]) == y[[4,2,1,4]]
    end
    for (xv,expected) in ((Float32[0 1 1 1],false),(Float32[0 0 1 1],true))
        m = J.fit(J.data(xv,vec(xv),ones(4)),J.Options(;min_leaf=1),1)
        @test only(only(m.trees).nodes).default_left == expected
    end
end

@testset "A split on missingness keeps every finite measurement" begin
    x = repeat(Float32[0 0 0 1 1 1 NaN NaN NaN NaN],1,10)
    y = [isnan(a) ? 0. : -80. for a in vec(x)]
    probe = Float32[-floatmax(Float32) 0 1 nextfloat(1f0) floatmax(Float32) NaN]
    truth = [-80.,-80.,-80.,-80.,-80.,0.]
    for bins in (3,63), q in (nothing,.5)
        d = J.data(x,y,ones(length(y));max_bin=bins)
        @test only(d.cuts) == [0f0,1f0]
        o = J.Options(;eta=1.,min_leaf=2,leaves=2,rows=.6,quantile=q)
        w = J.Work(d,o)
        offset = J.initial(d,o,w)
        fill!(w.point,offset)
        J.sample!(d,o,w,Xoshiro(1))
        held = w.rows[length(w.spans[1])+1:end]
        @test any(isnan,x[held]) && any(isfinite,x[held])
        tree = J.grow!(d,o,w,offset)
        @test only(tree.nodes).threshold == floatmax(Float32)
        J.update!(d,w,tree,true)
        # With two finite bins and max_bin=3 the next bin is NaN.
        @test w.point == y
        m = J.fit(d,o,1)
        @test J.prediction(m,probe,axes(probe,2)) == truth
        @test map(first(portable([m])),eachcol(probe)) == truth
    end

    # An ordinary interior split and an older model with a threshold
    # at the former maximum must still use the recorded inclusive edge.
    x = Float32[1 1 nextfloat(1f0) nextfloat(1f0)]
    d = J.data(x,[-80.,-80.,0.,0.],ones(4))
    interior = J.fit(d,J.Options(;eta=1.,min_leaf=2),1)
    legacy = J.Model(1,[J.Tree([J.Node(1,1f0,false,-1,-2)],Float32[-80,0])])
    for m in (interior,legacy)
        @test only(only(m.trees).nodes).threshold == 1f0
        @test map(first(portable([m])),eachcol(probe)) == [-80.,-80.,-80.,0.,0.,m===legacy ? 0. : -80.]
    end
end

@testset "Binning preserves the serving comparisons" begin
    x = Float32[-0. 0. 1. nextfloat(1f0) -1. NaN floatmax(Float32) -floatmax(Float32)]
    for k in (3,4,63,255)
        d = J.data(x,zeros(8),ones(8);max_bin=k)
        @test d.bins[1,1]==d.bins[2,1]
        @test d.bins[6,1]==k
        @test length(d.cuts[1]) <= k-1
        for (j,v) in enumerate(d.cuts[1])
            @test (d.bins[:,1].<=j) == vec(x.<=v)
        end
        @test all(b->1<=b<=k,d.bins)
    end
    x = fill(NaN32,2,7)
    t = J.fit(J.data(x,fill(7.,7),ones(7)),J.Options(),8)
    ensemble,_ = portable([t,t])
    @test length(ensemble.root)==16
    @test all(<(0),ensemble.root)
    @test all(==(7.),map(ensemble,eachcol(x)))
end

@testset "Retain rare levels and ignore sample order" begin
    x = fill(0f0,1,16384)
    x[1,2:2048:end] .= 2f0
    x[1,4:2048:end] .= 3f0
    y = Float64.(vec(x))
    w = ones(length(y))
    d = J.data(x,y,w;max_bin=4)
    @test d.cuts[1] == [0f0,2f0,3f0]
    @test d.bins[2,1] < d.bins[4,1]
    model = J.fit(d,J.Options(;leaves=3,min_leaf=4,eta=1.),1)
    @test maximum(abs.(J.prediction(model,x,1:length(y)).-y)) < 1e-6
    rng = Xoshiro(451)
    x2 = randn(rng,Float32,5,length(y))
    x2[1,1:2:end] .= 1f0
    x2[2,1:2:end] .= NaN32
    x2[3,:] .= NaN32
    x2[4,:] .= 1f0
    x2[5,100:end] .= -45f0
    p = randperm(rng,length(y))
    a,b = J.data(x2,y,w),J.data(x2[:,p],y[p],w[p])
    @test a.cuts == b.cuts
    @test a.bins[p,:] == b.bins
    @test length.(a.cuts) == [62,62,0,1,62]
end

@testset "Ordered floats and feature blocks" begin
    rng = Xoshiro(60691)
    counts = zeros(Int,2048)
    tmp = Float32[]
    boundaries = Float32[-floatmax(Float32),-1,prevfloat(0f0),-0.,0.,
                         nextfloat(0f0),1,floatmax(Float32)]
    for n in (0,1,4095,4096,4097,16384)
        x = collect(reinterpret(Float32,rand(rng,UInt32,n)))
        x[.!isfinite.(x)] .= 0f0
        n>=8 && (x[1:8] .= boundaries)
        @test isequal(J.order!(copy(x),tmp,counts),sort(x))
    end
    @test_throws DimensionMismatch J.order!(copy(boundaries),tmp,Int[])
    @test_throws ArgumentError J.order!(tmp,tmp,counts)
    @test_throws ArgumentError J.edges(boundaries,1)
    # The number of predictors need not be a multiple of the block
    # width. Missing columns must have an independent empty grid.
    n = 5001
    x = randn(rng,Float32,35,n)
    x[2,:] .= NaN32
    x[16,:] .= 0f0
    x[17,:] .= NaN32
    x[33,1:8] .= boundaries
    x[34,:] .= x[1,:]
    x[35,1:3:end] .= NaN32
    for k in (3,63,255)
        d = J.data(x,ones(n),ones(n);max_bin=k)
        @test d.cuts[1]==d.cuts[34]
        @test isempty(d.cuts[2]) && isempty(d.cuts[17])
        @test d.cuts[16]==Float32[0]
        for j in axes(x,1)
            c = J.edges(view(x,j,:),k-1)
            @test isequal(c,d.cuts[j])
            @test all(i->d.bins[i,j]==(isnan(x[j,i]) ? k :
                searchsortedfirst(c,x[j,i];lt=(<))),axes(x,2))
        end
    end
end

@testset "Ties and cut counts under a skewed distribution" begin
    rng = Xoshiro(4512)
    for m in (0,1,2,3,4,5,9,60,61,62,63,64,255,810), bins in (2,3,4,6,62,254)
        values = collect(Float32,1:m)
        x = vcat(values,fill(NaN32,64))
        if !isempty(values)
            append!(x,fill(rand(rng,values),2000))
            append!(x,rand(rng,values,300))
        end
        actual = J.edges(x,bins)
        @test length(actual)==min(m,bins)
        @test J.edges(shuffle(rng,x),bins)==actual
        @test issorted(actual) && allunique(actual)
        @test all(in(values),actual)
        isempty(values) && continue
        @test extrema(actual)==extrema(values)
        if m <= bins
            @test actual==values
        end
    end
end

@testset "Predictions after every sampled tree" begin
    xrng = Xoshiro(1993)
    for n in (1,29,2049)
        x = randn(xrng,Float32,6,n)
        y = randn(xrng,n)
        x[1,1:3:end] .= NaN32
        x[2,:] .= -0.0f0
        x[3,2:4:end] .= 0.0f0
        d = J.data(x,y,.5 .+ rand(xrng,n))
        for a in (nothing,.95), r in (1.,.61,nextfloat(0.))
            o = J.Options(;rows=r,features=.75,quantile=a,min_leaf=3,leaves=11)
            rng = Xoshiro(1692)
            w = J.Work(d,o)
            offset = J.initial(d,o,w)
            fill!(w.point,offset)
            ref = zeros(n)
            for k in 1:8
                J.sample!(d,o,w,rng)
                bag = length(w.spans[1])
                @test r == 1 ? bag == n : r == nextfloat(0.) ? bag == 1 : 1 <= bag <= n
                @test issorted(w.rows[1:bag])
                tree = J.grow!(d,o,w,k==1 ? offset : 0.)
                @test sort(w.rows) == 1:n
                @test sum(length,w.spans[eachindex(tree.values)]) == bag
                J.update!(d,w,tree,k==1)
                # Walk every tree from its root on the unbinned data.
                for j in 1:n
                    ref[j] += J.predict(tree,x,j)
                end
                @test w.point == ref
            end
        end
    end
end

@testset "Deterministic Julia fits, tree topology and portable folds" begin
    rng = Xoshiro(81)
    x = randn(rng,Float32,9,2048)
    y = .8 .* x[1,:] .+ .4 .* abs.(x[2,:]) .+ .3 .* x[4,:] .+ .05randn(rng,2048)
    x[1,1:11:end] .= NaN32
    x[3,:] .= NaN32
    w = .5 .+ rand(rng,2048)
    d = J.data(x,y,w)
    saved = deepcopy(d)
    err(p,a) = isnothing(a) ? mean(abs2,y.-p) : mean((y.-p).*(a.-(y.<p)))
    for a in (nothing,.05,.5,.95)
        function run(seed)
            opts = J.Options(;eta=.1,min_leaf=14,leaves=13,features=.75,rows=.7,penalty=1.,quantile=a,seed)
            return J.fit(d,opts,45)
        end
        t,u,v = run(1),run(2),run(1)
        @test length(t.trees)==45
        for t1 in t.trees
            @test 1 <= length(t1.values)==length(t1.nodes)+1 <= 13
            @test all(isfinite,t1.values)
        end
        p,r = J.prediction(t,x,1:length(y)),J.prediction(u,x,1:length(y))
        @test p == J.prediction(v,x,1:length(y))
        @test p != r
        @test err(p,a) < .75err(fill(isnothing(a) ? mean(y) : quantile(y,a),length(y)),a)
        tree,bytes = portable([t])
        @test map(tree,eachcol(x)) == p
        mix,bytes2 = portable([t,u,v])
        @test iszero(mix.base)
        @test bytes2 == last(portable([v,u,t]))
        @test bytes != last(portable([u]))
        @test maximum(abs.((2 .*p.+r)./3 .- map(mix,eachcol(x)))) < 2e-6
        # With an independent fold order, the first 45 roots reproduce t.
        out = IOBuffer()
        write(out,"STORMTR1")
        J.write_ensemble(out,"a",[t])
        J.write_ensemble(out,"b",[u])
        file = Portable.read_tree_file(IOBuffer(take!(out)),"mock.trees")
        @test length(file)==2 && file["a"].root==tree.root
        @test map(file["a"],eachcol(x)) == p
        @test map(file["b"],eachcol(x)) == r
        @test_throws DimensionMismatch J.prediction(t,zeros(Float32,4,1),[1])
        @test_throws BoundsError J.prediction(t,x,[0])
        @test_throws ErrorException portable([t,J.fit(d,J.Options(),2)])
    end
    @test d.bins==saved.bins && d.cuts==saved.cuts && d.y==saved.y && d.w==saved.w
    @test !any(p->occursin(r"(?i)(libpython|numpy|lightgbm)",p),Libdl.dllist())
end

@testset "Stratum mass survives rounding and label exchange" begin
    # Seven unit weights disappear in a Float64 sum with the first.
    # Reversing every label must leave the actual training rows unchanged.
    weights = [2.0^57;ones(7)]
    lost = BitVector([true;falses(7)])
    @test sum(weights)==weights[1]
    @test J.balanced_weights(weights,lost)==[2.0^56;fill(2.0^56/7,7)]
    @test J.balanced_weights(weights,.!lost)==J.balanced_weights(weights,lost)
    x = reshape(Float32.(1:8),1,8)
    d = J.data(x,[0.,1.,3.,4.,1.,2.,5.,4.],weights)
    o = J.Options(leaves=3,min_leaf=1,penalty=5.)
    a = J.fit_branches(d,o,2,1,lost)
    b = J.fit_branches(d,o,2,1,.!lost)
    @test last(portable([a.balanced]))==last(portable([b.balanced]))
    @test d.w==weights

    # The point fit takes all disturbed starts and samples quieter
    # conditions at 35 percent. Compute all three totals independently.
    w = [i%5==0 ? 1. : 1/.35 for i in 1:8193]
    flags = [i%7<3 for i in eachindex(w)]
    exact(v) = Float64(sum(BigFloat,v))
    total = exact(w)
    left = total/(2*exact(w[flags]))
    right = total/(2*exact(w[.!flags]))
    expected = w .* ifelse.(flags,left,right)
    @test J.balanced_weights(w,flags)==expected
    @test J.balanced_weights(w,.!flags)==expected
    @test J.balanced_weights(reverse(w),reverse(flags))==reverse(expected)
    @test_throws ArgumentError J.balanced_weights([1.,NaN],Bool[0,1])
    @test_throws ArgumentError J.balanced_weights([1.,-1.],Bool[1,0])
    @test_throws DimensionMismatch J.balanced_weights([1.,1.],trues(1))
end

@testset "Two continuations of one fitted regression" begin
    r = Xoshiro(51)
    n = 180
    outages = [i%3==0 for i in 1:n]
    x = randn(r,Float32,4,n)
    x[4,1:7:end] .= NaN32
    y = 12 .+ 3 .* x[1,:] .- x[2,:] .+ 5 .* outages
    # The disrupted rows initially have a quarter of the total mass.
    weights = ifelse.(outages,2.,3.)
    d = J.data(x,y,weights)
    o = J.Options(;leaves=5,min_leaf=4,rows=.67,features=.75,seed=19)
    branches = J.fit_branches(d,o,13,6,outages)
    bytes(m) = last(portable([m]))
    joint = J.Model(4,vcat(branches.base.trees,branches.ordinary.trees))
    @test bytes(branches.base)==bytes(J.fit(d,o,13))
    @test bytes(joint)==bytes(J.fit(d,o,19))
    @test bytes(branches.ordinary)!=bytes(branches.balanced)
    @test bytes(branches.balanced)==bytes(J.fit_branches(d,o,13,6,outages).balanced)
    @test d.w==weights
    # Rebuild the last six trees with the stratum weights calculated
    # by hand and the predictions of the first thirteen trees.
    other = J.data(x,y,ifelse.(outages,4.,2.))
    w = J.Work(d,o)
    random = Xoshiro(o.seed)
    offset = J.initial(d,o,w)
    fill!(w.point,offset)
    for k in 1:13
        J.sample!(d,o,w,random)
        tree = J.grow!(d,o,w,k==1 ? offset : 0.)
        J.update!(d,w,tree,k==1)
    end
    @test w.point==J.prediction(branches.base,x,1:n)
    ref = J.Tree[]
    for k in 1:6
        J.sample!(other,o,w,random)
        tree = J.grow!(other,o,w,0.)
        J.update!(other,w,tree,false)
        push!(ref,tree)
    end
    @test bytes(J.Model(4,ref))==bytes(branches.balanced)
    for missing in (trues(n),falses(n))
        @test_throws ArgumentError J.fit_branches(d,o,2,1,missing)
    end
    @test_throws DimensionMismatch J.fit_branches(d,o,2,1,trues(n-1))
    @test_throws ArgumentError J.fit_branches(d,J.Options(quantile=.5),2,1,outages)
    @test_throws ArgumentError J.fit_branches(d,o,0,1,outages)
    @test_throws ArgumentError J.fit_branches(d,o,1,0,outages)
end

@testset "Reject malformed trees before traversal or export" begin
    x = Float32[-1 0 1 NaN]
    stump = J.Node(1,0f0,false,-1,-2)
    bad = J.Model[]
    for node in (J.Node(0,0f0,false,-1,-2), J.Node(2,0f0,false,-1,-2),
                 J.Node(1,NaN32,false,-1,-2), J.Node(1,Inf32,false,-1,-2),
                 J.Node(1,0f0,false,-1,-1), J.Node(1,0f0,false,0,-2),
                 J.Node(1,0f0,false,-1,-3), J.Node(1,0f0,false,-1,-128))
        push!(bad,J.Model(1,[J.Tree([node],Float32[7,-12])]))
    end
    for v in (Inf32,NaN32)
        push!(bad,J.Model(1,[J.Tree([stump],Float32[7,v])]))
    end
    # In aggregate these trees look like a stump and a constant.
    # The first tree has an extra leaf and the second an extra node.
    push!(bad,J.Model(1,[J.Tree(J.Node[],Float32[7,-12]),J.Tree([stump],Float32[3])]))
    push!(bad,J.Model(1,[J.Tree([J.Node(1,0f0,false,1,1),stump],Float32[2,3,4])]))
    for m in bad
        io=IOBuffer()
        @test_throws ArgumentError J.write_ensemble(io,"a",[m])
        @test position(io)==0
        @test_throws ArgumentError J.prediction(m,x,1:4)
    end
    # -128 is a valid child only in a 128-leaf tree.
    nodes=[J.Node(1,Float32(i),false,-i,i==127 ? -128 : i) for i in 1:127]
    m=J.Model(1,[J.Tree(nodes,Float32.(1:128))])
    @test J.prediction(m,x,1:4)==[1.,1.,1.,128.]
    @test map(first(portable([m])),eachcol(x))==[1.,1.,1.,128.]
end

@testset "Fit rejects malformed data and unsupported settings" begin
    x = zeros(Float32,2,3)
    y = ones(3)
    @test_throws DimensionMismatch J.data(x,y,ones(2))
    @test_throws DimensionMismatch J.data(zeros(Float32,0,3),y,y)
    @test_throws DimensionMismatch J.data(zeros(Float32,2,0),Float64[],Float64[])
    @test_throws ArgumentError J.data(x,y,y;max_bin=2)
    @test_throws ArgumentError J.data(x,y,y;max_bin=256)
    @test_throws ArgumentError J.data(x,y,[1.,0.,1.])
    @test_throws ArgumentError J.data(x,y,[1.,-1.,1.])
    @test_throws ArgumentError J.data(x,y,[1.,NaN,1.])
    @test_throws ArgumentError J.data(x,[1.,Inf,1.],y)
    @test_throws ArgumentError J.data(x,[1.,NaN,1.],y)
    @test_throws ArgumentError J.data(fill(Inf32,2,3),y,y)
    d = J.data(x,y,y)
    x[1,1] = Inf32
    @test_throws ArgumentError J.prediction(J.fit(d,J.Options(),1),x,[1])
    for b in (0x00,0x02,0xfe)
        damaged = deepcopy(d)
        damaged.bins[1,1] = b
        @test_throws ArgumentError J.fit(damaged,J.Options(),1)
    end
    for cut in (Inf32,-Inf32,0f0,NaN32)
        damaged = deepcopy(d)
        push!(damaged.cuts[1],cut)
        @test_throws ArgumentError J.fit(damaged,J.Options(),1)
    end
    damaged = deepcopy(d)
    pop!(damaged.y)
    @test_throws DimensionMismatch J.fit(damaged,J.Options(),1)
    @test_throws ErrorException J.write_ensemble(IOBuffer(),"trees",J.Model[])
    @test_throws ArgumentError J.pinball!([(1.,1.)],1,0.,1.)
    @test_throws ArgumentError J.pinball!([(1.,1.)],1,.5,Inf)
    @test_throws ArgumentError J.fit(d,J.Options(),0)
    for opts in (J.Options(leaves=128),J.Options(min_leaf=0),J.Options(quantile=0.),
                 J.Options(seed=-1),J.Options(eta=1.1),J.Options(features=0.),
                 J.Options(penalty=-1.),J.Options(quantile=NaN),J.Options(rows=Inf))
        @test_throws ArgumentError J.fit(d,opts,1)
    end
end
end
