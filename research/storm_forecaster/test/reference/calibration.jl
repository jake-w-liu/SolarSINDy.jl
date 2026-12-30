# Pass the same uncapped gradient, residual and cap loss used by the native fit.
function opinion_fit(level,delta,target)
    sample = NTuple{4,Float64}[]
    for i in eachindex(level), h in 2:7
        rate = (-100-level[i])*(h-1)/600
        a,b = delta[h,i],target[h,i]
        rate>0 && a!=0 && push!(sample,(.8/rate,rate*a,b,(.8a-b)^2))
    end
    return R.slope_fit(sample)
end

@testset "Capped second equation" begin
    level = [-200.,-110.]
    delta = zeros(8,2)
    target = zeros(8,2)
    delta[7,:] = [2.,1.]
    target[7,:] = [.2,.4]
    @test opinion_fit(level,delta,target) ≈ .44/4.01 atol=5e-8 rtol=0
    @test opinion_fit(level,delta,-target)==0
    @test opinion_fit(level,zero(delta),target)==0
    @test opinion_fit(level,delta,10target)==5.
    o = S.SecondOpinion(0.,-100.,.8,-135.)
    @test all(isapprox.([S.opinion_weight(o,k,level[1]) for k in 1:7],.8 .* (0:6) ./ 6;rtol=1e-14,atol=0))
    @test all(iszero,S.opinion_weight.(Ref(o),1:7,level[2]))
    # Forty distinct training hours establish the known depth. The stored
    # eighth target receives no contribution from the second equation.
    anchors = [720:759;1000;1001]
    n = length(anchors)
    write_rows(60 .* (anchors .+ 1))
    dir = write_split("opinion",[720,759],[1000,1010])
    R.split_rows(dir)
    write(joinpath(TABLE,"targets.f32"),zeros(Float32,7,n))
    write(joinpath(dir,"names.txt"),"zero_level\n")
    write(joinpath(dir,"inputs.f32"),zeros(Float32,n))
    write(joinpath(dir,"level.f32"),Float32.([fill(-135.,40);level]))
    write(joinpath(dir,"mean.f32"),zeros(Float32,8,n))
    write(joinpath(dir,"second.f32"),ones(Float32,8,n))
    R.opinion(dir)
    w = R.matrix(dir,"final",8,n)
    @test w[:,41]==Float32.([.8 .* (0:6) ./ 6;0.])
    @test all(iszero,w[:,42])
end

@testset "Independent global minimum between caps" begin
    # Seed 123. Each case has six depths and two 6 by 8 matrices.
    a = frozen("opinion.csv")
    @test size(a)==(17,150)
    for rows in Iterators.partition(1:150,6)
        level,delta,target = a[1,rows],a[2:9,rows],a[10:17,rows]
        fit = opinion_fit(level,delta,target)
        function loss(x)
            w(h,i) = clamp(x*(h-1)*(-100-level[i])/600,0.,.8)
            sum((w(h,i)*delta[h,i]-target[h,i])^2 for h in 1:7 for i in 1:6)
        end
        cuts = [min(5.,480/((-100-z)*h)) for z in level if z < -100 for h in 1:6]
        sort!(unique!(append!(cuts,[0.,5.])))
        candidates = copy(cuts)
        for (lo,hi) in zip(cuts,cuts[2:end])
            mid = (lo+hi)/2
            l,m,r = loss(lo),loss(mid),loss(hi)
            c = l+r-2m
            c>1e-12 && push!(candidates,clamp(mid+(hi-lo)*(l-r)/(4c),lo,hi))
        end
        @test fit>=0
        @test fit<=5
        @test loss(fit) ≈ minimum(loss,candidates) atol=5e-10 rtol=0
    end
end

@testset "Quantiles invert the normal-score tails" begin
    q = [-100. -60 -20 5 11 20 30; -100 -60 -10 -5 11 20 30]
    curves = [S.ErrorDistribution(Z,q[i,:],tail) for (i,tail) in pairs((0.,.8))]
    for p in (.0005,.01,.123,.4,.5,.95,.99,.9995), d in curves
        x = S.quantile_at_score(d,R.normal_z(p))
        @test S.probability_below(d,x) ≈ p atol=1e-12 rtol=0
    end
    @test maximum(d->S.probability_below(d,-9.),curves)<.353
    pooled = S.ErrorDistribution(Z,vec(minimum(q;dims=1)),.8)
    @test S.probability_below(pooled,-9.)>.428
end

function calibration_case(raw,n,view;order=collect(1:n))
    issue = 60 .* (order .- 1)
    return (;issue,view,full=sortperm(issue),y=fill(40.,7,n),error_sd=zeros(n),
             nominal=repeat(reshape(raw,7,1,1),1,7,n),gap=fill(.02,7,n))
end

@testset "Causal ranges and delayed observations" begin
    raw = [-60.,-30.,-9.,0.,9.,30.,60.]
    d = calibration_case(raw,9,0)
    step = log(1.3)/.9
    _,hi,width = R.interval_replay(d,1;step)
    @test width[2] ≈ 1.3
    @test hi[2] ≈ 39. atol=5e-8 rtol=0
    @test hi[2]<40.
    @test width[3]>width[2]
    for (h,v,first) in ((1,1,3),(4,0,4),(4,1,6),(7,0,7))
        w = R.interval_replay(calibration_case(raw,9,v),h)[3]
        @test all(isone,w[1:first])
        @test w[first+1] ≈ exp(.009)
        # Seed 42, zero-based permutation shifted to Julia indices.
        order = [3,0,7,2,4,6,1,5,8] .+ 1
        shuffled = calibration_case(raw,9,v;order)
        out = R.interval_replay(shuffled,h)[3]
        @test out[invperm(shuffled.full)]==w[order]
    end
    d.y[:,1] .= NaN
    @test all(isone,R.interval_replay(d,1)[3][1:2])
    d.y[:,1] .= 40.
    d.error_sd .= 7.
    expected = sqrt(30^2*1.30^2+(7^2-4^2)*R.normal_z(.95)^2)
    @test R.interval_replay(d,1;step)[2][2] ≈ expected atol=5e-8 rtol=0
end

@testset "Close knots before and after the change in width order" begin
    raw = 20 .* [-1.,-.0001,-.00001,0.,.00001,.0001,1.]
    d = calibration_case(raw,2,0)
    lo,hi,w = R.interval_replay(d,1;step=log(1.3)/.9)
    @test w[2] ≈ 1.30
    # The historical reference applied width first, then enforced the minimum gap.
    function spaced(v)
        out = copy(v)
        for j in 2:length(v)
            out[j] = max(out[j],out[j-1]+.020)
        end
        out
    end
    old = spaced(raw .* w[2])
    @test old[2] ≈ -.0026 atol=5e-8 rtol=0
    @test old[6] ≈ .0774 atol=5e-8 rtol=0
    # The current service fixes the nominal median before stretching.
    curve = spaced(raw)
    @test lo[2] ≈ curve[4]+1.3*(curve[2]-curve[4]) ≈ -.014
    @test hi[2] ≈ curve[4]+1.3*(curve[6]-curve[4]) ≈ .090
end

@testset "A ranking cannot split ties" begin
    for (score,n) in ((fill(.2,3),0),([.3,.2,.1],1))
        a = R.paired_alerts(score,[-70.,-5.,-3.],zeros(3),trues(3),-50.)
        @test (count(a.other),count(a.own))==(1,n)
        @test a.matched==(n==1)
    end
end
