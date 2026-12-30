using Test
include(joinpath(@__DIR__,"..","diagnostics","size_of_errors.jl"))
@testset "Error-scale controls and independent Gaussian optimum" begin
    @test_throws "RUN" ErrorSize.main(String[])
    withenv("HOLD_SCORES"=>"1") do
        @test_throws "HOLD_SCORES" ErrorSize.main(["absent"])
    end
    @test_throws "initial" ErrorSize.minimize(_ -> Inf,[2.,3.,4.])
    f(x) = (x[1]-2)^2+5*(x[2]+7)^2
    result = ErrorSize.minimize(f,[0.,3.])
    @test result.loss<1e-7
    @test result.point≈[2.,-7.] atol=1e-4 rtol=0
    n = 120
    level = [-4. - mod(j*73,120) for j in 1:n]
    base = [level[j]+26sin(2j+h) for h in 1:8,j in 1:n]
    spread = [2+mod(j*h*7+15h,37) for h in 1:8,j in 1:n]
    d = (;level,base,spread,weight=[isodd(j) ? 4. : 1. for j in 1:n],error=zeros(8,n))
    # For a single squared residual e² the Gaussian cost is minimized at
    # variance e². This gives a known global optimum for the complete table.
    p = [2.2,.45,1.3,.5,0.,.07,.45]
    for j in 1:n, h in 1:8
        d.error[h,j] = sqrt((2.2+.45min(h,7))^2+(1.3spread[h,j])^2+
                       (.5*(base[h,j]-level[j]))^2+(.07min(base[h,j],0))^2+(.45spread[7,j])^2)
        @test ErrorSize.variance(p,d,h,j)≈d.error[h,j]^2
    end
    optimum = ErrorSize.loss(p,d)
    @test isinf(ErrorSize.loss(zeros(7),d))
    answer = ErrorSize.fit(d,[1,2,3,4,6,7],[2.8,.33,1.3,.5,.09,.2])
    @test answer[5]==0 && all(>=(0.),answer)
    @test abs(ErrorSize.loss(answer,d)-optimum)<1e-7
    @test minimum(m->ErrorSize.loss(ErrorSize.ORIGINAL,d;factor=m),ErrorSize.FACTORS)>optimum
    ordinary = zeros(Int,n)
    ordinary[end] = 3
    s = (;train=BitVector((1:n).<=100),test=BitVector((1:n).>100),kind=ordinary,years=1995 .+ (1:n).%2)
    y = fill(0.,8,n)
    depth = fill(-30.,n)
    depth[6] = 0.
    y[1,110] = NaN
    rows = ErrorSize.sample(s,zeros(8,n),y,depth)
    @test 1 ∉ rows.even && 2 ∉ rows.odd && 3 in rows.even && 5 in rows.even
    @test all(iseven,s.years[rows.even]) && all(isodd,s.years[rows.odd])
    @test rows.test==[101:109;111:119]
    @test rows.weights[6]==4 && rows.weights[7]==1
    s.train[end] = true
    @test_throws "overlapping" ErrorSize.sample(s,zeros(8,n),y,depth)
end
