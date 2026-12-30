module FitComponentTests
using Test
include(joinpath(@__DIR__,"..","diagnostics","fit_components.jl"))
const F = FitComponents
const R = StormResearch

@testset "Scoring permissions and forecast components" begin
    @test_throws "use fit_components" F.main(String[])
    @test_throws "one run" F.main(["../outside"])
    withenv("HOLD_SCORES"=>"1") do
        @test_throws "HOLD_SCORES" F.checked("absent")
    end
    mktempdir() do dir
        write(joinpath(dir,"split.json"),"""{"train":[1,9999],"test":[11500,219144]}""")
        @test_throws "sealed" F.checked(dir)
    end
    y = [3. 4. NaN;1. 7. 4.]
    x = [0. 0. 0.;0. NaN 9.]
    r = F.errors(1:3,y,x)
    @test r[1]==(;n=2,rms=sqrt(12.5)) && r[2]==(;n=2,rms=sqrt(13.))
    r = F.errors(1:3,y,x;subset=(h,i)->y[h,i]>=4)
    @test r[1]==(;n=1,rms=4.) && r[2]==(;n=1,rms=5.)
    @test ismissing(F.errors([3],y,x)[1].rms)
    @test_throws "misaligned" F.errors(1:3,y,x[:,1:2])
    x[2,1] = Inf
    @test_throws "infinite" F.errors([1],y,x)
    @test F.coverage(1:4,[1.,2.,3.,NaN],ones(4),fill(2.,4))==(;n=3,covered=2)

    opinion = R.SF.SecondOpinion(1.5,-100.,.8,-180.)
    depth = [-205.,-250.,-180.,NaN]
    beyond = F.extrapolated(zeros(8,4),fill(10.,8,4),depth,opinion)
    @test beyond[1,:]==beyond[8,:]==zeros(4)
    @test beyond[4,:]==[2.,4.,0.,0.]
    @test beyond[7,:]==[4.,8.,0.,0.]
end

@testset "Wind rank classes and tied observations" begin
    forecast = repeat(permutedims(collect(1.:1000.)),7,1)
    raw = R.uniforms(1,7000)
    draw = reshape(raw,1000,7)
    tied = F.spread_scores(forecast,ones(size(forecast)))
    # The CDF divides a tied rank by its class size. The product and
    # quotient can differ from the original uniform by one rounding step.
    width = [fill(50,900);fill(30,60);fill(20,20);fill(10,10);fill(7,7);fill(3,3)]
    u = draw .* width ./ width
    @test maximum(abs,u-draw)<=eps(1.)
    @test tied==R.normal_z.(clamp.(u,.0001,.9999))
    ordered = F.spread_scores(forecast,forecast)
    for (lo,hi) in ((1,50),(51,100),(901,930),(991,997),(998,1000))
        for j in lo:hi
            p = (j-lo+draw[j,7])/(hi-lo+1)
            @test ordered[j,7]==R.normal_z(clamp(p,.0001,.9999))
        end
    end
    @test_throws "misaligned" F.spread_scores(forecast,zeros(7,20))
    @test_throws "empty wind class" F.spread_scores(ones(7,1000),forecast)
    s = (;issue=1:1001,kind=zeros(Int,1001),view=zeros(Int,1001),
          train=BitVector([trues(1000);false]))
    out = IOBuffer()
    F.spread(out,s,ones(1001),hcat(forecast,zeros(7)),hcat(forecast,zeros(7)),trues(1001))
    text = String(take!(out))
    @test occursin("wind_training_rows = 1000",text)
    @test occursin("observed_ratio = [500.5, 500.5, 500.5]",text)
    @test count("predicted_ratio = missing",text)==4
end

@testset "Ordinary, received and outage denominators" begin
    s = (;issue=[60,120,180,245,300,360,425],test=BitVector([0,1,1,1,1,1,1]),
          kind=[0,0,0,0,0,1,0],view=[0,0,1,1,0,0,0])
    @test F.ordinary(s,0)==[2,5] && F.ordinary(s,1)==[3]
    y = repeat(permutedims([4.,-50.,2.,1.,NaN,0.,0.]),8,1)
    q = repeat(reshape(collect(-3.:3.),1,1,7),6,8,1)
    z = Dict{String,Any}("q"=>q,"widening"=>ones(7),"tail"=>1.)
    out = IOBuffer()
    F.intervals(out,s,y,[0.,-50.,1.,-50.,2.,3.,4.],z)
    text = String(take!(out))
    @test count("target = ",text)==8
    @test count("archive = (n = 1, covered = 0)",text)==8
    @test count("observed_low = (n = 1, covered = 0)",text)==8
    @test count("width_nt = 4.0",text)==8
    @test count("received = (n = 2, covered = 2)",text)==8
    @test count("received_low = (n = 1, covered = 1)",text)==8
    @test count("lost = (n = 1, covered = 1)",text)==8
end
end
