module RegimeTests
using Test
include(joinpath(@__DIR__,"..","diagnostics","regimes.jl"))
include("diagnostic_rows.jl")
const R = StormResearch
const T = ScoreTables
const G = RegimeScores

@testset "Whole storms, paired bootstrap and calibration bins" begin
    @test T.storms([0,24,49,50,75])==[1,1,2,2,3]
    @test_throws "distinct chronological" T.storm_samples([0,0,24])
    @test G.minima([NaN,-50.,-50.,-10.,NaN],[1,1,1,2,3])==[2,4]
    w = (;wk=[1,2],count=[1 1;2 0;0 2])
    e = [1. 2.;3. 4.]
    @test T.compare(w,[1,2],e).center==[2.,3.]
    @test T.compare(w,[1,2],e).intervals==[[-1.,-1.]]
    @test T.compare(w,[1],e[1:1,:]).intervals==[[-1.,-1.]]
    @test T.compare(w,[1,2],e;rms=true).center==[sqrt(5.),sqrt(10.)]
    @test_throws "paired finite" T.compare(w,[1],e)
    err = T.errors(zeros(399),[fill(-70.,200);fill(1.,199)],[fill(2.,200);fill(4.,199)])
    @test all(==(2.),err[R.error_class(0.,-70.)])
    @test !haskey(err,R.error_class(0.,1.)) && err[-1][100]==4.
    @test_throws "empty reference" T.errors([NaN],[0.],[1.])
    bins = T.reliability([fill(.02,20);fill(.90,20);zeros(19)],[ones(10);zeros(49)])
    @test [b.bin for b in bins]==[1,6]
    @test bins[1].observed==.5 && bins[2].observed==0.
end

@testset "Membership of held-fold training diagnostics" begin
    @test_throws "regimes.jl" G.main(String[])
    withenv("HOLD_SCORES"=>"1") do
        @test_throws "HOLD_SCORES" G.main(["training","absent"])
        @test_throws "HOLD_SCORES" G.main(["excluded","absent"])
    end
    s = (;train=BitVector([1,1,1,0,1]),test=BitVector([0,0,0,1,0]),kind=[0,0,0,0,0],
          issue=[180,120,60,240,305],view=[0,1,0,0,0],final=[9,8,7,10,12])
    z = Dict{String,Any}("q"=>repeat(reshape(-3.:3.,1,1,7),3,8,1),
                         "tail"=>.8,"rows"=>[0,1,2],"widening"=>ones(7),
                         "probabilities"=>copy(R.PROBS))
    sample(v=0) = G.training_rows(s,z,zeros(8,5),v)
    @test sample()[1]==[3,1] && sample(1)[1]==[2]
    @test size(sample()[2])==(7,8,2)
    z["rows"][1] = 3
    @test_throws "invalid training" sample()
    z["rows"][1] = 0
    s.test[3] = true
    @test_throws "assessment row" sample()
    s.test[3] = false
    z["q"][1,1,6] = 1.
    @test_throws "invalid training" sample()
    z["q"][1,1,6] = 2.
    z["probabilities"][4] = .45
    @test_throws "invalid training" sample()
    z["probabilities"][4] = .5
    z["widening"][6] = 0.
    @test_throws "invalid training" sample()
    z["widening"][6] = 1.
    z["tail"] = -1.
    @test_throws "invalid training" sample()
end

@testset "Training and excluded-storm tables" begin
    d = diagnostic_rows(21:120;period=4)
    clusters = T.storm_samples(d.issue.÷60)
    @test all(==(1),clusters.count)
    dict = Dict("leave_out_wind"=>10)
    rows = G.held_groups([-50.,-49.],[10.,15.],[-110.,-120.],dict)
    @test rows[6].second==[true,true] && rows[7].second==[false,true]
    @test rows[8].second==[false,false] && rows[end].second==[false,true]
    d.s.train[21] = true
    @test_throws "excluded row" G.reference_history(d)
    d.s.train[21] = false
    past = [Dict(-1=>zeros(100)) for _ in 1:7]
    out = IOBuffer()
    G.excluded(d,d.wind,past;io=out)
    text = String(take!(out))
    @test count("lowest_hours = 1",text)==7
    @test count("crps_nt =",text)==7
    @test occursin("level = -100.0",text)
    G.training(d,d.level;io=out)
    text = String(take!(out))
    @test count("crps_nt =",text)==7
    @test occursin("calibration =",text)
    quiet = diagnostic_rows(21:120;period=18)
    G.training(quiet,quiet.level;io=out)
    text = String(take!(out))
    @test count("form = :all",text)==10
    @test count("met = ",text)==20
    @test count("form = :eligible",text)==10
end
end
