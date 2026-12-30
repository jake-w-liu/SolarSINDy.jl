module TailFractionTests
using Test
include(joinpath(@__DIR__,"..","storm.jl"))
const R = StormResearch

@testset "Weighted tail misses at the first minimizing grid point" begin
    # Per side, 500 weighted observations. The fitted widths are all 1.
    # The interval includes errors of magnitude 5 starting at tail 1.1.
    # Only two of 1,000 weighted observations then miss on each lead.
    y = [fill(1.,445);fill(2.,41);fill(3.,11);5.;100.]
    observations = [y;-y;NaN]
    weights = [isnan(x) ? 1e6 : abs(x)==5 ? 2. : 1. for x in observations]
    data = (;z=repeat(permutedims(observations),8,1),wt=weights)
    q = repeat(reshape(-3.:3.,7,1,1),1,8,length(observations))
    expected = (ones(7),1.1)
    @test R.calibration(data,q)==expected
    out = IOBuffer()
    @test R.calibration(data,q;io=out)==expected
    @test String(take!(out))=="Weighted fraction outside the fitted 99.8% interval 0.002\n"
    withenv("HOLD_SCORES"=>"1") do
        @test R.calibration(data,q;io=out)==expected
        @test isempty(take!(out))
    end
end
end
