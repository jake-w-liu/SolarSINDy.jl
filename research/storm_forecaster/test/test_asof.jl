module AsOfTests
using Test, Dates
include(joinpath(@__DIR__,"..","ingest.jl"))
const I = StormIngest

@testset "Monthly release, valid time and no backfill" begin
    @test I.position_issue(":Issued: 2017 Sep 30 0010 UT")==DateTime(2017,9,30,0,10)
    @test_throws "invalid" I.position_issue(":Issued: 2017 Sep 30 0060 UT")
    @test_throws "invalid" I.position_issue(":Issued: 2017 Sep 30 1200")
    mktempdir() do d
        file = joinpath(d,"201709_ace_loc_1h.txt")
        header = ":Issued: 2017 Sep 30 0010 UT\n"
        records = "2017 09 30 0000 0 0 240 0 12\n2017 09 30 0300 0 0 240 0 -8\n"
        args = (d,Date(2017,9,29),Date(2017,10,1))
        write(file,records)
        @test_throws "missing" I.position_history(args...;asof=true)
        write(file,header*header*records)
        @test_throws "ambiguous" I.position_history(args...;asof=true)
        write(file,header*records*records)
        @test_throws "duplicate" I.position_history(args...;asof=true)
        write(file,replace(header,"Sep"=>"Aug")*records)
        @test_throws "publication month" I.position_history(args...;asof=true)
        write(file,header*replace(records,"09 30"=>"08 30"))
        @test_throws "position month" I.position_history(d,Date(2017,8),args[3];asof=true)
        write(file,header*records)
        h = I.position_history(args...;asof=true)
        @test h.available[25]==26 && h.available[28]==28
        result = I.orbit_asof(h.v,h.available)
        @test all(isnan,result.values[1:25])
        @test result.source[25:28]==[0,25,25,28]
        @test result.values[26]==result.values[27]==h.v[25]
        @test result.values[28]==h.v[28]
        old = I.interpolate_orbit(h.v)
        @test old[1]==h.v[25] && old[26]!=result.values[26]
        out = joinpath(d,"asof")
        I.latitude_asof(d,out;start=args[2],stop=args[3])
        x = reinterpret(Float32,read(joinpath(out,"latitude.f32")))
        @test isequal(x,Float32.(result.values))
        @test_throws "new ACE" I.latitude_asof(d,out;start=args[2],stop=args[3])
        @test_throws "new ACE" I.cli(["latitude-asof",d,out])
        write(file,header*replace(records,"0 -8"=>"0 13"))
        h2 = I.position_history(args...;asof=true)
        changed = I.orbit_asof(h2.v,h2.available)
        @test isequal(changed.values[1:27],result.values[1:27])
        @test changed.values[28]!=result.values[28]
    end
end

@testset "Causal extrapolation, geometric bounds and stale data" begin
    y = 6 .* sinpi.((1:9700) ./ (12*180))
    v = copy(y)
    v[4802:end] .= NaN
    available = collect(eachindex(v))
    baseline = I.orbit_asof(v,available)
    @test baseline.values[4801:4849]==fill(v[4801],49)
    @test maximum(abs.(baseline.values[4850:9601].-y[4850:9601]))<1e-10
    @test all(isnan,baseline.values[9602:end])
    @test all(iszero,baseline.source[9602:end])
    @test all(i->0<=baseline.source[i]<=i,eachindex(v))

    # Inserting observations whose file was released later cannot change
    # either a previous estimate or the choice of which orbit to fit.
    v[4900:5700] .= -8
    available[4900:6000] .= 6000
    updated = I.orbit_asof(v,available)
    @test updated.values[1:5999]==baseline.values[1:5999]
    @test updated.source[1:5999]==baseline.source[1:5999]
    @test updated.values[6000]!=baseline.values[6000]
    @test all(i->updated.source[i]==0 || available[updated.source[i]]<=i,eachindex(v))
    @test all(x->isnan(x) || abs(x)<=I.ORBIT_MAX_DEG,updated.values)

    short = I.orbit_asof([1.;fill(NaN,49)],1:50)
    @test short.values[49]==1. && isnan(short.values[50])
    @test_throws "invalid ACE" I.orbit_asof([0.,I.ORBIT_MAX_DEG+1],1:2)
    @test_throws "invalid ACE" I.orbit_asof([0.,1.],[1,1])
    @test_throws "invalid ACE" I.orbit_asof([0.,1.],[3,2])
    @test_throws "misaligned" I.orbit_asof([0.,1.],[1])
end
end
