using Test, Statistics
include(joinpath(@__DIR__,"..","diagnostics","later_wind.jl"))
@testset "Continuation of hourly wind and pressure" begin
    @test LaterWind.BINS==1997280
    @test LaterWind.BINS÷12<166560
    @test_throws "no arguments" LaterWind.main(["extra"])
    withenv("HOLD_SCORES"=>"1") do
        @test_throws "HOLD_SCORES" LaterWind.main(String[])
    end
    mktempdir() do dir
        write(joinpath(dir,"3.f64"),ones(8))
        @test_throws "incomplete" LaterWind.read_wind(dir,3)
    end
    raw = [1.,NaN,3.,NaN,NaN,6.,7.,NaN,NaN,NaN,NaN,NaN]
    for w in (6,12)
        actual = LaterWind.trailing(raw,w)
        for j in eachindex(actual)
            v = filter(isfinite,raw[max(1,j-w+1):j])
            @test isequal(actual[j],length(v)>=w/2 ? mean(v) : NaN)
        end
    end
    # Only one complete start. The shifted mean must use the twelve
    # bins after that start and exclude all six initial bins.
    v = zeros(769)
    v[284:289] .= 2
    v[290:301] = 1:12
    v[710:721] .= 7
    a = LaterWind.summary(v,.35,LaterWind.CLASSES)
    @test ismissing(a[1].now) && all(ismissing,a[1].fraction)
    @test (a[2].starts,a[2].days,a[2].now)==(1,1,2.)
    @test a[2].means[1]==6.5 && a[2].means[end]==7
    @test a[2].fraction[1]==(6.5-.35)/(2-.35)
    b = LaterWind.summary(fill(8.,288*6),2.,LaterWind.CLASSES)
    @test b[4].days==4 && b[4].starts>4
    @test all(isone,b[4].fraction)
end
