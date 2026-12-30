using Test, Dates, JSON, TOML
const ROOT = mktempdir()
withenv("STORM_ODDS_RAW"=>joinpath(ROOT,"raw")) do
    include("odds.jl")
end
const R = OddsResearch
const C = R.C
include("reference_tests/fixtures.jl")

@testset "Exclusive end of a replay schedule" begin
    clocks(step) = C.datetime.(collect(R.rehearsal_times(MAY,STOP,step)))
    schedule(m) = collect(DateTime(MAY):m:DateTime(STOP)-Millisecond(1))
    @test clocks(1)==schedule(Hour(1))
    @test clocks(.5)==schedule(Minute(30))
    @test clocks(2.5)==schedule(Minute(150))
    @test clocks(13/60)==schedule(Minute(13))
    @test last(clocks(.5))==DateTime(2010,5,31,23,30)
    @test_throws ErrorException R.rehearsal_times(STOP,MAY,1)
    for bad in (0,-1,true,NaN,Inf,1e-10,.5+1e-8)
        @test_throws ErrorException R.rehearsal_times(MAY,STOP,bad)
    end
end

@testset "Offline half-hour rehearsal and replay" begin
    @test R.RAW==joinpath(ROOT,"raw")
    raw = invent(R.RAW)
    inputs = R.inventory(raw,STOP)
    folder = joinpath(ROOT,"synthetic")
    args = ["rehearse",string(MAY),string(STOP),folder]
    @test_throws ErrorException R.cli([args;"--step";"0"])
    @test_throws ErrorException R.cli([args;"--steps";"0.5"])
    @test_throws ErrorException R.cli(["replay",string(MAY),string(STOP),raw,folder,"--step","0.5"])
    @test !ispath(folder)
    R.cli([args;"--step";".5"])
    log = joinpath(folder,"log")
    states = readlines(joinpath(log,"outlook_states_2010-05.csv"))[2:end]
    expected = collect(DateTime(MAY):Minute(30):DateTime(STOP)-Minute(30))
    @test length(states)==length(expected)==1488
    @test DateTime.(first.(split.(states,',')))==expected
    offers,inputs_by_time = R.outlooks(log)
    @test C.datetime.(getfield.(offers,:t))==expected
    @test sort!(collect(keys(inputs_by_time)))==getfield.(offers,:t)
    settings = TOML.parsefile(joinpath(folder,"run.toml"))
    @test settings["rehearsal_step_hours"]==.5
    @test settings["command"]=="rehearse"
    replay = joinpath(ROOT,"replay")
    R.cli(["replay",string(MAY),string(STOP),log,replay])
    @test read(joinpath(folder,"replay.csv"))==read(joinpath(replay,"replay.csv"))
    @test !haskey(TOML.parsefile(joinpath(replay,"run.toml")),"rehearsal_step_hours")
    @test_throws "fresh result" R.cli([args;"--step";".5"])
    @test inputs==R.inventory(raw,STOP)
end
