# What the tests of the storm service share. All data sources give invented answers, and no network is used.
using Test, Dates, JSON
# Compiling the service takes longest, so all test files of one process share one copy of it.
isdefined(Main, :StormService) || Base.include(Main, joinpath(@__DIR__, "..", "..", "src", "storm_service", "StormService.jl"))
include("fake_feeds.jl")
const S = Main.StormService
const SF = S.StormForecaster
const PARAMETERS = joinpath(@__DIR__, "..", "..", "..", "deploy", "dst_now", "dstnow_parameters.txt")
const OUTLOOK_PARAMETERS = joinpath(@__DIR__, "..", "..", "..", "deploy", "cme_storm_odds", "model_live.toml")
const GROUND_MODEL = joinpath(@__DIR__, "..", "..", "..", "deploy", "ground_rates", "model.txt")
const T0 = DateTime(2026, 12, 20, 14, 1)

new_service(folder, world; model=mktempdir(), options...) = @test_logs (:error,) match_mode = :any S.Service(folder; model_folder=model, parameter_file=PARAMETERS, request=FakeFeeds.request(world), time=world.now, options...)
"Runs cycles every five minutes until `last`; returns the last product."
function run_until!(s, world, last)
    product = nothing
    while world.now <= last; product = S.run_cycle!(s, floor(world.now, S.STEP); clock=() -> world.now); world.now += Minute(5); end
    return product
end
"Whether this process still holds a file of `folder` open. Linux lists the open files. Windows does not remove one, so the files are gone after this question."
function still_open(folder)
    Sys.islinux() && return any(f -> islink(f) && startswith(readlink(f), realpath(folder)), readdir("/proc/self/fd"; join=true))
    try; foreach(rm, readdir(folder; join=true)); return false; catch e; e isa Base.IOError || rethrow(); return true; end
end
published(folder) = JSON.parse(read(joinpath(folder, S.PRODUCT_FILE), String))
"A storm that begins on 20 December at 10:00 with 15 nT southward field, seen at 12:01."
function invented_storm()
    begins = DateTime(2026, 12, 20, 10); arrives = begins + Minute(50); level(t) = FakeFeeds.quiet(t) - (t < arrives ? 0.0 : 110 * (1 - exp(-Dates.value(t - arrives) / 3.6e6 / 3)))
    return FakeFeeds.World(DateTime(2026, 12, 20, 12, 1); bz=t -> t >= begins ? -15.0 : 1.0, speed=t -> t >= begins ? 600.0 : 420.0, dst=level), level
end
"Leaves the product of one cycle in this storm in `folder` and returns its time of issue; the tests of the dashboard read it."
leave_storm_product(folder) = (w = invented_storm()[1]; s = new_service(folder, w); S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now); floor(w.now, S.STEP))
