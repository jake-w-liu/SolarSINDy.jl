# End-to-end training on invented inputs, with only Julia on PATH.
include("fixture.jl")
home = generate_fixture(abspath(only(ARGS)))
ENV["STORM_HOME"] = home
for (key,sub) in (("TABLE","table"),("ARCHIVE_STORE","archive"),("REALTIME_STORE","realtime"),("SHOWN_STORE","shown"))
    ENV["STORM_"*key] = joinpath(home,sub)
end
ENV["HOLD_SCORES"] = "1"
for key in ("STORM_ALLOW_POST2019","STORM_ANY_START_ROWS","STOP_AFTER")
    pop!(ENV,key,nothing)
end
include(joinpath(@__DIR__,"..","..","storm.jl"))
const R = StormResearch
stage(name) = R.subprocess("test/synthetic/fixture_stage.jl",R.RESEARCH,name)
stage("targets")
stage("wind")
function fixture_stage(name,dir,bounds)
    name in ("main","references") ? stage(name) : R.train_stage(name,dir,bounds)
end
R.chain("synthetic",(720,43608);stagefn=fixture_stage,stop="spread")
R.chain("synthetic",(720,43608);stagefn=fixture_stage)
R.chain("synthetic",(720,43608);stagefn=(_...)->error("unexpected rerun"))
R.cli(["package","synthetic",joinpath(home,"model"),"synthetic"])
stage("check")

include("intervals.jl")
@testset "Synthetic end-to-end calibration and resume checks" begin
    verify_intervals(home)
    # Corrupt the manifest record in this private synthetic fixture, restore it
    # in finally and prove the resume check rejects a changed output.
    state = joinpath(home,"runs","synthetic",".julia-completed.json")
    saved = read(state)
    try
        data = R.JSON.parse(String(copy(saved)); dicttype=Dict{String,Any})
        engine = string(R.tree_engine())
        @test data["inputs"]["policy"]["hourly_curve"]=="midpoints"
        @test data["inputs"]["policy"]["wind_scales"]=="float64-v1"
        for name in ("wind_scales.f64","wind_scales.toml")
            path = joinpath(home,"table",name)
            @test data["inputs"]["files"][path]==R.digest(path)
        end
        @test R.SF.load_storm_model(joinpath(home,"model")).hourly_curve==R.SF.Midpoints
        delete!(data["inputs"]["policy"],"hourly_curve")
        write(state,R.JSON.json(data))
        @test_throws "training inputs, library or policy" R.chain("synthetic",(720,43608))
        @test_throws "interpolation" R.verified_package(dirname(state),joinpath(home,"model"))
        write(state,saved)
        data["inputs"]["policy"]["hourly_curve"] = "midpoints"
        @test data["inputs"]["policy"]["STORM_TREE_ENGINE"] == engine
        if engine=="julia"
            @test !haskey(data["inputs"]["files"],R.LIBRARY)
            @test !any(p->occursin(r"(?i)(libpython|numpy|lightgbm)",p),R.Libdl.dllist())
        else
            @test haskey(data["inputs"]["files"],R.LIBRARY)
        end
        withenv("STORM_TREE_ENGINE"=>(engine=="julia" ? "lightgbm" : "julia")) do
            entered = Ref(false)
            stagefn = (_...) -> (entered[] = true)
            @test_throws ErrorException R.chain("synthetic",(720,43608);stagefn)
            @test !entered[]
            @test read(state)==saved
        end
        data["steps"][end]["outputs"]["references.f32"] = repeat("0",64)
        write(state,R.JSON.json(data))
        @test_throws "unverified references outputs" R.chain("synthetic",(720,43608);stagefn=(_...)->error("unexpected rerun"))
    finally
        write(state,saved)
    end
end
