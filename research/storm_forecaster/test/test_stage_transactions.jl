# Exercise the real stage writer with small synthetic tables. The stand-in
# trainer writes each declared file and can simulate a mid-fit interruption.
module StageFixture
using ..StormResearch: root, table, specification, preflight, digest, JSON, InputStore, verify_archive_axis, ARCHIVE_MARKER, ARCHIVE_TIMING
using ..StormResearch: FIRST_TEST_HOUR, required_archive_hours
using ..StormResearch: archive_choice, verify_wind_axis, WIND_AXIS_MARKER, ARCHIVE_REFERENCE, paired_archive
# This fixture's test interval ends at zero-based hour 400.
const FIXTURE_HOURS = 401
const STORE = mktempdir()
write(joinpath(STORE,"history.bin"),"0")
for k in 1:10
    write(joinpath(STORE,"$k.f64"),zeros(k==10 ? FIXTURE_HOURS : 12FIXTURE_HOURS))
end
const REALTIME_STORE = STORE
const SHOWN_STORE = STORE
check_engine() = joinpath(root(),"engine")
include(joinpath(@__DIR__,"..","native","chain.jl"))
end

@testset "Training records commit only verified stages" begin
    C = StageFixture
    function fixture(f)
        mktempdir() do root
            d = mkpath(joinpath(root,"runs","case"))
            tab = mkdir(joinpath(root,"table"))
            write(joinpath(root,"engine"),"unchanged")
            write(joinpath(d,"split.json"),"""{"train":[0,100],"test":[276,400]}""")
            for (name,content) in (("issues.i64",Int64[60]),("arrived.i64",Int64[60]),
                                  ("views.i8",Int8[1]),("kinds.i8",Int8[0]),
                                  ("known_hours.i64",Int64[0]),("targets.f32",zeros(Float32,7)),
                                  ("wind_bin.i64",Int64[11]),("wind_inputs.f32",Float32[-1]),
                                  ("wind_last_hour.txt","219143"),("targets_last_hour.txt","219143"))
                write(joinpath(tab,name),content)
            end
            withenv("STORM_HOME"=>root,"STORM_TABLE"=>tab,"STOP_AFTER"=>nothing) do
                f(d,joinpath(tab,"wind_inputs.f32"))
            end
        end
    end
    function simulate(callback)
        return function(stage,dir,bounds)
            for file in split(Dict(C.STAGES)[stage])
                write(joinpath(dir,file),file)
            end
            callback(stage,dir)
        end
    end
    fit(stagefn;stop="") = C.chain("case",(0,100);stagefn,stop)
    clean = simulate((stage,dir)->nothing)
    for name in ("history.bin","10.f64")
        fixture() do d,input
            path=joinpath(C.STORE,name)
            original=read(path)
            try
                name=="history.bin" ? rm(path) : write(path,original[1:end-8])
                @test_throws "archive" fit(clean;stop="spread")
                @test !ispath(joinpath(d,".julia-completed.json"))
                @test !ispath(joinpath(d,"left_out.u8"))
            finally
                write(path,original)
            end
        end
    end
    # A stopped writer can leave all columns in place, with one
    # pending marker. It must not become a valid training record.
    for in_run in (false,true)
        fixture() do d,input
            folder = in_run ? d : dirname(input)
            pending = mkdir(joinpath(folder,R.InputStore.MARKER))
            @test_throws "busy or interrupted" fit(clean)
            @test !ispath(joinpath(d,".julia-completed.json"))
            @test !ispath(joinpath(d,"left_out.u8"))
            rm(pending)
        end
    end
    for failure in ("spread","mean","references")
        fixture() do d,input
            alter = simulate((s,dir)->s==failure && write(input,Float32[-2]))
            stop = failure=="references" ? "" : failure
            @test_throws "inputs changed" fit(alter;stop)
            @test !ispath(joinpath(d,".chain.lock"))
            @test_throws "incomplete" R.verify_replay_files(d,failure)
            @test_throws "inputs" fit(clean)
        end
    end
    fixture() do d,input
        abort = simulate((s,dir)->s=="range" && error("power loss"))
        @test_throws "power loss" fit(abort)
        @test !ispath(joinpath(d,".chain.lock"))
        @test isnothing(R.verify_replay_files(d,"share"))
        @test_throws "incomplete" R.verify_replay_files(d)
        @test_throws "uncommitted" fit(clean)
    end
    fixture() do d,input
        alter = simulate((s,dir)->s=="pressure" && write(joinpath(dir,"equation"),"changed"))
        @test_throws "changed stage output" fit(alter)
        @test_throws "equation" R.verify_replay_files(d,"equation")
    end
    fixture() do d,input
        fit(clean;stop="spread")
        @test isnothing(R.verify_replay_files(d,"spread"))
        fit(clean)
        @test isnothing(R.verify_replay_files(d))
        record = joinpath(d,".julia-completed.json")
        saved = R.JSON.parsefile(record;dicttype=Dict{String,Any})
        push!(saved["steps"],last(saved["steps"]))
        write(record,R.JSON.json(saved))
        @test_throws "stage count" R.verify_replay_files(d)
        @test_throws "stage count" fit(clean)
    end
    fixture() do d,input
        fit(clean)
        # The historical trainer writes .completed.tmp before its rename.
        tmp = joinpath(d,".completed.tmp")
        write(tmp,"{")
        @test_throws "incomplete training record" R.verify_replay_files(d)
        @test_throws "training record" fit(clean)
        rm(tmp)
        saved = R.JSON.parsefile(joinpath(d,".julia-completed.json");dicttype=Dict{String,Any})
        saved["steps"] = Dict(t["stage"]=>t["outputs"] for t in saved["steps"])
        rm(joinpath(d,".julia-completed.json"))
        write(joinpath(d,".completed.json"),R.JSON.json(saved))
        @test isnothing(R.verify_replay_files(d))
        write(tmp,"{")
        @test_throws "incomplete training record" R.verify_replay_files(d)
    end
    for filename in (".completed.json",".completed.json.tmp",".completed.tmp")
        fixture() do d,input
            write(joinpath(d,filename),"{}")
            @test_throws "training record" fit(clean)
            @test !isfile(joinpath(d,".julia-completed.json"))
        end
    end
end
