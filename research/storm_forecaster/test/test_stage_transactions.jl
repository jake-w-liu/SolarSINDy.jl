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
include(joinpath(@__DIR__,"..","native","chain.jl"))
end

@testset "A fitted ensemble returns its labels through the model file" begin
    X = reshape(Float32[0,0,0,1,1,1],1,:)
    y = Float64[-2,-2,-2,4,4,4]
    data = R.JuliaBoost.data(X,y,ones(6))
    options(quantile) = R.JuliaBoost.Options(;leaves=2,min_leaf=2,eta=1.,quantile)
    for quantile in (nothing,.75)
        model,v = R.boost(data,options(quantile),3,X,1:6)
        @test v == y
        file = IOBuffer()
        R.JuliaBoost.write_ensemble(file,"fit",[model])
        @test map(R.SF.read_ensemble(IOBuffer(take!(file))),eachcol(X)) == v
    end
    @test [R.quantile_options(p).quantile for p in R.PROBS] == R.PROBS
end

@testset "Training records commit only verified stages" begin
    C = StageFixture
    function fixture(f)
        mktempdir() do root
            d = mkpath(joinpath(root,"runs","case"))
            tab = mkdir(joinpath(root,"table"))
            write(joinpath(d,"split.json"),"""{"train":[0,100],"test":[276,400]}""")
            for (name,content) in (("issues.i64",Int64[60]),("arrived.i64",Int64[60]),
                                  ("views.i8",Int8[1]),("kinds.i8",Int8[0]),
                                  ("known_hours.i64",Int64[0]),("targets.f32",zeros(Float32,7)),
                                  ("wind_bin.i64",Int64[11]),("wind_inputs.f32",Float32[-1]),
                                  ("wind_last_hour.txt","219143"),("targets_last_hour.txt","219143"))
                write(joinpath(tab,name),content)
            end
            # The synthetic files above represent the unmarked virtual
            # L1 archive, even when the caller uses a measured archive.
            withenv("STORM_HOME"=>root,"STORM_TABLE"=>tab,"STOP_AFTER"=>nothing,
                    "STORM_ARCHIVE_AXIS"=>"virtual_l1") do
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
    if !Sys.iswindows()
        for resume in (false,true)
            fixture() do d,input
                state = joinpath(d,".julia-completed.json")
                resume && fit(clean;stop="spread")
                saved = resume ? read(state) : UInt8[]
                split = joinpath(d,"split.json")
                original = joinpath(dirname(d),"original.json")
                mv(split,original)
                symlink(original,split)
                @test_throws "linked split" fit(clean)
                @test_throws "linked split" R.verify_replay_files(d)
                @test_throws "linked run or split" R.diagnostic_run(d)
                @test resume ? read(state)==saved : !ispath(state)
                @test !ispath(joinpath(d,".chain.lock"))
            end
        end
    end
    fixture() do d,input
        # An escaped name can spell the same key. Reject conflicts
        # before using a period, resuming training or reading a replay.
        split = joinpath(d,"split.json")
        good = read(split,String)
        write(split,raw"""{"tr\u0061in":[0,80],"train":[0,100],"test":[276,400]}""")
        @test_throws R.JSON.DuplicateKeyError R.specification(d)
        @test_throws R.JSON.DuplicateKeyError fit(clean)
        @test !isfile(joinpath(d,"left_out.u8"))
        write(split,good)
        fit(clean;stop="spread")
        record = joinpath(d,".julia-completed.json")
        conflict = replace(read(record,String),"\"policy\":{"=>
            "\"policy\":{\"hourly_curve\":\"invalid\",";count=1)
        write(record,conflict)
        @test_throws R.JSON.DuplicateKeyError R.training_record(d)
        @test_throws R.JSON.DuplicateKeyError fit(clean)
        @test read(record,String)==conflict
        @test !isfile(joinpath(d,"inputs.f32"))
        mv(record,joinpath(d,".completed.json"))
        @test_throws R.JSON.DuplicateKeyError R.training_record(d)
    end
    # A saved partial run must never continue under another policy.
    fixture() do d,input
        file = joinpath(d,".julia-completed.json")
        @test_throws "STOP_AFTER" fit(clean;stop="wind")
        @test !ispath(file)
        fit(clean;stop="spread")
        before = read(file)
        withenv("HOLD_SCORES"=>"another") do
            @test_throws "policy changed" fit(clean)
            @test read(file) == before
            @test !ispath(joinpath(d,"inputs.f32"))
        end
        fit(clean)
        @test isnothing(R.verify_replay_files(d))
    end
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
    fixture() do d,input
        file = joinpath(d,"equation")
        early = simulate((s,dir)->s=="split" && write(file,"previous"))
        @test_throws "uncommitted output of equation" fit(early)
        @test read(file,String)=="previous"
        @test !ispath(joinpath(d,".julia-completed.json"))
        @test !ispath(joinpath(d,".chain.lock"))
    end
    fixture() do d,input
        fit(clean;stop="spread")
        state = joinpath(d,".julia-completed.json")
        saved = read(state)
        file = joinpath(d,"range.trees")
        early = simulate((s,dir)->s=="main" && write(file,"previous"))
        @test_throws "uncommitted output of range" fit(early;stop="mean")
        @test read(file,String)=="previous"
        @test read(state)==saved
        @test !ispath(joinpath(d,"mean.f32"))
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
    for name in (".julia-completed.json.tmp",".completed.tmp",".completed.json.tmp",".completed.json")
        fixture() do d,input
            tmp = joinpath(d,name)
            state = joinpath(d,".julia-completed.json")
            raw = joinpath(d,"left_out.u8")
            saved = Ref(UInt8[])
            conflict = simulate() do stage,dir
                if stage=="references"
                    saved[] = read(state)
                    hardlink(raw,tmp)
                end
            end
            @test_throws "incomplete" fit(conflict)
            @test samefile(raw,tmp) && read(raw,String)=="left_out.u8"
            @test read(state)==saved[]
            @test !ispath(joinpath(d,".chain.lock"))
            rm(tmp)
            @test isnothing(R.verify_replay_files(d,"range"))
            @test_throws "incomplete training at references" R.verify_replay_files(d)
        end
    end
    for filename in (".completed.json",".completed.json.tmp",".completed.tmp")
        fixture() do d,input
            write(joinpath(d,filename),"{}")
            @test_throws "training record" fit(clean)
            @test !isfile(joinpath(d,".julia-completed.json"))
        end
    end
end
