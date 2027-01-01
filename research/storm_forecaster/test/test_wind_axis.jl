module WindAxisTests
using Test, Dates
include(joinpath(@__DIR__,"..","build_table_core.jl"))
include(joinpath(@__DIR__,"..","native","chain.jl"))
digest(path)=bytes2hex(open(sha256,path))
@testset "Wind tables keep the measured archive identity" begin
    mktempdir() do root
        store=joinpath(root,"archive")
        other=joinpath(root,"other")
        folder=joinpath(root,"table")
        legacy=joinpath(root,"legacy")
        h=StormHistory(DateTime(1995),(fill(1.,24) for _=1:9)...,0,[-3.,-4.])
        publish_archive(store,h,zeros(Int32,9,24))
        publish_archive(other,h,ones(Int32,9,24))
        entries=("wind_inputs.f32"=>ones(Float32,1,2),"wind_names.txt"=>"field",
                 "wind_bin.i64"=>Int64[10,11],"wind_size.f32"=>Float32[1,1],
                 "wind_targets.f32"=>zeros(Float32,7,2),"pressure_targets.f32"=>ones(Float32,7,2),
                 "wind_last_hour.txt"=>"219143")
        withenv("STORM_ARCHIVE_AXIS"=>"virtual_l1") do
            @test isnothing(publish_wind_table(legacy,nothing,entries...))
            @test isnothing(verify_wind_axis(legacy))
            @test isnothing(verify_wind_record(Dict("files"=>Dict()),legacy,root))
            @test !ispath(joinpath(legacy,WIND_AXIS_MARKER))
        end
        withenv("STORM_ARCHIVE_AXIS"=>"measured") do
            id=wind_archive_id(store)
            @test isnothing(verify_target_destination(folder,store))
            @test_throws ErrorException verify_target_destination(legacy,store)
            @test_throws ErrorException verify_wind_axis(legacy,store)
            @test_throws ErrorException publish_wind_table(legacy,id,entries...;store)
            @test_throws ErrorException publish_wind_table(folder,id,entries[2:end]...;store)
            @test_throws ErrorException publish_wind_table(folder,id,entries...;store=other)
            function interrupted(a,b)
                @test_throws "busy or interrupted" verify_wind_axis(folder,store)
                basename(b)==WIND_AXIS_MARKER && error("interruption before marker")
                hardlink(a,b)
            end
            @test_throws "interruption before marker" publish_wind_table(folder,id,entries...;store,install=interrupted)
            @test isempty(readdir(folder))
            @test isnothing(publish_wind_table(folder,id,entries...;store))
            @test isnothing(publish_wind_table(folder,id,entries...;store))
            @test isnothing(verify_wind_axis(folder,store))
            @test isnothing(verify_target_destination(folder,store))
            @test_throws ErrorException verify_target_destination(folder,other)
            @test_throws ErrorException verify_wind_axis(folder,other)
            files=Dict(p=>digest(p) for d in (folder,store) for p in readdir(d;join=true))
            record=Dict("files"=>files,"policy"=>Dict("STORM_ARCHIVE_AXIS"=>"measured"))
            @test isnothing(verify_wind_axis(folder,store;hashes=files))
            @test isnothing(verify_wind_record(record,folder,store))
            pending=mkdir(joinpath(folder,InputStore.MARKER))
            @test_throws "busy or interrupted" verify_wind_record(record,folder,store)
            rm(pending)
            for name in (WIND_AXIS_MARKER,WIND_AXIS_FILES...)
                file=joinpath(folder,name)
                original=read(file)
                rm(file)
                @test_throws ErrorException verify_wind_axis(folder,store)
                @test_throws ErrorException verify_target_destination(folder,store)
                @test_throws ErrorException verify_wind_record(record,folder,store)
                write(file,original .⊻ 0x01)
                @test_throws ErrorException verify_wind_axis(folder,store)
                @test_throws ErrorException verify_target_destination(folder,store)
                @test_throws ErrorException verify_wind_record(record,folder,store)
                write(file,original)
            end
            for f in (joinpath(folder,WIND_AXIS_MARKER),joinpath(store,ARCHIVE_MARKER),joinpath(store,ARCHIVE_TIMING))
                altered=deepcopy(record)
                delete!(altered["files"],f)
                @test_throws ErrorException verify_wind_record(altered,folder,store)
                altered["files"][f]="changed"
                @test_throws ErrorException verify_wind_record(altered,folder,store)
            end
            @test isnothing(verify_wind_record(record,folder,store))
            withenv("STORM_ARCHIVE_AXIS"=>"virtual_l1") do
                @test isnothing(verify_target_destination(legacy,root))
                @test_throws ErrorException verify_target_destination(folder,root)
                @test_throws ErrorException verify_wind_record(record,folder,store)
                @test_throws ErrorException verify_wind_axis(folder,store)
                @test_throws ErrorException verify_target_destination(folder,store)
                @test_throws ErrorException publish_wind_table(folder,nothing,entries...)
            end
        end
    end
end
end
