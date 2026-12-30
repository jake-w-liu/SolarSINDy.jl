module ArchiveChainTests
using Test, Dates
include(joinpath(@__DIR__,"..","build_table_core.jl"))
include(joinpath(@__DIR__,"..","native","chain.jl"))
digest(path)=bytes2hex(open(sha256,path))
@testset "Replay verifies the clock and timing sidecar" begin
    mktempdir() do dir
        h=StormHistory(DateTime(1995),(fill(1.,24) for _=1:9)...,0,[-3.,-4.])
        publish_archive(dir,h,zeros(Int32,9,24))
        inputs=Dict(path=>digest(path) for path in readdir(dir;join=true))
        marker=joinpath(dir,ARCHIVE_MARKER)
        source=joinpath(dir,ARCHIVE_TIMING)
        withenv("STORM_ARCHIVE_AXIS"=>"measured") do
            @test isnothing(verify_archive_inputs(inputs,dir,true))
            @test isnothing(verify_archive_inputs(inputs,dir,false;hourly_only=true))
            for key in (marker,source)
                changed=copy(inputs)
                delete!(changed,key)
                @test_throws ErrorException verify_archive_inputs(changed,dir,true)
                changed[key]="wrong"
                @test_throws ErrorException verify_archive_inputs(changed,dir,true)
            end
        end
        withenv("STORM_ARCHIVE_AXIS"=>"virtual_l1") do
            @test_throws ErrorException verify_archive_inputs(inputs,dir,true)
            rm(marker)
            @test_throws ErrorException verify_archive_inputs(inputs,dir,true)
            rm(source)
            @test_throws ErrorException verify_archive_inputs(inputs,dir,true)
            delete!(inputs,marker)
            delete!(inputs,source)
            @test isnothing(verify_archive_inputs(inputs,dir,true))
        end
    end
end
end
