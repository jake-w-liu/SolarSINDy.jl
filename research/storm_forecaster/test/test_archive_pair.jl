module ArchivePairTests
using Test, Dates
include(joinpath(@__DIR__,"..","build_table_core.jl"))
include(joinpath(@__DIR__,"..","native","chain.jl"))
digest(path)=bytes2hex(open(sha256,path))

function fixture(root)
    # The reporting monitor is near Earth. Word 10 is always zero,
    # so the virtual clock alone moves wind values into earlier bins.
    row=ones(42)
    row[5:13]=[60,60,8,7,13,0,17,1.25,300]
    row[14:19]=[20,9,2,3,4,-5]
    row[22]=400
    row[26:28]=[4,80000,1.5]
    row[32]=42
    row[42]=-80
    tail=join(row[5:42]," ")
    file=joinpath(root,"omni_5min1995.asc")
    open(file,"w") do io
        for i=0:365*288-1
            println(io,1995,' ',i÷288+1,' ',i÷12%24,' ',i%12*5,' ',tail)
        end
    end
    open(joinpath(root,"omni2_all_years.dat"),"w") do io
        tail=repeat(" 1",37)*" -20"
        for i=0:365*24-1
            println(io,1995,' ',i÷24+1,' ',i%24,tail)
        end
        println(io,"outside the requested prefix")
    end
    return file
end

@testset "Virtual control from the same OMNI prefix" begin
    mktempdir() do root
        measured=joinpath(root,"measured")
        store=joinpath(root,"virtual")
        folder=joinpath(root,"wind")
        raw=fixture(root)
        hours=365*24
        @test isnothing(build_measured_archive(root,measured,1995))
        @test_throws ArgumentError build_virtual_archive(root,measured,store,2020)
        @test_throws "new or empty" build_virtual_archive(root,measured,measured,1995)
        @test_throws "incomplete measured" build_virtual_archive(root,measured,store,1996)
        @test !ispath(store)
        @test isnothing(build_virtual_archive(root,measured,store,1995))
        @test_throws "new or empty" build_virtual_archive(root,measured,store,1995)
        @test isnothing(verify_archive_axis(store,:virtual_l1;hours))
        @test_throws ErrorException verify_archive_axis(store,:measured;hours)
        @test_throws ErrorException verify_archive_axis(store,:virtual_l1;hours=hours-1)
        @test_throws ErrorException stored_history(;store,axis=:virtual_l1)
        a=stored_history(;store,axis=:virtual_l1,hours)
        b=stored_history(;store=measured,axis=:measured,hours)
        @test a.index==b.index==fill(-80.,12hours)
        @test a.dst==b.dst==fill(-20.,hours)
        @test a.bx[1]==b.bx[1]==9.
        @test isnan(a.bx[end]) && b.bx[end]==9.
        ref=joinpath(store,ARCHIVE_REFERENCE)
        @test read(ref)==read(joinpath(measured,ARCHIVE_MARKER))
        @test !ispath(joinpath(store,ARCHIVE_TIMING))
        withenv("STORM_ARCHIVE_AXIS"=>"virtual_l1") do
            @test required_archive_hours([7];store)==FIRST_TEST_HOUR
            id=wind_archive_id(store)
            entries=("wind_inputs.f32"=>ones(Float32,1,2),"wind_names.txt"=>"field",
                     "wind_bin.i64"=>Int64[10,11],"wind_size.f32"=>Float32[1,1],
                     "wind_targets.f32"=>zeros(Float32,7,2),"pressure_targets.f32"=>ones(Float32,7,2),
                     "wind_last_hour.txt"=>"219143")
            @test isnothing(publish_wind_table(folder,id,entries...;store))
            @test isnothing(verify_wind_axis(folder,store))
            @test_throws ErrorException verify_wind_axis(folder,root)
            files=Dict(p=>digest(p) for d in (folder,store) for p in readdir(d;join=true))
            record=Dict("files"=>files,"policy"=>Dict("STORM_ARCHIVE_AXIS"=>"virtual_l1"))
            @test isnothing(verify_wind_record(record,folder,store))
            @test_throws ErrorException verify_wind_record(record,folder,root)
            for path in (joinpath(store,ARCHIVE_MARKER),ref,joinpath(folder,WIND_AXIS_MARKER))
                altered=deepcopy(record)
                delete!(altered["files"],path)
                @test_throws ErrorException verify_wind_record(altered,folder,store)
                original=read(path)
                rm(path)
                @test_throws ErrorException verify_wind_record(record,folder,store)
                write(path,original .⊻ 0x01)
                @test_throws ErrorException verify_wind_record(record,folder,store)
                write(path,original)
            end
            @test isnothing(verify_wind_record(record,folder,store))
        end
        withenv("STORM_ARCHIVE_AXIS"=>"measured") do
            @test_throws ErrorException verify_wind_axis(folder,measured)
        end
        # A timing-only edit leaves all measured wind columns untouched.
        # The timing table checksum must still reject the candidate.
        open(raw,"r+") do io
            line=readline(io)
            seekstart(io)
            write(io,replace(line,"17.0"=>"18.0";count=1))
        end
        wrong=joinpath(root,"wrong")
        @test_throws "does not reproduce" build_virtual_archive(root,measured,wrong,1995)
        @test !ispath(wrong)
    end
end
end
