using Test, Dates
include(joinpath(@__DIR__,"..","ingest.jl"))

@testset "ACE daily file identity, clock and duplicates" begin
    mktempdir() do dir
        day = Date(2017,9,7)
        file = "20170907_ace_mag_1m.txt"
        header = ":Data_list: $file\n"
        valid = "2017 09 07 0015 58003 900 2 10 -8 -999 15\n"
        function read_day(text)
            write(joinpath(dir,file),text)
            x = Dict(k=>fill(NaN32,1440) for k in StormIngest.VARIABLES)
            flags = Dict("field_status"=>fill(UInt8(9),1440))
            StormIngest.ace_day!(x,flags,dir,day,0)
            return x,flags["field_status"]
        end
        spill = "2017 09 08 0000 58004 0 0 99 -8 -999 99\n"
        x,s = read_day(header*valid*valid*spill)
        @test s[16]==2 && count(!=(9),s)==1
        @test x["bx"][16]==10 && isnan(x["bz"][16]) && isnan(x["bx"][1])
        @test isequal(read_day(valid),(x,s))
        @test_throws "ACE product" read_day(replace(header,"mag"=>"swepam")*valid)
        @test_throws "ACE clock" read_day(header*replace(valid,"58003"=>"58004"))
        @test_throws "ACE clock" read_day(header*replace(valid,"900"=>"901"))
        @test_throws "ACE clock" read_day(header*replace(valid,"58003 900"=>"0 0"))
        @test_throws "conflicting ACE" read_day(header*valid*replace(valid,"-999"=>"-12"))
        @test_throws "conflicting ACE" read_day(header*valid*replace(valid," 2 "=>" 0 "))
    end
end
