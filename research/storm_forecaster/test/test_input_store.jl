module InputStoreTests
using Test, Dates
include(joinpath(@__DIR__,"..","ingest.jl"))
const I = StormIngest
const P = I.InputStore
include(joinpath(@__DIR__,"..","..","..","src","dst_now","DstNow.jl"))

@testset "Inputs survive failures, retries and a competing publisher" begin
    mktempdir() do dir
        out = joinpath(dir,"columns")
        a,b = "a.f32"=>Float32[1,2,3],"b.u8"=>UInt8[2,1]
        path(name) = joinpath(out,name)
        function injected(io,x)
            P.ready(dir)
            @test_throws "busy or interrupted" P.ready(out)
            @test_throws "busy or interrupted" P.publish(out,b)
            x isa Vector{Float32} && return write(io,x)
            write(io,x[1])
            error("interrupted")
        end
        @test_throws "interrupted" P.publish(out,a,b;writer=injected)
        @test isempty(readdir(out))
        @test_throws "short write" P.publish(out,a,b;writer=(io,x)->write(io,x[1]))
        @test isempty(readdir(out))
        function midbatch(old,new)
            endswith(new,"b.u8") && error("install failed")
            hardlink(old,new)
        end
        @test_throws "install failed" P.publish(out,a,b;install=midbatch)
        @test isempty(readdir(out))
        function competing(old,new)
            endswith(new,"b.u8") && write(new,"different")
            hardlink(old,new)
        end
        @test_throws Exception P.publish(out,a,b;install=competing)
        @test readdir(out)==["b.u8"] && read(path("b.u8"),String)=="different"
        @test_throws "incomplete" P.publish(out,a,b)
        @test read(path("b.u8"),String)=="different"
        rm(path("b.u8"))
        @test P.publish(out,a,b)===nothing
        @test reinterpret(Float32,read(path("a.f32")))==last(a)
        @test read(path("b.u8"))==last(b)
        @test P.publish(out,a,b)===nothing
        @test_throws "incomplete" P.publish(out,a,b;fresh=true)
        @test_throws "different" P.publish(out,a,"b.u8"=>reverse(last(b)))
        @test read(path("b.u8"))==last(b)
        @test_throws ArgumentError P.publish(out,a,a)
        @test_throws ArgumentError P.publish(out,"../other"=>"test")
        @test_throws ArgumentError P.publish(out,"a/b"=>"test")
        @test_throws ArgumentError P.publish(out)
        mkdir(path(P.MARKER))
        @test_throws "busy or interrupted" P.ready(out)
        @test_throws "busy or interrupted" P.publish(out,a,b)
        @test isdir(path(P.MARKER))
        rm(path(P.MARKER))
        @test P.ready(out)===nothing
        if !Sys.iswindows()
            symlink(path("b.u8"),path("link"))
            @test_throws "linked" P.publish(out,"link"=>last(b))
            symlink(out,joinpath(dir,"alias"))
            @test_throws "linked" P.publish(joinpath(dir,"alias"),a,b)
        end
    end
end

@testset "Unaligned station inputs end at the requested year" begin
    mktempdir() do folder
        d = mkdir(joinpath(folder,"kmin"))
        dest = joinpath(folder,"raw")
        # A shift by half a Float32 spacing can merge distinct minute values.
        # That can turn a quiet interval into a falsely stalled instrument.
        a = 35_000.25f0
        plateau = vcat(fill(a,17),fill(nextfloat(a),17))
        raw = vcat(Float32[31_204.125,31_207.5,NaN,31_196.75],plateau)
        I.npzwrite(joinpath(d,"HON_2012.npz"),Dict("h"=>raw))
        write(joinpath(d,"HON_2013.npz"),"not an input for 2012")
        write(joinpath(d,"HON_2021.npz"),"not an alignment source for 2012")
        @test_throws ArgumentError I.station_minutes(folder,dest;stop_year=2012)
        @test_throws ArgumentError I.station_minutes(folder,dest;stop_year=2013,align_archive=true)
        @test !ispath(dest)
        @test I.station_minutes(folder,dest;stop_year=2013)===nothing
        @test split(read(joinpath(dest,"minutes.txt"),String))==collect(I.STATIONS)
        values = reinterpret(Float32,read(joinpath(dest,"minutes.f32")))
        @test length(values)==8*366*1440
        @test isequal(values[1:length(raw)],raw)
        @test all(isnan,@view values[length(raw)+1:end])
        preserved = Float64.(values[5:length(raw)])
        DstNow.drop_stuck!(preserved)
        @test preserved == plateau
        rounded = Float64.(plateau .- eps(a)/2)
        @test all(==(a),rounded)
        DstNow.drop_stuck!(rounded)
        @test count(isnan,rounded) == length(plateau)-1
        # Integral samples have a separate, longer stall threshold.
        whole = fill(35_000.0,length(plateau))
        DstNow.drop_stuck!(whole)
        @test all(isfinite,whole)
        @test I.station_minutes(folder,dest;stop_year=2013)===nothing
        I.npzwrite(joinpath(d,"HON_2012.npz"),Dict("h"=>raw.+100f0))
        @test_throws "different" I.station_minutes(folder,dest;stop_year=2013)
        @test isequal(values,reinterpret(Float32,read(joinpath(dest,"minutes.f32"))))
    end
end

@testset "Unrelated and complete inputs survive a later failure" begin
    mktempdir() do d
        path=joinpath(d,"bx.f32")
        write(path,Float32[99])
        mkpath(joinpath(d,"field.u8"))
        @test_throws Exception I.write_data(d,Dict("bx"=>Float32[10]),Dict("field"=>UInt8[0x00]))
        @test reinterpret(Float32,read(path))==Float32[99]
    end
    mktempdir() do d
        path=joinpath(d,"bx.f32")
        mkpath(joinpath(d,"field.u8"))
        @test_throws Exception I.write_data(d,Dict("bx"=>Float32[10]),Dict("field"=>UInt8[0x00]))
        @test !ispath(path)
    end
    mktempdir() do d
        file=joinpath(d,"201709_ace_loc_1h.txt")
        write(file,":Issued: 2017 Sep 30 0010 UT\n2017 09 30 0000 0 0 240 0 -8\n2017 09 30 0300 0 0 240 0 1\n")
        dest=joinpath(d,"out")
        I.cli(["latitude",d,dest])
        x=reinterpret(Float32,read(joinpath(dest,"latitude.f32")))
        i=24Dates.value(Date(2017,9,30)-I.ACE_START)+1
        @test all(isnan,x[1:i])
        @test isfinite(x[i+1])
        source = reinterpret(Int64,read(joinpath(dest,"latitude_source.i64")))
        available = reinterpret(Int64,read(joinpath(dest,"latitude_available.i64")))
        @test source[i]==0 && source[i+1]==i && available[i+1]==i+1
        @test_throws "new ACE" I.cli(["latitude-archive",d,dest])
        legacy = joinpath(d,"legacy")
        I.cli(["latitude-archive",d,legacy])
        @test all(isfinite,reinterpret(Float32,read(joinpath(legacy,"latitude.f32")))[1:i])
        @test_throws "new ACE" I.cli(["latitude",d,legacy])
    end
end
end
