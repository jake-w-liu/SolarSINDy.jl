using Test, Dates, NCDatasets, CodecZlib, NPZ
include(joinpath(@__DIR__,"..","ingest.jl"))
const I = StormIngest

@testset "ACE historical period grid" begin
    # A 196-day signal would fit exactly if the search included its open
    # upper endpoint. Compute the independent 165–195 day reference.
    a,b = 2949,5041
    sample = [1:a;b:9201][1:6:end]
    basis(t,p) = hcat(ones(length(t)),t./1000,sinpi.(t./(12p)),cospi.(t./(12p)))
    y = sinpi.((1:9201)./(12*196))
    function fit(p)
        x = basis(sample,p)
        beta = (x'*x)\(x'*y[sample])
        return sum(abs2,x*beta-y[sample]),p,beta
    end
    _,period,beta = argmin(first,fit.(165:195))
    @test period==195
    wave = basis(a:b,period)*beta
    endpoint = wave[[1,end]].-y[[a,b]]
    expected = wave.-range(endpoint[1],endpoint[2];length=length(wave))
    y[a+1:b-1] .= NaN
    result = I.interpolate_orbit(y)
    @test maximum(abs.(result[a:b].-expected))<1e-11
end

@testset "ACE minute flags and orbit" begin
    mktempdir() do d
        write(joinpath(d,"20170907_ace_mag_1m.txt"),
              "# header\n2017 09 07 0015 0 0 2 10 -8 -999 15\n2017 09 07 0065 0 0 1 9 8 7 6\n")
        write(joinpath(d,"20170907_ace_swepam_1m.txt"),"2017 09 07 0015 0 0 0 8 420 10000\n")
        I.ace(d,d;start=Date(2017,9,7),stop=Date(2017,9,8))
        x(k) = reinterpret(Float32,read(joinpath(d,k*".f32")))
        @test x("v")[16]==420 && x("n")[16]==8
        @test x("bx")[16]==10 && isnan(x("bz")[16])
        @test count(isfinite,x("bx"))==1
        @test read(joinpath(d,"field_status.u8"))[16]==2
        @test read(joinpath(d,"plasma_status.u8"))[17]==9
        @test I.interpolate_orbit([NaN,1.,NaN,3.,NaN])==[1,1,2,3,3]
        v = sin.(2pi .* (0:300) ./ (24*180))
        y = copy(v)
        y[101:200] .= NaN
        @test maximum(abs.(I.interpolate_orbit(y)-v))<1e-9
        # A future sample with the same clock minute must never overwrite today.
        open(joinpath(d,"20170907_ace_mag_1m.txt"),"a") do io
            println(io,"2017 09 08 0015 0 0 0 115 123 125 190")
        end
        I.ace(d,d;start=Date(2017,9,7),stop=Date(2017,9,8))
        @test x("bx")[16]==10
        @test read(joinpath(d,"field_status.u8"))[16]==2
        write(joinpath(d,"201709_ace_loc_1h.txt"),
              "2017 09 07 0000 0 0 240 0 0\n2017 09 07 2400 0 0 240 0 30\n")
        I.latitude(d,d;start=Date(2017,9,7),stop=Date(2017,9,9))
        @test all(iszero,x("latitude"))
    end
end

@testset "Monthly UTC columns and repeated Kyoto hours" begin
    mktempdir() do d
        header = join(("month",(0:23)...),',')*"\n"
        row(x) = "2017-09,"*join(fill(x,24),',')*"\n"
        jump = joinpath(d,"ql_jump.csv")
        offset = joinpath(d,"ql_offset.csv")
        obs = joinpath(d,"observed.csv")
        dest = joinpath(d,"output")
        write(jump,header*row(1))
        for broken in (row(7)*row(1),replace(header,",0,1,"=>",1,0,")*row(7),
                       header*"2017-09,2,3\n",header*row(Inf),header)
            write(offset,broken)
            @test_throws ErrorException I.hourly_levels(offset)
        end
        write(offset,header*row(""))
        @test isempty(I.hourly_levels(offset))
        for content in (row(7)*row(1),row(1)*row(7),row(7)*row(""))
            write(offset,header*content)
            @test_throws "conflicting monthly" I.hourly_levels(offset)
        end
        write(offset,header*row(7)*row(7))
        @test only(values(I.hourly_levels(offset))) == fill(7.,24)
        line = "2017-09-09T00:29:30Z,-31,10\n"
        for wrong in ("2017-09-09X00:29:30Z","2017-09-09T00:71:30Z",
                      "2017-09-09T24:00:00Z","2017-09-09T00:29:30+02:00")
            write(obs,line*wrong*",-151,10\n")
            @test_throws "invalid Kyoto UTC hour" I.shown(obs,d,dest)
            @test !ispath(dest)
        end
        for t in (":13:37Z",":29:31Z",":29:30.1Z",":00:00.001Z",":30:00Z")
            write(obs,"2017-09-09T00$t,-151,10\n")
            @test_throws "invalid Kyoto UTC hour" I.shown(obs,d,dest)
            @test !ispath(dest)
        end
        for data in ("invalid,-151,10\n"*line,line*",23,10\n",line*"broken\n",line*"Time,Dst,Version\n")
            write(obs,data)
            @test_throws ErrorException I.shown(obs,d,dest)
            @test !ispath(dest)
        end
        write(obs,"\ufeff# Hourly data\nTime,Dst,Version\n"*line*
            "2017-09-09T00:00:00.000Z,-31,10\n2017-09-09T00:29:30.000Z,-31,10\n")
        records = Tuple[]
        I.kyoto_hours(obs) do d,h,x
            push!(records,(d,h,x))
        end
        @test records==[(Date(2017,9,9),0,-31.)]
        other = "2017-09-09T00:00:00Z,-151,10\n"
        for content in (line*other,other*line)
            write(obs,content)
            @test_throws "conflicting Kyoto" I.shown(obs,d,dest)
            @test !ispath(dest)
        end
        write(obs,line*line)
        I.shown(obs,d,dest)
        j = 24Dates.value(Date(2017,9,9)-Date(1995))
        for name in ("early","late")
            open(joinpath(dest,"shown_$name.f64")) do io
                seek(io,8j)
                @test read(io,Float64)==-24
            end
        end
    end
end

@testset "Stored Dst pages and station time axis" begin
    mktempdir() do d
        row(k,x) = k*","*join(fill(x,24),',')*"\n"
        write(joinpath(d,"ql_offset.csv"),"month\n"*row("2017-08",2)*row("2017-09",7))
        write(joinpath(d,"ql_jump.csv"),"month\n"*row("2017-09",1))
        obs = joinpath(d,"obs.csv")
        write(obs,join(["2017-09-0$(i)T00:29:30Z,-31,10" for i in (1,4,9)],"\n"))
        I.shown(obs,d,d)
        idx = [1+24Dates.value(Date(2017,9,i)-Date(1995)) for i in (1,4,9)]
        @test reinterpret(Float64,read(joinpath(d,"shown_late.f64")))[idx]==[-28,-24,-24]
        @test reinterpret(Float64,read(joinpath(d,"shown_early.f64")))[idx]==[-28,-28,-24]
        @test I.firstminute(2020)==4207681
        mkpath(joinpath(d,"gin"))
        for v in ("a","b")
            npzwrite(joinpath(d,"gin","HON_$(v)_2021.npz"),Dict("h"=>ones(Float32,1440)))
        end
        @test endswith(I.station_file(d,"HON",2021),"HON_b_2021.npz")
        @test isnothing(I.station_file(d,"DST4",2019))
        malformed = joinpath(d,"malformed.csv")
        write(malformed,"month\n"*row("2017-09","invalid"))
        @test_throws ArgumentError I.hourly_levels(malformed)
        rm(malformed)
        @test !ispath(malformed)
    end
end

@testset "Daily NetCDF selection, flags, late arrival and fill values" begin
    mktempdir() do d
        file = joinpath(d,"source.nc")
        start = Date(2017,9,7)
        for (stamp,level) in (("20170908000000",5.),("20170909000000",25.))
            NCDataset(file,"c";format=:netcdf3_classic) do ds
                defDim(ds,"records",15)
                function put(k,v)
                    defVar(ds,k,eltype(v),("records",))[:] = v
                end
                put("time",Float64.(86400000Dates.value(start-Date(1970)) .+ (0:14).*60000))
                for k in ("bx_gsm","by_gsm","bz_gsm","bt")
                    put(k,[level,-9999.,fill(level,13)...])
                end
                put("overall_quality",Int32.(0:14 .== 2))
                put("backfill_flag",Int32.(0:14 .== 3))
            end
            name = "oe_m1m_dscovr_s20170907000000_e20170907235959_p$(stamp)_pub.nc.gz"
            write(joinpath(d,name),transcode(GzipCompressor,read(file)))
        end
        I.spacecraft("DSCOVR",d,d;start,stop=start+Day(1))
        x = reinterpret(Float32,read(joinpath(d,"bx.f32")))
        @test x[1]==5 && isnan(x[2]) && isnan(x[4])
        @test read(joinpath(d,"field_good.u8"))[1:5]==[1,1,0,0,1]
        @test read(joinpath(d,"field_late.u8"))[1:5]==[0,0,0,1,0]
        @test count(isfinite,x)==13
    end
end
