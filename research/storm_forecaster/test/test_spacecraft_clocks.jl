using Test, Dates, NCDatasets, CodecZlib
include(joinpath(@__DIR__,"..","ingest.jl"))

# Synthetic clocks use the UTC leap-second day whose DSCOVR archive has
# 1,440 minute starts. SOLAR-1 schemas are exercised with the same dates.
const day0 = Date(2016,12,31)
const m1m,f1m = StormIngest.PRODUCTS["DSCOVR"]
const mag,l2,l3 = StormIngest.PRODUCTS["SOLAR1"]
const utc1958 = "microseconds since 1958-01-01T00:00:00, corrected for leap seconds"
const minute_us = 60_000_000
const t0 = minute_us * 1440Dates.value(day0-Date(1958))
const labels = Float64.(t0 .+ minute_us .* (0:11))

function product(dir,prefix,vars; made="20170101T022000Z", extra="pub",
                 date="20161231", unit=nothing, coverage=nothing, missingval=nothing, packed=false)
    stamp = "s$(date)T000000Z_e$(date)T235959Z_p$made"
    path = joinpath(dir,"$(prefix)_$(stamp)_$extra.nc.gz")
    mktempdir() do temp
        nc = joinpath(temp,"test.nc")
        NCDataset(nc,"c";format=:netcdf3_classic) do ds
            if !isnothing(coverage)
                ds.attrib["time_coverage_start"] = coverage
            end
            for (k,x) in vars
                dims = ntuple(i->"axis$(i)_$(size(x,i))",ndims(x))
                for (d,n) in zip(dims,size(x))
                    haskey(ds.dim,d) || defDim(ds,d,n)
                end
                defVar(ds,k,eltype(x),dims)[ntuple(_->Colon(),ndims(x))...] = x
                attr = NCDatasets.variable(ds,k).attrib
                if k=="time" && prefix in (m1m,f1m)
                    attr["units"] = something(unit,"milliseconds since 1970-01-01T00:00:00Z")
                elseif k=="time_min"
                    attr["units"] = "microseconds since 1958-01-01T00:00:00.000"
                elseif k=="time" || k=="final_packet_time" && prefix==l3
                    attr["units"] = "microseconds since 1958-01-01"
                elseif occursin("time",k)
                    attr["units"] = something(unit,utc1958)
                end
                k=="bx_gsm" && !isnothing(missingval) && (attr["missing_value"]=missingval)
                k=="bx_gsm" && packed && (attr["scale_factor"]=2.)
            end
        end
        write(path,transcode(GzipCompressor,read(nc)))
    end
    return path
end

function magnetic()
    t = Float64.(86_400_000Dates.value(day0-Date(1970)) .+ (1428:1439).*60_000)
    Dict{String,Array}("time"=>t, "backfill_flag"=>zeros(Int32,12),
        "overall_quality"=>zeros(Int32,12), "future_packet_time_flag"=>zeros(Int32,12),
        (k=>collect(1.:12.) for k in ("bx_gsm","by_gsm","bz_gsm","bt"))...)
end
function sweeps()
    Dict{String,Array}("initial_packet_time"=>copy(labels), "backfill"=>zeros(Int32,12),
        "final_packet_time"=>labels.+minute_us, "sweep_start_time"=>labels.-70_000,
        "sweep_end_time"=>labels.+minute_us, "proton_n_uncorr"=>collect(1.:12.),
        "proton_t_uncorr"=>fill(12_000.,12), "proton_v_uncorr_gse"=>repeat([240.,320.,0.],1,12))
end
function plasma()
    Dict{String,Array}("time_utc"=>copy(labels), "time"=>labels.+36_000_000,
        "final_packet_time_utc"=>labels.+minute_us, "final_packet_time"=>labels.+96_000_000,
        "speed_proton"=>fill(525.,12), "T_proton"=>fill(15_000.,12), "n_proton"=>fill(15.,12),
        "backfill"=>zeros(Int32,12), "flags"=>zeros(Int32,12))
end

function build(d,craft="SOLAR1")
    folder = joinpath(d,"minutes")
    StormIngest.spacecraft(craft,d,folder;start=day0,stop=day0+Day(1))
    return folder
end
values32(folder,k) = reinterpret(Float32,read(joinpath(folder,"$k.f32")))
marks(folder,k) = read(joinpath(folder,"$k.u8"))

@testset "UTC daily products" begin
    @testset "integer clocks, identity and instrument flags" begin
        mktempdir() do d
            b = magnetic()
            b["future_packet_time_flag"][2] = 1
            b["backfill_flag"][3] = 1
            b["overall_quality"][4] = 1
            product(d,m1m,b;missingval=5.)
            path = build(d,"DSCOVR")
            x = values32(path,"bx")
            @test all(isnan,x[1:1428])
            @test x[1429]==1 && x[end]==12
            @test all(isnan,x[1428 .+ [2,3,5]])
            @test marks(path,"field_late")[1429:1432]==[0,1,1,0]
            @test marks(path,"field_good")[1429:1432]==[1,0,0,0]
        end
        for err in (:date,:subminute,:units,:day,:coverage,:tie,:empty)
            mktempdir() do d
                b = magnetic()
                if err==:day
                    b["time"] .-= 86_400_000
                elseif err==:subminute
                    b["time"][2] += 1
                elseif err==:tie
                    product(d,m1m,b;extra="other")
                elseif err==:empty
                    foreach(v->fill!(v,v[1]),values(b))
                end
                product(d,m1m,b;date=err==:date ? "20161230" : "20161231",
                        unit=err==:units ? "seconds since 1970-01-01" : nothing,
                        coverage=err==:coverage ? "2016-12-30T00:00:00.000Z" : nothing)
                @test_throws ErrorException build(d,"DSCOVR")
                @test !isdir(joinpath(d,"minutes"))
            end
        end
        # Two different records of one minute cost this minute and no other.
        mktempdir() do d
            b = magnetic()
            b["time"][2] = b["time"][1]
            product(d,m1m,b)
            x = values32((@test_logs (:warn,r"records with the same time") match_mode=:any build(d,"DSCOVR")),"bx")
            @test all(isnan,x[1:1430]) && x[1431:end]==3:12
        end
        mktempdir() do d
            b = magnetic()
            product(d,m1m,b;made="20170101T021000Z")
            b["bx_gsm"] .+= 100
            product(d,m1m,b;made="20170101030000")
            outside = product(d,m1m,b;date="20161230")
            write(outside,"unreadable product outside the requested days")
            @test values32(build(d,"DSCOVR"),"bx")[end]==12
        end
    end

    @testset "completed sweeps and independent products" begin
        for clock in ("sweep_end_time","final_packet_time")
            mktempdir() do d
                s = sweeps()
                # The last reading is still in progress at 00:12:00.
                s[clock][end] += 1
                s["backfill"][4] = 1
                s["sweep_start_time"][6] = s["sweep_end_time"][6]+1
                product(d,l2,s)
                path = build(d)
                x = values32(path,"v")
                @test x[1]==x[11]==x[13]==400
                @test all(isnan,x[[4,6,12]])
                @test values32(path,"n")[13]==12
                @test marks(path,"plasma_late")[4]==1
                @test !any(!iszero,marks(path,"field_good"))
            end
        end
        mktempdir() do d
            s = sweeps()
            # Different sweeps complete one minute apart except the
            # first two, at 00:01:30 and 00:02. File order is reversed.
            s["final_packet_time"][1] += 30_000_000
            for k in keys(s)
                s[k] = reverse(s[k];dims=ndims(s[k]))
            end
            product(d,l2,s)
            n = values32(build(d),"n")
            @test isnan(n[1]) && n[2]==2
        end
        mktempdir() do d
            s = sweeps()
            for k in ("sweep_end_time","final_packet_time")
                s[k][1] = s[k][2]
            end
            product(d,l2,s)
            # Two different sweeps end at the same time. Neither counts, and the others do.
            n = values32((@test_logs (:warn,r"records with the same time") match_mode=:any build(d)),"n")
            @test all(isnan,n[1:2]) && n[3]==3
        end
        mktempdir() do d
            b = repeat([4.,3.,0.],1,12)
            a = repeat([5.,0.,0.],1,12)
            product(d,mag,Dict("time_min"=>labels,"b_gsm_min"=>b,
                               "b_gsm_sphr_min"=>a,"flags"=>ones(Int32,720)))
            path = build(d)
            @test values32(path,"bx")[1]==4 && values32(path,"by")[1]==3
            @test values32(path,"b")[12]==5
            @test all(isnan,values32(path,"n"))
        end
        for missing in ("sweep_end_time","final_packet_time")
            s = delete!(sweeps(),missing)
            mktempdir() do d
                product(d,l2,s)
                @test_logs (:warn,r"SWiPS L2") (@test_throws "usable plasma" build(d))
                @test !isdir(joinpath(d,"minutes"))
            end
            mktempdir() do d
                product(d,l2,s)
                p = delete!(plasma(),"flags")
                product(d,l3,p)
                path = @test_logs (:warn,r"SWiPS L2") build(d)
                @test all(==(525),values32(path,"v")[1:12])
            end
        end
        mktempdir() do d
            s = sweeps()
            s["backfill"] .= 1
            product(d,l2,s)
            @test_throws "usable plasma" build(d)
        end
        mktempdir() do d
            product(d,l2,sweeps())
            p = plasma()
            p["final_packet_time_utc"][2] += 1
            p["backfill"][3] = 1
            p["flags"][4:6] = [8,16,1]
            product(d,l3,p)
            path = build(d)
            @test values32(path,"v")[1:5]==[525,400,400,525,525]
            @test marks(path,"plasma_late")[1:4]==[0,1,1,0]
            @test marks(path,"plasma_good")[1:6]==[1,1,1,1,1,0]
        end
    end

    @testset "non-observations and calendar edges" begin
        mktempdir() do d
            # Floating clocks can carry a fraction of a microsecond.
            s = sweeps()
            s["sweep_end_time"][end] = nextfloat(s["sweep_end_time"][end])
            product(d,l2,s)
            x = values32(build(d),"v")
            @test isnan(x[12]) && x[13]==400
        end
        for bad in (:unverified,:empty)
            mktempdir() do d
                s = sweeps()
                bad==:empty && fill!(s["sweep_end_time"],-9999)
                units = bad==:unverified ? "microseconds since 1958-01-01" : utc1958
                product(d,l2,s;unit=units)
                product(d,l3,plasma())
                path = @test_logs (:warn,r"SWiPS L2") build(d)
                @test values32(path,"v")[1]==525
            end
        end
        mktempdir() do d
            b = magnetic()
            b["sample_count"] = ones(Int32,12)
            b["sample_count"][1] = 0
            b["fill_flag"] = zeros(Int32,12)
            b["fill_flag"][2] = 1
            b["old_packet_time_flag"] = ones(Int32,12)
            product(d,m1m,b)
            x = values32(build(d,"DSCOVR"),"bx")
            @test all(isnan,x[1429:1430])
            @test x[1431:end]==3:12
        end
        mktempdir() do d
            b = magnetic()
            p = Dict("time"=>b["time"],"overall_quality"=>b["overall_quality"],
                     "backfill_flag"=>b["backfill_flag"],"sample_count"=>Int32.(0:11),
                     "proton_speed"=>fill(500.,12),"proton_density"=>fill(5.,12),
                     "proton_temperature"=>fill(13_000.,12))
            product(d,f1m,p)
            path = build(d,"DSCOVR")
            @test marks(path,"plasma_sent")[1429:end]==[0;ones(Int,11)]
            @test all(isnan,values32(path,"b"))
        end
        mktempdir() do d
            s = sweeps()
            midnight = Float64(t0+1440minute_us)
            s["sweep_end_time"][11:12] = [midnight,midnight+1]
            product(d,l2,s)
            path = joinpath(d,"result")
            @test_logs (:warn,r"outside.*UTC") StormIngest.spacecraft("SOLAR1",d,path;
                start=day0,stop=day0+Day(2))
            x = values32(path,"n")
            @test x[1440]==11 && all(isnan,x[1441:end])
        end
        mktempdir() do d
            p = plasma()
            p["final_packet_time_utc"][2] = -9999
            product(d,l3,p)
            path = build(d)
            @test isnan(values32(path,"v")[2]) && marks(path,"plasma_sent")[2]==0
        end
        mktempdir() do d
            product(d,l3,plasma();unit="microseconds since 1958-01-01")
            @test_throws "units" build(d)
        end
        mktempdir() do d
            s = sweeps()
            s["proton_v_uncorr_gse"][3,1] = -9999.99
            s["proton_v_uncorr_gse"][1,2] = -9999
            product(d,l2,s)
            @test all(isnan,values32(build(d),"v")[1:2])
        end
    end
end

@testset "unsupported clocks, malformed columns and competing levels" begin
    for (name,x,message) in (("time",Float32.(magnetic()["time"]),"precision"),
                             ("time",fill(2.0^54,12),"invalid time"),
                             ("bx_gsm",ones(3,4),"one-dimensional"),
                             ("bx_gsm",ones(11),"mismatched spacecraft"),
                             ("future_packet_time_flag",ones(1),"packet flags"),
                             ("sample_count",ones(11),"sample flags"),
                             ("fill_flag",ones(1),"sample flags"))
        mktempdir() do d
            b = magnetic()
            b[name] = x
            product(d,m1m,b)
            @test_throws message build(d,"DSCOVR")
        end
    end
    mktempdir() do d
        product(d,m1m,magnetic();packed=true)
        @test_throws "unsupported packed" build(d,"DSCOVR")
    end
    for (name,x,message) in (("proton_v_uncorr_gse",ones(12,3),"three components"),
                             ("final_packet_time",labels[1:11],"mismatched SWiPS"),
                             ("sweep_start_time",labels[1:11],"mismatched sweep_start_time"))
        mktempdir() do d
            s = sweeps()
            s[name] = x
            product(d,l2,s)
            @test_throws message build(d)
        end
    end
    mktempdir() do d
        p = plasma()
        p["final_packet_time_utc"] = p["final_packet_time_utc"][1:11]
        product(d,l3,p)
        @test_throws "mismatched final packet" build(d)
    end
    mktempdir() do d
        # A short higher-level file and a later backfilled sweep must
        # both leave the timely level 2 value intact.
        s = sweeps()
        s["final_packet_time"][1] += 10_000_000
        s["backfill"][2] = 1
        product(d,l2,s)
        product(d,l3,Dict(k=>v[1:9] for (k,v) in plasma()))
        path = build(d)
        @test values32(path,"n")[2]==1
        @test marks(path,"plasma_good")[2]==marks(path,"plasma_late")[2]==1
    end
    mktempdir() do d
        field = repeat([3.,4.,0.],1,12)
        lengthdir = repeat([5.,0.,0.],1,12)
        product(d,mag,Dict("time_min"=>labels,"b_gsm_min"=>field,"b_gsm_sphr_min"=>lengthdir))
        product(d,l2,delete!(sweeps(),"final_packet_time"))
        @test_logs (:warn,r"SWiPS L2") (@test_throws "usable plasma" build(d))
    end
end
