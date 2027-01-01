module InputQualityTests
using Test, Dates, NPZ
include(joinpath(@__DIR__,"..","diagnostics","input_quality.jl"))
const Q = InputQuality
const I = Q.I

@testset "Development sensor coverage and minute store alignment" begin
    @test_throws "development" Q.span(Date(1995),Date(2020,1,2))
    @test_throws "use" Q.main(String[])
    withenv("HOLD_SCORES"=>"1") do
        @test_throws "HOLD_SCORES" Q.main(["stations","absent"])
    end
    mktempdir() do d
        a,b = (joinpath(d,part*"_status.u8") for part in ("field","plasma"))
        data = repeat(UInt8.(0:9),144)
        write(a,data)
        write(b,fill(UInt8(1),1439))
        stop = I.ACE_START+Day(1)
        @test_throws "misaligned" Q.ace(d;stop)
        write(b,fill(UInt8(1),1440))
        f = Q.ace(d;stop)
        @test f.days==1 && f.field.share==.9 && f.plasma.share==1.
        @test f.field.status==[k=>144 for k in 0:9]
        @test f.plasma.status[2]==(1=>1440)
        data[end] = 10
        write(a,data)
        @test_throws "status" Q.ace(d;stop)
        stop = Date(2017,1,2)
        n = 1440Dates.value(stop-I.L1_START)
        for part in ("field_good","field_late","plasma_sent","plasma_good","plasma_late")
            x = zeros(UInt8,n)
            part=="field_good" && (x[1:end-1440].=1)
            part=="plasma_late" && (x[end-719:end].=1)
            write(joinpath(d,part*".u8"),x)
        end
        x = Q.spacecraft(d;stop)
        @test length(x)==2 && x[1].year==2016 && x[2].year==2017
        @test x[1].minutes==1440*184 && x[2].minutes==1440
        @test x[1].field_good==1. && x[2].field_good==0.
        @test x[2].plasma_late==.5 && x[2].plasma_sent==0.

        file = joinpath(d,"minutes.f32")
        labels = joinpath(d,"minutes.txt")
        write(labels,"DST4\n")
        stop = Date(2012,1,2)
        @test_throws "station order" Q.stations(d;stop)
        write(labels,join(I.STATIONS," ")*"\n")
        minutes = fill(NaN32,2880,8)
        minutes[1:720,1] .= 4
        minutes[1:1440,2] .= 0
        minutes[1441:end,:] .= 1
        write(file,minutes)
        stations = Q.stations(d;stop)
        @test length(stations)==8
        @test stations[1]==(;station="HON",year=2012,minutes=1440,share=.5)
        @test stations[2].share==1. && stations[8].share==0.
        write(file,minutes[1:end-1])
        @test_throws "station store" Q.stations(d;stop)
    end
end

@testset "Displayed Dst before the selection by day" begin
    mktempdir() do d
        path = joinpath(d,"kyoto.csv")
        row(m,x) = m*","*join(fill(x,24),",")*"\n"
        write(joinpath(d,"ql_jump.csv"),"header\n"*row("2016-02",.25))
        write(joinpath(d,"ql_offset.csv"),"header\n"*row("2016-01",1.25)*row("2016-02",.1))
        write(path,"2016-01-15T00:00:00Z,4,10\n"*
                   "2016-02-01T10:00:00Z,0,10\n2016-02-17T03:00:00Z,1,10\n"*
                   "2016-02-17T04:00:00Z,9999,10\n2016-03-01T00:00:00Z,1,10\n"*
                   "2016-03-31T01:00:00Z,invalid,10\n")
        # Day 1 has both published series early and day 17 both late.
        # Before that selection the differences are 0, 2, 1 nT.
        r = Q.shown(path,d;stop=Date(2016,3,2))
        @test r.hours==3 && r.rms_nt==sqrt(5/3)
        @test_throws "aligned" Q.shown(path,d;stop=Date(2016,1,1))
        open(path,"a") do io
            println(io,"2016-02-01T10:29:30Z,-15,10")
        end
        @test_throws "conflicting Kyoto" Q.shown(path,d;stop=Date(2016,3,2))
    end
end

@testset "Historical ACE wave and comparison with XYZ positions" begin
    start = Date(2016,1,1)
    period = 180
    angle = 2 .* sinpi.((1:9000)./(12period))
    raw = copy(angle)
    raw[3700:4200] .= NaN
    gap = only(Q.wave_gaps(raw,start))
    @test gap.start==DateTime(start)+Hour(3699) && gap.hours==501
    @test gap.period_days==period && gap.rms_deg<1e-12
    mktempdir() do d
        file = joinpath(d,"199501_ace_loc_1h.txt")
        write(file,":Issued: 1995 Jan 01 0000 UT\n"*
              "1995 01 01 0000 0 0 235 0 0\n1995 01 01 0200 0 0 235 0 0\n")
        check = joinpath(d,"check.npy")
        p = [1. 0. 0.;1. 0. 1.;1. 0. NaN]
        npzwrite(check,p)
        args = (;start=Date(1995),stop=Date(1995,1,2))
        report = Q.latitude(d,check;args...)
        @test report.hours==24 && report.available==2 && report.share==1/12
        @test isempty(report.gaps)
        @test report.comparison.recorded.hours==1 && report.comparison.recorded.rms_deg==0.
        @test report.comparison.imputed==(;hours=1,bias_deg=-45.,rms_deg=45.,max_deg=45.,
                                           utc=DateTime(1995,1,1,1))
        @test Q.latitude(d;args...).comparison===nothing
        npzwrite(check,zeros(2,4))
        @test_throws "XYZ" Q.latitude(d,check;args...)
        npzwrite(check,p[1:1,:])
        @test Q.latitude(d,check;args...).comparison.imputed.hours==0
    end
end
end
