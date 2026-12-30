module TestACEClock
using Dates, Test

include(joinpath(@__DIR__, "..", "realtime.jl"))

const base = DateTime(2006,5,12)
const start = base+Hour(13)
const stop = start+Day(1)
const blocked = 13*12+1:37*12
const ok = setdiff(1:576, blocked)

function synthetic(origin,n)
    m = Dates.value(origin-base)÷60_000
    r = SF.SensorRecords(n)
    for i in 1:n
        k = i+m
        r.bx[i], r.by[i], r.bz[i], r.b[i] = 1., 2., -1-k/1.e5, 4.
        r.v[i], r.n[i], r.t[i] = 420+k/1.e4, 6., 65000.
        r.field_good[i] = r.plasma_good[i] = r.plasma_sent[i] = true
    end
    return r
end

@testset "A day with early ACE time tags" begin
    function rows(t,name)
        return (time_tag=string(t), source=name, overall_quality=0, bx_gsm=1., by_gsm=2.,
                bz_gsm=-1., bt=4., proton_speed=420., proton_density=6., proton_temperature=65000.)
    end
    clocks = [start-Minute(1),start,stop-Minute(1),stop]
    for name in ("ACE"," ace ","DSCOVR")
        page = rows.(clocks,name)
        d = Dict{String,SF.SensorRecords}()
        keep = name=="DSCOVR" ? trues(4) : Bool[1,0,0,1]
        @test SF.read_noaa_records!(d,page,page,base,2880)==(2sum(keep),8-2sum(keep))
        rec = only(values(d))
        positions = [780,781,2220,2221]
        for flags in (rec.field_good,rec.plasma_good,rec.plasma_sent)
            @test flags[positions]==keep
        end
    end
    original = synthetic(base,2880)
    before = deepcopy(original)
    function asminutes(r)
        return Minutes(base,[Float32.(getfield(r,k)) for k in NAMES],
                       BitVector(r.field_good),BitVector(r.plasma_good),BitVector(r.plasma_sent),zeros(Float32,48))
    end
    m = asminutes(original)
    for name in ("ACE","DSCOVR")
        a, _ = checked_series(m,name,base,576)
        known = SF.KnownUntil(576,576,0,SF.NO_HOUR)
        b = SF.snapshot_wind(Dict(name=>original),base,base+Day(2); known)
        state = SF.snapshot_state(Dict(name=>synthetic(base,1440)),base,base+Day(1))
        c = SF.snapshot_wind(Dict(name=>synthetic(base+Day(1),1440)),base+Day(1),base+Day(2);
                             state,known=SF.KnownUntil(288,288,0,SF.NO_HOUR))
        for key in NAMES
            f = getfield(b,key)
            @test all(isfinite,f[ok])
            @test all(name=="ACE" ? isnan : isfinite, f[blocked])
            @test all(name=="ACE" ? isnan : isfinite, getfield(a,key)[blocked])
            @test all(isfinite,getfield(a,key)[ok])
            @test isequal(f[289:576],getfield(c,key))
        end
        for key in (:field_from,:plasma_from,:density_from)
            @test all(==(name=="ACE" ? 0 : 1),getfield(b,key)[blocked])
        end
    end
    @test all(k->isequal(getfield(original,k),getfield(before,k)),fieldnames(SF.SensorRecords))
    @test all(m.field_good .& m.plasma_sent .& m.plasma_good)
end

@testset "Read each ACE position only at and after its publication" begin
    mktempdir() do d
        ace = mkdir(joinpath(d,"ACE"))
        save(key,z) = write(joinpath(ace,key),z)
        r = synthetic(base,2880)
        for k in NAMES
            save("$k.f32",Float32.(getfield(r,k)))
        end
        save("field_status.u8",zeros(UInt8,2880))
        save("plasma_status.u8",zeros(UInt8,2880))
        save("latitude.f32",fill(1.f0,48))
        @test_throws "missing or misaligned" read_minutes(d,"ACE")
        @test read_minutes(d,"ACE";archive_orbit=true).latitude==fill(1.f0,48)
        source = collect(Int64,1:48)
        available = copy(source)
        save("latitude_source.i64",source)
        save("latitude_available.i64",available)
        @test_throws "dated orbit" read_minutes(d,"ACE";archive_orbit=true)
        m = read_minutes(d,"ACE")
        @test m.first==DateTime(2001,8,1)
        @test m.latitude==fill(1.f0,48)
        @test length(read_minutes(d,"ACE";through=Date(2001,8,1)).plasma_sent)==1440
        # A bounded read may use a full-day prefix from a longer or
        # shorter dated orbit. All three orbit columns must still agree.
        function orbit(n)
            save("latitude.f32",fill(1.f0,n))
            save("latitude_source.i64",collect(Int64,1:n))
            save("latitude_available.i64",collect(Int64,1:n))
        end
        firstday = Date(2001,8,1)
        for n in (24,72)
            orbit(n)
            @test read_minutes(d,"ACE";through=firstday).latitude==fill(1.f0,24)
            @test_throws "misaligned" read_minutes(d,"ACE")
        end
        orbit(24)
        @test_throws "misaligned" read_minutes(d,"ACE";through=firstday+Day(1))
        orbit(25)
        @test_throws "misaligned" read_minutes(d,"ACE";through=firstday)
        orbit(72)
        save("latitude_available.i64",available)
        @test_throws "misaligned" read_minutes(d,"ACE";through=firstday)
        orbit(48)
        available[30]=31
        save("latitude_available.i64",available)
        @test_throws "premature" read_minutes(d,"ACE")
        @test length(read_minutes(d,"ACE";through=Date(2001,8,1)).latitude)==24
        save("latitude_available.i64",source)
        save("latitude.f32",[NaN32;fill(1.f0,47)])
        @test_throws "inconsistent" read_minutes(d,"ACE")
        save("latitude.f32",fill(1.f0,48))
        save("latitude_source.i64",source[1:47])
        @test_throws "misaligned" read_minutes(d,"ACE")
        save("latitude_source.i64",source)
        save("v.f32",Float32[3])
        @test_throws "misaligned" read_minutes(d,"ACE")
        save("v.f32",Float32.(r.v))
        save("plasma_status.u8",fill(UInt8(10),2880))
        @test_throws "status" read_minutes(d,"ACE")
        mkdir(joinpath(ace,InputStore.MARKER))
        @test_throws "interrupted" read_minutes(d,"ACE")
        @test_throws "argument" realtime([d,"x","ACE","ACE"])
        @test_throws "UTC date" realtime([d,"x","--through=2001"])
        @test_throws "needs ACE" realtime([d,"x","--archive-orbit","DSCOVR"])
        @test_throws "argument" realtime([d,"x","--typo"])
        @test_throws "cutoff" received_wind([m],["ACE"],m.first,576,3)
        @test_throws "distinct" received_wind([m,m],["ACE","ACE"],m.first,576,2)
        @test_throws "chunk" received_wind([m],["ACE"],m.first,576,2;block=0)
        split = received_wind([m],["ACE"],m.first,864,2;block=1)
        whole = received_wind([m],["ACE"],m.first,864,2)
        @test isequal(split,whole)
        @test all(isfinite,whole.bz[1:576]) && all(isnan,whole.bz[577:end])
        @test all(iszero,whole.field_from[577:end])
        ref, _ = checked_series(m,"ACE",m.first,576)
        @test all(k->isequal(getfield(ref,k),getfield(split,k)[1:576]),NAMES)
        output = joinpath(d,"out")
        @test write_wind(output,["ACE"],split)===nothing
        @test read(joinpath(output,"sources.txt"),String)=="ACE"
        @test read(joinpath(output,"sources.u8"))==UInt8[split.field_from;split.plasma_from;split.density_from]
        @test isequal(reinterpret(Float64,read(joinpath(output,"8.f64"))),split.p)
        @test write_wind(output,["ACE"],whole)===nothing
        beyond = received_wind([m],["ACE"],m.first+Day(2),288,1)
        @test_throws "no usable" write_wind(output,["ACE"],beyond)
        write(joinpath(output,"history.bin"),"test")
        @test_throws "archive" write_wind(output,["ACE"],whole)
    end
end
end
