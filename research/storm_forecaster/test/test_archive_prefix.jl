module ArchivePrefixTests
using Test, Dates
const fixture = mktempdir()
withenv("STORM_ARCHIVE_STORE"=>joinpath(fixture,"archive"),
        "STORM_REALTIME_STORE"=>joinpath(fixture,"realtime")) do
    include(joinpath(@__DIR__,"..","build_table_core.jl"))
    include(joinpath(@__DIR__,"..","table_rows.jl"))
    include(joinpath(@__DIR__,"..","received_view.jl"))
end
function series(path,x,n)
    open(path,"w") do io
        write(io,x)
        truncate(io,n*8)
    end
end
@testset "Measured archive uses exact and documented wind prefixes" begin
    h=StormHistory(DateTime(1995),(fill(1.,24) for _=1:9)...,0,[-3.,-4.])
    withenv("STORM_ARCHIVE_AXIS"=>"measured") do
        mktempdir() do dir
            wind(k)=joinpath(dir,"$k.f64")
            ground(x)=joinpath(dir,"shown_$x.f64")
            full=24*Dates.value(Date(2027)-Date(1995))
            for hours in (2,full)
                for k=1:8
                    series(wind(k),fill(k==5 ? 400. : k==7 ? 1e5 : Float64(k),24),12hours)
                end
                for name in ("early","late")
                    series(ground(name),[-19.,-20.],hours)
                end
                dst=shown_dst(h,dir)
                @test dst.early==dst.late==[-19.,-20.]
                view=received_history(h,nothing,dst,dir)
                @test length(view.late.index)==length(view.late.bx)==24
                @test view.early.v==fill(400.,24)
                series(wind(3),ones(24),12hours+1)
                @test_throws "unsupported" received_history(h,nothing,dst,dir)
                series(ground("early"),ones(2),hours+1)
                @test_throws "unsupported" shown_dst(h,dir)
            end
            for k=1:8
                series(wind(k),ones(24),25)
            end
            for name in ("early","late")
                series(ground(name),ones(2),3)
            end
            @test_throws "unsupported" shown_dst(h,dir)
            @test_throws "unsupported" received_history(h,nothing,ShownDst(h.dst,h.dst),dir)
        end
    end
end

@testset "Displayed Dst requires two complete columns" begin
    h=StormHistory(DateTime(1995),(fill(1.,24) for _=1:9)...,-1,[-7.,-13.,-201.])
    withenv("STORM_ARCHIVE_AXIS"=>"virtual_l1","STORM_STATION_MODE"=>"dstnow","STORM_ALLOW_POST2019"=>nothing) do
        dir=mktempdir()
        readpair(early,late)=begin
            write(joinpath(dir,"shown_early.f64"),early)
            write(joinpath(dir,"shown_late.f64"),late)
            shown_dst(h,dir)
        end
        a=[-10.,-21.]
        b=[NaN,-22.]
        z=readpair(a,b)
        @test z.early==[-7.,-10.,-21.]
        @test z.late==[-7.,-13.,-22.]
        @test readpair([a;-31.],[b;-32.]).late==z.late
        for (x,y) in ((a[1:1],b),(a,b[1:1]),(a[1:1],b[1:1]),(Float64[],Float64[]),([a;NaN],b))
            @test_throws "incomplete or inconsistent" readpair(x,y)
        end
        @test_throws "infinite" readpair([-10.,Inf],b)
        @test_throws "infinite" readpair(a,[-Inf,-22.])

        # A development-only display may accompany a padded historical archive.
        n=FIRST_TEST_HOUR
        padded=(;index=1:12(n+1),first_hour=0,dst=fill(-201.,n+1))
        @test displayed_versions(padded,fill(-21.,n),fill(NaN,n)).early[end-1:end]==[-21.,-201.]
        @test_throws "incomplete" displayed_versions(padded,1:n-1,1:n-1)

        # The paired axis still permits only the exact prefix or the documented full file.
        @assert STORE==joinpath(fixture,"archive")
        mkpath(STORE)
        write(joinpath(STORE,ARCHIVE_REFERENCE),"paired fixture")
        @test readpair(a,b).early==z.early
        @test_throws "unsupported" readpair([a;-31.],[b;-32.])
    end
end
end
