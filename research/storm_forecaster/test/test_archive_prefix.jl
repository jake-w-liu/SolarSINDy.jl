module ArchivePrefixTests
using Test, Dates
include(joinpath(@__DIR__,"..","build_table_core.jl"))
include(joinpath(@__DIR__,"..","table_rows.jl"))
include(joinpath(@__DIR__,"..","received_view.jl"))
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
end
