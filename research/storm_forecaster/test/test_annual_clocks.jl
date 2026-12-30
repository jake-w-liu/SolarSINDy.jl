using Test
isdefined(@__MODULE__,:StormResearch) || include(joinpath(@__DIR__,"..","storm.jl"))

@testset "Pair only explicitly dated UTC hours" begin
    R = StormResearch
    t = R.utc_hour("2014-01-01T00:00:00Z")
    for suffix in ("","Z",":00",":00:00",":00:00.000Z")
        @test R.utc_hour("2014-01-01T00"*suffix)==t
    end
    for stamp in ("2014","2014-","2014Z","2014-01","2014-01-01","2014-01-01T",
                  "2014-01-01T00:","2014-01-01T00:00:","2014-01-01T00:00:00.")
        @test_throws "complete UTC date and hour" R.utc_hour(stamp)
    end
    @test_throws "whole UTC hours" R.utc_hour("2014-01-01T00:05:00Z")

    mktempdir() do root
        name = "learn_year_2014.csv"
        function annual(run,stamp)
            folder = mkpath(joinpath(root,run,"operational","superlearner_rolling"))
            open(joinpath(folder,name),"w") do io
                println(io,join((:issue_time_utc,:model_step_hours,R.OLD_COLUMNS...),','))
                for h in R.LEADS
                    println(io,join((stamp,h,fill(-12,10)...),','))
                end
            end
        end
        annual("A","2014")
        annual("C","2014-01-01T00:00:00Z")
        @test_throws "complete UTC date and hour" R.older_forecasts(root,2014:2014,[t])
        annual("A","2014-01-01T00:00:00.0")
        @test R.older_forecasts(root,2014:2014,[t])[1,:,1,1]==[-12.,-12.]

        # A failed read must release the checksum file for immediate repair.
        dir = joinpath(root,"A")
        path = joinpath(dir,"SHA256SUMS")
        key = "superlearner_rolling/"*name
        hash = R.digest(joinpath(dir,"operational","superlearner_rolling",name))
        row = hash*"  "*key*"\n"
        for (i,broken) in pairs(("bad\n",row*row))
            write(path,broken)
            @test_throws ErrorException R.annual_checksums(dir)
            mv(path,path*".invalid$i")
            write(path,row)
            @test R.annual_checksums(dir)==Dict(key=>hash)
        end
    end
end
