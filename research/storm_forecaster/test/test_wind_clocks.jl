@testset "Wind labels follow a recent field measurement" begin
    mktempdir() do d
        write(joinpath(d,"split.json"),"""{"train":[0,100],"test":[276,400]}""")
        t = 6000
        for (name,data) in (("issues.i64",Int64[t]),("arrived.i64",Int64[t]),
                            ("views.i8",Int8[0]),("kinds.i8",Int8[0]),
                            ("known_hours.i64",Int64[99]),("targets_last_hour.txt","219143"),
                            ("wind_last_hour.txt","219143"))
            write(joinpath(d,name),data)
        end
        withenv("STORM_TABLE"=>d) do
            bins = joinpath(d,"wind_bin.i64")
            m = R.metadata(d)
            masks = (;m...,left=falses(300),protected=falses(300))
            # No field, last bin admitted by the five-minute receipt
            # cutoff, or last bin inside the 48-hour expiry limit.
            for value in (0,1199,624)
                write(bins,Int64[value])
                @test R.preflight(d,(0,100)).issue == [t]
                @test only(R.wind_mask(masks)) == (value!=0)
            end
            for value in (-1,623,1200,1201,1296,typemax(Int64))
                write(bins,Int64[value])
                @test_throws "field bin" R.preflight(d,(0,100))
                @test_throws "field bin" R.wind_mask(masks)
            end
            write(bins,Int64[1199])
            write(joinpath(d,"kinds.i8"),Int8[3])
            @test_throws "field bin" R.preflight(d,(0,100))
            @test_throws "field bin" R.wind_mask((;masks...,kind=Int8[3]))
            # A complete 84-bin continuation ending on the last
            # representable bin fits. A single bin beyond it cannot.
            write(bins,Int64[1199])
            @test only(R.wind_mask((;m...,left=falses(107),protected=falses(107))))
            @test !only(R.wind_mask((;m...,left=falses(106),protected=falses(106))))
            write(bins,Int64[12*106-84])
            @test only(R.wind_mask((;m...,left=falses(106),protected=falses(106))))
            write(bins,Int64[12*106-83])
            @test !only(R.wind_mask((;m...,left=falses(106),protected=falses(106))))
        end
    end
end
