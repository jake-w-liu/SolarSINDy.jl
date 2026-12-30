@testset "Receipt cutoff for a delayed Dst page" begin
    S = R.SF
    T = R.TableRows
    raw = R.table_rows()
    dst = filter(r -> r.view==1 && r.kind==T.dst_late,raw)
    @test Set(r.late for r in dst)==Set((1,3,8,24,72,240))
    @test count(r -> 60*(r.known.hour+1)>r.moment-60r.late,dst)==0
    @test all(r -> r.known.hour==fld(r.moment,60)-1-r.late,dst)
    @test Set(fld(r.issue,60)-1-r.known.hour for r in raw if r.view==0 && r.kind==T.dst_late)==Set(1:6)

    # An issue at 12:20 with the last page at 09:20. Without station
    # estimates, 08:00–09:00 is the last full hour available. A station
    # estimate at 12:20 can cover 11:00–12:00, and a fully settled page
    # under the 125-minute rule ends no later than 08:00.
    mktempdir() do d
        write(joinpath(d,"split.json"),"""{"train":[0,100],"test":[276,400]}""")
        for (name,val) in (("issues.i64",Int64[740]),("arrived.i64",Int64[560]),
                           ("views.i8",Int8[1]),("kinds.i8",Int8[5]))
            write(joinpath(d,name),val)
        end
        withenv("STORM_TABLE"=>d) do
            for hour in (8,11,7)
                write(joinpath(d,"known_hours.i64"),Int64[hour])
                @test only(R.metadata(d).arrived)==560
            end
            write(joinpath(d,"known_hours.i64"),Int64[9])
            @test_throws "incompatible Dst receipt" R.metadata(d)
            write(joinpath(d,"arrived.i64"),Int64[620])
            @test_throws "incompatible Dst receipt" R.metadata(d)
        end
    end

    # Station coverage begins during the interruption. Hour 9 was
    # unavailable. Hour 10 has a backfill made without the missing page.
    n = 288
    h = S.StormHistory(DateTime(1995),fill(0.,n),fill(0.,n),fill(-5.,n),fill(5.,n),
        fill(400.,n),fill(2.,n),fill(20000.,n),fill(1.,n),fill(-15.,n),0,fill(-17.,24))
    e = R.Estimates(fill(NaN32,14,24),fill(NaN32,26,1),10,reshape(Int64[740,3],2,1),
                    fill(-101f0,14,2),[0,2])
    e.rows[25,1] = -13
    e.rows[26,1] = 1
    e.late[13,2] = -102
    v = R.ReceivedView((;early=S.StormHistory(h,fill(-51.,24)),late=h),e)
    r = R.TableRow(740,T.dst_late,1,S.known_at(740),740,3,1)
    for _ in 1:2
        seen = R.seen_by!(v,r)
        @test S.hourly_dst(seen,8)==-51.
        @test isnan(S.hourly_dst(seen,9))
        @test seen.index[120]==-15.
        @test S.hourly_dst(seen,10)==-102.
        @test S.hourly_dst(seen,11)==-13.
        @test S.hourly_dst(v.kept.late,9)==-17.
        seen = R.seen_by!(v,R.TableRow(800,T.none,1,S.known_at(800),800,0,0))
        @test S.hourly_dst(seen,9)==-51.
    end
end
