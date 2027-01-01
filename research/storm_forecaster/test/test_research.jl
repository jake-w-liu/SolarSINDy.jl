using Test, Dates
research = isempty(ARGS) ? dirname(@__DIR__) : abspath(only(ARGS))
include(joinpath(research, "build_table.jl"))
include(joinpath(research, "storm_trial.jl"))
@testset "Bounded pressure response and missing Dst hours" begin
    # At the severe threshold the normal density is 1/sqrt(2π).
    q = repeat(10 .* collect(StormTrial.GRID) .- 100, 1, 8)
    base = fill(-100., 8)
    wind = fill(-100., 7)
    start = StormTrial.Start(-50., 2., 1., (10, 10, 10, 0))
    @test StormTrial.points(start,base,0.,wind,zeros(7)) == base
    run(s, xs) = StormTrial.adaptive(s, base, q, wind, xs)
    points, first = run(start, (1, 3, 2, NaN, NaN))
    @test points[1:4] == base[1:4]
    # Float64 roundoff in reconstructing the lower scale from the quantiles.
    @test points[7] ≈ -100 - 10*7/25/sqrt(2π) atol=1e-12
    @test points[8] == points[7]
    @test first == q[:, 1]
    @test run(start, (NaN, 3, 2, 0, 0))[1] == base
    late = StormTrial.Start(-50., 0., 0., (10, 10, 10, 239))
    points, first = run(late, (NaN, NaN, NaN, 6., 1.))
    @test points[[1, 7, 8]] == [-101., -100.5, -101.]
    @test first[4] == -101.
    @test first[6] ≈ -101 + sqrt(103)*StormTrial.GRID[6] atol=1e-12
    @test_throws DimensionMismatch run(start, (1, 2, 3))
    q[2, 1] = q[1, 1]
    @test_throws ArgumentError run(start, (1, 2, 3, 4, 5))
end
@testset "No future samples in the research tables" begin
    @testset "Calendar maturity" begin
        @test FIRST_TEST_HOUR == 219144
        @test last_target_hour(60*219137) == 219143
        @test last_target_hour(60*219137 + 5) == 219144
        withenv("STORM_ALLOW_POST2019" => nothing, "HOLD_SCORES" => nothing) do
            @test within_scope(60*219137)
            @test !within_scope(60*219137+5)
            @test_throws ErrorException require_assessment(219144)
            @test isnothing(require_assessment(219143))
        end
        withenv("HOLD_SCORES"=>"1") do
            @test_throws ErrorException require_assessment(1)
        end
    end
    @testset "Each wind and pressure label follows the actual latest field bin" begin
        n=7200
        h=StormHistory(DateTime(1995),fill(0.,n),fill(0.,n),fill(-5.,n),fill(5.,n),fill(400.,n),fill(2.,n),fill(20000.,n),fill(1.,n),fill(-15.,n),0,fill(-14.,600))
        ws=SF.Workspace(); q=SF.DEFAULT_EQUATION
        issue=6000; known=SF.known_at(issue)
        X=zeros(Float32,1,1); size_e=zeros(1); W=zeros(Float32,7,1); P=similar(W); driver=collect(1.:n); root=driver .* 2
        # 400 km/s x 5 nT = 2 mV/m; n=2/cm³ -> 0.64 nPa with the archive conversion.
        @test SF.dynamic_pressure(2.,400.) ≈ 0.64 atol=1e-14
        for missing in (0,1,3,7,577)
            h.bz[1200-missing:1199].=NaN
            run=SF.WindRun(q,h)
            newest=wind_row!(X,size_e,W,P,1,ws,h,q,run,issue,known,driver,root)
            if missing<=576
                @test newest == 1199 - missing
                @test W[:,1] == Float32[newest+6.5+12j for j in 0:6]
                @test P[:,1] == 2 .* W[:,1]
                @test size_e[1] == 2.
            else
                @test newest == 0
                @test all(isnan,W) && all(isnan,P)
            end
        end
        @test later_root_pressure(h,h)[1]==1.
        @test later_driver(h,h)[1]==2.
        h.bz[1]=5.
        @test later_driver(h,h)[1]==0.
    end
    @testset "Station value and uncertainty share one availability clock" begin
        mktempdir() do dir
            write(joinpath(dir,"start_rows.i64"),reshape(Int64[740,2],2,1))
            for (name,n) in (("start_values",14),("start_rows",26),("start_late",14))
                write(joinpath(dir,"$name.f32"),ones(Float32,n))
            end
            @test only(read_estimates(dir).rows[26,:]) == 1
            for (name,n) in (("start_values",14),("start_rows",26),("start_late",14))
                path = joinpath(dir,"$name.f32")
                x = ones(Float32,n)
                for pair in ((NaN,1.),(-10.,NaN),(-10.,-1.),(-10.,Inf),(Inf,1.))
                    x[end-1:end] .= pair
                    write(path,x)
                    @test_throws "invalid station estimate" read_estimates(dir)
                end
                write(path,ones(Float32,n))
            end
            write(joinpath(dir,"start_rows.f32"),fill(NaN32,26))
            @test all(isnan,read_estimates(dir).rows)
        end
    end
    @testset "Timestamp sidecar and deterministic rows" begin
        mktempdir() do dir
            write(joinpath(dir,"start_values.f32"),ones(Float32,14,1)); write(joinpath(dir,"start_rows.f32"),ones(Float32,26,1))
            withenv("STORM_ANY_START_ROWS"=>"1") do
                @test_throws ErrorException read_estimates(dir)
                write(joinpath(dir,"start_rows.i64"), UInt8[])
                @test_throws ErrorException read_estimates(dir)
                write(joinpath(dir,"start_rows.i64"), ones(Int64,2,2))
                @test_throws ErrorException read_estimates(dir)
            end
            write(joinpath(dir,"start_rows.i64"), ones(Int64,2,1)); @test_throws SystemError read_estimates(dir)
            write(joinpath(dir,"start_late.f32"), Float32[]); @test_throws ErrorException table_rows(read_estimates(dir))
            write(joinpath(dir,"start_late.f32"), ones(Float32,14,1)); @test_throws ErrorException read_estimates(dir)
        end
        rows=table_rows()
        @test length(rows)==1_103_186
        @test all(r -> r.known.field <= (r.issue-5)÷5 && r.known.index <= (r.issue-5)÷5 && r.known.hour <= fld(r.issue,60)-1,rows)
        pairs = row_moments(rows)
        before=late_columns(pairs); e=Estimates(ones(Float32,14,TableRows.LAST_HOUR+1),ones(Float32,26,size(pairs,2)),0,pairs,ones(Float32,14,before[end]),before)
        @test length(table_rows(e))==length(rows)
        e.moments[1,end]-=5
        @test_throws ErrorException table_rows(e)
    end
    @testset "Hours that end during an interruption" begin
        # a row at 12:20 with values three hours late: the last page came at 9:20, and hours 9 and 10 ended after it and before the last finished hour 11
        @test hours_without_page(740,3) == 9:10 && isempty(hours_without_page(740,1)) && isempty(hours_without_page(740,0)) && hours_without_page(720,3) == 9:10 && length(hours_without_page(6000,24)) == 23
        @test late_columns([740 740 720; 3 0 24]) == [0,2,2,25]
    end
    @testset "Before the first station estimate arrives" begin
        # The first station estimate, of 12:00–13:00, is not made
        # until 13:00. Before then use the independent archive index.
        n = 12*36
        wind = (0.,0.,-4.,5.,400.,5.,1e5,2.)
        h = StormHistory(DateTime(1995),(fill(x,n) for x in wind)...,fill(-15.,n),0,fill(-17.,36))
        s = ShownDst(copy(h.dst),copy(h.dst))
        starts = fill(NaN32,14,36)
        e = Estimates(starts,fill(NaN32,26,1),12,reshape(Int64[755,0],2,1),zeros(Float32,14,0),[0,0])
        own = TableRow(755,TableRows.none,1,SF.known_at(755),755,0,1)
        late = TableRow(835,TableRows.dst_and_index_late,1,SF.known_at(755),755,0,1)
        after = TableRow(780,TableRows.none,1,SF.known_at(780),780,0,0)
        mktempdir() do dir
            for (k,x) in pairs(wind)
                write(joinpath(dir,"$k.f64"),fill(x,n))
            end
            @test received_history(h,nothing,s,dir).late.index == h.index
            for x in (-40f0,-130f0)
                starts[1:13,13] .= x
                starts[14,13] = 2
                rec = received_history(h,e,s,dir)
                v = ReceivedView(rec,e)
                for r in (own,after,late,after,own)
                    y = seen_by!(v,r)
                    k = SF.newest_known(y,r.known,r.issue)
                    @test SF.storm_level(y,k).level == (r===after ? x : -17.)
                    @test y.index[150] == (r===after ? x : -15.)
                    @test rec.late.index[150] == x
                    @test h.index[150] == -15.
                end
            end
        end
    end
    @testset "Lagged quick-look days and reversibility" begin
        n=288*60
        h=StormHistory(DateTime(1995),fill(0.,n),fill(0.,n),fill(-5.,n),fill(5.,n),fill(400.,n),fill(2.,n),fill(20000.,n),fill(1.,n),fill(-15.,n),0,fill(-14.,1440))
        # one row with values that come up to 24 hours late; the estimate of hour i of the interruption is -100 - i, its index -200 - i
        e=Estimates(fill(NaN32,14,1440),fill(NaN32,26,1),0,zeros(Int64,2,1),Float32[k <= 12 ? -200-i : k == 13 ? -100-i : 1 for k in 1:14, i in 1:24],[0,24])
        e.rows[25,1]=-13; e.rows[26,1]=1
        early=StormHistory(h,fill(-51.,1440)); late=StormHistory(h,fill(-17.,1440)); v=ReceivedView((;early,late),e)
        for (days,delay,expected) in [(8,3,-51.),(8,0,-17.),(31,3,-17.),(31,0,-17.),(32,0,-51.)]
            issue=1440days+120; k=SF.known_at(issue); t=fld(issue,60)-1
            seen=seen_by!(v,TableRow(issue,TableRows.dst_late,1,k,issue,delay,1))
            @test SF.hourly_dst(seen,t-10)==expected
            # issue at 2 h, so the last page came at (2 - delay) h, and the hours up to 0 h ended after it
            @test delay == 0 ? isnan(SF.hourly_dst(seen,t-1)) && isnan(seen.index[12t]) : SF.hourly_dst(seen,t-1) == -100-(delay-1) && seen.index[12t] == -200-(delay-1)
            @test delay == 0 || [SF.hourly_dst(seen,k) for k in t-delay+1:t-1] == [-100-i for i in 1:delay-1] && isnan(SF.hourly_dst(seen,t-delay))
            @test SF.hourly_dst(seen,t)==-13.
            @test SF.hourly_dst(v.kept.late,t)==-17.
            @test v.kept.late.index[12t]==-15.
        end
        issue=1440*12+120; k=SF.known_at(issue); t=fld(issue,60)-1
        e.hourly[13,t]=-250
        # the estimate of -250 nT was made with values that a row with a delay of a day does not know
        seen=seen_by!(v,TableRow(issue,TableRows.dst_late,1,k,issue,24,1))
        @test SF.hourly_dst(seen,t-1)==-123. && seen.index[12t]==-223.
        seen=seen_by!(v,TableRow(issue,TableRows.dst_late,1,k,issue,0,1))
        @test SF.hourly_dst(seen,t-1)==-250
        mktempdir() do dir
            for p in 1:8
                write(joinpath(dir,"$p.f64"),h.b)
            end
            rec=received_history(h,e,ShownDst(early.dst,late.dst),dir)
            @test isnan(rec.late.index[1])
            @test rec.late.dst[1]==-17.
            @test h.index[1]==-15.
        end
        issue=1440*50; k=SF.known_at(issue)
        seen=seen_by!(v,TableRow(issue,TableRows.none,1,k,issue,0,0))
        @test seen.index[12*(31*24+1)]==-15.
    end
end

module StartBuilder
const ARGS = ["hours", normpath(joinpath(Main.research,"..","..","src","dst_now"))]
include(joinpath(Main.research,"start_values.jl"))
end
@testset "Station builder resolves the matching parameter file" begin
    source = StartBuilder.ARGS[2]
    deployed = joinpath(research,"..","..","deploy","dst_now","dstnow_parameters.txt")
    expected = StartBuilder.load_parameters(deployed)
    actual = StartBuilder.station_parameters(source)
    @test actual.stations == expected.stations
    @test actual.array == expected.array
    mktempdir() do folder
        # A different module must supply its own parameters.
        @test_throws SystemError StartBuilder.station_parameters(folder)
        file = joinpath(folder,"dstnow_parameters.txt")
        cp(deployed,file)
        @test StartBuilder.station_parameters(folder).scalar == expected.scalar
        write(file,"unknown entry")
        @test_throws "unknown entry" StartBuilder.station_parameters(folder)
    end
end

module Fitted
include(joinpath(Main.research, "fit_equation.jl"))
end
@testset "Equation targets exclude the declared held-out outcomes" begin
    mktempdir() do folder
        write(joinpath(folder,"split.json"),"""{"train":[0,80],"train":[0,100],"test":[276,400]}""")
        @test_throws Fitted.JSON.DuplicateKeyError Fitted.run(folder,0,100)
    end
    left=zeros(UInt8,1800); left[1232+1:1376+1].=1
    protected=zeros(UInt8,1800); protected[1233+1:1383+1].=1
    train=Fitted.fit_hours(1000,1599,left,protected)
    @test train==[1000:1225;1383:1599]
    @test all(t -> all(k -> protected[t+k+1]==0, 1:7), train)
    @test_throws ErrorException Fitted.fit_hours(1000,1599,left,protected[1:1599])
    @test_throws ErrorException Fitted.fit_hours(1232,1376,left,protected)
    left[34]=5
    @test_throws ErrorException Fitted.fit_hours(1000,1599,left,protected)
end
