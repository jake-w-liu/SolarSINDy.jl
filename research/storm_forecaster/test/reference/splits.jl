@testset "UTC year boundary and seven-hour target limit" begin
    # Keep the historical two-argument staging contract as a text check.
    archived = joinpath(@__DIR__,"..","..","collect_present.py")
    @test occursin("RUNS, OUT = sys.argv[1:3]",read(archived,String))
    # Reproduce the two timestamps in each of the six annual exports.
    t = [R.utc_hour("$(year)-12-31T$(h):00:00Z") for year in 2014:2019 for h in 16:17]
    eligible = filter(j->R.within_scope(60*(j+1)),t)
    @test 2length(eligible)==22
    @test maximum(eligible)+7==219143
    @test R.utc_hour("2019-12-31T17:00:00Z")==219137
    # Native annual files use all six published leads for both A and C.
    root = mkdir(joinpath(HOME,"annual"))
    for run in ("A","C"), y in 2014:2019
        path = mkpath(joinpath(root,run,"operational","superlearner_rolling"))
        open(joinpath(path,"learn_year_$y.csv"),"w") do io
            println(io,"issue_time_utc,model_step_hours,",join(R.OLD_COLUMNS,','))
            for h in 16:17, k in R.LEADS
                println(io,"$(y)-12-31T$(h):00:00Z,$k",repeat(",1.0",length(R.OLD_COLUMNS)))
            end
        end
    end
    annual = R.older_forecasts(root,2014:2019,eligible)
    @test count(isfinite,annual[1,:,1,:])==22
    @test all(isone,annual[:,:,collect(R.LEADS),:])
    @test_throws "sealed" R.require_assessment(maximum(t)+7)
end

@testset "Calendar masks and wind year" begin
    issue = 60 .* ([720,8752,8753,8760,166368,166560,219136,219136,219137] .+ 1)
    issue[end-1] += 5
    write_rows(issue)
    dir = write_split("origin",[720,166368],[166560,219143])
    s = R.split_rows(dir)
    @test findall(s.train).-1 == [0,1,3,4]
    @test findall(s.test).-1 == [5,6]
    @test s.fold[4]==1996%5
    @test R.last_target_hour(issue[end-2])==219143
    @test R.last_target_hour(issue[end-1])==219144
    @test !any(s.train .& s.test)
    bins = (issue .- 5) .÷ 5
    bins[4:5] = [8760*12-1,0]
    write(joinpath(TABLE,"wind_bin.i64"),bins)
    @test !any(R.wind_mask(s)[4:5])
    for stage in ("wind","targets")
        write(joinpath(TABLE,stage*"_last_hour.txt"),"219143")
    end
    @test R.preflight(dir,(720,166368)).issue==issue
    @test_throws "bounds" R.preflight(dir,(720,166367))
end

@testset "Embargo boundary" begin
    @test R.specification(write_split("gap",[720,900],[1076,1800]))["train"]==[720,900]
    @test_throws "embargo" R.specification(write_split("nogap",[720,900],[1075,1800]))
end

@testset "Held storm and protected outcome hours" begin
    t = write_rows(60 .* collect(1001:1600))
    dir = write_split("held",[1000,1599],[1000,1599];leave_out=-200)
    write(joinpath(dir,"left_out.u8"),zeros(UInt8,maximum(t)+200))
    @test_throws "empty" R.masks_for(dir)
    y = zeros(Float32,7,length(t))
    write(joinpath(TABLE,"targets.f32"),y)
    @test_throws "empty" R.split_rows(dir)
    y[4,301] = -210
    write(joinpath(TABLE,"targets.f32"),y)
    R.split_rows(dir)
    s = R.masks_for(dir)
    @test t[s.test] == 1304-72:1304+72
    @test !any(s.train .& s.test)
    @test !s.train[301]
    @test findall(s.protected).-1 == 1233:1383
    outcomes(mask) = Set(h+k for h in t[mask] for k in 1:7)
    @test isdisjoint(outcomes(s.train),outcomes(s.test))
    @test all(s.train[in((1225,1383)).(t)])
    bins = (t .+ 1) .* 12 .- 1
    bins[t.==1383] .= 1370*12
    write(joinpath(TABLE,"wind_bin.i64"),bins)
    @test !any(R.wind_mask(s)[t.==1383])
    protected = UInt8.(s.protected)
    protected[1304+1] = 0
    write(joinpath(dir,"left_out_targets.u8"),protected)
    @test_throws "holdout targets" R.masks_for(dir)
end

@testset "Interpolation extends the protected window" begin
    write_rows([60*101,60*102+5,60*111])
    dir = write_split("between",[100,110],[100,110];leave_out=-200)
    left = falses(130)
    left[101:102] .= true
    s = R.selection(R.metadata(dir),left)
    @test s.test==[true,true,false]
    @test findall(s.protected).-1 == 101:109
    overlaps = [any(s.protected[a+1:b+1]) for (a,b) in zip((99,100,109,110),(100,101,115,116))]
    @test overlaps==[false,true,true,false]
end

@testset "Blocked assessments fail before any data read" begin
    dir = write_split("sealed",[720,218952],[219144,227927])
    @test_throws "sealed" R.specification(dir)
    @test_throws "sealed" R.replay("absent",2014,2020,0,:default)
    @test_throws "sealed" R.fallback_check(dir)
    withenv("HOLD_SCORES"=>"1") do
        @test_throws "HOLD_SCORES" R.replay("absent",2014,2019,0,:default)
        @test_throws "HOLD_SCORES" R.fallback_check(joinpath(RUNS,"origin"))
        @test_throws "HOLD_SCORES" R.exclusion_errors(joinpath(RUNS,"held"),:trial)
    end
end
