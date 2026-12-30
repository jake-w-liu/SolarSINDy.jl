using Test, Dates, JSON, TOML
include("check_odds.jl")
const P = OddsParity
const R = P.R
const C = P.C
include("reference_tests/fixtures.jl")

@testset "Service and research odds on four local window populations" begin
    mktempdir() do dir
        raw = invent(joinpath(dir,"raw"))
        candidate = joinpath(dir,"candidate.toml")
        z = TOML.parsefile(R.frozen("2.1"))
        z["note"] = "deliberately different fixture"
        z["other_activity"]["log_median"] += .17
        open(io->TOML.print(io,z),candidate,"w")
        inputs = R.inventory(raw,STOP)
        outcome = P.main(["2010-06-01","--number","3","--raw",raw,"--seed","13","--parameters",candidate])
        @test outcome.windows==12
        @test outcome.cmes>=6
        @test length(outcome.results)==4
        @test all(r->r.max_abs<1e-10,outcome.results)
        @test last(outcome.results).sha==R.filehash(candidate)
        @test R.inventory(raw,STOP)==inputs
        @test sort(readdir(dir))==["candidate.toml","raw"]
        m,cat = R.measurements(raw,STOP),R.read_catalogue(raw,STOP)
        data = R.build(m,cat,R.hours(STOP))
        rows = P.sample_cases(m,cat,data,3,13)
        @test getfield.(rows,:t)==getfield.(P.sample_cases(m,cat,data,3,13),:t)
        @test all(w->C.hours(C.datetime(w.t))==w.t,rows)
        @test_throws "eligible windows" P.sample_cases(m,cat,data,4,13)
        @test_throws ErrorException P.sample_cases(m,cat,data,0,13)
        @test_throws ErrorException P.main(["2010-06-03","--raw",raw])
        @test_throws ErrorException P.main(["2010-06-01","--raw",raw,"--raw",raw])
        model = P.checked_file(candidate)
        @test model.version=="2.1"
        w = forecast_window(m,cat)
        @test maximum(P.compare_case(model,m,cat,w)) < 1e-10
        @test all(x->x.missing_year==0,outcome.results)
        gap = deepcopy(m)
        fill!(gap.hourly.field.v,NaN)
        absent = forecast_window(gap,cat)
        @test isnan(absent.state.yearly_field)
        for v in ("1","2","2.1")
            testfile = P.checked_file(R.frozen(v))
            result = P.verify_cases(testfile,gap,cat,[absent])
            @test result.missing_year==1 && result.fallback_max<1e-10
            @test v=="1" ? result.neutral_max<1e-10 : result.neutral_max>1e-4
        end
        # Disturb the TOML input on the research side only. The service
        # still has the real fallback, so the comparison must now fail.
        bad_metadata = deepcopy(model.content)
        bad_metadata["fallback"]["yearly_field"] = 5.5
        wrong = merge(model,(content=bad_metadata,))
        @test_throws "odds disagree" P.verify_cases(wrong,gap,cat,[absent])
        @test isnan(absent.state.yearly_field)
        # The checker must notice an independently displaced research weight.
        different = copy(model.p)
        different[1] += log(2.)
        @test_throws "odds disagree" P.verify_cases(merge(model,(p=different,)),m,cat,[w])
        z["cme_arrival"]["softness"] = 8.
        open(io->TOML.print(io,z),candidate,"w")
        @test_throws "different cme_arrival" P.checked_file(candidate)

        # The table has 20 slots. Reconstructing it for live use must include
        # all admissible forecasts, including members with a future revision.
        event = cat.byname[NAME]
        order = [C.CME("event $i",event.start,event.cones,event.runs) for i in 1:23]
        crowded = (;order,times=fill(C.hours(event.start),length(order)))
        @test length(forecast_window(m,crowded;archived=true).clouds)==20
        complete = forecast_window(m,crowded)
        @test length(complete.clouds)==23
        @test maximum(P.compare_case(model,m,crowded,complete)) < 1e-10
        @test_throws "different numbers of CMEs" P.compare_case(model,m,crowded,forecast_window(m,crowded;archived=true))
    end
end
