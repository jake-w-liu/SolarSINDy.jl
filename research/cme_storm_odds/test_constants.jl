using Test, Dates, JSON, TOML, NPZ, LinearAlgebra, Statistics, Random
include("constants.jl")
const K = OddsConstants
const R = K.R
const C = R.C
include("reference_tests/constant_examples.jl")
include("reference_tests/fixture_tables.jl")

function check_reach(rows,coef)
    # Verify the score equations in standardized coordinates directly,
    # using only the coefficients returned in the original coordinates.
    m = stack(rows;dims=1)
    X,y = m[:,1:end-1],m[:,end]
    μ = mean(X;dims=1)
    σ = std(X;dims=1,corrected=false) .+ 1e-9
    b = coef[2:end]
    intercept = coef[1]+dot(vec(μ),b)
    p = 1 ./ (1 .+ exp.(-coef[1] .- X*b))
    @test abs(sum(p-y)+1e-6*intercept)<1e-5
    @test norm(((X.-μ)./σ)'*(p-y)+vec(σ).*b,Inf)<1e-5
end
function percentiles(values)
    data = sort(values)
    map((.05,.16,.5,.84,.95)) do p
        t = 1+p*(length(data)-1)
        lo,hi = floor(Int,t),ceil(Int,t)
        data[lo]+(t-lo)*(data[hi]-data[lo])
    end |> collect
end

function constant_input_tests()
    @testset "Versioned shock links" begin
        cme = Dict{String,Any}("activityID"=>"a","versionId"=>1,"linkedEvents"=>[Dict("activityID"=>"b")])
        ips = Dict{String,Any}("activityID"=>"b","versionId"=>1,"location"=>"Earth","eventTime"=>"2012-01-02T15:00:00Z")
        @test K.linked_shocks([cme],[ips])["a"]==[R.hours("2012-01-02")+15]
        moved = merge(ips,Dict("versionId"=>2,"location"=>"Mars"))
        unlinked = merge(cme,Dict("versionId"=>2,"linkedEvents"=>nothing))
        @test isempty(K.linked_shocks([cme],[moved,ips])["a"])
        @test isempty(K.linked_shocks([unlinked,cme],[ips])["a"])
        t = DateTime(2013)
        early = K.ListedCone(t+Hour(1),t,400,20,false,false,1,1)
        revised = K.ListedCone(t+Hour(2),t,800,20,false,false,1,3)
        out_of_order = K.ListedCone(t+Hour(3),t,900,20,true,false,1,2)
        late = K.ListedCone(t+Hour(5),t,950,20,true,false,2,1)
        run = C.Simulation(t+Hour(4),nothing,false)
        event = K.ListedCME(t,[early,revised,out_of_order,late],[run])
        @test K.first_forecast(event)==(revised,run)
        @test K.first_forecast(K.ListedCME(t,event.cones,C.Simulation[]))==(early,nothing)
    end
    @testset "Historical constant inputs and independent estimates" begin
        mktempdir() do dir
            raw = invented_lists(dir)
            pairs = K.read_icme(joinpath(raw,"icme","icmetable2.htm"))
            @test length(pairs)==108 && issorted(pairs)
            @test all(x->x[2]-x[1]==70,pairs)
            empty = joinpath(dir,"empty.htm")
            write(empty,"<table></table>")
            @test_throws "too few paired" K.read_icme(empty)
            rows = K.catalogue_rows(raw)
            frozen = TOML.parsefile(R.frozen("2.1"))
            a = frozen["cme_arrival"]
            stats = K.estimate(rows,a)
            @test stats.counts==(;travel=108,shift=36,reach=216,waiting=216,reach_hits=162,waiting_hits=162,
                                  with_simulation=54,without_simulation=108)
            @test stats.transit≈[log(70),-.33] atol=1e-7
            @test only(stats.shift)≈5 atol=1e-9
            @test length(stats.mae)==21 && stats.grid==collect(0.:.05:1.)
            check_reach(rows.reach,stats.reach)
            check_reach(rows.waiting,stats.waiting)
            simulated = filter(x->isfinite(x[3]),rows.spread)
            unassisted = [d-v for (d,v,e) in rows.spread if !isfinite(e)]
            errors(w) = [d-(1-w)*v-w*(eta+4.3) for (d,v,eta) in simulated]
            @test stats.without_simulation≈percentiles(unassisted)
            @test stats.with_simulation≈percentiles(errors(.65)) atol=1e-8
            @test stats.mae≈[mean(abs,errors(i/20)) for i in 0:20] atol=1e-8
            @test stats.minimum_weight==stats.grid[argmin(stats.mae)]
            comparison = K.compare(stats,frozen)
            @test length(comparison)==6
            @test !only(x for x in comparison if x.quantity==:transit).match
            @test only(x for x in comparison if x.quantity==:shift).rounded==[5.]
            @test_throws "two distinct" K.estimate(merge(rows,(;travel=rows.travel[1:1])),a)
            @test_throws "no shock" K.estimate(merge(rows,(;travel=[(v,t,NaN) for (v,t,_) in rows.travel])),a)
            @test_throws "with and without" K.estimate(merge(rows,(;spread=simulated)),a)
            @test_throws "no eligible" K.logit_weights(empty!(rows.waiting))
            @test_throws "invalid reach" K.logit_weights([(3.,4.,NaN)])
        end
    end
end

function sensitivity_tests()
    @testset "One-at-a-time sensitivities on synthetic archive" begin
        mktempdir() do dir
            raw = invented_lists(joinpath(dir,"raw"))
            n = 900
            samples = invented_windows(Xoshiro(413),n)
            tables = fixture_tables(joinpath(dir,"tables"),samples)
            initial = K.inventory(raw,tables)
            fit = K.main(["--raw",raw,"--archive",tables])
            @test fit.results.n==3n && isfinite(fit.results.loss)
            @test length(fit.results.trials)==11
            @test all(r->isfinite(r.loss) && r.delta==r.loss-fit.results.loss,fit.results.trials)
            @test any(r->abs(r.delta)>1e-3,fit.results.trials)
            @test all(r->r.setting!=r.value,fit.results.trials)
            @test K.inventory(raw,tables)==initial
            w = first(w for w in samples.random if any(c->c.hit,w.clouds))
            a = TOML.parsefile(R.frozen("2.1"))["cme_arrival"]
            d = R.design(w,.25)
            original = K.retimed(w,d,a)
            @test original.drivers==d.drivers
            @test R.odds(R.initial(),original)==R.odds(R.initial(),d)
            revised = K.retimed(w,d,merge(a,Dict("simulation_weight"=>.5)))
            @test original.drivers!=revised.drivers && original.drivers==d.drivers
            @test getfield.(original.drivers,:reach)==getfield.(revised.drivers,:reach)
            col = findfirst(c->c.hit,w.clouds)
            c = w.clouds[col]
            for trial in fit.results.trials
                val(k) = trial.name==k ? trial.value : a[String(k)]
                weight = val(:simulation_weight)
                eta = weight*(c.arrival_run+4.3)+(1-weight)*c.arrival_speed
                F(time,offset) = 1/(1+exp((eta+offset-time)/val(:softness)))
                mass = F(w.closes,val(:end_shift))-F(w.opens,val(:opening_shift))
                moved = K.retimed(w,d,merge(a,Dict(String(trial.name)=>trial.value)))
                @test moved.drivers[col].inside≈max(0.,mass) atol=1e-12
            end
            @test_throws ErrorException K.main(["--raw"])
            @test_throws ErrorException K.main(["--raw",raw,"--raw",raw])
            @test_throws "missing or linked input" K.check(raw;tables=joinpath(dir,"absent"))
        end
    end
end
if abspath(PROGRAM_FILE)==@__FILE__()
    constant_input_tests()
    sensitivity_tests()
end
