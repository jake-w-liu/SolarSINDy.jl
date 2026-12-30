using Test, Dates, JSON, TOML, NPZ, CSV
include("compare.jl")
const M = OddsComparison
const R = M.R
const C = R.C
include("reference_tests/fixtures.jl")
include("reference_tests/fixture_tables.jl")

function controls()
    data = (random=R.Window[],realtime=R.Window[],daily=R.Window[])
    # Identical covariates for paired outcomes above and below every
    # threshold give a known reference probability of one half.
    s = R.WindState((15.,.03,5.5,5.,420.,0.,-.6))
    for i in 1:12
        t = R.hours("2010-03-01")+24i
        y = isodd(i) ? 20. : 350.
        for (kind,leads) in ((:random,(0,18,42,66)),(:realtime,(24,12,0)),(:daily,(0,24,48)))
            for (j,lead) in pairs(leads)
                name = kind==:random ? "" : R.ISSUES[kind][j]
                a = t+lead
                push!(data[kind],R.Window(t,a,a+24,y,0.,10.,15.,s,[R.strong(a)],name,"",NaN))
            end
        end
    end
    data
end

@testset "Optional candidate stays outside the frozen comparison" begin
    mktempdir() do folder
        raw = invent(joinpath(folder,"raw"))
        tables = fixture_tables(joinpath(folder,"tables"),controls())
        log = joinpath(folder,"log")
        R.rehearse(raw,R.measurements(raw,STOP),MAY,STOP,log;step=6)
        candidate = joinpath(folder,"extra.toml")
        z = TOML.parsefile(R.frozen("2.1"))
        z["note"]="test windows of 2009-01 to 2009-12"
        open(io->TOML.print(io,z),candidate,"w")
        args = ["2010-05-01","2010-06-01",log,tables]
        base,extra = joinpath(folder,"base"),joinpath(folder,"extra")
        M.main([args;base];raw)
        M.main([args;extra;"--parameters";candidate];raw)
        for name in ("controls.csv","scores.csv","differences.csv","replay.csv","inputs.sha256",
                     "record.sha256","controls.sha256","run.toml")
            @test read(joinpath(base,name))==read(joinpath(extra,name))
        end
        @test !any(startswith("additional"),readdir(base))
        info = TOML.parsefile(joinpath(extra,"additional.toml"))
        @test info["version"]=="2.1" && info["sha256"]==R.filehash(candidate)
        @test info["issued_before_training_end"]==0 && info["training_end_exclusive"]=="2010-01-01"
        replay = [r for r in CSV.File(joinpath(base,"replay.csv");ntasks=1) if string(r.version)=="2.1"]
        values = CSV.File(joinpath(extra,"additional_probabilities.csv");ntasks=1)
        @test length(values)==length(replay)==90
        @test values.row==collect(1:90)
        for k in (:p30,:p50,:p75,:p100,:p150,:p200,:p300)
            @test getproperty(values,k)==getproperty.(replay,k)
        end
        scores = CSV.File(joinpath(extra,"additional_scores.csv");ntasks=1)
        @test length(scores)==18
        @test all(iszero,scores.v21_minus_additional)
        @test all(iszero,scores.low) && all(iszero,scores.high)
        launch = only(r for r in scores if r.kind=="realtime" && r.issue=="launch" && r.depth=="100")
        pos = only(i for (i,r) in pairs(replay) if r.kind=="realtime" && r.issue=="launch")
        p,y = values.p100[pos],replay[pos].depth>100
        @test launch.observed==y && launch.expected==p
        @test launch.skill≈100*(1-(p-y)^2/.25)
        @test launch.ratio≈y/p
        rejected = joinpath(folder,"rejected")
        @test_throws ErrorException M.main([args;rejected;"--other";candidate];raw)
        z["cme_arrival"]["softness"]=1.
        open(io->TOML.print(io,z),candidate,"w")
        @test_throws "different cme_arrival" M.main([args;rejected;"--parameters";candidate];raw)
        @test !ispath(rejected)
    end
end

@testset "Supplementary gain and recorded gaps" begin
    mktempdir() do folder
        # One positive 100 nT outcome. Raise the quiet-time median only, and
        # verify the sign and units of the difference in percentage points.
        t = R.hours("2010-05-10")
        state = R.WindState((15.,.03,NaN,5.,420.,0.,-.6))
        cloud = R.Cloud(t+24,NaN,1000.,15.,0.,40.,false,false,false,t-42,42.,true)
        make(s) = R.Window(t,t+12,t+36,120.,.2,0.,15.,s,[cloud],"launch","event",t-42)
        w = make(state)
        data = controls()
        base = R.parameters(R.frozen("2.1"))
        original = collect(R.odds(base,R.design(w;live=true,down=true)))
        result = (;rows=[w],chosen=[(;kind=:realtime,issue="launch")],down=[true],
                   predictions=Dict("version 2.1"=>permutedims(original)))
        z = TOML.parsefile(R.frozen("2.1"))
        z["other_activity"]["log_median"] += .4
        z["note"]="test windows of 2010-03 to 2010-05"
        path = joinpath(folder,"different.toml")
        open(io->TOML.print(io,z),path,"w")
        candidate = M.checked_file(path)
        M.additional(result,data,folder,candidate)
        metadata = TOML.parsefile(joinpath(folder,"additional.toml"))
        @test metadata["issued_before_training_end"]==1
        p = only(CSV.File(joinpath(folder,"additional_probabilities.csv");ntasks=1)).p100
        neutral = make(merge(state,(;yearly_field=5.5)))
        @test p==R.odds(candidate.p,R.design(neutral;live=true,down=true))[4]
        @test p!=R.odds(candidate.p,R.design(neutral;live=true,down=false))[4]
        @test original[4]<p
        scores = CSV.File(joinpath(folder,"additional_scores.csv");ntasks=1)
        row = only(r for r in scores if r.depth=="100")
        expected = 100*((1-p)^2-(1-original[4])^2)/.25
        @test row.v21_minus_additional≈expected
        @test row.low≈expected && row.high≈expected
        @test row.v21_minus_additional<0
    end
end
