using Test, Dates, CSV
include("check_results.jl")
const D = OddsResults
const R = D.R

# Synthetic windows span both sides of the historical display cutoff.
function examples(dir)
    starts = R.hours.(["2023-03-01","2024-03-01","2026-06-30T21:46","2026-06-30T21:47"])
    s = R.WindState((15.,.03,5.,5.,420.,0.,-.6))
    depths = [50.,100.,200.,250.]
    report = Dict{Symbol,Any}()
    for kind in keys(R.ISSUES)
        rows = R.Window[]
        for (i,start) in pairs(starts), (k,issue) in pairs(R.ISSUES[kind])
            a = start+72
            t = a-(3-k)*12
            push!(rows,R.Window(t,a,a+24,depths[i],0.,10.,15.,s,R.Cloud[],issue,"event$i",start))
        end
        scores = Dict(name=>fill(.5,length(rows),7) for name in R.METHODS)
        scores["version 2.1"] .= repeat([.2,.4,.6,.8];inner=3)
        scores["version 1"] .= .25
        scores["version 2"] .= .6
        scores["regression"][:,2] .= .8 # independent thresholds may cross
        scores["past average"] .= .45
        report[kind] = (;rows,scores)
    end
    R.save_scores(report,dir)
    R.tables(Dict(k=>report[k].rows for k in keys(report)),dir)
    ids = joinpath(dir,"ids.txt")
    write(ids,"event1\nevent4\n")
    ids
end

function capture(folder,args)
    path = joinpath(folder,"summary.csv")
    result = open(path,"w") do io
        redirect_stdout(io) do
            D.main(args)
        end
    end
    @test length(CSV.File(path;ntasks=1))==length(result)
    result
end

@testset "Annual skill by population, issue and storm depth" begin
    mktempdir() do dir
        ids = examples(dir)
        all = capture(dir,["summary",dir])
        @test length(all)==135
        one(rows,method,k,depth) = only(r for r in rows if r.kind==k && r.method==method &&
            r.depth==depth && r.issue==first(R.ISSUES[k]))
        best = one(all,"version 2.1",:realtime,"100")
        @test (best.observed50,best.observed100,best.observed200)==(3,2,1)
        @test (best.expected50,best.expected100,best.expected200)==(2.,2.,2.)
        @test best.skill≈60
        @test best.v21_minus_method==best.low_gain==best.high_gain==0
        other = one(all,"version 1",:realtime,"100")
        @test other.skill≈-25
        @test other.v21_minus_method≈85
        @test other.low_gain<other.v21_minus_method<other.high_gain
        # The reported gain is relative to version 2.1. Recompute the
        # seven-level squared errors independently for the ranked skill.
        p,y = [.2,.4,.6,.8],[50.,100.,200.,250.]
        ranked = sum((p[i]-(y[i]>level))^2 for i=1:4, level in (30,50,75,100,150,200,300))
        @test one(all,"version 2.1",:catalogue,"ranked").skill≈100*(1-ranked/7)
        # Compare all points and both endpoints with the normal Julia CSV.
        existing = CSV.File(joinpath(dir,"skill.csv");ntasks=1)
        @test length(existing)==length(all)
        @test Base.all(zip(existing,all)) do (e,r)
            (Symbol(e.kind),e.issue,e.method,e.depth,e.windows)==(r.kind,r.issue,r.method,r.depth,r.n) &&
            (e.skill_percent,e.low,e.high,e.gain_over_method,e.low_gain,e.high_gain)==
            (r.skill,r.low,r.high,r.v21_minus_method,r.low_gain,r.high_gain)
        end
        published = capture(dir,["summary",dir,"--published",dir,ids])
        @test length(published)==135
        @test Base.all(r->r.n==(r.kind==:catalogue ? 2 : r.kind==:realtime ? 3 : 4),published)
        pick(k) = one(published,"version 2.1",k,"100")
        @test pick(:catalogue).skill≈84
        @test pick(:catalogue).expected200≈1
        @test pick(:realtime).expected100≈1.2
        @test pick(:realtime).observed200==0
        @test pick(:daily).observed200==1
        # A mismatched opening row would leave the launch bins looking
        # plausible. The summary must independently align every issue.
        table = joinpath(dir,"catalogue_windows.csv")
        contents = read(table,String)
        write(table,replace(contents,",opening,"=>",day before,";count=1))
        @test_throws "mismatched catalogue" D.score_summary(dir;published=(dir,ids))
        @test_throws ErrorException D.main(["summary",dir,"--bad",dir,ids])
    end
end
