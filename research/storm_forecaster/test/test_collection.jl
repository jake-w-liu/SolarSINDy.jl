module CollectionTests
using Test
include(joinpath(@__DIR__,"..","diagnostics","collection.jl"))
include("diagnostic_rows.jl")
const C = RunCollection
const R = StormResearch
const T = ScoreTables

@testset "Combined test periods and separate reference calibrations" begin
    @test_throws "distinct runs" C.main(["full","2014","2019","1","root"])
    @test_throws "distinct runs" C.main(["outages","2014","2019","0","a","a"])
    @test_throws "invalid development" C.main(["watches","2014","2019","4","a"])
    withenv("HOLD_SCORES"=>"1") do
        @test_throws "HOLD_SCORES" C.main(["watches","2014","2019","1","absent"])
    end
    a,b = diagnostic_rows(21:70),diagnostic_rows(71:120;tail=.8)
    @test_throws "overlapping" C.combine([a,a])
    @test_throws "overlapping" C.combine([a,(;b...,issue=a.issue)])
    @test_throws "inconsistent" C.combine([a,(;b...,view=1)])
    @test_throws "eligible" C.combine([a,b];hourly=false)
    result = C.combine([b,a])
    @test result.issue==60 .* (21:120)
    @test result.r==21:120
    @test result.ids==[fill(2,50);fill(1,50)]
    @test result.tail==[zeros(50);fill(.8,50)]
    @test R.replay_distribution(result,1,90).tail==.8
    @test R.replay_distribution(result,1,2).tail==0
    @test R.interval_replay(result,7)==R.interval_replay(diagnostic_rows(21:120),7)

    function with_gaps(p)
        issue = collect(p.issue)
        issue[1] += 5
        kind = copy(p.kind)
        kind[2] = 3
        full = collect(3:length(issue))
        (;p...,kind,issue,full,gap=p.gap[:,full],nominal=p.nominal[:,:,full])
    end
    gaps = C.combine(with_gaps.([b,a]);hourly=false)
    @test gaps.full==[3:50;53:100]
    @test gaps.nominal==result.nominal[:,:,gaps.full]
    @test C.outages(gaps;io=devnull).issues==2

    mktempdir() do folder
        withenv("STORM_TABLE"=>folder) do
            write(joinpath(folder,"targets.f32"),zeros(Float32,7,120))
            function record(d,name,offset)
                dir = mkdir(joinpath(folder,name))
                write(joinpath(dir,"references.f32"),fill(Float32(-offset),28,120))
                write(joinpath(dir,"persistence.f32"),zeros(Float32,120))
                return (;d...,dir)
            end
            first = record(a,"a",2.)
            second = record(b,"b",19.)
            merged = C.combine([second,first])
            previous = map(p->R.past_errors(p,1),merged.histories)
            @test all(==(19.),previous[1][-1])
            @test all(==(2.),previous[2][-1])
            errors(i) = previous[merged.ids[i]]
            combined = T.scores(merged,1,merged.full,R.THRESHOLDS,errors,merged.last_level)
            by_run = map((first,second)) do p
                m = R.past_errors(p,1)
                T.scores(p,1,p.full,R.THRESHOLDS,_ -> m,p.last_level)
            end
            @test combined.crps==vcat(by_run[1].crps,by_run[2].crps)
            @test combined.brier==cat(by_run[1].brier,by_run[2].brier;dims=1)
            @test combined.crps!=T.scores(merged,1,merged.full,R.THRESHOLDS,
                                          _ -> previous[1],merged.last_level).crps

            # The one-run case must reproduce the native C4 report,
            # including its decision and order of floating-point sums.
            single = C.combine([first])
            old = zeros(10,2,7,50)
            old[2,:,:,:] .= -25
            old[3,:,:,:] .= 25
            c = (;old,t=first.issue.÷60 .- 1)
            outputs = map((first,single)) do p
                io = IOBuffer()
                failures = R.odds_checks(io,p,c,1,p.y[1,:],1:50,R.storm_odds(p))
                (;failures,lines=filter(startswith("C4 "),split(String(take!(io)),'\n')))
            end
            @test outputs[1]==outputs[2]

            # The scoring command judges the joined runs without the extra tables and gets the same
            # numbers. Each run compares with the past errors of its own training years.
            c = (;old=cat(old,old;dims=4),t=merged.issue.÷60 .- 1)
            plain = R.join_replays([second,first])
            lines = map((plain,merged)) do p
                io = IOBuffer()
                failures = R.odds_checks(io,p,c,1,p.y[1,:],1:100,R.storm_odds(p))
                (;failures,lines=filter(startswith("C4 "),split(String(take!(io)),'\n')))
            end
            @test lines[1]==lines[2]
            swapped = (;plain...,histories=reverse(plain.histories))
            io = IOBuffer()
            R.odds_checks(io,swapped,c,1,plain.y[1,:],1:100,R.storm_odds(plain))
            @test filter(startswith("C4 "),split(String(take!(io)),'\n'))!=lines[1].lines
            @test length(R.runs_of(plain))==2 && R.runs_of(first)==(first,)
        end
    end
end
end
