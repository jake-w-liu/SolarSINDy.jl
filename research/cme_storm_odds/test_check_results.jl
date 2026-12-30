using Test, Dates, TOML
include("check_results.jl")
const D = OddsResults
const R = D.R
@testset "Model file comparison" begin
    mktempdir() do folder
        original = R.frozen("2.1")
        @test D.main(["parameters",original,original]).difference==0
        @test_throws "parameter names differ" D.compare(R.frozen("1"),original)
        @test D.numbers(Dict("x"=>1,"note"=>"ignored","part"=>Dict("a"=>[2,3.5]))) ==
              Dict("x[0]"=>1.,"part.a[0]"=>2.,"part.a[1]"=>3.5)
        path = joinpath(folder,"changed.toml")
        z = TOML.parsefile(original)
        z["note"] = "only the note has changed"
        save() = open(io->TOML.print(io,z),path,"w")
        save()
        @test D.compare(path,original).difference==0
        z["range_of_fit"]["wind_speed"][1] /= 2
        save()
        result = D.compare(path,original)
        @test result.parameter=="range_of_fit.wind_speed[0]"
        @test result.difference≈.5
        @test D.compare(original,path).difference≈.5
        z["cme_arrival"]["softness"] += .5
        save()
        @test_throws "different cme_arrival" D.compare(path,original)
    end
end

function annual_fixture(folder)
    # Purely synthetic dates straddling the historical display cutoff.
    starts = [R.hours("2024-03-15"),R.hours("2024-05-01"),R.hours("2025-06-01"),
              R.hours("2026-06-30T21:46"),R.hours("2026-06-30T21:47")]
    state = R.WindState((15.,.03,5.,5.,420.,0.,-.6))
    grouped = (catalogue=R.Window[],realtime=R.Window[])
    p = [.04,.05,.3,.7,.9]
    y = [120.,90.,101.,100.,200.]
    open(joinpath(folder,"probabilities.csv"),"w") do io
        println(io,D.HEADER)
        for (i,start) in pairs(starts)
            kind = i<=2 ? :catalogue : :realtime
            t = start+3
            w = R.Window(t,t+21,t+57,y[i],0.,10.,15.,state,R.Cloud[],"launch","event$i",start)
            push!(grouped[kind],w)
            for method in R.METHODS
                odds = method=="version 2.1" ? p[i] : .5
                println(io,join((kind,"launch",t,w.opens,w.depth,method,fill(odds,7)...),','))
            end
        end
    end
    R.tables(grouped,folder)
end

@testset "Version 2.1 launch calibration" begin
    @test_throws ErrorException D.classes([.2],[NaN])
    @test_throws ErrorException D.classes([1.1],[100.])
    @test_throws ErrorException D.classes([.5],[100.,101.])
    @test_throws ErrorException D.classes(Float64[],Float64[])
    ends = D.classes([0.,1.],[1.,200.])
    @test first(ends).n==last(ends).n==1
    mktempdir() do dir
        annual_fixture(dir)
        rows = D.main(["calibration",dir])
        @test [(r.n,r.storms) for r in rows]==[(1,1),(1,0),(0,0),(0,0),(1,1),(0,0),(2,1)]
        @test last(rows).frequency==.5
        @test last(rows).average≈.8
        @test isnan(rows[4].frequency)
        ids = joinpath(dir,"ids.txt")
        write(ids,"event1\n")
        published = D.main(["calibration",dir,"--published",dir,ids])
        @test sum(c->c.n,published)==3
        @test sum(c->c.storms,published)==2
        @test last(published).n==1 && last(published).storms==0
        scores = joinpath(dir,"probabilities.csv")
        original = readlines(scores;keep=true)
        write(scores,join(original[1:end-1]))
        @test_throws "incomplete final forecast" D.calibration(dir)
        write(scores,join([original[1];original[3:end]]))
        @test_throws "out-of-order" D.calibration(dir)
        write(scores,join(original))
        path = joinpath(dir,"catalogue_windows.csv")
        text = read(path,String)
        @test occursin(",120.0,",text)
        write(path,replace(text,",120.0,"=>",121.0,"))
        @test_throws "mismatched catalogue launch" D.calibration(dir;published=(dir,ids))
    end
end

@testset "Independent regression thresholds may cross" begin
    function window(speed,y)
        state = R.WindState((15.,.03,5.,5.,speed,0.,-.6))
        t = R.hours("2011-01-01")
        R.Window(t,t+24,t+48,y,.1,0.,12.,state,R.Cloud[],"launch","x",t)
    end
    train = [window(300+100j,j==0 && i<=4 ? 125. : j==2 ? 78. : 20.) for j in 0:2 for i in 1:12]
    w = window(210.,20.)
    p = vec(R.regression(train,[w],R.hours("2013-01-01")))
    @test all(x->0<=x<=1,p) && p[4]>p[3]
    mktempdir() do dir
        path = joinpath(dir,"probabilities.csv")
        function example(;crossing="regression",values=p,kind="realtime")
            open(path,"w") do io
                println(io,D.HEADER)
                for method in R.METHODS
                    x = method==crossing ? values : fill(.51,7)
                    println(io,join((kind,"launch",w.t,w.opens,w.depth,method,x...),','))
                end
            end
        end
        example()
        @test only(D.launch_rows(path)).p==.51
        example(crossing="version 2.1")
        @test_throws "invalid annual odds" D.launch_rows(path)
        example(values=fill(1.1,7))
        @test_throws "invalid annual odds" D.launch_rows(path)
        example(kind="missing")
        @test_throws "unknown annual population" D.launch_rows(path)
    end
end
