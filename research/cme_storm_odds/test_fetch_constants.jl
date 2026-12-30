using Test, Dates, CSV, JSON, NPZ, Random
include("fetch_constants.jl")
const F = ConstantSources
const K = F.K
const R = K.R
include("reference_tests/constant_examples.jl")
include("reference_tests/fixture_tables.jl")

# Every acquisition below passes a local request function explicitly.
function mock(root,url,io)
    if url=="https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm"
        write(io,read(joinpath(root,"icme","icmetable2.htm")))
    else
        m = match(r"^https://ccmc\.gsfc\.nasa\.gov/DONKI-API/get/IPS\?startDate=(\d{4}-\d\d-01)&endDate=(\d{4}-\d\d-\d\d)&catalog=ALL&version=ALL$",url)
        isnothing(m) && error("unexpected target")
        d = Date(m[1])
        Date(m[2])==lastdayofmonth(d) || error("month not covered")
        d==Date(2010) || write(io,read(joinpath(root,"donki","shocks",m[1][1:7]*".json")))
    end
    200
end

@testset "Explicit private acquisition of optional lists" begin
    mktempdir() do dir
        source = invented_lists(joinpath(dir,"source"))
        out = joinpath(dir,"private")
        waiting = Float64[]
        calls = String[]
        pause(t) = push!(waiting,t)
        function request(url,io)
            push!(calls,url)
            if length(calls)==1
                write(io,"partial body")
                return 503
            end
            mock(source,url,io)
        end
        for args in (String[],["--out"],["--out",""],["--other",out],["--out",out,"--force"])
            @test_throws ErrorException F.main(args;request,pause)
        end
        @test !ispath(out) && isempty(calls)
        @test F.main(["--out",out];request,pause)==out
        @test length(calls)==159 && length(unique(calls))==158
        @test first(waiting)==5 && count(==(.3),waiting)==158
        @test read(joinpath(out,"donki","shocks","2010-01.json"),String)=="[]"
        @test occursin("startDate=2010-01-01",first(calls))
        @test occursin("endDate=2023-01-31",calls[end-1])
        @test any(contains("endDate=2012-02-29"),calls)
        receipts = CSV.File(joinpath(out,"receipts.csv");ntasks=1)
        @test length(receipts)==158
        @test all(r->r.bytes==filesize(joinpath(out,r.path)) && r.sha256==R.filehash(joinpath(out,r.path)),receipts)
        @test length(readlines(joinpath(out,"SHA256SUMS")))==159
        @test Sys.iswindows() || filemode(out)&0o077==0
        snapshots = read(joinpath(out,"SHA256SUMS"))
        @test_throws "fresh result" F.main(["--out",out];request,pause)
        @test read(joinpath(out,"SHA256SUMS"))==snapshots && length(calls)==159
        if Sys.isunix()
            link = joinpath(dir,"link")
            symlink(joinpath(dir,"missing"),link)
            @test_throws "fresh result" F.main(["--out",link];request,pause)
            @test islink(link) && !ispath(link) && length(calls)==159
        end

        # The calculated values must not depend on putting the shock lists
        # inside the main archive. Only the three ordinary catalogues exist there.
        ordinary = joinpath(dir,"ordinary")
        mkpath(joinpath(ordinary,"donki"))
        for kind in ("cmes","analyses","simulations")
            cp(joinpath(source,"donki",kind),joinpath(ordinary,"donki",kind))
        end
        @test isequal(K.catalogue_rows(ordinary;extra=out),K.catalogue_rows(source))
        tables = fixture_tables(joinpath(dir,"tables"),invented_windows(Xoshiro(413),900))
        @test_throws "missing or linked" K.inventory(ordinary,tables)
        before = K.inventory(ordinary,tables;extra=out)
        result = K.main(["--raw",ordinary,"--extra",out,"--archive",tables])
        @test result.found.counts.travel==108 && result.results.n==2700
        @test before==K.inventory(ordinary,tables;extra=out)
    end
end

@testset "Failed requests and a competing publisher" begin
    mktempdir() do dir
        source = invented_lists(joinpath(dir,"source"))
        out = joinpath(dir,"private")
        fetch(request) = F.main(["--out",out];request,pause=identity)
        for (message,status,body) in (("HTTP status 404",404,""),("HTTP status 500",500,""),
                ("catalogue list",200,"{}"),("missing shocks field",200,"[{}]"),
                ("invalid Earth shock time",200,JSON.json([(;activityID="x",versionId=1,location="Earth",eventTime="none")])),
                ("invalid shock ID",200,JSON.json([(;activityID="",versionId=1,location="Earth",eventTime="none")])))
            @test_throws message fetch((url,io)->(write(io,body); status))
            @test readdir(dir)==["source"]
        end
        @test_throws "too few paired" fetch((url,io)->(write(io,endswith(url,".htm") ? "<tr></tr>" : "[]"); 200))
        @test readdir(dir)==["source"]
        @test_throws "no Earth shocks" fetch((url,io)->endswith(url,".htm") ? mock(source,url,io) : 200)
        @test readdir(dir)==["source"]
        function competing(url,io)
            if endswith(url,".htm")
                mkdir(out)
                write(joinpath(out,"intact"),"another publisher")
            end
            mock(source,url,io)
        end
        @test_throws "destination changed" fetch(competing)
        @test readdir(out)==["intact"]
        @test read(joinpath(out,"intact"),String)=="another publisher"
    end
end
