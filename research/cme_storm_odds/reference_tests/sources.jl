# Load the actual retry, receipt and publication logic in isolation. Only the
# source list, HTTP transport and clock are replaced. No network client is
# imported into this module.
module Offline
using Dates, SHA
using ..OddsResearch: REQUIRED, COLUMNS, NO_FILE, entries, ace, omni, symh
const delays = Float64[]
const answers = Union{String,Symbol}[]
sleep(n) = push!(delays,n)
include("../julia/fetch.jl")
function sources(raw::String,d::Date)
    [Source(joinpath(raw,"donki","cmes","2010-03.json"),"mock://catalogue",:cmes,Date(2010,3),false)]
end
function get_file(url::String,io)
    @assert url=="mock://catalogue"
    a = popfirst!(answers)
    a===:timeout && error("simulated timeout")
    if a===:partial
        write(io,"[{")
        throw(EOFError())
    end
    write(io,a)
    200
end
end

function read_day(kind;lines=1440,made="2010 Mar 06 0004",swap=false)
    data = IOBuffer()
    println(data,":Data_list: invented\n:Created: $made UT")
    times = collect(0:(kind==:mag ? 1 : 5):lines-1)
    swap && ((times[8],times[9])=(times[9],times[8]))
    for t in times
        h,m = divrem(t,60)
        if kind==:epam
            values = (15=>h+1,10=>(m<(h==0 ? 20 : 15) ? 0 : 2))
        elseif h==0
            values = (10=>m,)
        elseif h==1
            values = (9=>(m<30 ? 6 : -6),)
        elseif h in (2,3)
            values = (10=>4,7=>(m<(h==2 ? 20 : 19) ? 0 : 9))
        else
            values = (8=>3,10=>-4)
        end
        row(data,16,1=>2010,2=>3,3=>5,4=>100h+m,values...)
    end
    R.ace_rows(seekstart(data),"day",kind,Date(2010,3,5),true)
end
function source_checks(raw)
    @testset "damaged_files_are_refused" begin
        mktempdir() do folder
            files = R.sources(raw,STOP)
            selected = Dict(f.kind=>f for f in files if f.date==Date(2010,3) ||
                            (f.kind in (:hour,:five) && f.date==Date(2010)))
            path = joinpath(folder,"file")
            function read_as(kind,text)
                write(path,text)
                R.amount(selected[kind],path)
            end
            expected = (;cmes=0,analyses=0,mag=3*744,symh=44640,hour=2*8760,five=4*105120)
            for k in keys(expected)
                text = read(selected[k].path,String)
                @test read_as(k,text) == expected[k]
                @test_throws Exception read_as(k,"<html>Service unavailable</html>")
                if k in (:mag,:symh,:hour,:five)
                    lines = readlines(IOBuffer(text);keep=true)
                    @test_throws ErrorException read_as(k,join(lines[1:end-30]))
                    if k==:symh
                        lines[6],lines[7] = lines[7],lines[6]
                        @test_throws "bad SYM-H minute" read_as(k,join(lines))
                        lines[6],lines[7] = lines[7],lines[6]
                        lines[8] = first(split(lines[8],','))*",-8000\n"
                        @test_throws "invalid SYM-H" read_as(k,join(lines))
                    end
                end
            end
            @test_throws Exception read_as(:cmes,"[{\"activityID\":\"a\"")
            @test_throws "catalogue list" read_as(:cmes,JSON.json((message="limit",)))
            @test_throws "missing cmes field" read_as(:cmes,JSON.json([(activityID="a",startTime="2010-03-01T00:00Z")]))
        end
    end
    @testset "files_of_one_day" begin
        x = read_day(:mag)
        @test isequal(x.bz[1:5],[29.5,0.,4.,NaN,-4.])
        @test isequal(x.bt[1:5],[29.5,0.,4.,NaN,5.])
        @test isequal(read_day(:epam).ions[1:2],[1.,NaN])
        early = read_day(:mag;lines=330,made="2010 Mar 05 0531")
        @test isequal(early.bz[5:7],[-4.,-4.,NaN])
        @test_throws "truncated ACE day" read_day(:mag;lines=330,made="2010 Mar 05 2355")
        @test_throws "unexpected ACE minute" read_day(:mag;swap=true)
    end
    @testset "download" begin
        mktempdir() do folder
            entries(n) = JSON.json([(activityID=string(i),versionId=1,startTime="2010-03-01T00:00Z",linkedEvents=nothing) for i in 1:n])
            path = joinpath(folder,"donki","cmes","2010-03.json")
            function fetch_with(answers)
                empty!(Offline.delays)
                empty!(Offline.answers)
                append!(Offline.answers,answers)
                with_logger(NullLogger()) do
                    redirect_stdout(devnull) do
                        Offline.fetch(folder,STOP;refresh=true)
                    end
                end
            end
            for n in (10,9)
                fetch_with([entries(n)])
                @test read(path,String)==entries(n)
                @test Offline.delays==[0.,.3]
            end
            for failure in ("<html>",entries(5),"",:timeout,:partial)
                @test_throws Exception fetch_with(fill(failure,4))
                @test isempty(Offline.answers) && Offline.delays==[0.,5.,15.,45.]
                @test read(path,String)==entries(9)
                @test readdir(dirname(path))==["2010-03.json"]
                @test !ispath(joinpath(folder,".julia-fetch-lock"))
            end
            fetch_with([:timeout,:partial,"[{",entries(12)])
            @test read(path,String)==entries(12)
            @test isempty(Offline.answers) && Offline.delays==[0.,5.,15.,45.,.3]
            records = [split(s,',') for s in readlines(joinpath(folder,"julia-receipts.csv"))]
            @test length(records)==3
            @test all(r->r[2:3]==["donki/cmes/2010-03.json","mock://catalogue"],records)
            @test [parse(Int,r[4]) for r in records] == [ncodeunits(entries(n)) for n in (10,9,12)]
            @test [r[5] for r in records] == [bytes2hex(sha256(entries(n))) for n in (10,9,12)]
            @test readdir(dirname(path))==["2010-03.json"]
        end
    end
end
