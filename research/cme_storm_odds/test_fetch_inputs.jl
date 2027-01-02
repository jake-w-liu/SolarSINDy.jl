# Exercise file validation and replacement without network access.
using Dates, JSON, Test
include("odds.jl")
const R = OddsResearch

response(body) = (_,io)->(write(io,body); 200)
function ace_month(kind;label=":Product: 201103_ace_$(kind)_1h.txt")
    buffer = IOBuffer()
    println(buffer,label)
    # Monthly EPAM rows are long enough to parse as magnetic field or wind.
    tail = kind==:mag ? "0 0 -0.8 0.1 5.7 0 0" :
           kind==:swepam ? "0 0 421 0" : "0 0 25.9 0 1460 0 0 0 1.4 0"
    for d in 1:31, h in 0:23
        println(buffer,"2011 03 $d $(100h) 0 0 $tail")
    end
    String(take!(buffer))
end

@testset "A complete month from the wrong ACE instrument" begin
    mktempdir() do folder
        d = Date(2011,3)
        for (kind,other) in ((:swepam,:epam),(:swepam,:mag),(:mag,:epam))
            p = R.acepath(folder,kind,d,false)
            f = R.Source(p,"mock://ace",kind,d,false)
            old = ace_month(kind)
            R.retrieve(f;request=response(old))
            @test R.amount(f,p) == (kind==:mag ? 3 : 1)*744
            for bad in (ace_month(other),ace_month(kind;label=":Product: 201102_ace_$(kind)_1h.txt"),
                        ace_month(kind;label=":Data_list: 20110301_ace_$(kind)_1m.txt"))
                @test_throws "unexpected ACE product" R.retrieve(f;request=response(bad))
                @test read(p,String) == old
            end
            @test R.ace_rows(IOBuffer(ace_month(kind;label="")),p,kind,d,false) ==
                  R.ace(p,kind,d,false)
        end
    end
end

@testset "A fresh catalogue must identify and date its records" begin
    mktempdir() do folder
        d = Date(2011,3)
        t = "2011-03-31T23:57Z"
        cone = Dict("time21_5"=>nothing)
        for (kind,id,clock,rest,other) in (
            (:cmes,"activityID","startTime",
                (versionId=1,linkedEvents=nothing),
                ("versionId"=>"bad","versionId"=>true,"linkedEvents"=>true,
                 "linkedEvents"=>[Dict("activityID"=>" ")])),
            (:cmes_latest,"activityID","startTime",
                (cmeAnalyses=[cone],),("cmeAnalyses"=>[Dict("time21_5"=>"bad")],)),
            (:analyses,"associatedCMEID","submissionTime",
                (link="https://example.invalid/23/view",versionId=1,time21_5=nothing,
                 speed=520,latitude=1,longitude=2,halfAngle=30,featureCode="SH",isMostAccurate=true),
                 ("time21_5"=>"bad","versionId"=>-1,"link"=>"missing")),
            (:simulations,"simulationID","modelCompletionTime",
                (estimatedShockArrivalTime=nothing,isEarthGB=false,cmeInputs=[cone]),
                ("cmeInputs"=>Dict(),"cmeInputs"=>[Dict("time21_5"=>"bad")],
                 "estimatedShockArrivalTime"=>"bad")),
            (:shocks,"activityID","eventTime",(location="Earth",versionId=1),
                ("location"=>nothing,"location"=>"  ","location"=>true)))
            p = R.catalogpath(folder,kind,d)
            f = R.Source(p,"mock://donki",kind,d,false)
            x = Dict{String,Any}(String(k)=>v for (k,v) in pairs(rest))
            x[id] = "record"
            # Filing after the event month and absent optional times are valid.
            x[clock] = kind==:analyses ? "2011-04-02T03:04Z" : t
            old = JSON.json([x])
            R.retrieve(f;request=response(old))
            @test R.entries(p,kind) == [x]
            for (key,value) in (id=>" ",id=>nothing,clock=>"bad",clock=>nothing,other...)
                bad = JSON.json([merge(x,Dict(key=>value))])
                @test_throws "invalid $key" R.retrieve(f;request=response(bad))
                @test read(p,String) == old
                @test readdir(dirname(p)) == [basename(p)]
            end
            # Existing archives keep their separate historical omission rules.
            write(p,JSON.json([merge(x,Dict(clock=>"bad"))]))
            @test only(R.entries(p,kind))[clock] == "bad"
        end
    end
end

@testset "Malformed service records release the file immediately" begin
    mktempdir() do folder
        p = joinpath(folder,"catalogue_2016-05.jsonl")
        x = (asked="2016-05-25T01:00:00.000Z",list="analyses",id="a")
        for bad in ((;x...,list="unknown"),(;x...,asked="2016-06-25T00:30:00Z"))
            write(p,JSON.json(x)*"\n"*JSON.json(bad)*"\n")
            rows,lost,_ = R.changes(folder)
            @test length(rows)==2 && lost==1
            # Windows cannot remove an open input. No GC or retry should be needed.
            rm(p)
            @test !ispath(p)
            write(p,JSON.json(bad)*"\n")
            @test_throws "empty catalogue record" R.changes(folder)
            rm(p)
            @test !ispath(p)
        end
    end
end

@testset "Archive transport and full replies" begin
    # Configure an actual offline handle without starting a transfer.
    d = R.archive_client()
    @test R.archive_client() === d
    @test d.easy_hook === R.archive_options
    curl = R.Downloads.Curl
    curl.with_handle(curl.Easy()) do easy
        @test isnothing(d.easy_hook(easy,(;)))
    end
    mktempdir() do folder
        p = joinpath(folder,"list.json")
        url = "https://example.invalid/archive"
        f = R.Source(p,url,:cmes,Date(2011,3),false)
        row = (activityID="event",startTime="2011-03-23T00:00Z",versionId=1,linkedEvents=nothing)
        old = JSON.json([row])
        revised = JSON.json([(;row...,versionId=2)])
        write(p,old)
        calls = Ref(0)
        function exchange(final,fields;status=200)
            function answer(u;output,timeout,headers,downloader)
                @test u==url && downloader===d && timeout>0
                calls[] += 1
                write(output,revised)
                (;url=final,status,headers=fields)
            end
            (u,io)->R.get_file(u,io;request=answer)
        end
        refused = exchange("http://example.invalid/file",())
        @test_throws "must use HTTPS" refused("http://example.invalid",IOBuffer())
        @test calls[] == 0
        @test_throws "left HTTPS" R.retrieve(f;request=refused)
        @test read(p,String) == old
        for field in ("Content-Range","content-range","CONTENT-RANGE")
            partial = exchange(url,[field=>"bytes 0-$(ncodeunits(revised)-1)/1024"])
            @test_throws "partial archive response" R.retrieve(f;request=partial)
            @test read(p,String) == old
        end
        @test_throws "status 206" R.retrieve(f;request=exchange(url,();status=206))
        @test read(p,String) == old
        R.retrieve(f;request=exchange("https://example.invalid/revised",()))
        @test read(p,String) == revised
        @test readdir(folder)==["list.json"] && calls[]==6
    end
end

# Use the real fetch loop, one synthetic catalogue and no network transport.
module LocalArchive
using Dates, SHA
using ..OddsResearch: REQUIRED, COLUMNS, NO_FILE, entries, ace, omni, symh
include("julia/fetch.jl")
const calls = Ref(0)
const reply = Ref("")
sleep(_) = nothing
function sources(raw::String,d::Date)
    path = joinpath(raw,"donki","cmes","2011-03.json")
    [Source(path,"mock://local",:cmes,Date(2011,3),false)]
end
function get_file(url::String,io)
    @assert url=="mock://local"
    calls[] += 1
    write(io,reply[])
    200
end
end

@testset "Completed UTC months and local publication" begin
    A = LocalArchive
    mktempdir() do folder
        f = Date(2011,4)
        raw = joinpath(folder,"raw")
        source = only(A.sources(raw,f))
        p = source.path
        receipt = joinpath(raw,"julia-receipts.csv")
        old = (activityID="x",startTime="2011-03-07T15:00Z",versionId=1,linkedEvents=nothing)
        A.reply[] = JSON.json([old])
        for stop in (Date(2011,3,6),Date(9998,1))
            @test_throws "completed months" A.fetch(raw,stop)
            @test !ispath(raw) && A.calls[]==0
        end
        mkpath(receipt)
        @test_throws "invalid or linked file" A.fetch(raw,f)
        @test !ispath(p) && A.calls[]==0
        rm(receipt)
        A.fetch(raw,f)
        @test read(p,String)==A.reply[]
        @test split(only(readlines(receipt)),',')[2:5] ==
              ["donki/cmes/2011-03.json","mock://local",string(filesize(p)),R.filehash(p)]
        A.fetch(raw,f)
        @test A.calls[]==1 && length(readlines(receipt))==1
        rm(receipt)
        function changed(url,io)
            mkdir(receipt)
            write(io,JSON.json([(;old...,versionId=2)]))
            200
        end
        @test_throws "invalid or linked file" A.retrieve(source;request=changed,raw)
        @test read(p,String)==A.reply[] && readdir(dirname(p))==[basename(p)]
        rm(receipt)
        if !Sys.iswindows()
            outside = joinpath(folder,"unrelated")
            write(outside,"unchanged")
            symlink(outside,receipt)
            @test_throws "invalid or linked file" A.fetch(raw,f;refresh=true)
            @test A.calls[]==1 && read(outside,String)=="unchanged"
            rm(receipt)
            separate = joinpath(folder,"new")
            mkdir(separate)
            symlink(joinpath(raw,"donki"),joinpath(separate,"donki"))
            @test_throws "invalid or linked directory" A.fetch(separate,f;refresh=true)
            @test_throws "invalid or linked directory" A.inventory(separate,f)
            @test A.calls[]==1 && read(p,String)==A.reply[]
        end
        @test !ispath(joinpath(raw,".julia-fetch-lock"))
    end
end

@testset "A source and its receipt commit together" begin
    A = LocalArchive
    stop = Date(2011,4)
    x = (activityID="a",startTime="2011-03-01T12:00Z",linkedEvents=nothing,versionId=1)
    old = JSON.json([x])
    fresh = JSON.json([(;x...,versionId=2)])
    line = "another receipt\n"
    for first_file in (false,true), first_log in (false,true)
        mktempdir() do raw
            f = only(A.sources(raw,stop))
            p = f.path
            receipt = joinpath(raw,"julia-receipts.csv")
            mkpath(dirname(p))
            first_file || write(p,old)
            first_log || write(receipt,line)
            for step in (:append,:staged,:backups,:pending,:source,:receipt)
                function fail(at)
                    at==step || return
                    if step in (:pending,:source,:receipt)
                        @test_throws "unfinished archive" A.inventory(raw,stop)
                        @test_throws "unfinished archive" R.measurements(raw,stop)
                        @test_throws "unfinished archive" R.read_catalogue(raw,stop)
                    end
                    error("simulated disk full")
                end
                @test_throws "simulated disk full" A.retrieve(f;raw,checkpoint=fail,request=response(fresh))
                @test first_file ? !ispath(p) : read(p,String)==old
                @test first_log ? !ispath(receipt) : read(receipt,String)==line
                @test !A.pending(raw)
                @test readdir(dirname(p))==(first_file ? String[] : [basename(p)])
                @test readdir(raw)==(first_log ? ["donki"] : ["donki",basename(receipt)])
            end
            A.retrieve(f;raw,request=response(fresh))
            @test read(p,String)==fresh
            @test first_log || startswith(read(receipt,String),line)
            @test last(split(last(readlines(receipt)),','))==R.filehash(p)
        end
    end

    # Leave the exact journal and backups that a stopped process would leave.
    function interrupted(raw,n)
        f = only(A.sources(raw,stop))
        mkpath(dirname(f.path))
        function candidate(path,before,after)
            write(path,before)
            stage,io = mktemp(dirname(path);cleanup=false)
            write(io,after)
            close(io)
            a = A.ArchiveFile(path,stage,A.filehash(path),A.filehash(stage))
            A.keep_previous(a)
            a
        end
        pair = (candidate(f.path,old,fresh),candidate(joinpath(raw,"julia-receipts.csv"),line,line*"new\n"))
        A.begin_update(raw,A.journal(raw,f,pair))
        for a in pair[1:n]
            Base.Filesystem.rename(a.staged,a.path)
        end
        pair
    end
    for n in 0:2
        mktempdir() do raw
            pair = interrupted(raw,n)
            @test_throws "unfinished archive" A.inventory(raw,stop)
            @test_throws "rerun fetch" A.recover_update(raw,A.Source[])
            if n>0
                @test_throws "interrupted again" A.recover_update(raw,A.sources(raw,stop);
                    checkpoint=_->error("interrupted again"))
                @test A.pending(raw)
            end
            before = A.calls[]
            A.fetch(raw,stop)
            @test !A.pending(raw) && before==A.calls[]
            @test read(pair[1].path,String)==old && read(pair[2].path,String)==line
            @test all(x->!ispath(A.previous(x)) && !ispath(x.staged),pair)
            @test !ispath(joinpath(raw,".julia-fetch-lock"))
        end
    end
    mktempdir() do raw
        pair = interrupted(raw,2)
        write(pair[2].path,"unrelated update")
        @test_throws "archive changed" A.fetch(raw,stop)
        @test A.pending(raw) && read(pair[2].path,String)=="unrelated update"
        @test read(A.previous(pair[2]),String)==line && read(A.previous(pair[1]),String)==old
        @test read(pair[1].path,String)==fresh
        write(A.pending_file(raw),"invalid marker")
        @test_throws "invalid archive journal" A.fetch(raw,stop)
        @test read(A.pending_file(raw),String)=="invalid marker"
    end
    mktempdir() do raw
        A.with_fetch_lock(raw) do
            @test_throws "archive locked" A.fetch(raw,stop)
        end
        lock = joinpath(raw,".julia-fetch-lock")
        write(lock,"a foreign file")
        @test_throws "archive locked" A.fetch(raw,stop)
        @test read(lock,String)=="a foreign file"
    end
    mktempdir() do raw
        pair = interrupted(raw,2)
        step(_) = write(pair[2].path,"another writer")
        @test_throws "archive changed" A.recover_update(raw,A.sources(raw,stop);checkpoint=step)
        @test A.pending(raw) && read(pair[2].path,String)=="another writer"
        @test read(pair[1].path,String)==old && read(A.previous(pair[2]),String)==line
    end
    mktempdir() do raw
        f = only(A.sources(raw,stop))
        mkpath(dirname(f.path))
        write(f.path,old)
        receipt = joinpath(raw,"julia-receipts.csv")
        write(receipt,"short log")
        @test_throws "incomplete previous" A.retrieve(f;raw,request=response(fresh))
        @test read(receipt,String)=="short log" && read(f.path,String)==old
        if Sys.iswindows()
            # An open reader prevents Windows from replacing the final receipt.
            write(receipt,line)
            stages = Symbol[]
            open(receipt) do reader
                @test_throws Base.IOError A.retrieve(f;raw,request=response(fresh),
                    checkpoint=step->push!(stages,step))
                @test last(stages)==:source
                @test read(reader,String)==line
            end
            @test read(receipt,String)==line && read(f.path,String)==old
            @test !A.pending(raw) && readdir(raw)==["donki",basename(receipt)]
        end
    end
end

module ArchiveTables
using Dates
using ..OddsResearch
const R = OddsResearch
const C = R.C
include("julia/constant_inputs.jl")
end

@testset "A partial ICME table can still contain many valid pairs" begin
    mktempdir() do folder
        path = joinpath(folder,"icmetable2.htm")
        row = "<tr><td>2011/03/21 1530</td><td>2011/03/19 1400</td></tr>\n"
        prefix = "<TABLE>\n"*repeat(row,106)*"<tr><td>2011/03"
        write(path,prefix)
        @test length(ArchiveTables.read_icme(path))==106
        @test_throws "incomplete ICME table" ArchiveTables.read_icme(path;incoming=true)
        write(path,prefix*"/23 0100</td></TABLE>")
        @test length(ArchiveTables.read_icme(path;incoming=true))==106
    end
end
