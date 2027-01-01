# Use only synthetic provider responses. Each endpoint owns its receipt.
function receive60(root,product,t,body; status=200, start=t-Millisecond(1))
    bytes = body isa String ? collect(codeunits(body)) : body
    stamps = [start,t]
    function getpage(url;response_stream,request_timeout,max_decompressed_size,kw...)
        @test url==SS.RECEIPT_PRODUCTS[product]
        @test request_timeout>0 && max_decompressed_size==length(response_stream)
        @test !kw[:redirect] && kw[:retries]==0
        resize!(response_stream,length(bytes))
        copyto!(response_stream,bytes)
        return (;status,body=response_stream)
    end
    return capture_receipt(root,product; http_get=getpage,clock=()->popfirst!(stamps))
end

@testset "Trailing separators cannot turn a symlink into a receipt directory" begin
    mktempdir() do parent
        dir = mkdir(joinpath(parent,"source"))
        @test SS.receipt_folder(dir)==SS.receipt_folder(joinpath(dir,"."))
        if !Sys.iswindows()
            link = joinpath(parent,"link")
            symlink(dir,link)
            for path in (link,link*"/",joinpath(link,"."))
                @test_throws "local receipt directory" receipt_request(path,T)
                @test_throws "local receipt directory" receive60(path,:dst,T,"[]")
            end
            @test isempty(readdir(dir))
        end
    end
end

@testset "Each archived response is available at its own UTC receipt" begin
    mktempdir() do dir
        m = floor(T,Day)
        dst = JSON.json([(time_tag=h,dst=v) for (h,v) in zip(page.hours,page.values)])
        data = JSON.json(wind)
        @test forecast_snapshot(config,receipt_request(dir,T)).status=="withheld"
        r = receive60(dir,:mag,m,data)
        @test r.product==:mag && r.received==SS.stamp(m) && r.bytes==ncodeunits(data)
        @test read(joinpath(dir,r.file),String)==data
        @test receive60(dir,:mag,m,data)==r
        @test readdir(dir)==[r.file]
        p = receive60(dir,:plasma,m,data)
        @test r.digest!=p.digest
        d = receive60(dir,:dst,T,dst)
        @test length(readdir(dir))==3
        req = receipt_request(dir,T)
        @test length(req.wind)==2 && length(req.dst)==1
        @test req.receipts.count==3 && length(req.receipts.sha256)==64
        @test req.receipts==receipt_request(dir,T;expected_sha256=req.receipts.sha256).receipts
        @test isempty(receipt_request(dir,m).dst)
        baseline = forecast_snapshot(config,full)
        @test baseline.status=="issued"
        @test forecast_snapshot(config,req)==baseline
        cache = prepare_wind_cache(Date(T),req.wind;through=Date(T))
        cached() = forecast_snapshot(config,receipt_request(dir,T;wind_cache=cache);wind_cache=cache)
        @test cached()==baseline
        # The indexed request no longer carries the frozen pages.
        indexed = receipt_request(dir,T;wind_cache=cache)
        @test isempty(indexed.wind)
        @test_throws "wind cache passed" prepare_snapshot(config,indexed)
        @test_throws "wind cache passed" prepare_snapshot(config,Dict(pairs(indexed)))
        other = prepare_wind_cache(Date(T),SS.ReceiptPage[];through=Date(T))
        @test_throws "wind cache passed" forecast_snapshot(config,indexed;wind_cache=other)
        packet = Dict(string(k)=>v for (k,v) in pairs(indexed))
        @test_throws "wind cache passed" prepare_snapshot(config,packet;wind_cache=other)
        @test_throws "wind cache passed" prepare_snapshot(config,req;wind_cache=other)
        # Empty prefixes can agree even when the boundaries differ.
        early = prepare_wind_cache(Date(T),SS.ReceiptPage[];through=Date(T)-Day(1))
        earlier = prepare_wind_cache(Date(T),SS.ReceiptPage[];through=Date(T)-Day(2))
        suffix = receipt_request(dir,T;wind_cache=early)
        @test early.receipt_prefix==earlier.receipt_prefix
        @test_throws "wind cache passed" prepare_snapshot(config,suffix;wind_cache=earlier)
        # Same magnetic vector in the next response, with reversed Bz.
        changed = [merge(x,(bz_gsm=-x.bz_gsm,)) for x in wind]
        c = receive60(dir,:mag,T-Millisecond(1),JSON.json(changed))
        @test forecast_snapshot(config,req)==baseline
        @test_throws "expected archive" receipt_request(dir,T;expected_sha256=req.receipts.sha256)
        reply = forecast_snapshot(config,receipt_request(dir,T))
        @test reply==cached()
        @test reply.forecast!=baseline.forecast
        @test reply.forecast==forecast_snapshot(config,
            merge(full,(wind=[merge(feed,(mag=changed,))],))).forecast
        # A future file cannot alter the prior issue, even when corrupted.
        future = receive60(dir,:dst,T+Millisecond(1),dst)
        write(joinpath(dir,future.file),"truncated")
        @test forecast_snapshot(config,receipt_request(dir,T))==reply
        @test_throws "checksum" receipt_request(dir,T+Minute(5))
        @test_throws "already exists" receive60(dir,:dst,T+Millisecond(1),dst)
        @test read(joinpath(dir,future.file),String)=="truncated"
        # Both a retimed response and a changed body must fail before use.
        original = joinpath(dir,c.file)
        renamed = replace(c.file,"000459.999Z"=>"000459.998Z")
        @test renamed!=c.file
        cp(original,joinpath(dir,renamed))
        @test_throws "checksum" prepare_snapshot(config,receipt_request(dir,T))
        rm(joinpath(dir,renamed))
        write(original,"[]")
        @test_throws "checksum" prepare_snapshot(config,receipt_request(dir,T))
        @test_throws "checksum" cached()
        rm(original)
        @test forecast_snapshot(config,receipt_request(dir,T))==baseline
        @test readdir(dir)==sort([r.file,p.file,d.file,future.file])
        # Backfilled data dated inside a frozen prefix invalidates the cache.
        prior = receive60(dir,:mag,m-Millisecond(5),data)
        @test_throws "cached prefix" cached()
        rm(joinpath(dir,prior.file))
        @test cached()==baseline
        rm(joinpath(dir,p.file))
        @test_throws "cached prefix" cached()
        @test_throws "expected archive" receipt_request(dir,T;expected_sha256=req.receipts.sha256)
    end
end

@testset "A transport can retain and reuse its own response bytes" begin
    mktempdir() do dir
        data = JSON.json([(time_tag="2017-01-02T22:00:00Z",dst=-44)])
        bytes = collect(codeunits(data))
        fetch(url;kw...) = (;status=200,body=bytes)
        getcopy() = capture_receipt(dir,:dst;http_get=fetch,clock=()->T)
        firstcopy = getcopy()
        @test bytes==codeunits(data)
        @test getcopy()==firstcopy
        @test read(joinpath(dir,firstcopy.file))==bytes
        bad = "[{}]"
        bytes = collect(codeunits(bad))
        @test_throws "no valid measurements" getcopy()
        @test bytes==codeunits(bad)
        @test readdir(dir)==[firstcopy.file]
    end
end

@testset "Incomplete or invalid transfers cannot publish a receipt" begin
    mktempdir() do dir
        function offline(url;kw...)
            error("transfer interrupted")
        end
        @test_throws "interrupted" capture_receipt(dir,:mag;http_get=offline)
        @test_throws ArgumentError capture_receipt(dir,:other;http_get=offline)
        @test_throws ArgumentError capture_receipt("",:dst;http_get=offline)
        @test_throws "HTTP status" receive60(dir,:mag,T,"[]";status=503)
        @test_throws "HTTP status" receive60(dir,:mag,T,"[]";status=206)
        @test_throws "backwards" receive60(dir,:mag,T,"[]";start=T+Millisecond(5))
        @test_throws "UTF-8" receive60(dir,:mag,T,UInt8[0xff])
        @test_throws "nonempty" receive60(dir,:dst,T,"[]")
        @test_throws "schema" receive60(dir,:mag,T,"[{}]")
        @test_throws "schema" receive60(dir,:plasma,T,"[1]")
        @test_throws "hour starts" receive60(dir,:dst,T,JSON.json([(time_tag=SS.stamp(T),dst=-5)]))
        @test_throws JSON.DuplicateKeyError receive60(dir,:mag,T,"[{\"k\":true,\"k\":false}]")
        # All fields would be usable with a last-key-wins JSON parser.
        row = replace(JSON.json(first(wind)),"\"bt\":"=>"\"bt\":0,\"bt\":")
        @test_throws JSON.DuplicateKeyError receive60(dir,:mag,T,"[$row]")
        @test_throws ArgumentError receipt_request(dir,T+Millisecond(1))
        @test isempty(readdir(dir))
        write(joinpath(dir,"interrupted.tmp"),"interrupted")
        @test isempty(receipt_request(dir,T).wind)
        write(joinpath(dir,"corrupt.swpc"),"truncated")
        @test_throws "unrecognized" receipt_request(dir,T)
    end
end

@testset "Both Dst readers use the declared legacy columns" begin
    t = "2017-01-02 22:00:00"
    expected = ([DateTime(2017,1,2,22)],[-105.0])
    for rows in ([(time_tag="2017-01-02T22:00:00Z",dst=-105)],[[t,"-105"]],
                 [["time_tag","dst"],[t,"-105"]],[["time_tag","quality","Dst"],[t,0,-105]],
                 [["dst","time_tag"],[-105,t]],[["bad","-2"],[t,"-105"]])
        body = JSON.json(rows)
        @test SolarSINDy._swpc_dst_rows(JSON.parse(body))==expected
        @test Tuple(SS.receipt_rows(:dst,body))==expected
    end
    for rows in ([["time_tag","bt"],[t,39]],[["time_tag","dst","Dst"],[t,0,-105]],
                 [["time_tag","time_tag","dst"],[t,t,-105]],[["quality","bt"],[t,39]],
                 [["time_tag","dst"],[t,0,-105]],[[t,0,-105]],[[t,-105],["time_tag","dst"]])
        body = JSON.json(rows)
        @test_throws ArgumentError SolarSINDy._swpc_dst_rows(JSON.parse(body))
        @test_throws ArgumentError SS.receipt_rows(:dst,body)
    end
end

@testset "Every usable Dst receipt tag starts its UTC hour" begin
    h = "2017-01-02T22:00:00"
    whole = (time_tag=h*"Z",dst=-44)
    partial = (time_tag="2017-01-02T22:37:00Z",dst=-44)
    mktempdir() do dir
        for rows in ([whole,partial],[partial,whole],[[whole.time_tag,-44],[partial.time_tag,-44]])
            @test_throws "hour starts" receive60(dir,:dst,T,JSON.json(rows))
        end
        for suffix in (".001Z",".0001Z",".0000001")
            @test_throws "hour starts" receive60(dir,:dst,T,JSON.json([(time_tag=h*suffix,dst=-44)]))
        end
        @test isempty(readdir(dir))
        body = JSON.json([whole,(time_tag=h*".000000Z",dst=-44)])
        receive60(dir,:dst,T,body)
        dst = only(receipt_request(dir,T).dst)
        @test dst.hours==[DateTime(2017,1,2,22)] && dst.values==[-44.0]
        # The general SWPC decoder still accepts subhour measurements.
        @test first(SolarSINDy._swpc_dst_rows(JSON.parse(JSON.json([partial]))))==[DateTime(2017,1,2,22,37)]
    end
end

include(joinpath(@__DIR__,"..","examples","storm_receipts.jl"))

@testset "An archived wind prefix cannot include extra ACE positions" begin
    mktempdir() do dir
        origin = floor(T,Day)-Day(SS.HISTORY_DAYS)
        h = origin+Hour(6)
        rows = [(time_tag=SS.stamp(h+Minute(k)),source="ACE",overall_quality=0,
                 bx_gsm=6.,by_gsm=5.,bz_gsm=-12.0-k/33,bt=14.5+k/33) for k in 0:9]
        receive60(dir,:mag,h+Minute(20),JSON.json(rows))
        files = receipt_request(dir,T).wind
        through = Date(origin)+Day(1)
        plain = prepare_wind_cache(Date(T),files;through)
        positions = [(hour=h,received=h,latitude_deg=7.5)]
        rotated = prepare_wind_cache(Date(T),files;through,ace_positions=positions)
        @test plain.accepted==rotated.accepted==10
        @test plain.receipt_prefix==rotated.receipt_prefix
        @test !isequal(plain.prefix.bz,rotated.prefix.bz)
        indexed = receipt_request(dir,T;wind_cache=plain)
        @test_throws "ACE positions" receipt_request(dir,T;wind_cache=rotated)
        @test_throws "ACE positions" prepare_snapshot(config,indexed;wind_cache=rotated)
    end
end

@testset "Command line issue, replay and missing products" begin
    run = StormReceiptsCLI.execute
    @test run(["--help"];output=IOBuffer())==0
    @test_throws ArgumentError run(["capture","wrong","sun"])
    @test_throws ArgumentError run(["forecast","missing"])
    mktempdir() do dir
        outputs = IOBuffer()
        args = ["forecast",dir,SS.stamp(T)]
        @test run(args;output=outputs)==2
        absent = JSON.parse(String(take!(outputs)))
        @test absent.status=="withheld" && iszero(absent.receipts.count)
        function transfer(path,product)
            t = floor(T,Day)
            data = product===:dst ? [(time_tag=x,dst=y) for (x,y) in zip(page.hours,page.values)] : wind
            return receive60(path,product,t,JSON.json(data))
        end
        # Plasma alone supplies neither a magnetic field nor a ground
        # anchor. Either a current field or a mature Dst is sufficient.
        for product in (:plasma,:mag,:dst)
            mktempdir() do single
                transfer(single,product)
                code = product===:plasma ? 2 : 0
                @test run(["forecast",single,SS.stamp(T)];output=outputs)==code
                result = JSON.parse(String(take!(outputs)))
                @test result.status==(code==2 ? "withheld" : "issued")
                @test result.input.ages_minutes.field===(product===:mag ? 5 : nothing)
                @test result.input.ages_minutes.plasma===(product===:plasma ? 5 : nothing)
                # The midnight receipt preceded maturity of the 22 UTC
                # hour by five minutes. Age is measured from the end of
                # the last mature hour (21 UTC) to the 00:05 issue.
                @test result.input.ages_minutes.dst===(product===:dst ? 125 : nothing)
                if product===:dst
                    data = JSON.json([(time_tag=x,dst=y) for (x,y) in zip(page.hours,page.values)])
                    receive60(single,:dst,T-Millisecond(1),data)
                    @test run(["forecast",single,SS.stamp(T)];output=outputs)==0
                    early = JSON.parse(String(take!(outputs)))
                    @test early.input.ages_minutes.dst==125
                    receive60(single,:dst,T,data)
                    @test run(["forecast",single,SS.stamp(T)];output=outputs)==0
                    mature = JSON.parse(String(take!(outputs)))
                    @test mature.input.ages_minutes.dst==65
                    @test mature.forecast!=early.forecast
                end
                @test (result.forecast===nothing)==(code==2)
            end
        end
        for product in ("mag","plasma","dst")
            @test run(["capture",dir,product];capture=transfer,output=outputs)==0
            row = JSON.parse(String(take!(outputs)))
            @test row.product==product && isfile(joinpath(dir,row.file))
            if product!="dst"
                @test run(args;output=outputs)==0
                result = JSON.parse(String(take!(outputs)))
                @test result.status=="issued"
                @test result.input.sources.field=="ACE"
                @test result.input.ages_minutes.dst===nothing
                @test result.input.ages_minutes.plasma===(product=="mag" ? nothing : 5)
            end
        end
        @test run(args;output=outputs)==0
        result = String(take!(outputs))
        issued = JSON.parse(result)
        @test issued.status=="issued" && issued.receipts.count==3
        @test run([args;issued.receipts.sha256];output=outputs)==0
        @test String(take!(outputs))==result
        @test_throws "expected archive" run([args;absent.receipts.sha256];output=outputs)
        @test isempty(take!(outputs))
    end
end

@testset "Offline issue stream and exit status" begin
    mktempdir() do dir
        run = StormReceiptsCLI.execute
        args = ["replay",dir]
        out = IOBuffer()
        call(s) = run(args;input=IOBuffer(s),output=out)
        @test_throws ArgumentError call("")
        @test_throws ArgumentError call("a b c\n")
        @test_throws ArgumentError call("$(SS.stamp(T+Minute(1)))\n")
        @test isempty(take!(out))
        m = floor(T,Day)
        t = T+Minute(5)
        SS.save_receipt(dir,:mag,T,JSON.json(wind))
        ids = receipt_request(dir,T).receipts.sha256
        @test call("$(SS.stamp(m))\n$(SS.stamp(T)) $ids\n$(SS.stamp(t))")==2
        lines = readlines(IOBuffer(take!(out)))
        @test length(lines)==3
        @test [JSON.parse(s).status for s in lines]==["withheld","issued","issued"]
        for (i,issue) in enumerate((m,T,t))
            @test run(["forecast",dir,SS.stamp(issue)];output=out)==(i==1 ? 2 : 0)
            @test String(take!(out))==lines[i]*"\n"
        end
        @test call("$(SS.stamp(T))\n$(SS.stamp(t))\n")==0
        @test readlines(IOBuffer(take!(out)))==lines[2:3]
        @test_throws "expected archive" call("$(SS.stamp(T))\n$(SS.stamp(t)) wrong\n")
        @test readlines(IOBuffer(take!(out)))==lines[2:2]
        @test_throws "backwards" call("$(SS.stamp(t))\n$(SS.stamp(T))")
        @test readlines(IOBuffer(take!(out)))==lines[3:3]
    end
end

@testset "A sub-millisecond receipt never enters the preceding issue" begin
    m = DateTime(2017,3,1)
    epoch = Int(datetime2unix(m))
    tick(us) = Libc.TimeVal(epoch+fld(us,1_000_000),mod(us,1_000_000))
    record(tag; source="ACE") = (;time_tag=tag,source,overall_quality=0,bz_gsm=-12.,proton_speed=530.)
    body(tag; kw...) = JSON.json([record(tag;kw...)])
    archive(us) = SS.receipt_stamp(SS.capture_instant(tick(us)),:dst,())
    @test SS.capture_instant(tick(-400))==(m-Millisecond(1),600)
    @test archive(-400)==m-Millisecond(1)
    @test archive(0)==m
    @test archive(1)==archive(999)==archive(1000)==m+Millisecond(1)
    @test archive(60_000_400)==m+Minute(1)
    @test archive(300_000_400)==m+Minute(5)+Millisecond(1)
    # Float seconds can also push an exact millisecond back by one.
    early = DateTime(2004,1,20)
    sample = Libc.TimeVal(Int(datetime2unix(early)),1000)
    @test SS.capture_instant(sample)==(early+Millisecond(1),0)
    mktempdir() do dir
        save(p,us,text) = receive60(dir,p,tick(us),text;start=tick(us-1))
        # The old conversion of epoch + 0.000400 seconds to a millisecond
        # timestamp placed this receipt at midnight, before it finished.
        text = body("2017-03-01T05:29:00.0004000+05:30")
        r = save(:mag,400,text)
        @test r.received==SS.stamp(m+Millisecond(1))
        @test read(joinpath(dir,r.file),String)==text
        @test receipt_request(dir,m).receipts.count==0
        @test receipt_request(dir,m+Minute(5)).receipts.count==1
        @test_throws "backwards" receive60(dir,:mag,tick(400),text;start=tick(401))
        for product in (:mag,:plasma), suffix in (".0004001Z",".001Z")
            @test_throws "incomplete wind minute" save(product,400,body("2017-02-28T23:59:00"*suffix))
        end
        @test readdir(dir)==[r.file]
        # A later tag cannot be admitted even with the rounded timestamp.
        save(:plasma,400,body("2017-02-28T23:59:00.0010001Z"))
        # Rounding all times up would also admit this unfinished minute.
        save(:plasma,-400,body("2017-02-28T23:59:00Z"))
        req = receipt_request(dir,m+Minute(10))
        _, counts = SS.wind_records(req.wind,m-Minute(5),m+Minute(10),SS.S.known_at(15))
        @test counts==(accepted=1,skipped=2)
        # A caller-supplied exact timestamp retains its v1 key and time.
        old = receive60(dir,:mag,m,text)
        @test old.digest==SS.receipt_key(:mag,m,text)
        @test only(filter(p->p.product===:mag,receipt_request(dir,m).wind)).received==m
    end
end

@testset "Large pages reject every duplicate, including keys the reader does not use" begin
    mktempdir() do dir
        row = JSON.json((source="ACE",time_tag=SS.stamp(T),overall_quality=0,bz_gsm=-7.,
                         units="B: nT",unread="µ",other=true))
        prefix = "[" * repeat(row * ",",128)
        body(part) = prefix * part * "]"
        @test sizeof(prefix) > 8192
        page = body(row)
        strict(s) = JSON.parse(s; allownan=true,duplicate_keys=:error)
        @test SS.same_member_count(strict(page),page)
        @test SS.receipt_rows(:mag,page)==strict(page)
        for extra in (raw"""{"a":["ü:a",{"a":4}]}""",JSON.json((a="x\":y",s="\\")),
                      raw"""{"a:b":5,"c:d":1}""", "null", "[1,true]")
            s = body(extra)
            @test isequal(SS.receipt_rows(:mag,s),strict(s))
        end
        for extra in (chop(row) * ""","unread":"µ"}""",
                      chop(row) * ""","time_tag":"x"}""",
                      raw"""{"a":1,"\u0061":2}""",
                      raw"""{"":false,"":0}""",
                      raw"""{"a":[{"s:t":1,"s:t":1}]}""",
                      "{\"x:\\\"\":2,\"x:\\\"\":3}")
            s = body(extra)
            @test !SS.same_member_count(JSON.parse(s),s)
            @test_throws JSON.DuplicateKeyError SS.receipt_rows(:mag,s)
            @test_throws JSON.DuplicateKeyError receive60(dir,:mag,T,s)
        end
        @test isempty(readdir(dir))
    end
end
