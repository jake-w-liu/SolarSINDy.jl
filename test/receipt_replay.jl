@testset "Advancing receipt replay matches a fresh issue" begin
    mktempdir() do dir
        m = floor(T,Day)
        save(product,time,rows) = SS.save_receipt(dir,product,time,JSON.json(rows))
        function verify(t; cache=nothing)
            req = receipt_request(dir,t)
            plain = merge(forecast_snapshot(config,req),(receipts=req.receipts,))
            step = forecast_receipts(config,dir,t;cache,expected_sha256=req.receipts.sha256)
            @test step.result==plain
            @test step.cache.issued==t
            @test step.cache.wind.through==t-Minute(5)
            return step
        end
        prior = verify(m-Minute(5))
        @test prior.result.status=="withheld"
        a = save(:mag,m,wind)
        save(:plasma,m,wind)
        raw = [(time_tag=x,dst=y) for (x,y) in zip(page.hours,page.values)]
        save(:dst,m,raw)
        firststep = verify(m;cache=prior.cache)
        # At 00:00 the 22 UTC value has aged 120 minutes from its
        # start. The mature 21 UTC value ended at 22 UTC. Report
        # elapsed time since that end, not age from the hour start.
        last_end = DateTime(2017,1,2,22)
        @test m-(last_end-Hour(1))>=Minute(125)
        @test m-last_end<Minute(125)
        @test firststep.result.input.ages_minutes.dst==Dates.value(m-last_end)÷60_000==120

        # An accumulation ending a millisecond after the cutoff becomes
        # eligible at the next issue, never at this one.
        row = merge(first(wind),(time_tag=SS.stamp(m-Minute(1)+Millisecond(1)),bz_gsm=8.))
        pending = save(:mag,m+Millisecond(1),[row])
        d = save(:dst,T,raw)
        secondstep = verify(T;cache=firststep.cache)
        @test secondstep.result.input.ages_minutes.dst==65
        @test secondstep.result.input.wind_skipped>=1
        check = verify(T;cache=secondstep.cache)
        @test check.result==secondstep.result
        @test check.cache.wind.records===secondstep.cache.wind.records
        @test_throws ArgumentError forecast_receipts(config,dir,m;cache=check.cache)
        @test_throws "expected archive" forecast_receipts(config,dir,T;
            cache=check.cache,expected_sha256=prior.result.receipts.sha256)
        # A copy can be audited with the same public hash, but it has
        # no claim on the original directory's cached observations.
        mktempdir() do other
            empty_time = prior.result.issued
            @test isempty(receipt_request(other,empty_time;wind_cache=prior.cache.wind).wind)
            @test forecast_receipts(config,other,empty_time;cache=prior.cache).result==prior.result
            for file in readdir(dir)
                cp(joinpath(dir,file),joinpath(other,file))
            end
            replay() = forecast_receipts(config,other,T;cache=check.cache,
                                          expected_sha256=check.result.receipts.sha256)
            @test replay().result==check.result
            @test_throws "cached prefix" receipt_request(other,T;wind_cache=check.cache.wind)
            @test length(receipt_request(dir,T;wind_cache=check.cache.wind).wind)==1
            for file in (a.file,d.file,pending.file)
                path = joinpath(other,file)
                write(path,"[]")
                @test_throws "checksum" replay()
                write(path,read(joinpath(dir,file)))
            end
        end
        third = verify(T+Minute(5);cache=check.cache)
        @test third.result.input.wind_used>check.result.input.wind_used
        @test third.cache.wind.records["ACE"].bz[SS.HISTORY_DAYS*1440]==8.
        @test check.cache.wind.records["ACE"].bz[SS.HISTORY_DAYS*1440]<0
        @test third.cache.wind.state!==check.cache.wind.state
        # A change confined to today can reuse the midnight filters.
        stamp = SS.stamp(m+Minute(12))
        save(:plasma,T+Minute(10),[merge(row,(time_tag=stamp,))])
        save(:dst,T+Minute(15),[merge(x,(dst=x.dst-10,)) for x in raw])
        next = verify(T+Minute(15);cache=third.cache)
        @test next.cache.wind.state===third.cache.wind.state
        @test next.result.forecast!=third.result.forecast

        # Conflicting simultaneous revisions must apply together. A new
        # spacecraft, even on a late page, changes the replay source set.
        t = m+Minute(25)
        save(:mag,t,[row])
        save(:mag,t,[merge(row,(bz_gsm=4.,))])
        save(:mag,t,[merge(row,(source="DSCOVR",))])
        revised = verify(m+Minute(30);cache=next.cache)
        @test isnan(revised.cache.wind.records["ACE"].bz[SS.HISTORY_DAYS*1440])
        @test revised.cache.wind.records["DSCOVR"].bz[SS.HISTORY_DAYS*1440]==8.
        @test revised.cache.wind.state!==next.cache.wind.state
        @test verify(T;cache=firststep.cache).result==secondstep.result
        @test verify(m+Day(1);cache=revised.cache).cache.wind.origin==m-Day(45)

        # A truncated response, an added old file and a deleted file
        # must leave the previous in-memory state usable.
        later = save(:mag,t+Minute(10),[row])
        file = joinpath(dir,later.file)
        write(file,"[")
        @test_throws "checksum" forecast_receipts(config,dir,t+Minute(15);cache=revised.cache)
        rm(file)
        old = save(:plasma,m-Millisecond(1),wind)
        @test_throws "receipt set" forecast_receipts(config,dir,t+Minute(15);cache=revised.cache)
        rm(joinpath(dir,old.file))
        @test verify(m+Minute(30);cache=revised.cache).result==revised.result
        for prior_file in (a.file,d.file)
            path = joinpath(dir,prior_file)
            bytes = read(path)
            rm(path)
            @test_throws "receipt set" forecast_receipts(config,dir,t+Minute(15);cache=revised.cache)
            write(path,bytes)
        end
    end
end

@testset "Expired wind readings and expired deliveries have different dates" begin
    mktempdir() do dir
        midnight = floor(T,Day)
        begin_at = midnight-Day(SS.HISTORY_DAYS)
        save(product,receipt,rows) = SS.save_receipt(dir,product,receipt,JSON.json(rows))
        mag(t,source="ACE",value=-8.) = merge(first(wind),(time_tag=SS.stamp(t),source=source,bz_gsm=value))
        function check(t; prior=nothing)
            step = forecast_receipts(config,dir,t;cache=prior)
            req = receipt_request(dir,t)
            @test step.result==merge(forecast_snapshot(config,req),(receipts=req.receipts,))
            @test sum(step.cache.daily.accepted)==step.cache.wind.accepted
            @test sum(step.cache.daily.delivered)==step.cache.wind.accepted+step.cache.wind.skipped
            return step.cache
        end
        # The first file expires. The next two contain one old minute,
        # an identical duplicate, a conflict and one retained minute.
        earlier = mag(begin_at-Hour(1),"IMAP")
        save(:mag,begin_at-Minute(1),[earlier])
        a = mag(begin_at)
        b = mag(begin_at+Minute(1),"DSCOVR")
        r = begin_at+Hour(3)
        save(:mag,r,[earlier,a,a,b])
        save(:mag,r,[merge(b,(bz_gsm=-18.,))])
        save(:dst,r,[(time_tag=SS.stamp(begin_at+Hour(j)),dst=-20-j) for j in -2:1])
        future = begin_at+Day(1)+Hour(4)
        save(:plasma,future,[mag(future-Hour(3))])
        before = check(midnight-Minute(5))
        @test (before.wind.accepted,before.wind.skipped)==(4,3)
        @test haskey(before.wind.records,"IMAP")
        @test haskey(before.dst.values,begin_at-Hour(1))
        after = check(midnight;prior=before)
        @test (after.wind.accepted,after.wind.skipped)==(2,4)
        @test after.wind.records["ACE"].bz[1]==-8.
        @test !haskey(after.wind.records,"IMAP")
        @test isnan(after.wind.records["DSCOVR"].bz[2])
        @test after.wind.records["DSCOVR"].plasma_sent[2]
        @test all(>=(begin_at),keys(after.dst.values))
        @test all(>=(begin_at),keys(after.dst.received))
        @test haskey(after.dst.values,begin_at)
        @test haskey(before.wind.records,"IMAP")
        @test haskey(before.dst.values,begin_at-Hour(1))
        @test first(before.daily.accepted)==2

        late = midnight+Day(1)
        later = check(late;prior=after)
        @test (later.wind.accepted,later.wind.skipped)==(1,0)
        @test Set(keys(later.wind.records))==Set(["ACE"])
        @test isempty(later.dst.values) && isempty(later.dst.received)
        leap = check(late;prior=before)
        @test leap.inventory==later.inventory && leap.daily.delivered==later.daily.delivered
        # The retained archive changed across days. A cold replay must
        # include the previously missing page instead of trusting memory.
        save(:mag,future,[mag(future-Minute(2),"IMAP")])
        refresh = check(late;prior=before)
        @test haskey(refresh.wind.records,"IMAP")
        @test refresh.wind.accepted==2
        @test_throws "receipt set" forecast_receipts(config,dir,late;cache=later)
        gap = check(late+Day(SS.HISTORY_DAYS+1);prior=refresh)
        @test isempty(gap.wind.records) && isempty(gap.files)
    end
end

@testset "Only recent wind responses use the bounded delay buffer" begin
    mktempdir() do dir
        for i in 1:SS.RETAIN_PAGES+2
            SS.save_receipt(dir,:mag,T,JSON.json([windrow(7+i)]))
        end
        # Larger pages remain on the ordinary checked path.
        payload = JSON.json([windrow(6)])
        f = SS.save_receipt(dir,:plasma,T,payload*repeat(" ",SS.RETAIN_BYTES))
        file = SS.receipt_file(dir,f.file)
        @test SS.remember_wind(file,SS.RETAIN_BYTES)===file
        a = forecast_receipts(config,dir,T)
        @test length(a.cache.pending)==SS.RETAIN_PAGES
        @test sum(p.bytes for p in values(a.cache.pending))<=SS.RETAIN_BYTES
        @test !haskey(a.cache.pending,f.file)
        @test isempty(a.cache.wind.records)
        @test a.result.input.wind_used==SS.RETAIN_PAGES+3
        b = forecast_receipts(config,dir,T;cache=a.cache)
        @test b.result==a.result
        @test all(b.cache.pending[k].rows===v.rows for (k,v) in a.cache.pending)
        c = forecast_receipts(config,dir,T+Minute(5);cache=a.cache)
        fresh = receipt_request(dir,T+Minute(5))
        @test c.result==merge(forecast_snapshot(config,fresh),(receipts=fresh.receipts,))
        @test isempty(c.cache.pending)
        @test c.cache.wind.accepted==SS.RETAIN_PAGES+3
        @test length(a.cache.pending)==SS.RETAIN_PAGES
        # The raw reader bounds allocation before reading and still
        # accepts a complete response at exactly the size limit.
        raw = joinpath(dir,"bounds")
        write(raw,"")
        @test SS.receipt_body(raw)==""
        write(raw,"abc")
        @test SS.receipt_body(raw)=="abc"
        open(io->truncate(io,SS.RECEIPT_LIMIT),raw,"w")
        @test ncodeunits(SS.receipt_body(raw))==SS.RECEIPT_LIMIT
        open(io->truncate(io,SS.RECEIPT_LIMIT+1),raw,"w")
        @test_throws "oversize" SS.receipt_body(raw)
    end
end

@testset "Updating recent wind preserves earlier days and independent branches" begin
    mktempdir() do dir
        m = floor(T,Day)
        mark = m-Day(1)
        row(t,z=-6.;source="ACE") = merge(first(wind),(;time_tag=SS.stamp(t),bz_gsm=z,source))
        save(p,t,rows) = SS.save_receipt(dir,p,t,JSON.json(rows))
        function check(t,previous)
            step = forecast_receipts(config,dir,t;cache=previous)
            cold = forecast_receipts(config,dir,t)
            @test step.result==cold.result
            @test step.cache.daily.accepted==cold.cache.daily.accepted
            @test step.cache.daily.delivered==cold.cache.daily.delivered
            got,expected = step.cache.wind.records,cold.cache.wind.records
            @test keys(got)==keys(expected)
            for (name,value) in got
                @test all(k->isequal(getfield(value,k),getfield(expected[name],k)),
                          fieldnames(S.SensorRecords))
            end
            return step.cache
        end
        t = m+Hour(4)
        old = row(mark-Minute(1),-8.)
        first_day = row(mark)
        newer = row(m)
        save(:mag,t-Minute(10),[old,first_day,newer])
        save(:plasma,t-Minute(10),[first_day,newer])
        save(:dst,t-Minute(10),[(time_tag=SS.stamp(t-Hour(h)),dst=-10-h) for h in 1:6])
        # The exact split lies inside this page. A newly completed minute
        # from the same craft can reuse the unmodified overnight state.
        save(:mag,t,[first_day,row(t-Minute(6))])
        original = forecast_receipts(config,dir,t).cache
        save(:mag,t+Minute(5),[newer,row(t-Minute(1))])
        a = check(t+Minute(5),original)
        b = check(t+Minute(10),a)
        @test a.wind.records isa SS.RecentRecords
        @test b.wind.records isa SS.RecentRecords
        @test a.wind.records.prefix===b.wind.records.prefix===original.wind.records
        @test a.wind.records.tail!==b.wind.records.tail
        @test a.wind.state===b.wind.state===original.wind.state
        # A skipped issue must admit both the buffered page and a
        # previously unseen frozen page, including all conflicts.
        from_original = check(t+Minute(10),original)
        @test from_original.daily.accepted==b.daily.accepted
        # Revise a sample just inside the frozen period, then another
        # outside the short buffer, through a different spacecraft.
        save(:mag,t+Minute(15),[row(mark,1.)])
        c = check(t+Minute(15),b)
        c2 = check(t+Minute(20),c)
        @test c2.wind.state!==b.wind.state
        split = (SS.HISTORY_DAYS-1)*1440
        @test b.wind.records["ACE"].bz[split+1]==-6.
        @test c2.wind.records["ACE"].bz[split+1]==1.
        save(:mag,t+Minute(25),[newer])
        d = check(t+Minute(25),c2)
        save(:mag,t+Minute(30),[row(mark-Minute(1),4.;source="IMAP")])
        e = check(t+Minute(30),d)
        @test e.wind.records isa SS.RecentRecords
        f = check(t+Minute(35),e)
        @test f.wind.records["IMAP"].bz[split]==4.
        @test !haskey(e.wind.records,"IMAP")
        @test !haskey(original.wind.records,"IMAP")
        @test f.wind.records["ACE"].bz[split]==-8.
        @test f.wind.records["ACE"].bz[split+1]==1.
        check(m+Day(1),e)
        check(m+Day(1),f)
        @test b.wind.records["ACE"].bz[split+1]==-6.
        @test original.wind.records["ACE"].bz[split+1]==-6.
    end
end

@testset "Receipt inventories retain sorted bytes and canonical names" begin
    exact(keys,sep) = bytes2hex(SS.sha256(join(sort(collect(String,keys)),sep)))
    for names in (String[],[""],["δ","a","z","a","δ\nz"])
        before = copy(names)
        @test SS.receipt_id(names)==exact(names,"\n")
        @test SS.receipt_id((s for s in names))==exact(names,"\n")
        @test SS.receipt_id(sort(names))==exact(names,"\n")
        @test names==before
    end
    digest = repeat("a",64)
    name = "swpc-20160229T235959.999Z-mag-$digest.swpc"
    @test SS.receipt_file(".",name).received==DateTime(2016,2,29,23,59,59,999)
    for root in ("",".","/","relative/","β\nδ","C:","\\\\host\\share")
        @test SS.receipt_file(root,name).path==joinpath(root,name)
    end
    for tag in ("00000101T000000.000","20160229T240000.000",
                "20150229T235959.999","20161231T235960.000")
        @test_throws "invalid receipt timestamp" SS.receipt_file(".",replace(name,"20160229T235959.999"=>tag))
    end
    pages = SS.ReceiptPage[SS.receipt_file(root,name) for root in ("z","β\nδ","z","a")]
    for group in (SS.ReceiptPage[],pages,sort(pages;by=p->p.path))
        before = copy(group)
        @test SS.wind_cache_id(group)==exact((p.path for p in group),"\0")
        @test group==before
    end
    mktempdir() do parent
        a,b = mkdir(joinpath(parent,"first")),mkdir(joinpath(parent,"first-β"))
        current = replace(name,"20160229T235959.999"=>"20170103T000000.000")
        write(joinpath(a,current),"[]")
        write(joinpath(b,current),"[]")
        previous = Dict(current=>SS.receipt_file(realpath(a),current))
        idx = SS.receipt_index(joinpath(b,"."),DateTime(2017,1,3),nothing;previous)
        @test only(idx.pages).path==joinpath(realpath(b),current)
        @test idx.receipts.sha256==exact([current],"\n")
    end
end

@testset "Wind years stay in range before and after UTC conversion" begin
    for tag in ("0000-01-01T00:00","0000-01-01T00:00:00Z","0000-01-01T00:00:00.000Z",
                "0000-01-01T00:00:00.0000Z","0000-12-31T23:59:00-01:00",
                "0001-01-01T00:00+00:01","9999-12-31T23:59-00:01")
        @test isnothing(S.feed_time(tag))
        @test isnothing(S.record_time(tag))
        row = (source="ACE",time_tag=tag,overall_quality=0,bz_gsm=-9.)
        @test_throws ArgumentError SS.receipt_rows(:mag,JSON.json([row]))
    end
    for (tag,t) in (("0001-01-01T00:00Z",DateTime(1)),
                    ("9999-12-31T23:59Z",DateTime(9999,12,31,23,59)),
                    ("0001-01-01T00:01+00:01",DateTime(1)),
                    ("9999-12-31T23:58-00:01",DateTime(9999,12,31,23,59)))
        @test S.feed_time(tag)==S.record_time(tag)==t
        @test S.feed_time(t)==t
    end
end

@testset "The delayed cutoff seals yesterday exactly once" begin
    for earlier in (false,true)
        mktempdir() do dir
            midnight = floor(T,Day)
            start = midnight-Day(1)
            old = start-Minute(1)
            row(t,b=-9.) = merge(first(wind),(time_tag=SS.stamp(t),bz_gsm=b))
            save(p,t,x) = SS.save_receipt(dir,p,t,JSON.json(x))
            for p in (:mag,:plasma)
                save(p,start,[row(old)])
                save(p,midnight-Minute(10),[row(start),windrow.(16:145)...])
            end
            save(:dst,midnight-Minute(10),[(time_tag=h,dst=z) for (h,z) in zip(page.hours,page.values)])
            # Revise either the first minute of yesterday or its predecessor.
            # Only the former can start at the retained sensor state.
            revised = earlier ? old : start
            save(:mag,midnight,[row(revised,3.),windrow.(6:15)...])
            save(:plasma,midnight,windrow.(6:15))
            before = forecast_receipts(config,dir,midnight)
            state = before.cache.wind.state
            @test state.origin==start
            @test before.cache.wind.through==midnight-Minute(5)
            sealed = forecast_receipts(config,dir,T;cache=before.cache)
            cold = forecast_receipts(config,dir,T)
            @test sealed.result==cold.result
            @test sealed.result.status=="issued"
            @test sealed.cache.daily.accepted==cold.cache.daily.accepted
            @test sealed.cache.daily.delivered==cold.cache.daily.delivered
            w, w0 = sealed.cache.wind, cold.cache.wind
            @test (w.records isa SS.RecentRecords)==!earlier
            @test w.state.origin==midnight && w.state.bins==w0.state.bins
            @test isequal(w.prefix,w0.prefix)
            @test isequal(w.state.sensors["ACE"].measured,w0.state.sensors["ACE"].measured)
            j = SS.minutes(revised,w.origin)+1
            @test w.records["ACE"].bz[j]==3.
            @test before.cache.wind.records["ACE"].bz[j]==-9.
            @test state.origin==start
            @test forecast_receipts(config,dir,T;cache=before.cache).result==cold.result
            # A source absent at midnight needs a fresh set of checks.
            save(:mag,T+Minute(1),[merge(row(midnight),(source="IMAP",))])
            issue = T+Minute(10)
            direct = forecast_receipts(config,dir,issue)
            for cache in (sealed.cache,before.cache)
                updated = forecast_receipts(config,dir,issue;cache)
                @test updated.result==direct.result
                @test isequal(updated.cache.wind.prefix,direct.cache.wind.prefix)
                @test haskey(updated.cache.wind.state.sensors,"IMAP")
            end
        end
    end
end

@testset "Changed in-memory observations cannot inherit a verified inventory" begin
    mktempdir() do root
        dir = mkdir(joinpath(root,"receipts"))
        folder = mkdir(joinpath(root,"state"))
        m = floor(T,Day)
        raw = [(time_tag=x,dst=y) for (x,y) in zip(page.hours,page.values)]
        for (product,rows) in ((:mag,wind),(:plasma,wind),(:dst,raw))
            SS.save_receipt(dir,product,m,JSON.json(rows))
        end
        model = load_snapshot_model(;stations=nothing)
        firststep = forecast_receipts(RangeReplay(model;quiet_bias=true),dir,m)
        checkpoint = save_replay_checkpoint(firststep.replay,folder)
        expected = forecast_receipts(model,dir,T)
        expected_sha256 = expected.result.receipts.sha256
        @test !isnothing(expected.result.forecast)
        @test !isempty(firststep.cache.pending)
        @test firststep.cache===firststep.replay.cache
        # Keep the same issue, receipt filenames and delivery clock. Without
        # a content check the next forecast accepts a fabricated storm.
        h = m-Hour(3)
        value,clock = firststep.cache.dst.values[h]
        firststep.cache.dst.values[h] = (-201.,clock)
        @test_throws "cache changed in memory" forecast_receipts(model,dir,T;
            cache=firststep.cache,expected_sha256)
        @test_throws "cache changed in memory" forecast_receipts(firststep.replay,dir,m)
        @test_throws "cache changed in memory" forecast_receipts(firststep.replay,dir,T;expected_sha256)
        @test_throws "cache changed in memory" save_replay_checkpoint(firststep.replay,folder)
        restored = restore_replay(model,dir,folder,checkpoint.sha256;quiet_bias=true)
        @test restored.sha256==firststep.replay.sha256
        firststep.cache.dst.values[h] = (value,clock)
        @test forecast_receipts(firststep.replay,dir,T).result==forecast_receipts(restored,dir,T).result
        @test forecast_receipts(model,dir,T;cache=firststep.cache,expected_sha256).result==expected.result

        function reject(change,original)
            cache = deepcopy(original)
            change(cache)
            @test_throws "cache changed in memory" forecast_receipts(model,dir,cache.issued;cache)
        end
        a = firststep.cache
        @test !haskey(a.dst.received,h)
        reject(c->(c.dst.received[h]=T),a)
        reject(c->(c.daily.accepted[1]+=1),a)
        reject(c->(c.daily.delivered[end]+=1),a)
        reject(c->empty!(c.files),a)
        reject(c->empty!(first(values(c.pending)).rows),a)
        reject(c->(first(first(values(c.pending)).rows)["source"]=:ACE),a)
        reject(a) do cache
            rows = first(values(cache.pending)).rows
            push!(rows,rows)
        end
        reject(c->(first(first(values(c.pending)).rows)["bz_gsm"]=9.),a)
        b = expected.cache
        reject(c->(c.wind.records["ACE"].bz[end-1440]=9.),b)
        reject(c->push!(c.wind.positions,SS.Position(m,m,1.)),b)
        reject(c->(c.wind.prefix.bz[end]=9.),b)
        reject(c->empty!(c.wind.prefix.names),b)
        reject(c->(c.wind.state.sensors["ACE"].tail.v[end]=999.),b)
        reject(c->(c.wind.state.sensors["ACE"].checks.level=999.),b)
        reject(c->(c.wind.state.sensors["ACE"].measured.bz[end]=9.),b)
        request = receipt_request(dir,T;wind_cache=b.wind)
        changed = deepcopy(b.wind)
        changed.prefix.v[end] = 999.
        @test_throws "cache changed in memory" prepare_snapshot(model,request;wind_cache=changed)

        row = merge(first(wind),(time_tag=SS.stamp(m+Minute(1)),))
        SS.save_receipt(dir,:mag,T+Minute(1),JSON.json([row]))
        recent = forecast_receipts(model,dir,T+Minute(5);cache=b).cache
        @test length(recent.pending)==1
        c = forecast_receipts(model,dir,T+Minute(10);cache=recent).cache
        @test c.wind.records isa SS.RecentRecords
        reject(x->(x.wind.records.prefix["ACE"].bz[1]=9.),c)
        reject(x->(x.wind.records.tail["ACE"].bz[end]=9.),c)
        @test forecast_receipts(model,dir,c.issued;cache=c).result==
              forecast_receipts(model,dir,c.issued).result
    end
end
