@testset "Delayed feedback uses one mature receipt per forecast and target" begin
    mktempdir() do dir
        t0 = floor(T,Day)
        function ground(t, pairs)
            raw = [(time_tag=SS.stamp(t0+Hour(k)),dst=y) for (k,y) in pairs]
            SS.save_receipt(dir,:dst,t,JSON.json(raw))
        end
        ground(t0,[-4=>-30,-3=>-24,-2=>-16,-1=>-40,0=>-10])
        source = RangeReplay(config)
        first_step = forecast_receipts(source,dir,t0)
        before = first_step.result
        @test before.status=="issued" && before.feedback.pending==1
        @test before.feedback.widths==ntuple(_->1.,8)
        @test before.forecast==forecast_receipts(config,dir,t0).result.forecast
        @test isempty(source.pending) && isnothing(source.cache)
        base = forecast_receipts(config,dir,t0).result
        content = SS.predict_snapshot(config,prepare_snapshot(config,receipt_request(dir,t0)),ones(8))
        digest(x) = bytes2hex(SS.sha256(JSON.json((source.sha256,base.receipts.sha256,x,
            before.feedback.widths,before.feedback.learned,before.feedback.expired,1))))
        @test digest(content)==before.feedback.sha256
        modified = deepcopy(content)
        modified.forecast.hourly[1].probabilities[1] = 0.123456789
        @test digest(modified)!=before.feedback.sha256
        @test_throws "expected sequence" forecast_receipts(source,dir,t0;
            expected_replay_sha256=digest(modified))
        @test forecast_receipts(first_step.replay,dir,t0).result==before
        @test_throws ArgumentError forecast_receipts(first_step.replay,dir,t0-Minute(5))
        # An old page re-received after 125 minutes still contains
        # only an early publication of its newest hour.
        ground(t0+Minute(125),[0=>-400])
        stale = forecast_receipts(first_step.replay,dir,t0+Minute(125))
        @test all(iszero,stale.result.feedback.learned)
        @test stale.result.feedback.pending==1
        # This page carries a later hour. At its own receipt, the first
        # value is mature and the second is young.
        ground(t0+Minute(130),[0=>-400,1=>-30])
        current = forecast_receipts(stale.replay,dir,t0+Minute(130))
        @test current.result.feedback.learned==(1,0,0,0,0,0,0,0)
        @test current.result.feedback.widths[1]≈exp(.009)
        @test all(isone,current.result.feedback.widths[2:8])
        @test current.result.feedback.pending==1
        @test current.replay.pending[1].lowest == -400
        @test isinf(first_step.replay.pending[1].lowest)
        @test all(iszero,stale.replay.learned)
        @test forecast_receipts(current.replay,dir,t0+Minute(130)).result==current.result
        # The first mature value is frozen. A later, milder revision of
        # that first hour must not change the stored minimum.
        values=[-400.,-31.,-32.,-35.,-26.,-27.,-33.]
        ground(t0+Minute(485),[k=>(k==0 ? -20. : k==7 ? -11. : values[k+1]) for k=0:7])
        final = forecast_receipts(current.replay,dir,t0+Minute(485))
        @test final.result.feedback.pending==0
        @test forecast_receipts(final.replay,dir,t0+Minute(485)).result==final.result
        @test forecast_receipts(final.replay,dir,t0+Minute(490)).result.feedback.sha256!=final.replay.sha256
        @test final.result.feedback.learned==ntuple(_->1,8)
        @test all(iszero,final.result.feedback.expired)
        curve = S.RangeControl()
        for h in 1:8
            q=h==8 ? before.forecast.lowest : before.forecast.hourly[h]
            S.learn!(curve,h,q.q05_nt,q.q95_nt,h==8 ? minimum(values) : values[h])
        end
        @test collect(final.result.feedback.widths)==S.range_widths(curve)
        @test final.result.feedback.widths[end]≈exp(.009)
        ordinary = forecast_receipts(config,dir,t0+Minute(485)).result
        @test ordinary.status=="issued"
        @test !hasproperty(ordinary,:feedback)
        @test ordinary.forecast.lowest.mean_nt==final.result.forecast.lowest.mean_nt
        @test ordinary.forecast.hourly[1].q05_nt>final.result.forecast.hourly[1].q05_nt
        req = receipt_request(dir,t0+Minute(485))
        snapshot = prepare_snapshot(config,req)
        manual = S.forecast_if_current(config.model,snapshot.history,snapshot.minute;
                                       known=snapshot.known,widths=S.range_widths(curve))
        @test final.result.forecast==SS.results(manual)
        @test forecast_receipts(first_step.replay,dir,t0).result==before
        @test_throws "expected sequence" forecast_receipts(stale.replay,dir,t0+Minute(130);
            expected_replay_sha256=before.feedback.sha256)
        again = forecast_receipts(stale.replay,dir,t0+Minute(130);
            expected_sha256=current.result.receipts.sha256,
            expected_replay_sha256=current.result.feedback.sha256)
        @test again.result==current.result
        # With a missing observation, each unscored target expires once.
        gap = forecast_receipts(current.replay,dir,t0+Day(SS.HISTORY_DAYS+2))
        @test gap.result.status=="withheld" && gap.result.feedback.pending==0
        @test gap.result.feedback.learned==(1,0,0,0,0,0,0,0)
        @test gap.result.feedback.expired==(0,1,1,1,1,1,1,1)
        @test gap.result.feedback.widths==current.result.feedback.widths
        @test forecast_receipts(gap.replay,dir,t0+Day(SS.HISTORY_DAYS+3)).replay.expired==gap.replay.expired
        # An old insert can change previous scores. Require a fresh
        # replay whether or not a UTC day rolled over.
        ground(t0+Minute(45),[-3=>-12,0=>-50])
        @test_throws ArgumentError forecast_receipts(current.replay,dir,t0+Minute(135))
        @test_throws ArgumentError forecast_receipts(current.replay,dir,t0+Day(1))
    end
end

@testset "Only full UTC issues train the next forecast ranges" begin
    mktempdir() do dir
        t0=floor(T,Day)
        start=RangeReplay(load_snapshot_model(;stations=nothing))
        nothing_yet=forecast_receipts(start,dir,t0-Hour(2))
        @test nothing_yet.result.status=="withheld" && isempty(nothing_yet.replay.pending)
        save(t,p)=SS.save_receipt(dir,:dst,t,JSON.json([(time_tag=SS.stamp(t0+Hour(k)),dst=v) for (k,v) in p]))
        save(t0,[-4=>-9,-3=>-11,-2=>-14,0=>-32])
        # Two overlapping forecast windows and a subhourly issue.
        s1=forecast_receipts(nothing_yet.replay,dir,t0)
        partial=forecast_receipts(s1.replay,dir,t0+Minute(55))
        s2=forecast_receipts(partial.replay,dir,t0+Hour(1))
        @test s1.result.feedback.pending==partial.result.feedback.pending==1
        @test s2.result.feedback.pending==2
        save(t0+Minute(124),[0=>-320,1=>-35])
        early=forecast_receipts(s2.replay,dir,t0+Minute(125))
        @test all(iszero,early.replay.learned)
        save(t0+Minute(130),[0=>-320,1=>-35])
        save(t0+Minute(245),[1=>-32,2=>-35,3=>-39])
        step=forecast_receipts(early.replay,dir,t0+Minute(245))
        @test step.result.feedback.learned==(2,2,1,0,0,0,0,0)
        @test step.result.feedback.pending==2
        # A monotone issue file is enough to rebuild the state. Include
        # withheld issues in the replay hash.
        steps=(nothing_yet,s1,partial,s2,early,step)
        pinned=join([join((x.result.issued,x.result.receipts.sha256,x.result.feedback.sha256)," ")
                     for x in steps],"\n")
        out=IOBuffer()
        code=StormReceiptsCLI.execute(["replay",dir,"--adaptive"];input=IOBuffer(pinned),output=out)
        @test code==2
        @test split(chomp(String(take!(out))),'\n')==[JSON.json(x.result) for x in steps]
        wrong=replace(pinned,step.result.feedback.sha256=>"0"^64)
        @test_throws ArgumentError StormReceiptsCLI.execute(["replay",dir,"--adaptive"];
            input=IOBuffer(wrong),output=out)
        @test count(==('\n'),String(take!(out)))==length(steps)-1
    end
end
