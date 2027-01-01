@testset "First mature residuals, UTC days and the quiet correction" begin
    t = DateTime(2018,4,21,15)
    clean = (5,5,5,5)
    q = S.QuietHistory()
    delta(t; ages=clean, arrived=t) = S.quiet_shifts(q,t,ages,arrived)
    @test all(iszero,delta(t))
    @test_throws ArgumentError S.record_quiet!(q,t+Minute(5),1,2.,3.,t+Hour(2))
    @test_throws ArgumentError S.record_quiet!(q,t,0,2.,3.,t+Hour(2))
    @test_throws ArgumentError S.record_quiet!(q,t,2,2.,3.,t+Hour(1))
    @test_throws ArgumentError S.record_quiet!(q,t,1,2.,NaN,t+Hour(2))
    @test_throws ArgumentError S.record_quiet!(q,t,1,Inf,2.,t+Hour(2))
    @test_throws ArgumentError delta(t;arrived=t+Minute(1))
    @test_throws ArgumentError delta(t;arrived=t-Day(61))
    @test all(iszero,delta(t))
    S.record_quiet!(q,t,1,3.,-5.,t+Hour(3))
    @test_throws ArgumentError delta(t+Hour(2))
    @test_throws ArgumentError S.record_quiet!(q,t,1,3.,-7.,t+Hour(4))
    @test_throws ArgumentError S.record_quiet!(q,t,2,1.,-1.,t+Hour(2))
    S.record_quiet!(q,t,2,3.,500.,t+Hour(4))
    S.record_quiet!(q,t+Hour(1),1,0.,-99.,t+Hour(4))
    a = floor(t,Day)+Day(6)+Hour(9)
    @test all(iszero,delta(a-Minute(1)))
    @test delta(a)[1:2]==(-26/506,18sqrt(2)/505)
    @test all(iszero,delta(a)[3:end])
    cap = 5S.AGE_LIMIT_BINS
    for (ages,days) in (((cap,5,5,5),21),((5,cap,5,5),21),
                        ((5,5,cap,5),6),((5,5,5,cap),6))
        @test all(iszero,delta(a+Day(days)-Minute(1);ages))
        @test delta(a+Day(days);ages)==delta(a)
    end
    @test all(iszero,delta(a;arrived=a-Day(5)-Minute(1)))
    @test delta(a+Day(60)-Minute(1))==delta(a)
    @test all(iszero,delta(a+Day(60)))
    S.record_quiet!(q,t+Day(88),1,3.,2.,t+Day(89))
    @test delta(a+Day(88))[1]==-1/505
    @test_throws ArgumentError S.record_quiet!(q,t,1,1.,2.,t+Day(89))
    t1=DateTime(2018,12,10)
    S.record_quiet!(q,t1,1,3.,-1.,t1+Hour(2))
    @test delta(DateTime(2018,12,31))[1]==-4/505
    @test all(iszero,delta(DateTime(2019)))
    # Independently sum the last sixty complete issue days. This also
    # checks ring reuse and lead-dependent saturation across a leap day.
    past = Tuple{DateTime,Int,Float64}[]
    start = DateTime(2020)
    for j in 0:24*140
        issued = start+Hour(j)
        for k in 1:7
            mod(3j+k,11)==0 && continue
            observed = k==1 ? -60. : 20cos(j/130+k)
            S.record_quiet!(q,issued,k,1.,observed,issued+Hour(9))
            push!(past,(issued,k,observed-1))
        end
        j%32==0 || continue
        now=issued+Hour(9)
        for (age,gap) in ((clean,5),((cap,5,5,5),26))
            b = floor(now-Day(gap)-Hour(9),Day)
            shift = delta(now;ages=age)
            for k in 1:7
                v = [clamp(e,-18sqrt(k),18sqrt(k)) for (t0,h,e) in past if h==k && b-Day(60)<=t0<b]
                @test shift[k]≈clamp(sum(v)/(504+length(v)),-2.5sqrt(k),2.5sqrt(k)) atol=1.e-11
            end
        end
    end
    @test delta(start+Day(141))[1]==-2.5

    raw = [fill(-20.,7); -40.]
    shifts = ntuple(k->-sqrt(k),7)
    function adjusted(data=raw;level=-20.,driver=.2,ages=clean,spread=ones(7))
        p = copy(data)
        S.quiet_point!(p,raw[1:7],spread,level,driver,ages,shifts)
        p
    end
    @test adjusted()[1]≈-20-.9/(1+1/12.25)
    @test adjusted(;spread=fill(NaN,7))[1]≈-20.9
    @test adjusted(;driver=2.)==adjusted(;level=-50.)==raw
    @test adjusted()[1] < adjusted(;ages=(65,65,65,65))[1] < raw[1]
    @test adjusted()[end]==raw[end]
    @test adjusted(fill(-20.,8))[end]==minimum(adjusted()[1:7])
    @test adjusted([fill(-20.,6);-50.;-50.])==[fill(-20.,6);-50.;-50.]
end

@testset "A late Dst page cannot enter a simulated earlier inventory" begin
    q=S.QuietHistory()
    t=DateTime(2015,4,1)
    at=t+Day(22)
    before=at-Day(10)
    ages=(5,5,5,5)
    S.record_quiet!(q,t,1,0.,-20.,at-Hour(2))
    @test S.quiet_shifts(q,at,ages)[1]==-18/505
    @test_throws ArgumentError S.quiet_shifts(q,at,ages,before)
    @test_throws ArgumentError S.QuietRequest(q,before)
end

@testset "The quiet correction learns the unadjusted fit once" begin
    mktempdir() do dir
        cfg = load_snapshot_model(;stations=nothing)
        @test_throws ArgumentError RangeReplay(load_snapshot_model(nothing;stations=nothing);quiet_bias=true)
        @test_throws ArgumentError StormReceiptsCLI.execute(["replay",dir,"--quiet-bias"];input=IOBuffer())
        t0 = floor(T,Day)
        function page(t, hours)
            rows = [(time_tag=SS.stamp(t0+Hour(k)),dst=v) for (k,v) in hours]
            SS.save_receipt(dir,:dst,t,JSON.json(rows))
        end
        page(t0,[-4=>-3,-3=>0,-2=>1])
        a = RangeReplay(cfg;quiet_bias=true)
        b = RangeReplay(cfg)
        @test a.sha256!=b.sha256
        first = forecast_receipts(a,dir,t0)
        fixed = forecast_receipts(b,dir,t0)
        @test first.result.forecast==fixed.result.forecast
        @test !hasproperty(fixed.result.feedback,:quiet_shifts_nt)
        @test isnothing(fixed.replay.quiet) && isnothing(only(fixed.replay.pending).raw)
        @test endswith(first.result.identity,"+quiet-bias")
        @test all(iszero,first.result.feedback.quiet_shifts_nt)
        raw = only(first.replay.pending).raw
        @test all(isfinite,raw) && all(raw .== Float32.(raw))
        @test all(abs(raw[k]-first.result.forecast.hourly[k].mean_nt)<.001 for k in 1:7)
        @test forecast_receipts(first.replay,dir,t0).result==first.result
        page(t0+Minute(124),[0=>-400])
        too_early = forecast_receipts(first.replay,dir,t0+Minute(125))
        @test all(iszero,too_early.replay.quiet.hours)
        # An old page with no newer entry remains provisional, even if
        # received after the target would normally have matured.
        page(t0+Minute(129),[0=>-50])
        @test_throws "five-minute" forecast_receipts(too_early.replay,dir,t0+Minute(129))
        old_page = forecast_receipts(too_early.replay,dir,t0+Minute(130))
        @test all(iszero,old_page.replay.quiet.hours)
        @test old_page.result.feedback.pending==1
        page(t0+Minute(135),[0=>-50,1=>-8])
        @test_throws ArgumentError forecast_receipts(old_page.replay,dir,t0+Minute(135);
            expected_replay_sha256=first.replay.sha256)
        @test all(iszero,too_early.replay.quiet.hours)
        @test all(iszero,old_page.replay.quiet.hours)
        learned = forecast_receipts(old_page.replay,dir,t0+Minute(135))
        @test sum(count_ones,learned.replay.quiet.hours)==1
        @test sum(learned.replay.quiet.totals)==clamp(-50-raw[1],-18.,18.)
        @test all(iszero,first.replay.quiet.hours)
        page(t0+Minute(485),[k=>(k==0 ? 40 : -7) for k in 0:7])
        late = forecast_receipts(learned.replay,dir,t0+Minute(485))
        @test late.result.feedback.pending==0
        @test sum(count_ones,late.replay.quiet.hours)==7
        @test sum(count_ones,learned.replay.quiet.hours)==1
        sealed = late.replay.quiet
        @test sum(sealed.totals[1,:])==clamp(-50-raw[1],-18.,18.)
        empty_day = forecast_receipts(late.replay,dir,t0+Day(2))
        @test empty_day.result.status=="withheld"
        @test isnothing(empty_day.result.feedback.quiet_shifts_nt)
        @test empty_day.replay.pending==late.replay.pending
        @test forecast_receipts(empty_day.replay,dir,t0+Day(2)).result==empty_day.result
        # With wind missing the first eligible day ends after 26 days
        # and the extra nine hours. Earlier forecasts cannot use it.
        t = t0+Day(27)+Hour(9)
        j = 27*24+9
        page(t-Minute(5),[j-5=>0,j-4=>0,j-3=>0])
        held = forecast_receipts(empty_day.replay,dir,t-Minute(5))
        @test all(iszero,held.result.feedback.quiet_shifts_nt)
        @test isempty(held.replay.pending)
        step = forecast_receipts(held.replay,dir,t)
        predicted = step.result.forecast
        shifts = step.result.feedback.quiet_shifts_nt
        @test shifts==ntuple(k->clamp((k==1 ? -50 : -7)-raw[k],-18sqrt(k),18sqrt(k))/505,7)
        plain = SS.predict_snapshot(cfg,prepare_snapshot(cfg,receipt_request(dir,t)),
                                    collect(step.result.feedback.widths))
        @test predicted.hourly[1].mean_nt < plain.forecast.hourly[1].mean_nt
        @test only(step.replay.pending).raw[1]≈plain.forecast.hourly[1].mean_nt atol=.001
        for (x,y) in zip([predicted.hourly;predicted.lowest],[plain.forecast.hourly;plain.forecast.lowest])
            @test x.probabilities==y.probabilities
            @test (x.q05_nt,x.q50_nt,x.q95_nt)==(y.q05_nt,y.q50_nt,y.q95_nt)
            @test all(v->(x.mean_nt<=v)==(y.mean_nt<=v),S.QUIET_LIMITS)
        end
        @test forecast_receipts(step.replay,dir,t).result==step.result
        # The digest binds both the forecasts and the summary. Mutating
        # a copied state in an unused slot must also invalidate a retry.
        changed = deepcopy(step.replay)
        changed.quiet.totals[1,1] += 1
        @test_throws ArgumentError forecast_receipts(changed,dir,t)
        @test forecast_receipts(step.replay,dir,t).result==step.result
        steps = (first,too_early,old_page,learned,late,empty_day,held,step)
        pinned = join([join((x.result.issued,x.result.receipts.sha256,x.result.feedback.sha256)," ")
                       for x in steps],"\n")
        out = IOBuffer()
        argv = ["replay",dir,"--adaptive","--quiet-bias"]
        @test StormReceiptsCLI.execute(argv;input=IOBuffer(pinned),output=out)==2
        @test split(chomp(String(take!(out))),'\n')==[JSON.json(x.result) for x in steps]
        @test_throws ArgumentError StormReceiptsCLI.execute(argv[1:3];input=IOBuffer(pinned),output=out)
    end
end
