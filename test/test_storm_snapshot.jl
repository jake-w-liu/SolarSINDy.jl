module SnapshotTests
using Test, Dates, Random, SolarSINDy
using SolarSINDy.StormSnapshots
import JSON
include(joinpath(@__DIR__,"..","examples","storm_snapshot.jl"))
const SS = SolarSINDy.StormSnapshots
const S = SolarSINDy.StormForecaster
const D = SolarSINDy.DstNow
const cli = StormSnapshotCLI
const config = load_snapshot_model()
const T = DateTime(2017,1,3,0,5)
const base = (schema=SS.SCHEMA, issued=SS.stamp(T))
const page = (received=base.issued, hours=[SS.stamp(T-Minute(k)) for k in 5:60:240],
              values=[-20.,-25.,-35.,-32.])

function windrow(k)
    return (time_tag=SS.stamp(T-Minute(k)), source="ACE", bz_gsm=-10.01-.001*k,
            by_gsm=1., bx_gsm=.5, bt=10.5, proton_speed=475.0+.01*k, proton_density=8.0+.001*k,
            proton_temperature=102823., overall_quality=0)
end

const wind = windrow.(6:126)
const feed = (received=base.issued, mag=wind, plasma=wind)
const full = merge(base,(dst=[page], wind=[feed]))

@testset "Simultaneous Dst pages retain their own maturity clocks" begin
    t = DateTime(2016,3,1,0,5)
    h = t-Minute(125)
    delayed = (received=t,hours=[h],values=[-150.])
    other = (received=t,hours=[h+Hour(1)],values=[-4.])
    both = (received=t,hours=[h,h+Hour(1)],values=[-150.,-4.])
    early = merge(both,(received=t-Millisecond(1),))
    changed = merge(delayed,(values=[-120.],))
    packet(pages; issued=t) = (; schema=SS.SCHEMA,issued,dst=pages)
    read_pages(pages) = SS.quicklook(pages,DateTime(2016,2,29),t)
    for pages in ([other,delayed],[delayed,other,delayed])
        q = read_pages(pages)
        @test q.values[h] == (-150.,h+Minute(95))
        @test D.received_at(q,h) == t
        @test SS.forecast_snapshot(config,packet(pages)).status == "withheld"
    end
    # A re-download cannot turn a provisional value into an observation.
    for pages in ([other,delayed,early],[early,delayed,other])
        @test read_pages(pages).values[h] == (-150.,t-Millisecond(1))
    end
    for pages in ([both,delayed],[delayed,other,both])
        @test read_pages(pages).values[h] == (-150.,t)
        @test SS.forecast_snapshot(config,packet(pages)).status == "issued"
    end
    # Even an obsolete copy can conflict with another page in its
    # receipt. A genuinely later response may revise the same hour.
    for pages in ([both,changed],[changed,both],[early,delayed,changed],[changed,delayed,early])
        @test_throws ArgumentError read_pages(pages)
    end
    fix = merge(both,(received=t+Minute(5),values=[-91.,-1.]))
    @test read_pages([fix,both]).values[h] == (-150.,t)
    q = SS.prepare_snapshot(config,packet([fix,both]; issued=fix.received))
    @test q.history.dst[end-1] == -91.
end

@testset "A late replay cannot reverse a newer receipt" begin
    origin = DateTime(2015)
    a = (time_tag="2015-01-01T00:00Z", source="ACE", overall_quality=0,
         bx_gsm=0., by_gsm=1., bz_gsm=-5., bt=5.1)
    b = merge(a,(bz_gsm=3.,))
    newer = origin + Minute(3)
    r = S.feed_receipts(origin,10)
    @test S.read_noaa_receipt!(r,[a,b],[]; received=newer-Millisecond(1)) == (0,2)
    @test isnan(S.received_records(r)["ACE"].bz[1])
    @test S.read_noaa_receipt!(r,[b],[]; received=newer) == (1,0)
    @test S.received_records(r)["ACE"].bz[1] == 3.
    # Repeated times must be merged before de-duplication. Do not
    # accept a separate contradictory copy as a later revision.
    for second in (newer-Minute(1), newer, nothing)
        r = S.feed_receipts(origin,10)
        @test S.read_noaa_receipt!(r,[b],[]; received=newer) == (1,0)
        @test_throws ArgumentError S.read_noaa_receipt!(r,[a],[]; received=second)
        @test_throws ArgumentError S.received_records(r)
    end
    untimed = S.feed_receipts(origin,10)
    @test S.read_noaa_receipt!(untimed,[a],[]) == (1,0)
    @test_throws ArgumentError S.read_noaa_receipt!(untimed,[b],[]; received=newer)
    @test_throws ArgumentError S.received_records(untimed)
    both = Dict{Any,Any}(pairs(a))
    both["time_tag"] = "2015-01-01T00:01Z"
    typed = S.feed_receipts(origin,10)
    @test_throws ArgumentError S.read_noaa_receipt!(typed,[both],[]; received=newer)
    @test_throws ArgumentError S.received_records(typed)
    # Untimed file processing retains its documented symbol-key preference.
    plain = S.feed_receipts(origin,10)
    @test S.read_noaa_receipt!(plain,[both],[]) == (1,0)
    @test S.received_records(plain)["ACE"].bz[1] == -5.
end

@testset "A snapshot has one timestamp per key" begin
    t = "2015-01-01T00:05:00Z"
    @test SS.item(Dict(:issued => t),:issued) == t
    @test SS.item(Dict("issued" => t),:issued) == t
    @test SS.item(Dict{Any,Any}("a" => 1,:issued => t),:issued) == t
    @test_throws ArgumentError SS.item(Dict{Any,Any}("issued"=>t,:issued=>"2015-01-01T00:00:00Z"),:issued)
    @test_throws ArgumentError SS.item(Dict{Any,Any}(:received=>t,"received"=>t),:received)
end

@testset "One forecast from timestamped pages" begin
    @test config.model_sha256 == bytes2hex(SS.sha256(join(sort(readlines(
        joinpath(SS.DEFAULT_STORM,"SHA256SUMS")); by=x->last(split(x))),"\n") * "\n"))
    s = prepare_snapshot(config,full)
    z = forecast_snapshot(config,s)
    @test z.status == "issued" && z.development && z.method == "fitted"
    @test z == forecast_snapshot(config,JSON.parse(JSON.json(full)))
    @test z.input.ages_minutes == (field=5,plasma=5,index=nothing,dst=65)
    @test z.input.sources.field == "ACE" && z.input.sources.plasma == "ACE"
    @test z.input.wind_used == 2 * length(wind) && z.input.wind_skipped == 0
    @test s.history.dst[end-1] == -35. && isnan(s.history.dst[end])
    @test s.history.bz[end-1] ≈ cosd(3.) * sum(wind[k].bz_gsm for k=1:5)/5 + sind(3.)
    @test isnan(s.history.bz[end]) && isnan(s.history.p[end])
    # Compare all probabilities, endpoints and points with the service
    # on a manually timed, independent Dst history.
    dst = fill(NaN,length(s.history.dst))
    dst[end-2:end-1] .= [-32.,-35.]
    h = S.StormHistory(s.history,dst)
    ref = S.forecast_if_current(config.model,h,s.minute)
    @test ref.time == T && z.input.level_error_nt == 0
    @test z.forecast.levels_nt == collect(S.STORM_LEVELS_NT)
    for (i,f) in pairs([z.forecast.hourly;z.forecast.lowest])
        @test f.mean_nt == (i==8 ? ref.lowest : ref.hourly[i])
        @test (f.q05_nt,f.q50_nt,f.q95_nt) == (ref.low[i],ref.median[i],ref.high[i])
        @test f.probabilities == ref.odds[:,i]
        if i<=7
            @test f.start == SS.stamp(T+Hour(i-1)) && f.stop == SS.stamp(T+Hour(i))
        end
    end
    @test all(i->all(z.forecast.lowest.probabilities .>= i.probabilities),z.forecast.hourly)
    @test all(isfinite,ref.odds)
end

@testset "Time ordering, repeated issues and page visibility" begin
    orig = forecast_snapshot(config,full)
    # Crossing a UTC day does not admit the next five-minute bin.
    hold = SS.stamp(T+Millisecond(1))
    poison = (received=hold, mag=Any[windrow(6),nothing], plasma=wind)
    invalid = (received=hold, values=[-800.])
    future = merge(base,(dst=Any[invalid,page],wind=Any[feed,poison],stations=[invalid]))
    @test orig == forecast_snapshot(config,future)
    inserted = [merge(windrow(k),(bz_gsm=-350.,bt=350.)) for k in -4:5]
    also = merge(feed,(mag=[inserted;wind],))
    early = merge(full,(wind=[also],))
    delayed = forecast_snapshot(config,early)
    @test delayed.forecast == orig.forecast && delayed.input.wind_skipped == length(inserted)
    # An early page cannot report an unfinished minute, even if the issue
    # is much later. A later valid revision can replace an older value.
    early_time = SS.stamp(T-Minute(10)+Second(59))
    partial = merge(feed,(received=early_time,))
    s = prepare_snapshot(config,merge(full,(wind=[partial],)))
    @test S.newest_known(s.history,s.known,s.minute).field == s.known.field-1
    @test isnan(s.history.bz[s.known.field])
    earlier = merge(page,(received=SS.stamp(T-Minute(1)),values=[-20.,-25.,-98.,-90.]))
    @test forecast_snapshot(config,merge(full,(dst=[page,earlier],))) == orig
    @test forecast_snapshot(config,merge(full,(dst=[earlier,page],))) == orig
    @test_throws ArgumentError prepare_snapshot(config,merge(full,(dst=[page,merge(earlier,(received=base.issued,))],)))
    @test_throws DimensionMismatch prepare_snapshot(config,merge(full,(dst=[merge(page,(values=[2.],))],)))
    conflict = merge(windrow(8),(bz_gsm=10.5,))
    a = (received=base.issued,mag=[conflict])
    b = merge(full,(wind=Any[feed,a],))
    c = merge(full,(wind=Any[a,feed],))
    @test forecast_snapshot(config,b) == forecast_snapshot(config,c)
    @test forecast_snapshot(config,b).input.wind_skipped == 2
    spoof = [(received=base.issued,mag=[merge(windrow(8),(source="other",))])]
    @test forecast_snapshot(config,merge(base,(wind=spoof,))).status == "withheld"
    @test_throws ArgumentError prepare_snapshot(config,merge(full,(issued="2017-01-03T00:05:00",)))
    @test_throws ArgumentError prepare_snapshot(config,merge(full,(issued=T+Minute(1),)))
    @test_throws ArgumentError prepare_snapshot(config,merge(full,(issued=T+Second(1),)))
    @test_throws ArgumentError prepare_snapshot(config,merge(full,(schema="v0",)))
end
@testset "Time tags within a minute" begin
    origin = DateTime(2017,1,2,23,55)
    function visible(tag, at=T)
        row = merge(first(wind),(time_tag=tag,))
        p = (received=at,mag=[row],plasma=[row])
        record, count = SS.wind_records([p],origin,T,S.known_at(10))
        @test count.accepted + count.skipped == 2
        @test isempty(record) == iszero(count.accepted)
        return count.accepted
    end
    # Native UTC timestamps and their serialized forms use the same
    # millisecond for the end of the accumulation and the same slot.
    for tag in (DateTime(2017,1,2,23,58,10,500), T-Minute(6), T-Minute(6)+Millisecond(1))
        for delta in (-1,0,1)
            at = tag + Minute(1) + Millisecond(delta)
            expected = delta >= 0 && tag + Minute(1) <= T-Minute(5) ? 2 : 0
            @test visible(tag,at) == visible(SS.stamp(tag),at) == expected
        end
    end
    @test visible("2017-01-02T23:59:00Z") == 2
    @test visible("2017-01-02T23:59:00.000000001Z") == 0
    @test visible("2017-01-03T07:59:10+08:00") == 0
    @test visible("2017-01-02T20:28:59.99999999-03:30") == 2
    for text in ("2017-01-02T23:58:10.5", "2017-01-02T23:58:10.500Z",
                 "2017-01-03T07:58:10.500000+08:00")
        at = DateTime(2017,1,2,23,59,10,500)
        @test visible(text,at-Millisecond(1)) == 0
        @test visible(text,at) == 2
        @test visible(text,at+Millisecond(1)) == 2
    end
    @test visible("2017-01-02T23:58:10.500001Z", DateTime(2017,1,2,23,59,10,500)) == 0
    @test visible("2017-01-02T23:58:10.500001Z", DateTime(2017,1,2,23,59,10,501)) == 2
    @test visible("2017-01-02T23:58:59.99999999Z", DateTime(2017,1,2,23,59,59,999)) == 0
    @test visible("2017-01-02T23:58:59.99999999Z", DateTime(2017,1,3)) == 2
end

@testset "The minimum must include every hour" begin
    s = prepare_snapshot(config,full)
    ref = S.forecast_if_current(config.model,s.history,s.minute)
    @test SS.results(ref) == forecast_snapshot(config,s).forecast
    f = deepcopy(ref)
    f.hourly[3] = f.lowest - 1
    @test_throws ErrorException SS.results(f)
    f = deepcopy(ref)
    f.odds[:,1] .= 1
    f.odds[:,end] .= 0
    @test_throws ErrorException SS.results(f)
    f = deepcopy(ref)
    f.odds[:,1:7] .= 0.01
    f.odds[:,end] .= 0.08
    @test_throws ErrorException SS.results(f)
    f.odds[:,end] .= 0.06
    @test SS.results(f).lowest.probabilities == fill(.06,4)
    # All hourly curves are constant between these levels. Neither
    # pointwise bounds nor monotonicity suffice to detect this error.
    f.odds[1,end] = 0.065
    @test_throws ErrorException SS.results(f)
    f.odds[1,2] += 0.005
    @test SS.results(f).lowest.probabilities == [.065,.06,.06,.06]
    f = deepcopy(ref)
    f.low[1] = minimum(f.low) - 1
    @test_throws ErrorException SS.results(f)
    f = deepcopy(ref)
    f.odds[1,1] = NaN
    @test_throws ErrorException SS.results(f)
    f = deepcopy(ref)
    pop!(f.high)
    @test_throws ErrorException SS.results(f)
end

@testset "Several spacecraft can contribute to one product" begin
    other = [merge(row,(source="DSCOVR",)) for row in wind]
    both = [wind;other]
    p = (received=base.issued,mag=both,plasma=both)
    mix = merge(full,(wind=[p],))
    r = forecast_snapshot(config,mix)
    @test r.status == "issued"
    @test r.input.sources == (field="multiple",plasma="ACE",density="multiple")
    @test r.input.wind_used == 4length(wind)
    @test r == forecast_snapshot(config,merge(full,(wind=[merge(p,(mag=reverse(both),plasma=reverse(both)))],)))
end

@testset "A cached wind day matches a complete replay" begin
    day = Date(T)
    m = DateTime(day)
    initial = merge(feed,(received=SS.stamp(m),))
    prepared = prepare_wind_cache(day,[initial];through=day)
    no_new = merge(base,(dst=[page],))
    current = merge(full,(wind=[initial],))
    check = forecast_snapshot(config,current)
    @test forecast_snapshot(config,no_new;wind_cache=prepared) == check
    @test check.forecast == forecast_snapshot(config,full).forecast
    @test_throws ArgumentError prepare_wind_cache(day,[feed];through=day)
    @test_throws ArgumentError prepare_wind_cache(day,[];through=day+Day(1))
    @test_throws ArgumentError prepare_snapshot(config,current;wind_cache=prepared)
    @test_throws ArgumentError prepare_snapshot(config,merge(no_new,(issued=m,));wind_cache=prepared)
    @test_throws ArgumentError prepare_snapshot(config,merge(no_new,(issued=m+Day(1),));wind_cache=prepared)
    # Late corrections must also change the previously cached day.
    flip = [merge(row,(bz_gsm=abs(row.bz_gsm),)) for row in wind[1:15]]
    later = (received=SS.stamp(T),mag=flip)
    duplicate = (received=SS.stamp(T),mag=wind[1:15],plasma=wind[1:15])
    newsource = (received=SS.stamp(T),mag=[merge(r,(source="IMAP",)) for r in wind])
    currentday = [windrow(k) for k in -225:5]
    today = (received=SS.stamp(T+Hour(5)),mag=currentday,plasma=currentday)
    for pages in (Any[later],Any[duplicate],Any[newsource],Any[today],Any[today,later],
                  Any[duplicate,later],Any[today,duplicate],Any[today,newsource])
        t = any(==(today),pages) ? T+Hour(5) : T
        allpages = merge(current,(issued=t,wind=Any[initial;pages],))
        suffix = merge(current,(issued=t,wind=pages,))
        a = prepare_snapshot(config,allpages)
        b = prepare_snapshot(config,suffix;wind_cache=prepared)
        @test forecast_snapshot(config,a) == forecast_snapshot(config,b)
        for k in (:bx,:by,:bz,:b,:v,:n,:t,:p)
            @test isequal(getfield(a.history,k),getfield(b.history,k))
        end
        @test (b.accepted,b.skipped) == (a.accepted,a.skipped)
        if pages == [later]
            @test !isequal(a.history.bz[1:end-1],prepared.prefix.bz)
        end
    end
    c = prepare_snapshot(config,merge(current,(wind=[later],)); wind_cache=prepared)
    @test c.history.bz[end-1] > 0 && prepared.prefix.bz[end] < 0
    @test forecast_snapshot(config,no_new;wind_cache=prepared) == check
    # A correction can reach back over a partial five-minute bin, even
    # after many days. A page from the future is not available to parse.
    future = (received=T+Millisecond(1),mag=42,plasma="invalid")
    @test SS.working_origin([future],prepared,T)==m-Minute(5)
    @test SS.working_origin([duplicate],prepared,T)==m-Minute(15)
    @test_throws ArgumentError SS.working_origin([(received=m-Day(6),)],prepared,T)
    for delta in (1,61,24*60+3,4*24*60+4,SS.HISTORY_DAYS*1440)
        hour = m-Minute(delta)
        r = merge(first(wind),(time_tag=SS.stamp(hour),))
        correction = (received=T,plasma=Any[r,missing],mag=Any[Dict(pairs(r)),nothing])
        from = SS.working_origin([correction],prepared,T)
        @test from==m-Minute(5cld(delta,5))
        a = prepare_snapshot(config,merge(current,(wind=Any[initial,correction,future],)))
        b = prepare_snapshot(config,merge(current,(wind=Any[future,correction],));wind_cache=prepared)
        @test (a.accepted,a.skipped)==(b.accepted,b.skipped)
        @test forecast_snapshot(config,b)==forecast_snapshot(config,a)
        for k in (:bx,:by,:bz,:b,:v,:n,:t,:p)
            @test isequal(getfield(a.history,k),getfield(b.history,k))
        end
    end
    # Even at one millisecond past the cache boundary, duplicate
    # Symbol and String keys must not bypass row validation.
    bad = Dict{Any,Any}(:time_tag=>wind[1].time_tag,"time_tag"=>"broken")
    malformed = (received=m+Millisecond(1),plasma=Any[bad])
    for cache in (nothing,prepared)
        req = merge(current,(wind=Any[malformed],))
        @test_throws ArgumentError prepare_snapshot(config,req;wind_cache=cache)
    end
    @test forecast_snapshot(config,no_new;wind_cache=prepared)==check
    # With one day left open the same cache serves the midnight issue.
    earlier = prepare_wind_cache(day,[])
    pre = merge(current,(issued=m,))
    @test forecast_snapshot(config,pre;wind_cache=earlier) == forecast_snapshot(config,pre)
    @test forecast_snapshot(config,base;wind_cache=earlier) == forecast_snapshot(config,base)
end
@testset "Stale and absent inputs cannot fabricate forecasts" begin
    z = forecast_snapshot(config,base)
    @test z.status == "withheld" && isnothing(z.forecast)
    @test all(isnothing, z.input.ages_minutes)
    @test forecast_snapshot(config,merge(base,(dst=[page],))).status == "issued"
    @test forecast_snapshot(config,merge(base,(wind=[feed],))).status == "issued"
    plasma = (received=base.issued, plasma=wind)
    @test forecast_snapshot(config,merge(base,(wind=[plasma],))).status == "withheld"
    @test forecast_snapshot(config,merge(full,(issued=T+Hour(6),))).status == "withheld"
    @test forecast_snapshot(config,merge(full,(issued=T+Hour(6)-Minute(5),))).status == "issued"
    # A new receipt of an old page cannot promote the last immature
    # reading simply because the feed stopped.
    stale = (received=base.issued,hours=page.hours[3:3],values=[-200.])
    @test forecast_snapshot(config,merge(base,(dst=[stale],))).status == "withheld"

    simplified = load_snapshot_model(nothing;stations=nothing)
    alt = forecast_snapshot(simplified,full)
    @test alt.method == "equation" && alt.status == "issued"
    @test isnothing(alt.model_sha256) && isnothing(alt.station_sha256)
    @test alt.forecast != forecast_snapshot(config,full).forecast
    @test_throws ArgumentError load_snapshot_model(nothing;on_missing=:ignore)
    mktempdir() do dir
        missing = joinpath(dir,"no-file")
        @test_throws ArgumentError load_snapshot_model(nothing;stations=missing)
        cfg = @test_logs (:warn,r"Missing storm") (:warn,r"Missing station") load_snapshot_model(
            missing;stations=missing,on_missing=:fallback)
        @test forecast_snapshot(cfg,full) == alt
        path = joinpath(dir,"SHA256SUMS")
        write(path,"not a manifest")
        @test_throws ArgumentError load_snapshot_model(dir;on_missing=:fallback)
        write(path,read(joinpath(SS.DEFAULT_STORM,"SHA256SUMS")))
        write(joinpath(dir,"model.txt"),"wrong bytes")
        @test_throws ArgumentError load_snapshot_model(dir;on_missing=:fallback)
        @test_throws ArgumentError load_snapshot_model(nothing;stations=path,on_missing=:fallback)
    end
end

@testset "Repeated hourly Dst and the six-hour gate" begin
    t = DateTime(2018,3,24,18,5)
    latest = t-Minute(125)
    function repeated(n)
        hours = collect(latest-Hour(n-1):Hour(1):latest+Hour(1))
        # The final quick-look below is too young to enter the history.
        return (received=t,hours,values=[fill(-140.,n); -12.])
    end
    packet(pages; issued=t) = (; schema=SS.SCHEMA,issued,dst=pages)
    a, b = repeated(12), repeated(11)
    # A minute is an exact clock boundary. An apparent mature slot 1 ms
    # early cannot complete a stuck sequence on its own.
    before = merge(a, (received=t-Millisecond(1),))
    just_early = SS.prepare_snapshot(config,packet([before]))
    @test count(isfinite,just_early.history.dst) == 11
    @test isnan(just_early.history.dst[end-1])
    for cfg in (config, SS.load_snapshot_model(nothing; stations=nothing))
        x = SS.prepare_snapshot(cfg,packet([a]))
        @test findall(isfinite,x.history.dst) == [length(x.history.dst)-12]
        @test SS.forecast_snapshot(cfg,x).status == "withheld"
        # Identical downloads of eleven quiet hours are still eleven hours.
        quiet = merge(b,(values=fill(-4.,12),))
        q = SS.prepare_snapshot(cfg,packet([quiet,quiet]))
        @test count(isfinite,q.history.dst) == 11
        @test SS.forecast_snapshot(cfg,q).status == "issued"
        # One change separates the runs even if the level then returns.
        change = deepcopy(a)
        change.values[7] = -139.
        @test count(isfinite,SS.prepare_snapshot(cfg,packet([change])).history.dst) == 12
    end
    # A rejected mature value cannot suppress a valid station estimate.
    # A later correction can become the newest level only from its receipt.
    s = SS.StationStart(latest+Hour(1),latest,-63.,4.,fill(-63.,11),
                        [first(config.parameters.core)],config.parameters_sha256)
    fix = (received=t+Minute(5),hours=[latest,latest+Hour(1)],values=[-39.,-19.])
    old = SS.prepare_snapshot(config,packet([a,fix]); previous=[s])
    @test old.level_station === s && old.known.level_error == s.sd
    @test old.history.dst[end-1] == s.value
    revised = SS.prepare_snapshot(config,packet([fix,a];issued=fix.received); previous=[s])
    @test isnothing(revised.level_station) && iszero(revised.known.level_error)
    @test revised.history.dst[end-1] == -39.
    # A genuinely persistent storm can still be observed independently.
    # Repetition in a station estimate is not a stuck Kyoto feed.
    stations = [SS.StationStart(h+Hour(1),h,-140.,4.,[-140. + 0.1sin(k) for k in 1:11],
                    [first(config.parameters.core)],config.parameters_sha256)
                for h in a.hours[2:end-1]]
    sustained = SS.prepare_snapshot(config,packet([a]); previous=stations)
    @test all(==(-140.),sustained.history.dst[end-12:end-1])
    @test sustained.level_station === last(stations)
    @test SS.forecast_snapshot(config,sustained).status == "issued"
end

@testset "A station outage cannot validate a contradicted hour" begin
    start = DateTime(2017,1)
    n = 26*1440 + 12*60 + 5
    t = start + Minute(n)
    hr = n÷60
    hours = start .+ Hour.(0:hr-1)
    p = config.parameters
    for mode in (:quiet,:fall,:recovery)
        function ring(i)
            x = -10 + 5sin(2pi*i/(1440*6.3)) + 2cos(i/45)
            mode == :quiet && return x
            mode == :fall && return x - 140clamp((i-60*(hr-3))/60,0,1)
            # A genuine recovery by over 100 nT in the latest mature hour.
            return x - 160clamp((i-60*(hr-9))/60,0,1) * clamp((60*(hr-2)+20-i)/20,0,1)
        end
        function channel(name)
            k = Float64(sum(Int,name)%7)
            g = cosd(p.glat[findfirst(==(name),p.stations)])
            return [20000 + 100k + (15+k)*cos(2pi*(i/1440+k/7)) +
                    6sin(4pi*(i/1440+k/5)) + g*ring(i) for i=0:n-45]
        end
        sites = [(received=t,first=start,station=name,values=channel(name)) for name in p.core]
        levels = [round(sum(ring(i) for i in 60h:60h+59)/60) for h in 0:hr-1]
        mode == :recovery && @test levels[end-1] - levels[end-2] > 100
        good = (;received=t,hours,values=levels)
        bad = deepcopy(good)
        bad.values[end-1] = mode == :fall ? 180. : -550.
        snapshot(pages, issued; stations=sites) = SS.prepare_snapshot(config,
            (;schema=SS.SCHEMA,issued,dst=pages,stations))
        recent = snapshot([bad],t)
        @test recent.status == "ok" && isnan(recent.history.dst[end-1])
        # The same pages five minutes later still document that hour.
        later = t+Minute(5)
        stale = snapshot([bad],later)
        @test stale.status == "no stations" && isnothing(stale.station)
        @test isnan(stale.history.dst[end-1])
        @test SS.provenance(stale).ages_minutes.dst == 130
        omitted = deepcopy(bad)
        omitted.values[end-1] = NaN
        @test SS.forecast_snapshot(config,stale).forecast ==
              SS.forecast_snapshot(config,snapshot([omitted],later)).forecast
        # A corrected version is checked again. Real rapid changes count.
        clean = snapshot([good],later)
        @test clean.history.dst[end-1] == levels[end-1]
        revision = (received=later,hours=hours[end-1:end],values=levels[end-1:end])
        revised = snapshot([bad,revision],later)
        @test isequal(revised.history.dst,clean.history.dst)
        @test SS.provenance(revised).ages_minutes.dst == 70
        # One stale station and a sudden jump cannot veto an hour by themselves.
        single = snapshot([bad],later;stations=sites[1:1])
        @test single.status == "no stations"
        @test single.history.dst[end-1] == bad.values[end-1]
    end
end

@testset "Station checks carry through to the hourly history" begin
    t0 = DateTime(2017,1,1)
    n = 26*1440 + 12*60 + 5
    t = t0+Minute(n)
    hr = n÷60
    hours = [t0+Hour(h) for h in 0:hr-1]
    p = config.parameters
    for (fall, wrong) in ((0.,-550.), (140.,180.))
        # The stations agree on a quiet interval or a genuine rapid fall.
        ring(i) = -10 + 5sin(2pi*i/(1440*6.3)) + 2cos(i/45) - fall*clamp((i-60*(hr-3))/60,0,1)
        function channel(name)
            k = Float64(sum(Int,name)%7)
            g = cosd(p.glat[findfirst(==(name),p.stations)])
            return [20000 + 100k + (15+k)*cos(2pi*(i/1440+k/7)) +
                    6sin(4pi*(i/1440+k/5)) + g*ring(i) for i=0:n-3]
        end
        sites = [(received=t,first=t0,station=name,values=channel(name)) for name in p.core]
        levels = [round(sum(ring(i) for i in 60h:60h+59)/60) for h=0:hr-1]
        good = (; received=t,hours,values=levels)
        bad = deepcopy(good)
        bad.values[end-1] = wrong
        packet(pages; issued=t) = (; schema=SS.SCHEMA,issued,dst=pages,stations=sites)
        clean = SS.prepare_snapshot(config,packet([good]))
        @test clean.history.dst[end-1] == levels[end-1]
        fall > 0 && @test levels[end-1] < -100.
        rejected = SS.prepare_snapshot(config,packet([bad]))
        @test rejected.status == "ok"
        @test isnan(rejected.history.dst[end-1])
        @test rejected.history.dst[end] == rejected.station.value
        @test SS.provenance(rejected).ages_minutes.dst == 5
        prior = SS.StationStart(hours[end],hours[end-1],levels[end-1],4.,fill(levels[end-1],11),
                                [first(p.core)],config.parameters_sha256)
        filled = SS.prepare_snapshot(config,packet([bad]);previous=[prior])
        @test filled.history.dst[end-1] == prior.value
        fix = (received=t+Minute(5),hours=hours[end-1:end],values=levels[end-1:end])
        revised = SS.prepare_snapshot(config,packet([fix,bad];issued=fix.received))
        @test revised.history.dst[end-1] == levels[end-1]
        @test SS.provenance(revised).ages_minutes.dst == 10
    end
end

@testset "A delayed station feed can supply only the hourly start" begin
    # At 00:00 a last reading at 23:19 is recent enough for DstNow
    # to estimate the completed hour. An index offset needs five bins.
    t = DateTime(2015,6)
    function with_error(sd, bins)
        values = fill(NaN,11)
        values[1:bins] .= -68.
        return SS.StationStart(t,t-Hour(1),-68.,sd,values,
                               [first(config.parameters.core)],config.parameters_sha256)
    end
    function prepared(sd, bins; issued=t, dst=())
        request = (;schema=SS.SCHEMA,issued,dst)
        return SS.prepare_snapshot(config,request;previous=[with_error(sd,bins)])
    end
    # Test a missing offset, an available but older minute level, and
    # a fresh minute level. Count the start error once in every case.
    for bins in (4,5,11)
        clean = prepared(0.,bins)
        delayed = prepared(18.,bins)
        k = S.newest_known(delayed.history,delayed.known,delayed.minute)
        level = S.storm_level(delayed.history,k)
        @test isfinite(level.level) == (bins >= 5)
        @test first(S.level_source(delayed.minute,k,level,true)) == (bins==11 ? :index : :dst)
        for m in (config.model,S.equation_only_model())
            cfg = SS.SnapshotModel(m,config.parameters,nothing,config.parameters_sha256)
            a = SS.forecast_snapshot(cfg,clean)
            b = SS.forecast_snapshot(cfg,delayed)
            @test a.status == b.status == "issued"
            @test b.input.level_error_nt == 18.
            @test b.input.station_receipts.dst == SS.stamp(t)
            @test a.forecast.start_level_nt == b.forecast.start_level_nt
            # With a usable offset, level_error is also a tree input.
            # Hold every feature fixed and change only the width w.
            # Here the start is fresh, so V(w) = w² V(tree) + excess.
            # Eliminate V(tree) using the widths one and two.
            function at_width(snap,w)
                workspace = S.Workspace()
                f = S.forecast_if_current(m,snap.history,snap.minute; known=snap.known,
                                          estimated_dst=true,widths=fill(w,8),workspace)
                return f, workspace.inputs.values[1:workspace.inputs.count]
            end
            variance(d) = ((S.quantile_of(d,.95) - S.quantile_of(d,.05)) /
                            (2*S.normal_quantile(.95)))^2
            nominal,features = at_width(delayed,1.)
            wide,wider_inputs = at_width(delayed,2.)
            ref,clean_inputs = at_width(clean,1.)
            @test a.forecast == SS.results(ref)
            @test b.forecast == SS.results(nominal)
            @test isequal(features,wider_inputs)
            changed = findall(i -> !isequal(features[i],clean_inputs[i]),eachindex(features))
            @test S.input_name_lists()[2][changed] == (bins < 5 ? String[] : ["level_error"])
            for h in 1:8
                one = nominal.distributions[h]
                two = wide.distributions[h]
                @test S.quantile_of(one,.5) == S.quantile_of(two,.5)
                @test variance(two) > variance(one)
                @test (4variance(one)-variance(two))/3 ≈ 18^2 - S.LEVEL_ERROR_LEARNED_NT^2
            end
            @test nominal.hourly == wide.hourly
            @test nominal.lowest == wide.lowest
            for (x,y) in zip(a.forecast.hourly,b.forecast.hourly)
                @test y.q05_nt < x.q05_nt < x.q95_nt < y.q95_nt
                # The missing-offset and equation cases also admit a
                # direct comparison to a start with zero uncertainty.
                if isempty(changed) || isempty(m.quantiles)
                    @test x.mean_nt == y.mean_nt
                    @test x.q50_nt == y.q50_nt
                    scale(z) = (z.q95_nt-z.q05_nt)/(2*S.normal_quantile(.95))
                    @test scale(y)^2 - scale(x)^2 ≈ 18^2 - S.LEVEL_ERROR_LEARNED_NT^2
                end
            end
        end
    end
    # A mature revision retires the station estimate for this hour.
    published = (received=t+Minute(65),hours=[t-Hour(1),t],values=[-66.,-48.])
    revised = prepared(18.,4;issued=published.received,dst=[published])
    @test isnothing(revised.level_station) && iszero(revised.known.level_error)
    @test revised.history.dst[end-1] == -66.
end

@testset "Station history and hourly updates" begin
    # A ground disturbance plus quiet-day harmonics, sampled every minute.
    t0 = DateTime(2017,1,1)
    n = 26*1440 + 12*60 + 40
    t = t0 + Minute(n)
    hr = n ÷ 60
    ring(i) = -10 + 6sin(2pi*i/(1440*6.3)) - 120max(0,i-n+340)/360
    function localseries(name)
        k = Float64(sum(Int,name) % 7)
        p = config.parameters
        g = cosd(p.glat[findfirst(==(name),p.stations)])
        return [20000 + 100k + (15+k)*cos(2pi*(i/1440+k/7)) + 6sin(4pi*(i/1440+k/5)) +
                g*ring(i) for i=0:n-3]
    end
    rows = Dict(name=>localseries(name) for name in config.parameters.core)
    hours = [t0+Hour(h) for h=0:hr-1]
    levels = [round(sum(ring(i) for i=60h:60h+59)/60) for h=0:hr-1]
    raw = D.QuickLookStore()
    D.update!(raw,t,hours,levels)
    expected = D.nowcast(config.parameters,t,t0,rows,raw)
    @test expected.status == "ok"
    ds = (received=t,hours=hours,values=levels)
    sites = [(received=t,first=t0,station=name,values=x) for (name,x) in rows]
    packet = (schema=SS.SCHEMA,issued=t,dst=[ds],stations=sites)
    data = prepare_snapshot(config,packet)
    @test data.station !== nothing
    @test data.station.hour == t0+Hour(hr-1)
    @test data.station.value == expected.last.value && data.station.sd == expected.last.sd
    @test data.history.dst[end] == expected.last.value
    @test data.known.level_error == expected.last.sd
    @test data.station.stations == expected.stations
    @test !isempty(data.station.stations)
    j = first(expected.minutes)
    for (b,x) in pairs(data.station.bins)
        k = 60*(hr-1)+5*(b-1)-j+1
        z = filter(isfinite,expected.index_dst[k:k+4])
        @test length(z)>=2 ? isapprox(x,sum(z)/length(z)) : isnan(x)
    end
    @test forecast_snapshot(config,data).status == "issued"
    # The last element of each station page covers a minute that is
    # still open at receipt. A value from that minute has no effect.
    future = [(;a...,first=t,values=[-1e7]) for a in sites]
    unchanged = prepare_snapshot(config,merge(packet,(stations=[sites;future],)))
    @test isequal(data.history.index,unchanged.history.index)
    @test isequal(data.history.dst,unchanged.history.dst)
    wrong = merge(first(sites),(values=[3.],))
    @test_throws ArgumentError prepare_snapshot(config,merge(packet,(stations=[sites;wrong],)))
    later = (schema=SS.SCHEMA,issued=t+Minute(5),dst=[ds])
    old = prepare_snapshot(config,later; previous=[data.station])
    @test old.history.dst[end] == data.station.value
    @test old.known.level_error == data.station.sd
    earlier = forecast_snapshot(config,old)
    @test earlier.input.stations == expected.stations
    @test earlier.input.station_receipts == (index=SS.stamp(t),dst=SS.stamp(t))
    expired = merge(base,(issued=t+Day(9),))
    q = forecast_snapshot(config,expired)
    oldq = prepare_snapshot(config,expired; previous=[data.station])
    @test oldq.known.level_error == 0.
    @test forecast_snapshot(config,oldq).input == q.input
    @test isnothing(oldq.index_station) && isnothing(oldq.level_station)
    # An old level may contribute to the baseline, even though its error
    # and its station names are no longer attributed to the current issue.
    @test any(isfinite,oldq.history.dst)
    modified = deepcopy(data)
    modified.station.bins[1] = isequal(modified.station.bins[1],-100.) ? -99. : -100.
    @test_throws "station estimate changed" forecast_snapshot(config,modified)
    @test_throws "station estimate changed" prepare_snapshot(config,later;previous=[modified.station])
    # A station fit can also be used by DstNow outside this request.
    # Its memoized regression weights must not affect a later issue.
    spare = deepcopy(config.parameters)
    @test any(x->x isa Matrix,values(spare.cache))
    for x in values(spare.cache)
        x isa Matrix && fill!(x,NaN)
    end
    isolated = SS.SnapshotModel(config.model,spare,config.model_sha256,config.parameters_sha256)
    @test forecast_snapshot(isolated,packet)==forecast_snapshot(config,data)

    malformed = deepcopy(data.station)
    malformed.bins[end] = Inf
    @test_throws ArgumentError prepare_snapshot(config,later;previous=[malformed])
    conflicting = deepcopy(data.station)
    empty!(conflicting.stations)
    @test_throws ArgumentError prepare_snapshot(config,later;previous=[data.station,conflicting])
    not_yet = prepare_snapshot(config,merge(base,(issued=t-Minute(5),)); previous=[data.station])
    @test all(isnan,not_yet.history.dst)
    final = (hours=[t0+Hour(hr-1),t0+Hour(hr+1)],values=[-123.,-101.],received=t+Hour(2))
    revised = prepare_snapshot(config,(schema=SS.SCHEMA,issued=t+Hour(2),dst=[ds,final]);
                               previous=[data.station])
    @test revised.history.dst[end-2] == -123.
    @test revised.known.level_error == 0.
    final_input = forecast_snapshot(config,revised).input
    @test isnothing(final_input.station_receipts.dst)
    @test final_input.station_receipts.index == SS.stamp(t)
    nofit = load_snapshot_model(nothing;stations=nothing)
    @test_throws ArgumentError forecast_snapshot(nofit,data)
end

@testset "Local snapshot command reads one packet and emits one result" begin
    out = IOBuffer()
    args = ["--equation","--no-stations","-"]
    @test cli.execute(args;input=IOBuffer(JSON.json(base)),output=out) == 2
    @test JSON.parse(String(take!(out))).status == "withheld"
    @test cli.execute(args;input=IOBuffer(JSON.json(full)),output=out) == 0
    msg = String(take!(out))
    @test count(==('\n'),msg) == 1
    @test JSON.parse(msg).status == "issued"
    @test_throws JSON.DuplicateKeyError cli.execute(args;
        input=IOBuffer("""{"issued":0,"issued":1}"""),output=out)
    @test isempty(take!(out))
    stream = [args;"--stream"]
    batch = join(JSON.json.([full,base,full]),"\n")
    @test cli.execute(stream;input=IOBuffer(batch),output=out) == 2
    result = JSON.parse.(readlines(IOBuffer(take!(out))))
    @test [z.status for z in result] == ["issued","withheld","issued"]
    @test result[1] == result[3] && result[1] == JSON.parse(msg)
    @test isnothing(result[2].forecast)
    @test_throws ArgumentError cli.execute(stream;input=IOBuffer(),output=out)
    @test_throws ArgumentError cli.execute(stream;input=IOBuffer(join((JSON.json(base),"{}",
        JSON.json(full)),"\n")),output=out)
    @test JSON.parse(String(take!(out))).status == "withheld"
    @test_throws ArgumentError cli.execute(stream;input=IOBuffer(UInt8[0xff]),output=out)
    @test isempty(take!(out))
    @test_throws ArgumentError cli.options(["--stream","--stream","-"])
    for a in (String[],["a","b"],["--bad","-"],["--model"],["--equation","--model","a","-"],
              ["--no-stations","--stations","a","-"],["--fallback","--fallback","-"])
        @test_throws ArgumentError cli.options(a)
    end
end

include("snapshot_integrity.jl")
include("storm_receipts.jl")
include("receipt_replay.jl")
include("range_replay.jl")
include("snapshot_driving.jl")
include("quiet_feedback.jl")
include("replay_checkpoint.jl")
include("receipt_transport.jl")
include("ace_positions.jl")
end
