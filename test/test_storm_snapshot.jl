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

include("ace_positions.jl")
end
