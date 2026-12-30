# Timestamped ACE positions must rotate the magnetic field only in UTC
# hours at or after both validity and receipt. A late archive is not a
# measurement of what a forecast knew earlier.
@testset "ACE position at the start of each field hour" begin
    midnight = floor(T,Day)
    last = midnight-Hour(1)
    function position(h, t=h, lat=5.0)
        return (hour=SS.stamp(h),received=SS.stamp(t),latitude_deg=lat)
    end
    usefix(rows) = merge(full,(ace_positions=rows,))
    initial = prepare_snapshot(config,full)
    original = forecast_snapshot(config,initial)
    v = position(last)
    request = usefix([v])
    corrected = prepare_snapshot(config,request)
    answer = forecast_snapshot(config,corrected)
    @test corrected.history.bz[end-1] ≈ cosd(8.) * sum(wind[k].bz_gsm for k=1:5)/5 + sind(8.)
    @test corrected.history.bz[end-1]!=initial.history.bz[end-1]
    @test isequal(corrected.history.bz[1:end-13],initial.history.bz[1:end-13])
    @test isequal(corrected.history.v,initial.history.v)
    @test isequal(corrected.history.p,initial.history.p)
    @test answer.forecast!=original.forecast
    @test forecast_snapshot(config,JSON.parse(JSON.json(request)))==answer
    @test forecast_snapshot(config,usefix([v,v]))==answer
    @test forecast_snapshot(config,usefix([position(last,last+Millisecond(1))]))==original
    # The position expired at the newest field hour but was still
    # usable at the preceding hour. A late receipt cannot revise it.
    expired = prepare_snapshot(config,usefix([position(last-Hour(49))]))
    @test expired.history.bz[end-1]==initial.history.bz[end-1]
    @test expired.history.bz[end-13] ≈ cosd(8.) * sum(wind[k].bz_gsm for k=61:65)/5 + sind(8.)
    @test isnothing(expired.ace_rotation)
    @test forecast_snapshot(config,usefix([position(last-Hour(49),last)]))==original
    @test forecast_snapshot(config,usefix([position(midnight,last)]))==original
    @test forecast_snapshot(config,usefix(Any[v,(received=SS.stamp(T+Millisecond(1)),)]))==answer
    for value in (true,nothing,missing,NaN,Inf,-Inf,"1.0",12.0,-12.0)
        @test_throws ArgumentError prepare_snapshot(config,usefix([position(last,last,value)]))
    end
    @test_throws ArgumentError prepare_snapshot(config,usefix([position(last-Minute(1))]))
    @test_throws ArgumentError prepare_snapshot(config,usefix([position(last,last,-5.),v]))
    @test_throws ArgumentError prepare_snapshot(config,usefix("bad"))
end

@testset "Dated orbit revisions in cached and full forecasts" begin
    m = DateTime(Date(T))
    prior = m-Hour(2)
    pos(h,t,v)=(hour=SS.stamp(h),received=SS.stamp(t),latitude_deg=v)
    p = pos(prior,prior,4.)
    q = pos(prior,prior+Minute(2),-4.)
    positions = [q,p]
    f = merge(feed,(received=SS.stamp(m),))
    current = merge(full,(wind=[f],ace_positions=positions))
    s = prepare_snapshot(config,current)
    answer = forecast_snapshot(config,s)
    @test answer.input.ace_rotation == (hour=SS.stamp(m-Hour(1)),source_hour=p.hour,
        received=q.received,latitude_deg=-4.,mode="held")
    @test s.history.bz[end-1] ≈ cosd(-1.) * sum(wind[k].bz_gsm for k=1:5)/5 + sind(-1.)
    @test s.history.bz[end-13] ≈ cosd(7.) * sum(wind[k].bz_gsm for k=61:65)/5 + sind(7.)
    @test forecast_snapshot(config,merge(current,(ace_positions=reverse(positions),)))==answer
    cache = prepare_wind_cache(Date(T),[f];through=Date(T),ace_positions=positions)
    tail = merge(base,(dst=[page],))
    @test forecast_snapshot(config,tail;wind_cache=cache)==answer
    @test_throws ArgumentError forecast_snapshot(config,merge(tail,(ace_positions=[p],));wind_cache=cache)
    @test_throws ArgumentError prepare_wind_cache(Date(T),[f];through=Date(T),ace_positions=[pos(m,T,1.)])
    # A late wind revision rebuilds the cache with the original orbit.
    other = (received=base.issued, mag=[merge(windrow(6),(bz_gsm=-9.,))])
    cold = merge(current,(wind=Any[f,other],))
    warm = merge(tail,(wind=[other],))
    @test forecast_snapshot(config,cold)==forecast_snapshot(config,warm;wind_cache=cache)
    # After midnight an orbit revision enters only at the next UTC hour.
    t = m+Hour(1)+Minute(10)
    later = merge(base,(issued=SS.stamp(t),dst=[page]))
    updates = [pos(m,T,-2.)]
    rows = [merge(windrow(6),(time_tag=SS.stamp(t-Minute(k)),)) for k in 6:15]
    newest = (received=SS.stamp(t),mag=rows,plasma=rows)
    hot = merge(later,(wind=[newest],ace_positions=updates))
    cold = merge(later,(wind=Any[f,newest],ace_positions=[updates;positions]))
    a = prepare_snapshot(config,cold)
    b = prepare_snapshot(config,hot;wind_cache=cache)
    @test isequal(a.history.bz,b.history.bz)
    @test isequal(a.history.by,b.history.by)
    @test forecast_snapshot(config,a)==forecast_snapshot(config,b)
    @test b.ace_rotation.received==SS.stamp(T) && b.ace_rotation.latitude_deg == -2.
    @test forecast_snapshot(config,tail;wind_cache=cache)==answer
end

@testset "Orbit fit is causal and anchored to measured latitude" begin
    origin = DateTime(2017,1,1)
    start = origin-Day(200)
    signal(i) = 1.25+5*sinpi(i/(12*181))
    raw = [(hour=start+Hour(i),received=start+Hour(i),latitude_deg=signal(i)) for i in 0:4800]
    late = (hour=origin+Hour(1),received=origin+Hour(51)+Millisecond(1),latitude_deg=-3.)
    t = origin+Hour(60)
    series = SS.position_track(SS.read_positions([raw;late],origin,t),origin,60*12)
    @test series.latitude[1:49]==fill(Float32(signal(4800)),49)
    @test series.latitude[50:52]≈Float32.(signal.(4849:4851))
    @test SS.rotation(series,origin,12*52).mode=="extrapolated"
    @test all(isfinite,series.latitude[53:60]) && all(<(-2.),series.latitude[53:60])
    @test SS.rotation(series,origin,12*53).received==SS.stamp(late.received)
    @test abs(series.latitude[53]+3.)<.5
    offline = S.ACEOrbit.orbit_asof([signal.(0:4800);fill(NaN,59)],1:4860)
    @test Float32.(offline.values[4801:4852])==series.latitude[1:52]
end
