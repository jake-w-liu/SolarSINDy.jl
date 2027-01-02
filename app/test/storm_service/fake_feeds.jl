# Answers of all sources for an invented course of the solar wind and of Dst, so that the service can be tested without a network.
module FakeFeeds

using Dates, JSON

"What happens in space and on the ground at each minute, and which sources fail."
mutable struct World
    now::DateTime
    bz::Function
    speed::Function
    density::Function
    dst::Function
    zero::Function                  # zero level of the quick-look values
    jump::Function                  # (station, time) -> error of the station values
    fails::Function                 # url -> "" or what goes wrong: "status 500", "cut", "garbage", "timeout"
    plasma::Function                # t -> whether the plasma sensors work
    cmes::Vector                    # (start, speed, longitude, half_angle, filed, arrival, simulated): CMEs in the ecliptic; arrival `nothing` without a hit, simulated = end of the simulation or `nothing`
    gui_changes::DateTime           # end of the usual kind of data of the station GUI
    stir::Function                  # (station, time) -> change of the north component from one minute to the next [nT]
    sends::Function                 # (station, kind of data, time) -> whether X and Y of this minute arrive
    asked::Vector{String}
end
"Dst of a quiet time [nT]. It moves between -9 and -7, because the service refuses a feed that repeats one value for twelve hours."
quiet(t) = -8.0 + 0.9sinpi(2 * Dates.value(t - DateTime(2026)) / (17 * 3_600_000))
quiet_field(name, t) = name in ("BRW", "DED", "CMO", "SIT") ? 6.0 : 0.4
World(now; bz=t -> 1.0, speed=t -> 420.0, density=t -> 5.0, dst=quiet, zero=t -> 0.0, jump=(name, t) -> 0.0, fails=url -> "", plasma=t -> true, cmes=[], gui_changes=DateTime(2100), stir=quiet_field, sends=(name, kind, t) -> true) = World(now, bz, speed, density, dst, zero, jump, fails, plasma, cmes, gui_changes, stir, sends, String[])

wobble(t, k) = 0.3 * sin(Dates.value(t - DateTime(2026)) / 60_000 * 0.7 * k)         # no value repeats
iso(t) = Dates.format(t, dateformat"yyyy-mm-ddTHH:MM:SS")

# what the sensors of each spacecraft show of the true density and of the true speed; SOLAR1 and IMAP read 2.5% too low, as in reality
const CRAFT = Dict("SOLAR1" => (0.4, 1 / 1.025), "ACE" => (0.6, 1.0), "IMAP" => (1.0, 1 / 1.025))

"Latitude of ACE above the ecliptic, a wave of 178 days, and the field that the spacecraft shows there: it is turned from north to dusk by 3 degrees more than the latitude."
ace_latitude(t) = 6cospi(2 * Dates.value(t - DateTime(2026, 12, 20)) / (178 * 86_400_000))
shown_by_ace(by, bz, t) = (a = 3 + ace_latitude(t); (by * cosd(a) + bz * sind(a), bz * cosd(a) - by * sind(a)))
shown_field(craft, w, t) = (true_field = (sqrt(5.0), w.bz(t) + wobble(t, 1)); craft == "ACE" ? shown_by_ace(true_field..., t) : true_field)
function noaa_field(w)
    rows = [(time_tag=iso(t), active=c == "SOLAR1", source=c, bt=hypot(w.bz(t) + wobble(t, 1), 3.0), bx_gsm=2.0, by_gsm=y, bz_gsm=z, overall_quality=0) for t in floor(w.now, Minute)-Minute(1):-Minute(1):w.now-Day(1) for c in keys(CRAFT) for (y, z) in (shown_field(c, w, t),)]
    return JSON.json(rows)
end
function noaa_plasma(w)
    rows = [(time_tag=iso(t), active=c == "SOLAR1", source=c, proton_speed=w.plasma(t) ? g * (w.speed(t) + wobble(t, 2)) : nothing, proton_density=w.plasma(t) ? f * w.density(t) + 0.1wobble(t, 3) : nothing, proton_temperature=w.plasma(t) ? 80_000 : nothing, overall_quality=0) for t in floor(w.now, Minute)-Minute(1):-Minute(1):w.now-Day(1) for (c, (f, g)) in CRAFT]
    return JSON.json(rows)
end
function ace_day(w, url)
    day = Date(match(r"/(\d{8})_ace", url)[1], dateformat"yyyymmdd"); field = occursin("_mag_", url); out = IOBuffer(); println(out, ":Data_list: test\n# header")
    for m in 0:1439
        t = DateTime(day) + Minute(m); t < w.now || break
        head = "$(year(day)) $(lpad(month(day), 2, '0')) $(lpad(Dates.day(day), 2, '0'))  $(lpad(60 * 0 + 100 * (m ÷ 60) + m % 60, 4, '0'))   61395  $(60m)    0"
        y, z = shown_field("ACE", w, t)
        println(out, head, field ? "  2.0  $y  $z  $(sqrt(4 + y^2 + z^2))  0.0 0.0" : "  $(0.6 * w.density(t) + 0.1wobble(t, 3))  $(w.speed(t) + wobble(t, 2))  8.0e+04")
    end
    return String(take!(out))
end
const name_of_index = "Dst4"
quick_look(w) = JSON.json([(time_tag=iso(t), dst=round(Int, w.dst(t + Minute(30)) + w.zero(t))) for t in floor(w.now, Hour)-Day(7):Hour(1):w.now-Minute(20)])

# geomagnetic latitude, level and daily curve of the stations
const PLACES = Dict("HON" => (21.6, 27_000.0, 0.6), "SJG" => (27.3, 26_800.0, 0.2), "GUA" => (6.0, 35_600.0, 0.9), "TUC" => (39.6, 24_000.0, 0.1), "KAK" => (28.0, 30_100.0, 0.9), "GUI" => (33.0, 27_800.0, 0.5), "HYB" => (8.6, 230.0, 0.7))
station(w, name, t) = ((latitude, level, phase) = PLACES[name]; level + w.jump(name, t) + cosd(latitude) * w.dst(t) + 12cospi(2 * (Dates.value(Time(t)) / 86_400e9 - phase)) + 0.2wobble(t, 5))
"North and east component of a station: the first one goes to and fro by `stir` from minute to minute. The raw data have another level."
north_east(w, name, kind, t) = (20_000.0 + (kind == "adjusted" ? 0 : 700) + (isodd(Dates.value(t - DateTime(2026)) ÷ 60_000) ? w.stir(name, t) : 0.0), 3_000.0)
function field_minutes(w, url)
    m = match(r"id=(\w+)&elements=X,Y&type=(\w+)&.*starttime=([^Z]+)Z&endtime=([^Z]+)Z", url); times = DateTime(m[3]):Minute(1):floor(DateTime(m[4]), Minute)
    known = [t < w.now - Minute(2) && w.sends(m[1], m[2], t) for t in times]; part(k) = [ok ? round(north_east(w, m[1], m[2], t)[k], digits=3) : nothing for (t, ok) in zip(times, known)]
    return JSON.json((type="Timeseries", times=[iso(t) * ".000Z" for t in times], values=[(id="X", metadata=(element="X",), values=part(1)), (id="Y", metadata=(element="Y",), values=part(2))]))
end
"Positions of the spacecraft over thirty days: the newest ones lie 214, 240 and 218 Earth radii from the Earth along the Sun line."
positions(w; since=w.now-Day(30)) = JSON.json([(time_tag=iso(t), active=false, source=c, x_gse=x * 6371.2, y_gse=-0.1x * 6371.2, z_gse=c == "ACE" ? hypot(x, 0.1x) * 6371.2 * tand(ace_latitude(t)) : 0.0) for (c, near) in (("SOLAR1", 214), ("ACE", 240), ("IMAP", 218)) for t in floor(w.now, Hour):-Hour(1):since for x in (near - 0.01 * Dates.value(floor(w.now, Hour) - t) / 3_600_000,)])
function usgs(w, url)
    from = DateTime(match(r"starttime=([^Z]+)Z", url)[1]); to = DateTime(match(r"endtime=([^Z]+)Z", url)[1]); times = from:Minute(1):floor(to, Minute)
    if occursin("Dst4", url); last = floor(w.now - Minute(4), Minute(10)) - Minute(1); values = [t <= last ? round(w.dst(t) + w.jump(name_of_index, t), digits=2) : nothing for t in times]
    else; name = match(r"id=(\w+)&", url)[1]; values = [t < w.now - Minute(1) ? round(station(w, name, t), digits=3) : nothing for t in times]; end
    return JSON.json((type="Timeseries", times=[iso(t) * ".000Z" for t in times], values=[(id="H", values=values)]))
end
function intermagnet(w, url)
    name = match(r"observatoryIagaCode=(\w+)&", url)[1]; adjusted = occursin("publicationState=adjusted", url); usual = adjusted == (name == "KAK"); from = DateTime(Date(match(r"dataStartDate=([\d-]+)", url)[1])); days = parse(Int, match(r"dataDuration=(\d+)", url)[1]); out = IOBuffer(); println(out, " Format                 IAGA-2002                                    |\nDATE       TIME         DOY     $(name)H      $(name)D      $(name)Z      $(name)F   |")
    alive(t) = name != "GUI" ? usual : adjusted ? t >= w.gui_changes - Day(2) : t < w.gui_changes
    for t in from:Minute(1):from+Day(days)-Minute(1)
        value = t < w.now - Minute(12) && alive(t) ? station(w, name, t) + (name == "GUI" && adjusted ? 229.27 : 0.0) : 99999.0
        println(out, Dates.format(t, dateformat"yyyy-mm-dd HH:MM:SS.sss"), ' ', lpad(dayofyear(t), 3, '0'), "     ", round(value, digits=2), "   -479.91  36032.10  46990.30")
    end
    return String(take!(out))
end

# ---- sources of the outlook ----------------------------------------------------------------------------------------------------
name_of(c) = Dates.format(c.start, dateformat"yyyy-mm-ddTHH:MM:SS") * "-CME-001"
short(t) = Dates.format(t, dateformat"yyyy-mm-ddTHH:MM") * "Z"
cone(c) = (speed=c.speed, latitude=0.0, longitude=c.longitude, halfAngle=c.half_angle, time21_5=short(c.start + Second(round(Int, 18 * 695_700 / c.speed))), isMostAccurate=true)
in_list(w, url, t) = (r = r"startDate=([\d-]+)&endDate=([\d-]+)"; m = match(r, url); Date(m[1]) <= Date(t) <= Date(m[2]) && t <= w.now)
analyses(w, url) = JSON.json([(; associatedCMEID=name_of(c), submissionTime=short(c.filed), cone(c)..., featureCode="LE", versionId=1, link="https://x/DONKI/view/CMEAnalysis/$(1000 + k)/1") for (k, c) in enumerate(w.cmes) if in_list(w, url, c.start) && c.filed <= w.now])
simulations(w, url) = JSON.json([(simulationID="WSA-ENLIL/$k", modelCompletionTime=short(c.simulated), estimatedShockArrivalTime=c.arrival === nothing ? nothing : short(c.arrival), isEarthGB=false, cmeInputs=[(; CMEID=name_of(c), cone(c)...)])
                                  for (k, c) in enumerate(w.cmes) if c.simulated !== nothing && in_list(w, url, c.simulated)])
ions(w) = JSON.json([(time_tag=iso(t), dsflag=0, p7=0.2 * exp(wobble(t, 4)), dsflag_p7=0) for t in floor(w.now, Minute(5))-Day(1):Minute(5):w.now-Minute(5)])
"Table of one month in the format of the World Data Center. The real-time tables have the zero level of the shown values."
function dst_month(w, url)
    m = match(r"/(\d{4})(\d{2})/dst", url); first = DateTime(parse(Int, m[1]), parse(Int, m[2])); out = IOBuffer(); shown(t) = w.dst(t) + (occursin("dst_realtime", url) ? w.zero(t) : 0.0)
    for day in Date(first):Day(1):lastdayofmonth(Date(first))
        values = [DateTime(day) + Hour(h) <= w.now - Hour(1) ? round(Int, shown(DateTime(day) + Hour(h) + Minute(30))) : 9999 for h in 0:23]
        println(out, "DST", Dates.format(day, dateformat"yymm"), '*', Dates.format(day, dateformat"dd"), "  X1", Dates.format(day, dateformat"yyyy")[1:2], "   0", join(lpad.(values, 4)), "   0")
    end
    return String(take!(out))
end
"Hourly file of one year with a mean field of 6.5 nT; it ends a month before the present."
omni_year(w, url) = (y = parse(Int, match(r"omni2_(\d{4})", url)[1]); join("$y $(dayofyear(t)) $(hour(t)) 2612 71 71 64 64 $(isodd(hour(t)) ? 7.0 : 6.0) 5.1\n" for t in DateTime(y):Hour(1):min(DateTime(y + 1) - Hour(1), w.now - Day(30))))

"A request function for the service. The service asks from several threads at once, and `push!` without a lock loses entries then."
function request(w::World)
    one_at_a_time = ReentrantLock()
    function answer(url, timeout)
        @lock one_at_a_time push!(w.asked, url); trouble = w.fails(url)
        trouble == "timeout" && error("Operation timed out")
        startswith(trouble, "status") && return parse(Int, split(trouble)[2]), "", w.now
        trouble == "garbage" && return 200, "<html>maintenance]", w.now
        text = occursin("rtsw_mag", url) ? noaa_field(w) : occursin("rtsw_wind", url) ? noaa_plasma(w) : occursin("kyoto-dst", url) ? quick_look(w) : occursin("sohoftp", url) ? ace_day(w, url) : occursin("ephemerides", url) ? positions(w) : occursin("elements=X,Y", url) ? field_minutes(w, url) : occursin("geomag.usgs", url) ? usgs(w, url) :
               occursin("CMEAnalysis", url) ? analyses(w, url) : occursin("WSAEnlil", url) ? simulations(w, url) : occursin("epam", url) ? ions(w) : occursin("for.request", url) ? dst_month(w, url) : occursin("omni2_", url) ? omni_year(w, url) : intermagnet(w, url)
        trouble == "cut" && return 200, text[1:length(text)÷2], w.now
        return 200, text, w.now
    end
    return answer
end

end
