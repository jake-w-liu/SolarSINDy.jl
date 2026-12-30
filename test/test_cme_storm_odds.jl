# Tests of the storm odds of coronal mass ejections.
module CMEStormOddsTests
# Where the expected values come from:
#   hand calculation  worked out with the calculator `bc` (24 digits) from the formulas, without this program and without the Python program
#   textbook          Meeus, Astronomical Algorithms, example 29.a: tilt of the solar axis on 1992 October 13 = +5.99 degrees
#   Python program    reference/cases.json and cases_v2.json: 41 real forecasts computed by the numpy programs that were used for the fits and the tests
#   properties        statements that must hold for any parameters (order, limits, no use of later information)
using Test, Dates, JSON
using SolarSINDy.CMEStormOdds
const HERE = joinpath(@__DIR__, "reference", "cme_storm_odds")
const C = CMEStormOdds
const model, model2 = load_model(joinpath(HERE, "model_version1.toml")), load_model(joinpath(HERE, "model_test_2026.toml"))
at(h) = Millisecond(round(Int, h * 3.6e6))

@testset verbose=true "CMEStormOdds" begin

@testset "Sun and geometry" begin
    @test C.sub_earth_latitude(DateTime(1992, 10, 13)) ≈ 5.99 atol = 0.005                                   # textbook, two decimals
    @test abs(C.sub_earth_latitude(DateTime(2026, 6, 6))) < 0.2 && abs(C.sub_earth_latitude(DateTime(2026, 12, 7))) < 0.2       # the Earth crosses the solar equator
    @test C.sub_earth_latitude(DateTime(2026, 9, 8)) ≈ 7.25 atol = 0.01
    @test C.sub_earth_latitude(DateTime(2026, 3, 6)) ≈ -7.25 atol = 0.01
    t = DateTime(2026, 9, 8); b = C.sub_earth_latitude(t)
    @test C.earth_angle(b, 0, t) ≈ 0 atol = 1e-6
    @test C.earth_angle(b + 30, 0, t) ≈ 30 atol = 1e-9
    @test C.earth_angle(-b, 180, t) ≈ 180 atol = 1e-6
    @test C.earth_angle(0, 90, t) ≈ 90 atol = 1e-9                                                          # the limb, seen from any latitude of the Earth
    @test C.margin(ConeFit(t, 800, b - 10, 0, 45, t)) ≈ 35 atol = 1e-9
    @test C.datetime(C.hours(DateTime(2026, 12, 22, 19, 54, 30, 123))) == DateTime(2026, 12, 22, 19, 54, 30, 123)
    @test C.hours(DateTime(2000, 1, 2, 6)) == 30
end

@testset "Decay of a storm in progress" begin
    @test C.decaying_storm(50, 5, 0.5, 0; fade=Inf) ≈ 56.109644922340076 atol = 1e-10       # hand calculation: one step of half an hour under 5 mV/m
    @test C.decaying_storm(100, 0, 10, 0) ≈ 58.909279446765276 atol = 1e-10                 # hand calculation: decay alone, 20 steps
    @test C.decaying_storm(100, 0, 10, 24) ≈ 58.909279446765276 atol = 1e-10                # a decaying storm is deepest when the window opens
    @test C.decaying_storm(30, 8, 0, 24) ≈ 91.884332189893925 atol = 1e-10                  # hand calculation: 8 mV/m that fade with an e-fold time of 6 h
    @test C.decaying_storm(30, 0.4, 0, 24) == 30                                            # below 0.49 mV/m the wind feeds nothing
end

# A situation with round numbers: window centred on 22 March (day 81, where the seasonal term is 1), Dst -25 nT, field 5 nT, speed 420 km/s, no ions above the usual level.
flat_dst(x) = HourlySeries(DateTime(2027, 2, 1), fill(float(x), 24 * 50))
quiet = EarthState(dst=-25, storm_share=0.025, field=5, wind_speed=420, southward=0, ions=-0.6, yearly_field=5.5, past_dst=flat_dst(0))
disturbed = EarthState(dst=-25, field=30, wind_speed=620, southward=5, ions=-0.6, yearly_field=6.6, past_dst=flat_dst(-30))
@testset "Hand calculation: no CME" begin
    issue = DateTime(2027, 3, 21, 12)
    f = forecast(model, quiet, CME[], issue, issue, issue + Hour(24))
    @test storm_odds(f, 50) ≈ 0.092995500514621852 atol = 1e-12
    @test storm_odds(f, 100) ≈ 0.0045893516943573824 atol = 1e-12
    @test isempty(f.cmes)
    f = forecast(model2, quiet, CME[], issue, issue, issue + Hour(24))
    @test storm_odds(f, 50) ≈ 0.047967410362715527 atol = 1e-12
    @test storm_odds(f, 100) ≈ 0.0010787811440734983 atol = 1e-12
end

issue = DateTime(2027, 3, 20); opens = issue + Hour(36); closes = issue + Hour(72)
towards_earth(t) = C.sub_earth_latitude(t)
central(id, start, t21, speed; known=issue - Hour(1), runs=Simulation[], half=45) = CME(id, issue + at(start), [ConeFit(known, speed, towards_earth(issue + at(t21)), 0, half, issue + at(t21))], runs)
@testset "Hand calculation: one CME" begin
    f0 = forecast(model, quiet, CME[], issue, opens, closes)
    @test storm_odds(f0, 50) ≈ 0.16076404454018613 atol = 1e-12
    old = central("a", -30, -26, 600)                                      # 30 h old, no simulation: read as "not thought worth a simulation"
    f = forecast(model, quiet, [old], issue, opens, closes)
    @test length(f.cmes) == 1
    @test C.hours(f.cmes[1].expected) - C.hours(issue) ≈ 43.338478679277268 atol = 1e-6
    @test f.cmes[1].timing ≈ 0.81990909012462430 atol = 1e-8               # times are kept to one millisecond
    @test f.cmes[1].reach ≈ 0.32718674946849698 atol = 1e-12
    @test storm_odds(f, 50) ≈ 0.25454034263713188 atol = 1e-8
    @test storm_odds(f, 100) ≈ 0.034216107511787062 atol = 1e-8
    hit = central("b", -30, -26, 600; runs=[Simulation(issue - Hour(2), issue + Hour(40))])
    f = forecast(model, quiet, [hit], issue, opens, closes)
    @test C.hours(f.cmes[1].expected) - C.hours(issue) ≈ 43.963467537747044 atol = 1e-6
    @test f.cmes[1].reach ≈ 0.81138936778291558 atol = 1e-12
    @test storm_odds(f, 50) ≈ 0.39407526988320842 atol = 1e-8
    @test storm_odds(f, 100) ≈ 0.062007078215792799 atol = 1e-8
    young = central("c", -12, -10, 1200)                                   # 12 h old and fast, the simulation is not finished yet
    f = forecast(model, EarthState(dst=-25, storm_share=0.025, field=5, wind_speed=420, southward=0, ions=1.4), [young], issue, opens, closes)
    @test C.hours(f.cmes[1].expected) - C.hours(issue) ≈ 45.776452677988185 atol = 1e-6
    @test f.cmes[1].reach ≈ 0.90018223834872234 atol = 1e-12
    @test storm_odds(f, 50) ≈ 0.67424851799117409 atol = 1e-8
    @test storm_odds(f, 100) ≈ 0.25775190009440541 atol = 1e-8
end

@testset "Hand calculation: version 2 with every input" begin
    f = forecast(model2, disturbed, CME[], issue, opens, closes)
    @test f.other_log_median ≈ 4.0981433598292122 atol = 1e-12             # yearly field, season, field above 20 nT, speed, electric field, Dst one rotation earlier
    @test C.decaying_storm(25, 3.1, 36, 36) ≈ 8.9876669241601286 atol = 1e-10
    @test storm_odds(f, 50) ≈ 0.59565632605200329 atol = 1e-12
    @test storm_odds(f, 100) ≈ 0.21382383028703512 atol = 1e-12
    f = forecast(model2, disturbed, [central("a", -30, -26, 600)], issue, opens, closes)
    @test f.cmes[1].reach ≈ 0.21220784441177052 atol = 1e-12
    @test f.cmes[1].log_median ≈ 4.1967999862945962 atol = 1e-12
    @test storm_odds(f, 50) ≈ 0.64480569521436835 atol = 1e-8
    @test storm_odds(f, 100) ≈ 0.24535061184195135 atol = 1e-8
end

@testset "Limit of the field and of the size" begin
    @test C.bent.([0, 7.5, 20], Ref((20.0, 50.0))) == [0, 7.5, 20]         # as measured up to 20 nT
    @test C.bent.([25, 30, 48, 100], Ref((20.0, 50.0))) ≈ [24.605548253281578, 28.504060682786322, 38.202778373942052, 47.915496463315954] atol = 1e-12      # hand calculation
    x = C.bent.(0:0.5:300, Ref((20.0, 50.0))); @test all(diff(x) .> 0) && maximum(x) < 50 && maximum(abs.(diff(x, dims=1)[2:end] .- diff(x, dims=1)[1:end-1])) < 0.01        # smooth, rising, below the limit
    for m in (model, model2), field in (5, 30, 48, 100), south in (0, 0.9field)
        f = forecast(m, EarthState(dst=-30, storm_share=0.05, field=field, wind_speed=700, southward=south, yearly_field=7), CME[], issue, issue, issue + Hour(24))
        @test mean_storm_size(f) ≈ sum(storm_size(f, q) for q in 0.0005:0.001:0.9995) * 0.001 rtol = 0.005      # median, mean and ranges belong to one distribution: the mean is the integral of the quantiles
        @test storm_size(f, 0.999) <= 1000 && mean_storm_size(f) <= 1000
    end
    calm = EarthState(dst=-10, storm_share=0.05, field=48, wind_speed=400, southward=0, ions=-0.6, yearly_field=6.8); december = DateTime(2026, 12, 22, 12)     # 48 nT, everything else quiet
    f, g = [forecast(m, calm, CME[], december, december, december + Hour(24)) for m in (model, model2)]
    @test [storm_odds(f, 50), storm_odds(f, 200), storm_odds(f, 300), storm_size(f, 0.5) / 1000] ≈ [0.78878910552749693, 0.58243377331750382, 0.45455574786930262, 0.26331481472650089] atol = 1e-10       # hand calculation
    @test [storm_odds(g, 50), storm_odds(g, 200), storm_odds(g, 300), storm_size(g, 0.5) / 1000] ≈ [0.68941680131607096, 0.16631844907571670, 0.051852844408519501, 0.093673842096948449] atol = 1e-10
    @test_throws ArgumentError storm_odds(f, 1500)
end

@testset "Arrival windows" begin
    a = arrival(model, central("a", -30, -26, 600), issue)                 # speed alone: centre +9.1 h, 68 % range -17.9 to +26.9 h, 90 % range -26.5 to +49.3 h
    x(t) = C.hours(t) - C.hours(issue) - 43.338478679277268
    @test [x(a.centre), x(a.low68), x(a.high68), x(a.low90), x(a.high90)] ≈ [9.1, -17.9, 26.9, -26.5, 49.3] atol = 1e-6
    @test !a.simulated && a.reach ≈ 0.32718674946849698
    b = arrival(model, central("b", -30, -26, 600; runs=[Simulation(issue - Hour(2), issue + Hour(40))]), issue)
    y(t) = C.hours(t) - C.hours(issue) - 43.963467537747044
    @test [y(b.centre), y(b.low68), y(b.high68), y(b.low90), y(b.high90)] ≈ [-1.5, -12.6, 13.6, -23.6, 26.7] atol = 1e-6
    @test b.simulated
    c = arrival(model, central("c", -30, -26, 600; runs=[Simulation(issue - Hour(2), nothing, false, true)]), issue)       # an arrival is predicted, but its time is not usable
    @test c.centre == a.centre && c.high90 == a.high90 && !c.simulated       # time from the speed
    @test c.reach ≈ 0.81138936778291558 atol = 1e-12                         # chance as for a predicted arrival
    w = event_window(model, central("a", -30, -26, 600), issue)            # 12 h before to 36 h after the expected arrival
    @test C.hours(w[1]) - C.hours(issue) ≈ 31.338478679277268 atol = 1e-6
    @test w[2] - w[1] == Hour(48)
    late = event_window(model, central("a", -75, -70, 600), issue)         # expected about now: opens at the issue, lasts at least 24 h
    @test late[1] == issue && late[2] - late[1] >= Hour(24)
    @test event_window(model, central("a", -140, -136, 600), issue) === nothing
    @test arrival(model, central("d", -3, 1, 600; known=issue + Hour(2)), issue) === nothing
end

@testset "Only what was on file at the time of issue" begin
    t21 = issue - Hour(26); b = towards_earth(t21)
    first_fit = ConeFit(issue - Hour(20), 700, b + 20, 10, 30, t21; analysis=11, marked=true)
    base = CME("x", issue - Hour(30), [first_fit], [Simulation(issue - Hour(18), issue + Hour(40))])
    later = CME("x", issue - Hour(30), [first_fit, ConeFit(issue + Minute(1), 2500, b, 0, 90, t21; analysis=12)], [Simulation(issue - Hour(18), issue + Hour(40)), Simulation(issue + Minute(1), nothing)])
    unborn = CME("y", issue + Hour(1), [ConeFit(issue - Hour(1), 2500, b, 0, 90, t21)])
    unknown = CME("z", issue - Hour(30), [ConeFit(issue + Hour(1), 2500, b, 0, 90, t21)])
    f, g = [forecast(model, quiet, v, issue, opens, closes) for v in ([base], [later, unborn, unknown])]
    @test storm_odds(f, 50) == storm_odds(g, 50) && length(g.cmes) == 1
    @test storm_odds(forecast(model, quiet, [later], issue + Minute(2), opens, closes), 100) != storm_odds(forecast(model, quiet, [base], issue + Minute(2), opens, closes), 100)
    # which set of values counts
    v2 = ConeFit(issue - Hour(10), 750, b, 0, 30, t21; analysis=11, version=2, marked=true)
    unmarked = ConeFit(issue - Hour(1), 900, b, 0, 30, t21; analysis=13, marked=false)
    shock = ConeFit(issue - Hour(2), 950, b, 0, 30, t21; analysis=14, marked=true, shock_front=true)
    from_run = ConeFit(issue - Hour(1), 999, b, 0, 30, t21; analysis=0, marked=true)
    speed(cones, t=issue) = C.cone_at(CME("x", issue - Hour(30), cones), t).speed
    @test speed([v2, first_fit]) == 750                                     # the newest version of the same analysis
    @test speed([first_fit, v2], issue - Hour(15)) == 700                   # but not before it was filed
    @test speed([v2, unmarked]) == 750                                      # marked as most accurate before newer
    @test speed([v2, shock]) == 750                                         # leading edge before shock front
    @test speed([shock, unmarked]) == 950
    @test speed([from_run, first_fit]) == 700                               # an analysis before the inputs of a run
    @test speed([from_run]) == 999
    # Dst one rotation before a window is used only if it was known at the issue: the window opens 27.27 days after the last hour of a storm
    storm = HourlySeries(issue - Day(3), fill(-90.0, 48)); far = issue + Day(26)
    @test isnan(C.rotation_mean(storm, C.hours(issue) - 30, C.hours(far), C.hours(far) + 24)) && C.rotation_mean(storm, C.hours(issue) + 20, C.hours(far), C.hours(far) + 24) == -90
end

@testset "Entries of the same name count once" begin
    a = central("a", -30, -26, 600); run = Simulation(issue - Hour(2), issue + Hour(40)); hit = central("a", -30, -26, 600; runs=[run])
    odds(m, cmes) = storm_odds(forecast(m, quiet, cmes, issue, opens, closes), 50)
    for m in (model, model2)
        @test odds(m, [hit, hit]) == odds(m, [hit]) == odds(m, fill(hit, 5))
        @test odds(m, [a, hit]) == odds(m, [hit, a]) == odds(m, [hit])      # the parts of one CME are put together
    end
    both = merge_entries([a, central("b", -40, -36, 900), hit])
    @test [c.id for c in both] == ["a", "b"] && both[1].runs == [run] && length(both[1].cones) == 1
    @test length(outlook(model2, quiet, [hit, hit], issue).cmes) == 1
end

@testset "First sight uses only records on file" begin
    t = DateTime(2016, 5, 22, 12)
    visible = CME("a", t - Hour(54), [ConeFit(t - Hour(48), 700., 0., 0., 45., t - Hour(49))])
    later = CME("a", t - Day(12), [ConeFit(t + Millisecond(1), 700., 0., 0., 45., t + Hour(3))])
    run = CME("a", t - Day(12), ConeFit[], [Simulation(t + Millisecond(1), t + Hour(40))])
    state = EarthState()
    now(v) = outlook(model2, state, v, t)
    p(v) = storm_odds(forecast(model2, state, v, t, t, t + Day(1)), 100)
    @test simulations_down([visible], t)
    for xs in ([visible, later], [later, visible], [visible, run])
        @test simulations_down(xs, t)
        @test only(now(xs).cmes).first_sight == visible.start
        @test p(xs) == p([visible])
    end
    @test only(merge_entries([visible, later])).start == later.start  # complete catalogue
    # A very slow CME is still in transit at exactly six days.
    slow = CME("b", t - Day(6), [ConeFit(t - Day(5), 60., 0., 0., 45., t - Day(5))])
    @test only(now([slow]).cmes).id == "b"
    @test length(forecast(model2, state, [slow], t, t, t + Day(1)).cmes) == 1
    @test isempty(outlook(model2, state, [slow], t + Millisecond(1)).cmes)
end

@testset "Properties" begin
    a, b = central("a", -30, -26, 600), central("b", -40, -36, 900; runs=[Simulation(issue - Hour(3), issue + Hour(45))])
    sizes = [20, 30, 50, 75, 100, 150, 200, 300, 500]
    for m in (model, model2)
        f0, f1, f2 = [forecast(m, quiet, v, issue, opens, closes) for v in (CME[], [a], [a, b])]
        for f in (f0, f1, f2)
            p = [storm_odds(f, s) for s in sizes]
            @test all(diff(p) .< 0) && all(0 .< p .< 1)
            for q in (0.05, 0.16, 0.5, 0.84, 0.95)
                y = storm_size(f, q)
                y >= 20 && @test storm_odds(f, y) ≈ 1 - q atol = 1e-9       # sizes and odds are the same distribution
            end
            fine = 0.0005:0.001:1000                                        # mean by an independent sum of the odds
            @test mean_storm_size(f) ≈ sum(1 - C.below(f, y) for y in fine) * 0.001 rtol = 0.002
        end
        @test all(storm_odds(f0, s) < storm_odds(f1, s) < storm_odds(f2, s) for s in sizes)             # more causes, larger odds
        @test storm_odds(forecast(m, quiet, [b, a], issue, opens, closes), 50) == storm_odds(f2, 50)    # the order of the catalogue does not matter
        away = CME("w", issue - Hour(30), [ConeFit(issue - Hour(1), 600, 0, 180, 30, issue - Hour(26))])
        @test storm_odds(forecast(m, quiet, [away], issue, opens, closes), 50) == storm_odds(f0, 50)    # a CME that leaves on the far side changes nothing
        stormy = EarthState(dst=-150, storm_share=0.025, field=25, wind_speed=700, southward=15, ions=-0.6, yearly_field=5.5)
        near, far = [storm_odds(forecast(m, stormy, CME[], issue, issue + Hour(h), issue + Hour(h + 24)), 100) for h in (0, 72)]
        @test near > 0.9 && far < 0.1                                       # a storm in progress counts now and fades
        more_ions = EarthState(dst=-25, storm_share=0.025, field=5, wind_speed=420, southward=0, ions=2, yearly_field=5.5, past_dst=flat_dst(0))
        @test storm_odds(forecast(m, more_ions, [a], issue, opens, closes), 100) > storm_odds(f1, 100)
        @test storm_odds(forecast(m, more_ions, CME[], issue, opens, closes), 100) == storm_odds(f0, 100)   # ions speak only about a CME that is under way
        limb = CME("l", issue - Hour(60), [ConeFit(issue - Hour(50), 600, 0, 30, 20, issue - Hour(56))])
        @test storm_odds(forecast(m, quiet, [limb], issue, issue + Hour(1), issue + Hour(25); simulations_running=false), 50) > storm_odds(forecast(m, quiet, [limb], issue, issue + Hour(1), issue + Hour(25)), 50)
        longer = forecast(m, quiet, [a, b], issue, opens, opens + Hour(48))
        @test all(storm_odds(longer, s) >= storm_odds(f2, s) for s in sizes)                             # a longer window never has smaller odds
    end
    strong_year, weak_year = [forecast(model2, EarthState(dst=-25, field=5, wind_speed=420, southward=0, yearly_field=y), [a], issue, opens, closes) for y in (7.6, 3.9)]
    @test all(storm_odds(strong_year, s) > storm_odds(weak_year, s) for s in sizes)
    before(x) = storm_odds(forecast(model2, EarthState(yearly_field=5.5, past_dst=flat_dst(x)), CME[], issue, opens, closes), 50); @test before(-60) > before(-20) > before(10)      # activity returns with the rotation of the Sun
end

@testset "Missing and impossible inputs" begin
    usual = (dst=-15, storm_share=0.03, field=5, wind_speed=420, southward=0, ions=-0.6, past_dst=flat_dst(0))
    for m in (model, model2), (a, b) in ((opens, closes), (issue, issue + Hour(24)))        # a missing value counts like the usual one, also in a window that opens at once, where the present Dst counts most
        f, g = [forecast(m, e, CME[], issue, a, b) for e in (EarthState(), EarthState(; usual..., yearly_field=m.usual_field))]
        @test storm_odds(f, 50) ≈ storm_odds(g, 50) atol = 1e-12
    end
    f = forecast(model, EarthState(), CME[], issue, opens, closes)
    @test all(isfinite, [storm_odds(f, 50), storm_size(f, 0.95), mean_storm_size(f)])
    @test_throws ArgumentError EarthState(dst=9999)
    @test_throws ArgumentError EarthState(dst=-999)
    @test EarthState(wind_speed=999).wind_speed == 999                      # a possible speed and no mark for a missing value
    @test_throws ArgumentError EarthState(wind_speed=-9999.9)
    @test_throws ArgumentError EarthState(ions=-1e5)
    @test_throws ArgumentError EarthState(yearly_field=999.9)
    @test_throws ArgumentError ConeFit(issue, NaN, 0, 0, 30, issue)
    @test_throws ArgumentError ConeFit(issue, 0, 0, 0, 30, issue)
    @test_throws ArgumentError forecast(model, quiet, CME[], issue, issue - Hour(1), closes)
    @test_throws ArgumentError forecast(model, quiet, CME[], issue, opens, opens + Hour(2))
    @test_throws ArgumentError forecast(model, quiet, CME[], issue, opens, opens + Hour(72))
    @test_throws ArgumentError storm_odds(f, 10)
    @test_throws ArgumentError storm_size(f, 1.0)
    @test C.is_fill.([999, -999, 999.9, 9999, 9999.99, -99999, 99999.9, 998, 1000, 0, -422, 750]) == [true, true, true, true, true, true, true, false, false, false, false, false]
    @test missing_inputs(model2, EarthState()) == [:dst, :field, :wind_speed, :southward, :ions, :yearly_field, :past_dst]
    @test missing_inputs(model, EarthState(dst=-5)) == [:field, :wind_speed, :southward, :ions, :storm_share] && isempty(missing_inputs(model2, quiet))
    @test isempty(outside_fit(model, quiet)) && isempty(outside_fit(model2, EarthState()))      # usual and missing values need no notice
    notice = outside_fit(model, EarthState(dst=-25, storm_share=0.025, field=30, wind_speed=420, southward=0, ions=-0.6))
    @test length(notice) == 1 && startswith(notice[1], "field = 30")                             # the false alarm of October 2026
    @test length(outside_fit(model, EarthState(dst=-400, field=60, wind_speed=1100, southward=45))) == 4      # the state of a storm like that of May 2024
    folder, text = mktempdir(), read(joinpath(HERE, "model_test_2026.toml"), String)
    for (k, (a, b)) in enumerate((r"log_transit_600 = .*" => "log_transit_600 = nan", "format = 2" => "format = 7", "soon_field = -" => "sun_field = -", r"field_limit = .*" => "field_limit = 10.0"))
        @test occursin(a, text); path = joinpath(folder, "broken$k.toml"); write(path, replace(text, a => b)); @test_throws ErrorException load_model(path)
    end
end

@testset "Model integrity and numerical limits" begin
    mktempdir() do d
        path = joinpath(d, "fixture.toml")
        function changed(update)
            z = C.TOML.parsefile(joinpath(HERE, "model_test_2026.toml"))
            update(z)
            open(io -> C.TOML.print(io, z), path, "w")
            return load_model(path)
        end
        @test_throws ErrorException changed(z -> z["format"] = true)
        for (section, key, value) in (("other_activity", "season", true),
            ("cme_reach", "waiting", Any[1., 2., true, 4.]), ("cme_reach", "waiting_hours", -1.),
            ("other_activity", "log_shape", 1024.), ("cme_size", "log_shape", -1024.),
            ("cme_arrival", "log_transit_600", 900.), ("cme_arrival", "transit_exponent", 1.e6),
            ("cme_arrival", "end_shift", 80.), ("cme_arrival", "simulation_shift", 1.e100),
            ("range_of_fit", "field", [30., 5.]))
            @test_throws ErrorException changed(z -> z[section][key] = value)
        end
        flat = changed(z -> foreach(k -> delete!(z["other_activity"], String(k)), C.OTHER_INPUTS))
        t = DateTime(2016, 5, 22)
        f = forecast(flat, EarthState(), CME[], t, t, t + Day(1))
        @test f.other_log_median == flat.other.constant
    end
    tiny = C.Cause(0., Pair{Symbol,Float64}[], 2., 1.e-20)
    @test C.below(tiny, 0., 1.) ≈ inv(1 + exp(-2))
    @test abs(C.decaying_storm(150., 3., 1.e6, 24.)) < 1.e-300
end

@testset "Exact Dst availability" begin
    h = DateTime(2016, 5, 22, 10)
    dst = HourlySeries(h, [-100.])
    @test isnan(earth_state(h + Hour(2) - Millisecond(1); dst).dst)
    @test earth_state(h + Hour(2); dst).dst == -100.
    @test earth_state(h + Hour(5); dst).dst == -100.
    @test isnan(earth_state(h + Hour(5) + Millisecond(1); dst).dst)
end

@testset "Unique hourly coverage and physical vectors" begin
    t = DateTime(2016, 5, 22, 12)
    h = t - Hour(2)
    @test isnan(only(hourly_means(fill(h + Minute(1), 40), fill(90., 40)).values))
    stamps = collect(h:Minute(1):h + Minute(19))
    @test only(hourly_means([stamps; h], [collect(1.:20.); 1.]).values) == 10.5
    @test isnan(only(hourly_means([stamps; h], [collect(1.:20.); 2.]).values))
    @test isnan(only(hourly_means([h], [90.]; cadence=Minute(1)).values))
    @test_throws ArgumentError hourly_means([h], [90.]; cadence=Minute(0))
    @test earth_state(t; wind_speed=HourlySeries(h, [999.])).wind_speed == 999.
    bad = (stamps, fill(270., 20), fill(270., 20), zeros(20))
    @test isnan(earth_state(t; field=bad).field)
    # A conflict removes the entire vector at its stamp.
    v = vector_strength([stamps; h], [fill(4., 20); 7.], fill(3., 21), zeros(21))
    @test isnan(only(v.values))
end

@testset "Coverage counts distinct sampling intervals" begin
    h = DateTime(2016, 5, 22, 10)
    for (cadence, n) in ((Minute(1), 20), (Minute(5), 4))
        burst = [h + Millisecond(i) for i in 1:n]
        @test isnan(only(hourly_means(burst, ones(n); cadence).values))
        @test isnan(only(vector_strength(burst, ones(n), zeros(n), zeros(n); cadence).values))
        stamps = [h + i * cadence for i in 0:n-1]
        x = collect(1.:n)
        @test only(hourly_means([stamps; h + Second(1)], [x; 1.]; cadence).values) == (n+1)/2
        @test isnan(only(hourly_means([stamps; h + Second(1)], [x; 2.]; cadence).values))
        y = vector_strength([stamps; h + Second(1)], [x; 1.], zeros(n+1), [zeros(n); 1.]; cadence)
        @test isnan(only(y.values))
    end
end

@testset "State from hourly or shorter series" begin
    t = DateTime(2026, 12, 22, 12, 5)
    s = HourlySeries([DateTime(2026, 12, 22, h) for h in 0:12], Float64.(0:12))
    @test isequal(C.complete_hours(s, t, 3), [8.0, 9.0, 10.0])              # the hour from 11 to 12 is published only at 12:06
    @test isequal(C.complete_hours(s, t + Minute(1), 3), [9.0, 10.0, 11.0])
    @test isequal(C.complete_hours(s, DateTime(2026, 12, 22, 16, 30), 4), [12.0, NaN, NaN, NaN])     # a feed that stopped leaves gaps and no old values in their place
    gap = HourlySeries([DateTime(2026, 12, 22, h) for h in (6, 7, 10)], [1.0, 2.0, 5.0])
    @test isequal(gap.values, [1.0, 2.0, NaN, NaN, 5.0])
    @test C.newest_mean(gap, t) == 3.5                                       # valid hours among the last four complete ones: 7 and 10
    @test isnan(C.newest_mean(gap, DateTime(2026, 12, 22, 20)))
    dst = HourlySeries(DateTime(2026, 6, 1), vcat(fill(-60.0, 24 * 20), fill(-10.0, 24 * 185)))
    speeds, south, flux = HourlySeries(s.first, 300 .+ s.values), HourlySeries(s.first, -s.values), HourlySeries(s.first, fill(100.0, 13))
    e = earth_state(t; dst, field=s, wind_speed=speeds, bz=south, ion_flux=flux)
    @test e.dst == -10 && e.field == 9 && e.wind_speed == 309 && e.southward == 9 && e.ions ≈ 2 && isnan(e.yearly_field)
    first_stamp = DateTime(2026, 6, 25, 13)                                  # hours that start in the 180 days before t - 24 h: from 25 June 13:00 to 21 December 12:00
    @test e.storm_share ≈ count(k -> first_stamp <= DateTime(2026, 6, 1) + Hour(k) < DateTime(2026, 6, 21), 0:(24*205-1)) / (179 * 24)
    dip = HourlySeries([DateTime(2026, 12, 22, h) for h in 0:12], [h in 8:10 ? -40.0 : 0.0 for h in 0:12])
    @test earth_state(t; dst=dip).dst == -40                                 # hours 8, 9, 10; the hours from 11 on are not final yet
    @test isnan(earth_state(t; dst=dip).storm_share)                         # half a day is no record of 180 days
    @test earth_state(t; bz=HourlySeries(s.first, fill(3.0, 13))).southward == 0
    # the same state from one-minute, five-minute and hourly pairs of stamps and values; the minutes of an hour lie around its mean
    pairs_of(series, step) = ([series.first + Minute(m) for m in 0:step:(60*13-1)], [series.values[m÷60+1] + (iseven(m ÷ step) ? 0.5 : -0.5) for m in 0:step:(60*13-1)])
    hourly = ([DateTime(2026, 12, 22, h) for h in 0:12], Any[h == 12 ? nothing : float(h) for h in 0:12])
    for step in (1, 5)
        g = earth_state(t; field=pairs_of(s, step), wind_speed=pairs_of(speeds, step), bz=pairs_of(south, step))
        @test g.field ≈ 9 atol = 1e-9
        @test g.wind_speed ≈ 309 && g.southward ≈ 9
    end
    @test earth_state(t; field=hourly).field == 9
    few = ([DateTime(2026, 12, 22, 9) + Minute(m) for m in 0:18], fill(4.0, 19)); enough = ([DateTime(2026, 12, 22, 9) + Minute(m) for m in 0:19], fill(4.0, 20))
    @test isnan(earth_state(t; field=few).field) && earth_state(t; field=enough).field == 4      # an hour needs 20 minutes of values
    # the field with its components: strength of the hourly mean vector. A field that turns within the hour has a smaller one than its minutes, here 12 and 13 nT.
    times = [DateTime(2026, 12, 22, 9) + Minute(m) for m in 0:119]; turning = 2pi .* (0:119) ./ 60; strength(x...; notes=String[]) = earth_state(t; notes, field=(times, x...)).field
    @test strength(fill(3.0, 120), fill(4.0, 120), fill(-12.0, 120)) ≈ 13 && strength(5cos.(turning), 5sin.(turning), fill(12.0, 120)) ≈ 12 && vector_strength(times, 5cos.(turning), 5sin.(turning), fill(12.0, 120)).values ≈ [12, 12]
    @test strength([m < 60 ? 3.0 : -3.0 for m in 0:119], fill(4.0, 120), zeros(120)) ≈ 5                                                      # each hour by itself, then the mean of the hours
    first_half(a, b) = [m % 60 < 30 ? a : b for m in 0:119]; notes = String[]
    @test strength(first_half(3.0, NaN), first_half(4.0, 90.0), zeros(120)) ≈ 5 && strength(first_half(3.0, 9999.9), first_half(4.0, 90.0), zeros(120); notes) ≈ 5 && length(notes) == 1 && startswith(notes[1], "field: 60 values")      # a minute needs all three
    @test isnan(strength([m % 60 < 19 ? 3.0 : NaN for m in 0:119], fill(4.0, 120), zeros(120))) && strength([m % 60 < 20 ? 3.0 : NaN for m in 0:119], fill(4.0, 120), zeros(120)) ≈ 5
    @test_throws ArgumentError earth_state(t; field=(times, zeros(120), zeros(120), zeros(119))); @test_throws ArgumentError vector_strength(times, zeros(120), zeros(119), zeros(120))
    later = ([DateTime(2026, 12, 22, 9) + Minute(m) for m in 0:400], [m < 120 ? 4.0 : 90.0 for m in 0:400]); @test earth_state(t; field=later).field == 4       # values of the running hour and of the future do not count
    notes = String[]
    g = earth_state(t; notes, yearly_field=99.0, dst=HourlySeries(s.first, [h in 8:10 ? -999.0 : -20.0 for h in 0:12]), wind_speed=HourlySeries(s.first, [h == 10 ? 3999.0 : 400.0 for h in 0:12]), field=HourlySeries(s.first, fill(9999.9, 13)))
    @test isnan(g.dst) && g.wind_speed == 400 && isnan(g.field) && isnan(g.yearly_field) && length(notes) == 4      # impossible values are missing values, and each input with some is named
    @test_throws ArgumentError earth_state(t; field=([t], [1.0, 2.0]))
    # series as a service may pass them: empty and without a type, or with single stamps and values that are none
    hour(k) = DateTime(2026, 12, 22, k); notes = String[]
    @test isnan(earth_state(t; notes, field=([], [])).field) && isempty(notes)
    @test earth_state(t; notes, field=(Any[hour(8), hour(9), hour(10), nothing, "soon"], Any[4, missing, 6.0, 90.0, 90.0])).field == 5 && length(notes) == 1
    # three good hours whose mean equals a mark for missing data, as near 1000 km/s with whole numbers: the forecast must not end in the middle of a great storm
    @test earth_state(t; wind_speed=(hour.(8:10), [997, 1000, 1000])).wind_speed == 999
    @test earth_state(t; dst=(hour.(8:9), [-998, -1000])).dst ≈ -999 atol = 0.02
    # mean of one year that ends 45 days before the issue
    year = HourlySeries(t - Day(500), [h < 24 * 90 || h >= 24 * 455 ? 50.0 : isodd(h) ? 6.0 : 8.0 for h in 0:(24*500-1)])
    @test yearly_mean_field(t, year) ≈ 7 atol = 1e-9
    halves = HourlySeries(t - Day(500), [h < 24 * 90 || h >= 24 * 455 ? 50.0 : h < 24 * 90 + 12 * 365 ? 6.0 : 8.0 for h in 0:(24*500-1)]); @test yearly_mean_field(t, halves) ≈ 7 atol = 1e-9      # both halves of the year count
    @test isnan(yearly_mean_field(t, HourlySeries(t - Day(500), fill(6.0, 24 * 250))))     # less than half of the hours
    # the ions may be up to nine hours old, the southward field needs two hours
    @test earth_state(t; ion_flux=(hour.(2:4), [100.0, 100.0, 100.0])).ions ≈ 2 && isnan(earth_state(t; ion_flux=(hour.(0:1), [100.0, 100.0])).ions)
    @test isnan(earth_state(t; bz=(hour.(10:10), [-5.0])).southward) && earth_state(t; bz=(hour.(9:10), [-5.0, -7.0])).southward == 6
end

@testset "Simulation service" begin
    cones(k) = [CME("c$k", issue - Hour(30 + k), [ConeFit(issue - Hour(20), 600, 0, 90, 30, issue - Hour(26))]) for k in 1:k]      # they miss the Earth by 60 degrees
    @test simulations_down(cones(5), issue)
    @test !simulations_down(cones(4), issue)                                 # too few CMEs to tell
    @test !simulations_down([cones(4); cones(1)], issue)                     # the same CME twice is one CME
    @test !simulations_down(vcat(cones(5), CME("r", issue - Hour(90), [ConeFit(issue - Hour(80), 600, 0, 0, 30, issue - Hour(86))], [Simulation(issue - Hour(70))])), issue)
    # one CME that points to the Earth is enough, if it is older than a day and no run came in after it
    aimed(age, runs...) = CME("aimed", issue - Hour(age), [ConeFit(issue - Hour(age - 4), 600, 0, 0, 30, issue - Hour(age - 5))], collect(Simulation, runs))
    @test simulations_down([aimed(30)], issue) && !simulations_down([aimed(23)], issue) && !simulations_down([aimed(97)], issue) && !simulations_down([aimed(30, Simulation(issue - Hour(20)))], issue)
    other(known) = CME("other", issue - Hour(60), [ConeFit(issue - Hour(56), 600, 0, 120, 30, issue - Hour(55))], [Simulation(known)])
    @test !simulations_down([aimed(30), other(issue - Hour(10))], issue) && simulations_down([aimed(30), other(issue - Hour(50))], issue)
end

@testset "Outlook" begin
    hit = central("a", -30, -26, 900; runs=[Simulation(issue - Hour(2), issue + Hour(30))]); away = CME("w", issue - Hour(30), [ConeFit(issue - Hour(1), 600, 0, 180, 30, issue - Hour(26))])
    o = outlook(model2, quiet, [hit, away], issue)
    @test (o.issue, o.catalogue, o.simulations_running) == (issue, :ok, true) && isempty(o.missing) && isempty(o.outside_fit)
    @test [(d.opens, d.closes) for d in o.days] == [(issue + Day(k), issue + Day(k + 1)) for k in 0:2]
    @test [c.id for c in o.cmes] == ["a"]                                    # the CME that leaves behind the Sun is not listed
    @test outlook(model2, quiet, [], issue).days == outlook(model2, quiet, [away], issue).days == outlook(model2, quiet, CME[], issue).days      # an empty list needs no type
    w = o.cmes[1]; @test w.arrival.low90 < w.arrival.low68 < w.arrival.centre < w.arrival.high68 < w.arrival.high90 && w.simulated
    @test w.margin ≈ 45 atol = 1e-6
    f = forecast(model2, quiet, [hit, away], issue, issue + Day(1), issue + Day(2)); d = o.days[2]
    @test collect(d.odds) == [storm_odds(f, s) for s in (50, 100, 200, 300)] && d.size.q50 == storm_size(f, 0.5) && d.size.mean == mean_storm_size(f)
    without = outlook(model2, quiet, CME[], issue; catalogue=:unavailable, simulations=false)
    @test without.catalogue == :unavailable && !without.simulations_running && isempty(without.cmes) && without.days[2].odds.below_50 < d.odds.below_50
end

@testset "Agreement with the Python programs" begin
    z, z2 = [JSON.parse(read(joinpath(HERE, f), String)) for f in ("cases.json", "cases_v2.json")]; dt(s) = DateTime(String(s))
    catalogue = [CME(String(e.id), dt(e.start), [ConeFit(dt(c[1]), c[2], c[3], c[4], c[5], dt(c[6]); marked=c[7], shock_front=c[8], analysis=c[9], version=c[10]) for c in e.cones],
                     [Simulation(dt(r[1]), r[2] === nothing ? nothing : dt(r[2]), r[3]) for r in e.runs]) for e in z.catalogue]
    v(x) = x === nothing ? NaN : Float64(x); checked = [0, 0]
    for (c, c2) in zip(z.cases, z2.cases)
        r = c.row; @test r.id == c2.id && r.issue == c2.issue
        state = EarthState(dst=v(r.dst), storm_share=v(r.storm_share), field=v(r.field), wind_speed=v(r.wind_speed), southward=v(r.southward), ions=v(r.ions), yearly_field=c2.yearly_field, past_dst=HourlySeries(dt(c2.first_dst), v.(c2.dst)))
        for (k, m, expected) in ((1, model, r), (2, model2, c2))
            k == 1 && v(r.field) > 20 && continue                            # version 1 was fitted and tested without a limit of the field
            f = forecast(m, state, catalogue, dt(r.t), dt(r.w0), dt(r.w1); about=String(r.id))
            for (name, size) in ((:p30, 30), (:p50, 50), (:p75, 75), (:p100, 100), (:p150, 150), (:p200, 200), (:p300, 300))
                @test storm_odds(f, size) ≈ expected[name] atol = 1e-9
            end
            for (name, q) in ((:q05, 0.05), (:q16, 0.16), (:q50, 0.5), (:q84, 0.84), (:q95, 0.95))
                @test storm_size(f, q) ≈ expected[name] rtol = 1e-8
            end
            @test mean_storm_size(f) ≈ expected.mean rtol = 1e-9
            own = findfirst(p -> p.id == r.id, f.cmes)
            if k == 1 && own !== nothing
                @test f.cmes[own].reach ≈ r.own_reach atol = 1e-10
                @test f.cmes[own].timing ≈ r.own_time atol = 1e-8
                @test abs(Dates.value(f.cmes[own].expected - dt(r.own_arrival))) <= 2      # milliseconds
            end
            checked[k] += 1
        end
        @test C.rotation_mean(state.past_dst, C.hours(dt(r.t)), C.hours(dt(r.w0)), C.hours(dt(r.w1))) ≈ c2.rotation_dst atol = 1e-10
    end
    @test checked == [36, 41]
end

end
end
