using Test, Random, SolarSINDy

@testset "Dst forecast fit and warning verification" begin
    x = [-100., -110., -99., -80., -75., -110.]
    y = [-100., -90., -100., -90., NaN, missing]
    r = dst_verification(x, y; levels=(-100.,), curves=true)
    @test r.n == 4 && r.unavailable == 2
    @test r.rmse ≈ sqrt(501/4) && r.mae == 31/4 && r.mean_error ≈ -9/4
    @test r.slope ≈ .45 && r.intercept ≈ -54.5
    @test r.prediction_efficiency ≈ -4.01
    a = only(r.events)
    @test (a.hits, a.misses, a.false_alarms, a.correct_negatives) == (1, 1, 1, 1)
    @test (a.false_alarm_ratio, a.frequency_bias, a.threat_score) == (.5, 1., 1/3)
    @test a.true_skill == a.heidke_skill == 0
    @test a.roc_auc == .5
    @test a.roc[1].threshold === missing && a.roc[1].false_alarms == 0
    @test a.roc[end].detection == a.roc[end].false_detection == 1.
    @test only(filter(t -> isequal(t.threshold, -100.), a.roc)).hits == 1
    @test Tuple(e.level for e in dst_verification(x, y).events) ==
          StormForecaster.STORM_LEVELS_NT

    # Within a tie there is no ordering information.
    z = dst_verification(fill(-100., 4), [-100., -99., -100., -99.];
                         levels=[-100.], curves=true)
    u = only(z.events)
    @test u.roc_auc == .5 && length(u.roc) == 2 && u.hits == u.false_alarms == 2
    @test ismissing(z.correlation) && z.slope == 0. && z.intercept == -100.
    @test u.frequency_bias == 2 && u.detection == u.false_detection == 1
    quiet = dst_verification(fill(-90, 3), fill(-95, 3); levels=(-100,))
    v = only(quiet.events)
    @test v.roc === nothing && v.false_detection == 0 && v.correct_negatives == 3
    @test all(ismissing, (v.roc_auc, v.detection, v.heidke_skill, v.false_alarm_ratio,
                          v.frequency_bias, quiet.slope, quiet.intercept,
                          quiet.correlation, quiet.prediction_efficiency))
    @test only(dst_verification([-90., -101.], [-101., -90.]; levels=(-100.,)).events).heidke_skill == -1
    @test only(dst_verification([0., -0., -1.], [0., -1., -1.]; levels=(-1.,)).events).roc_auc == .75

    # Adjacent integers above 2^53 remain distinguishable.
    t = -(Int64(1) << 60)
    w = dst_verification([t-2, t+2], [t-1, t+1]; levels=(t,))
    @test w.slope == 2 && w.intercept == -t && w.mean_error == 0
    @test only(w.events).heidke_skill == only(w.events).roc_auc == 1
    @test_throws DimensionMismatch dst_verification([1.], [-90., -100.])
    for bad in (([], []), ([1.], [missing]), ([NaN], [1.]), ([true], [1.]),
                ([1.], [false]), ([1.], [Inf]), ([0., Inf], [0., missing]))
        @test_throws ArgumentError dst_verification(bad...)
    end
    for levels in ((), [-100., -100.], [NaN], [Inf], [true], "low")
        @test_throws ArgumentError dst_verification([1.], [0.]; levels)
    end

    # The warning threshold and an endpoint can be exactly equal thirds.
    # Independent integer counts at that scale must give the same ROC.
    large = Int64(1) << 60
    x = large .+ [-6, -1, -1, 0, 1, 2, 5, 9]
    y = large .+ [-3, 0, -6, 3, -1, 1, 5, 9]
    z = dst_verification(x .// 3, y .// 3; levels=(large//3,), curves=true)
    q = only(z.events)
    @test (q.hits, q.misses, q.false_alarms, q.correct_negatives) == (3, 1, 1, 3)
    @test q.heidke_skill == q.true_skill == .5
    @test length(q.roc) == 1 + length(unique(x))

    # Independent pairwise area, including tied and imbalanced samples.
    rng = Random.Xoshiro(888)
    for trial in 1:50
        p = rand(rng, -112:-88, 45)
        y = rand(rng, -112:-88, 45)
        y[1], y[2] = -100, -99
        r = only(dst_verification(p, y; levels=(-100,), curves=true).events)
        pos = p[y .<= -100]
        neg = p[y .> -100]
        concordance = sum(a < b ? 1. : a == b ? .5 : 0. for a in pos, b in neg)
        @test r.roc_auc == concordance / (length(pos) * length(neg))
        area = 0.
        for k in 2:length(r.roc)
            left, right = r.roc[k-1:k]
            @test right.hits == count(<=(right.threshold), pos)
            @test right.false_alarms == count(<=(right.threshold), neg)
            area += (right.false_detection - left.false_detection) *
                    (right.detection + left.detection) / 2
        end
        @test r.roc_auc ≈ area
    end
end
