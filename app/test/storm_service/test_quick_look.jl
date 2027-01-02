# The second source of the quick-look values.
include("common.jl")

@testset "quick-look values from the data centre itself" begin
    asked(w) = count(contains("dst_realtime"), w.asked); newest(s) = maximum(keys(s.stores.quick.values)); start = DateTime(2026, 12, 31, 22, 1)
    w = FakeFeeds.World(start; dst=t -> FakeFeeds.quiet(t) - clamp((t - start) / Hour(1), 0, 100)); s = new_service(mktempdir(), w); run_until!(s, w, start + Hour(1)); @test asked(w) == 0 && !any(x -> x.name == S.KYOTO_SOURCE, S.listed_sources(s))      # not while the copy at NOAA is alive
    last = newest(s); w.fails = url -> occursin("kyoto-dst", url) ? "timeout" : ""; run_until!(s, w, start + Hour(2)); @test asked(w) == 0 && newest(s) == last
    r = run_until!(s, w, start + Hour(6)); @test 4 <= asked(w) <= 30 && newest(s) >= DateTime(2027, 1, 1, 2) && abs(r.now.value + 14) < 2 && any(x -> x.name == S.KYOTO_SOURCE && x.failures == 0, S.listed_sources(s))      # across the end of the month
    before = asked(w); w.fails = url -> ""; run_until!(s, w, start + Hour(7)); @test asked(w) <= before + 1 && w.now - newest(s) < Hour(2)
    quick = S.DstNow.QuickLookStore(); @test_throws S.SourceError S.store_kyoto_month!(quick, "<html>maintenance", start)
end
