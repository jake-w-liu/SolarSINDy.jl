@testset "Exact ring-current evolution and time averages" begin
    coefficients = (10., 8., 5., 0.5, 6., 4., 50., 0.5, 0.1, 80., 3.)
    q = SF.StormEquation(coefficients...; integration=:analytic)
    @test SF.StormEquation(coefficients...) == Q0
    @test Q0.integration == :euler
    @test SF.StormEquation(coefficients...; integration=:euler) == Q0
    @test SF.equation_only_model(q).identity == "storm-equation+analytic"
    @test_throws ArgumentError SF.StormEquation(coefficients...; integration=:unknown)
    @test_throws ArgumentError SF.StormEquation(Base.setindex(coefficients, 1e308, 3)...)
    @test_throws ArgumentError SF.StormEquation(Base.setindex(coefficients, 1e308, 8)...)
    @test_throws ArgumentError SF.StormEquation(Base.setindex(coefficients, Inf, 11)...)
    @test SF.input_rate(q, 1e308) ≈ -250.0
    @test SF.input_rate(q, 0.0) == 0.0

    # Independent equilibrium form. Integrate x(t)-τs by hand and
    # evaluate at high precision even when the two large terms cancel.
    function reference(x, s, tau)
        a, b, t = BigFloat.((x, s, tau))
        balance = b * t
        decay = exp(-1 / (12t))
        return balance + (a - balance) * decay, balance + (a - balance) * (12t) * (1 - decay)
    end
    setprecision(BigFloat, 320) do
        for tau in (1e-18, 0.01, 1/12, 1/3, 2/3, 1.0, 2.4, 80.0, 1e18),
            x in (-600., 0., 9.), s in (-240., 0., 2.)
            a, b = SF.analytic_step(x, s, tau)
            expected, average = reference(x, s, tau)
            @test isapprox(a, Float64(expected); atol=2e-13, rtol=2e-14)
            @test isapprox(b, Float64(average); atol=2e-13, rtol=2e-14)
            @test min(x, a) - 2e-13 <= b <= max(x, a) + 2e-13
        end
        # One hour with alternating field, pressure and quiet steps.
        # Neither an endpoint nor their trapezoidal mean is the bin average.
        e = repeat([0., 18., 160., 0.5], 3)
        p = repeat([0.1, 12., 3.], 4)
        x, y = big"-62.0", big"-30.0"    # Dst=-80, b√P-c=12
        integrated, total = big"0.0", big"0.0"
        for j in eachindex(e)
            E, P = BigFloat.((e[j], p[j]))
            r = max(E - big"0.5", big"0.0")
            rate = -250r * sqrt(max(P, big"0.3") / 3) / sqrt(2500+r^2)
            x, u = reference(x, 9rate/10, 3 + 24/(4+E))
            y, v = reference(y, rate/10, 80)
            integrated += (u+v+10sqrt(P)-8)/12
            total += rate/12
        end
        out = zeros(1)
        last = SF.run_storm!(out, q, e, p, -80., 4., -30.)
        back, input = SF.run_back(q, e, p, -80., 4., -30.)
        @test last == back
        @test last ≈ Float64(x+y+10sqrt(BigFloat(p[end]))-8) rtol=3e-14
        @test only(out) ≈ Float64(integrated) rtol=3e-14
        @test input ≈ Float64(total) rtol=3e-14
        @test SF.slow_values(q, e, p)[end] ≈
            Float64(y + 30exp(-big"1.0"/80)) rtol=3e-14
        # All 64 ensemble members use the same integration as one wind.
        runs = SF.CoreRuns()
        fill!(runs.fast, -62.)
        fill!(runs.slow, -30.)
        fill!(runs.many, 0.)
        for j in eachindex(e)
            fill!(runs.step, e[j])
            SF.step_winds!(runs, q, 1, SF.pressure_factor(q,p[j]), SF.pressure_level(q,p[j]), 1/12)
        end
        @test all(z -> isapprox(z, only(out); rtol=3e-14), runs.many[:,1])
        @test all(z -> isapprox(z, Float64(y); rtol=3e-14), runs.slow)
    end
end

@testset "A decay shorter than one bin cannot reverse the current" begin
    for (slow, fast) in ((0.01, 0.01), (80., 0.01), (0.01, 3.), (nextfloat(0.), nextfloat(0.)))
        a = (0., 0., 5., 0.5, 0., 4., 50., 0.5, 0.1, slow, fast)
        q = SF.StormEquation(a...)
        @test q == SF.StormEquation(a...; integration=:analytic)
        @test_throws ArgumentError SF.StormEquation(a...; integration=:euler)
        y = zeros(7)
        last = SF.run_storm!(y, q, zeros(84), fill(4.,84), -100., 3., -20.)
        @test all(isfinite, y) && issorted(y) && -100 <= first(y) <= last <= 0
        @test last ≈ -80exp(-7/fast)-20exp(-7/slow) atol=1e-12
        @test sum(y) ≈ 80fast*expm1(-7/fast) + 20slow*expm1(-7/slow) atol=1e-12
        @test 0 <= SF.slow_multiplier(q) < 1
    end
    for tau in (3., 1/12, 0.01)
        q = SF.StormEquation(10,8,5,0.5,6,4,50,0.5,0.1,tau,tau; integration=:analytic)
        h = history(sample_history(; days=28))
        wind = SF.WindRun(q,h)
        e,p = SF.slow_wind(h)
        delay = SF.DRIVEN_TRAVEL_STEPS
        n = length(wind.driven)
        full = zeros(n)
        SF.run_storm!(full,q,[zeros(delay); e],[fill(2.,delay); p],
                      SF.pressure_level(q,2.),2.,0.)
        @test full ≈ wind.driven
    end
end
