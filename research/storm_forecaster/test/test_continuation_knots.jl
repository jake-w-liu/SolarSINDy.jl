module ContinuationKnots
using Test
include(joinpath(@__DIR__,"..","..","..","src","storm_forecaster","StormForecaster.jl"))
const S = StormForecaster

# Independent barycentric interpolation. A missing neighbour can affect
# the open interval on its side of a knot, never the knot itself.
function expected(m,current,hours,quiet)
    m==0 && return current
    knots = 30:60:390
    i = findfirst(==(m),knots)
    isnothing(i) || return hours[i]
    m>=390 && return m<=420 ? last(hours) : quiet+(last(hours)-quiet)*exp((420-m)/600)
    m<30 && return ((30-m)*current+m*hours[1])/30
    j = findlast(<(m),knots)
    return ((knots[j+1]-m)*hours[j]+(m-knots[j])*hours[j+1])/60
end

@testset "Wind and pressure interpolation at every knot" begin
    times = [0,1,419,420,421,1020,[k+d for k in 30:60:390 for d in -1:1]...]
    for missing_at in -1:7
        h = [2.,4.,5.,6.,12.,1.,21.]
        now = missing_at==0 ? NaN : 8.
        missing_at>0 && (h[missing_at]=NaN)
        for m in times
            driver = S.continued(:predicted,now,Float64(m),Tuple(h))
            pressure = S.later_pressure(now,Float64(m),true,h)
            @test isapprox(driver,expected(m,now,h,S.QUIET_FIELD_MV_M);nans=true,atol=2e-14)
            @test isapprox(pressure,expected(m,now,h,S.QUIET_PRESSURE_NPA);nans=true,atol=2e-14)
        end
        for t in (-1.,-30.,NaN,Inf,-Inf)
            @test_throws ArgumentError S.through_hours(now,t,h,.35)
        end
    end
    @test S.through_hours(8.,0.,fill(NaN,7),.35)==8.
    @test S.through_hours(8.,390.,collect(1.:7.),.35)==7.
    @test S.through_hours(8.,420.,collect(1.:7.),.35)==7.
    @test_throws DimensionMismatch S.through_hours(8.,390.,zeros(6),.35)
end

@testset "Both equation integrators and the predicted O'Brien reference" begin
    e = [2.,3.,4.,4.,5.,4.,26.]
    p = [2.,3.,2.,3.,2.,1.,15.]
    w = S.WindWindow()
    fill!(w.driver,3.)
    fill!(w.pressure,2.)
    now = S.PresentWind(3.,2.,2.,12,60.,S.WINDOW_BINS+1)
    drive = [expected(5k,3.,e,S.QUIET_FIELD_MV_M) for k in 1:84]
    pressure = [expected(5k,2.,p,S.QUIET_PRESSURE_NPA) for k in 1:84]
    for method in (:euler,:analytic)
        q = S.StormEquation((getfield(S.DEFAULT_EQUATION,k) for k in 1:11)...;integration=method)
        direct = zeros(7)
        S.run_storm!(direct,q,drive,pressure,-30.,2.,-5.)
        r = S.CoreRuns()
        S.run_core!(r,q,w,now,-30.,-5.,e,nothing,NaN,p)
        @test r.hourly[:,1] ≈ direct atol=1e-10
        # The earlier cap of 5.999 retained 0.1% of hour six in the
        # final plateau. Reconstruct that convention as a control.
        ea,pa = copy(drive),copy(pressure)
        ea[78:84] .= e[6]+(5.999-5)*(e[7]-e[6])
        pa[78:84] .= p[6]+(5.999-5)*(p[7]-p[6])
        original = zeros(7)
        S.run_storm!(original,q,ea,pa,-30.,2.,-5.)
        S.run_core!(r,q,w,now,-30.,-5.,e,nothing,NaN,p,S.NO_ZERO,S.OriginalCurve)
        @test r.hourly[:,1] ≈ original atol=1e-10
        @test direct[1:6]==original[1:6]
        @test abs(direct[7]-original[7])>1e-4
    end
    reference = zeros(8)
    S.run_second!(reference,w,now,-30.;driving=e)
    direct = zeros(7)
    x = -30. - (7.26sqrt(2.)-11)
    for i in eachindex(drive)
        tau = 2.4exp(9.74/(4.69+drive[i]))
        equilibrium = -4.4max(0.,drive[i]-.49)*tau
        x = equilibrium+(x-equilibrium)*exp(-1/(12tau))
        direct[cld(i,12)] += (x+7.26sqrt(2.)-11)/12
    end
    @test reference ≈ [direct;minimum(direct)] atol=1e-10
    old = zeros(8)
    S.run_second!(old,w,now,-30.;driving=e,curve=S.OriginalCurve)
    @test old[1:6]==reference[1:6]
    @test abs(old[7]-reference[7])>1e-4
end
end
