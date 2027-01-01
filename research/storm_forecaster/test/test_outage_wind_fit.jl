# The offline fitter reads no external files for these synthetic trials.
module TestOutageWindFit
using Test, Dates, LinearAlgebra
include("check_outage_wind.jl")
const C = OutageWindCheck
const T = C.OutageWindFit
const S = T.SF

@testset "Magnetic wind regression, constant profiles and independent normal equations" begin
    n = 128
    X = ones(4,n)
    X[2,:] .= 0.
    X[3,:] .= 1:n
    Y = fill(5.,1,n)
    rows = collect(1:n)
    b = T.regression(X,Y,rows)
    @test b[1] ≈ 5. && abs(b[3]) < 1e-12
    @test iszero(b[2]) && iszero(b[4])
    @test T.regression(ones(4,n),Y,rows) == reshape([5.,0.,0.,0.],4,1)
    # Four times per day, three delays, seven days. For a centred single
    # covariate, the ridge fit shrinks only its slope by 1/(1 + penalty).
    X[3,:] .-= (n+1)/2
    linear = 5 .+ 2 .* X[3:3,:]
    beta = T.regression(X,linear,rows)
    @test beta[1] ≈ 5.
    @test beta[3] ≈ 2/(1 + sqrt(84/n))
    @test iszero(beta[2]) && iszero(beta[4])
    X[2,:] .= sin.(rows)
    X[4,:] .= cos.(rows)
    G = X*X'
    expected = (G + sqrt(84/n)*Diagonal(diag(G) .- G[:,1].^2 ./ n)) \ (X*linear')
    @test T.regression(X,linear,rows) ≈ expected
    @test_throws ErrorException T.regression(X,linear,rows[1:99])
    X[2,1] = NaN
    @test_throws ArgumentError T.regression(X,linear,rows)
    X[2,1] = 1.
    @test_throws ArgumentError T.regression(X,linear .* Inf,rows)
    X[1,1] = 0.
    @test_throws ArgumentError T.regression(X,linear,rows)
end

@testset "Outage fit cutoff excludes targets and embargo exactly" begin
    n = 130
    allowed = T.minutes(T.AVAILABLE) - T.HORIZON - T.GUARD
    times = [allowed - 360*(n-i-1) for i in 1:n]
    # The penultimate row lies exactly at the forbidden boundary.
    X = ones(S.OUTAGE_SPEED_FEATURES,n)
    wind = vcat(fill(11.,1,n),fill(-3.,1,n))
    pressure = fill(4.,7,n)
    squared_error = fill(13.0^2,n)
    wind[1,1] = NaN
    pressure[7,2:3] .= NaN
    data = (;X,wind,pressure,times,squared_error)
    m = T.fit(data)
    @test m.available == T.AVAILABLE && m.speed_rmse == 13.
    @test m.speed_rows == n-3 && m.pressure_rows == n-4
    @test m.trend[1] == -3. && all(iszero,m.trend[2:end])
    @test m.speed[1] == 11. && all(iszero,m.speed[2:end])
    @test all(row -> row[1] == 4. && all(iszero,row[2:end]),m.pressure)
    for a in (wind,pressure,X)
        a[:,end-1:end] .= 1.e9
    end
    squared_error[end-1:end] .= Inf
    @test T.fit(data).checksum == m.checksum
    @test_throws ErrorException T.fit(data; available=T.AVAILABLE+Minute(1))
end

@testset "Seven-hour pressure scoring counts unavailable estimates" begin
    constant(x)=ntuple(_->Float64(x),7)
    trial(day,issued)=C.Trial(day,6.,420.,0,false,false,false,issued,
        constant(2),constant(issued ? 4 : 2),constant(4),constant(420))
    rows = [trial(0,true),trial(50,false)]
    full = C.compare(rows,:all,:pressure)
    @test full.n == fill(2,7) && full.control == 2.
    @test isapprox(full.fit,sqrt(2.);atol=1e-6)
    @test full.days27.nb == full.days35.nb == 2
    @test all(iszero,full.missed) && all(iszero,full.false_alarm)
    supported = C.compare(rows,:supported,:pressure)
    @test supported.n == ones(Int,7) && iszero(supported.fit)
    @test supported.days27.nb == 1 && all(isnan,supported.days27.ci)
    @test C.compare(rows,:rising_field,:pressure).n == zeros(Int,7)
end
end
