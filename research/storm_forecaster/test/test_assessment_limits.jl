using Test
isdefined(@__MODULE__,:StormResearch) || include(joinpath(@__DIR__,"..","storm.jl"))

@testset "Warning comparisons require eligible paired hours and windows" begin
    R = StormResearch
    n = 1050
    t = collect(0:n-1)
    # No false alarms on either side of a nonempty comparison is valid.
    dst = Float64[k%35==17 ? -120 : -5 for k in 0:n+6]
    y = [dst[j+h] for h in 1:7,j in 1:n]
    odds = zeros(8,n,3)
    for (k,x) in pairs(R.THRESHOLDS)
        odds[1:7,:,k] .= y .<= x
        odds[8,:,k] .= vec(minimum(y;dims=1)) .<= x
    end
    c = (;t,now=dst[1:n],grid=zeros(n,15,7),decide=6:6)
    d = (;full=collect(1:n),y)
    @test R.warning_checks(devnull,d,c,odds)==0

    # A different missing lead in each export leaves 875 pairs per lead,
    # including at least 20 events, but no complete reference window.
    for i in eachindex(t)
        c.grid[i,6,R.LEADS[mod1(i,length(R.LEADS))]] = NaN
    end
    for h in R.LEADS
        rows = findall(isfinite,c.grid[:,6,h])
        @test length(rows)==875 && count(<=( -100.),y[h,rows])>=20
    end
    io = IOBuffer()
    @test R.warning_checks(io,d,c,odds)==2
    @test occursin("no eligible seven-hour windows",String(take!(io)))

    # A whole lead present solely once the storm has begun is not a
    # before-onset comparison, even if every other lead does well.
    fill!(c.grid,0.)
    c.grid[c.now .> -50,6,3] .= NaN
    @test R.warning_checks(io,d,c,odds)==2
    @test occursin("no eligible pairs at 3 h",String(take!(io)))
end
