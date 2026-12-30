using Test
include(joinpath(@__DIR__,"..","diagnostics","check_months.jl"))
@testset "Causal monthly coverage at the 400-hour boundary" begin
    @test_throws "check_months" MonthCheck.main(String[])
    @test_throws "view" MonthCheck.main(["absent","2"])
    withenv("HOLD_SCORES"=>"1") do
        @test_throws "HOLD_SCORES" MonthCheck.main(["absent"])
    end
    # A midnight issue belongs to the hour just ended. Include both
    # month-end issues and 399 starts of a third, incomplete month.
    t = [345:744;1017:1416;1417:1815]
    n = length(t)
    raw = collect(-3.:3.)
    d = (;dir="invented",view=0,issue=60t,full=1:n,level=zeros(n),
         y=zeros(7,n),error_sd=zeros(n),nominal=repeat(reshape(raw,7,1,1),1,7,n),
         gap=fill(.02,7,n))
    d.y[1,401:600] .= 3.
    d.y[1,801:end] .= -3.
    d.y[2,1] = NaN
    d.y[7,:] .= NaN
    d.level[[2,401]] .= -50.
    rows = MonthCheck.report(d;io=devnull)
    @test size(rows)==(6,6)
    @test count(r->r.step==.01,rows)==6
    r = rows[1,1]
    @test r.h==1 && r.step==0 && r.width==1
    @test r.months==2 && r.percentiles≈[.525,.75,.975] && r.lowest==.5
    @test r.starts==2 && r.low_covered==.5
    @test r.n==1199 && r.covered==600/1199
    @test rows[2,1].months==1 && rows[2,1].n==1198
    @test rows[2,1].covered==1 && rows[2,1].percentiles==ones(3)
    @test all(r->r.months==0 && ismissing(r.percentiles) && ismissing(r.low_covered),rows[6,:])
    @test rows[3,4].width<1
    d.issue[2] = d.issue[1]
    @test_throws "chronological" MonthCheck.summarize(d,1,0.)
end
