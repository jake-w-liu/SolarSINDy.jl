using Test
include("trial_cases.jl")
@testset "Independent trial history and scalar comparison" begin
    @test_throws "no arguments" TrialCases.main(["norm"])
    withenv("HOLD_SCORES"=>"1") do
        @test_throws "HOLD_SCORES" TrialCases.main(String[])
    end
    issue = [60;1500;2940;2940;2955;3000:60:3720]
    n = length(issue)
    kind = zeros(Int,n)
    kind[4] = 5
    full = findall((issue.%60 .==0) .& (kind.==0))
    arrived = copy(issue)
    arrived[4] = 1620
    ages = fill((5,5,5,0),n)
    ages[6] = (425,5,5,0)
    ages[7] = (5,5,7200,1440)
    ages[9] = (5,5,5,245)
    ages[10] = (5,5,65,65)
    ages[13] = (5,1440,5,0)
    ages[15] = (5,5,5,360)
    ages[16] = (5,5,5,60)
    level,driver,sd = zeros(n),zeros(n),ones(n)
    level[[7,11,12,14]] .= -50
    level[13] = -150
    sd[[9,15,16]] .= 0
    sd[12:14] .= [22.,4.,NaN]
    driver[[8,11,12,14]] .= 2
    inputs = repeat([1.,3.,2.,7.,2.,-40.],1,n)
    inputs[4,15] = NaN
    point = zeros(8,n)
    point[:,[9,11,12,14,15,16]] .= -100
    point[:,13] .= -190
    refs = fill(-36.,7,4,n)
    # Use the original onset and pressure controls in their respective cases.
    refs[:,2,[9,15,16]] .= -40
    refs[:,2,[11,12,14]] .= -100
    refs[:,4,:] .= -125
    q = repeat(reshape(10 .* TrialCases.Z,7,1,1),1,8,n)
    q .+= reshape(point,1,8,n)
    q[:,8,:] .-= 80.
    y = zeros(7,n)
    y[:,1:2] .= [3. 9.]
    y[7,2] = NaN
    d = (;issue,kind,full,arrived,ages,level,driver,error_sd=sd,point,refs,q,y,
         view=1,mode=:default,r=1:n,s=(;view=ones(Int,n)),last_level=fill(-30.,n),
         equation=fill(-150.,7,n),tail=.8)
    hist = TrialCases.history(d)
    b(j) = TrialCases.clock(hist,d,j)
    @test b(3)==[fill(12/32,6);3/31]
    @test b(4)==fill(3/31,7)
    @test b(5)≈.75b(3)
    arrived[4] = 1625
    @test b(4)==[12/32;fill(3/31,6)]
    arrived[4] = 2941
    @test_throws "receipt" b(4)
    arrived[4] = 1620
    trial(j) = TrialCases.forecast(d,j,b(j),inputs[:,j])
    @test trial(6).point[1]==-15
    @test trial(8).point[7]==-18
    @test trial(9).adaptive[1]==-71.5
    @test trial(10).upper==q[6,1,10]+1
    @test trial(11).adaptive[7]<-100
    @test trial(12).excluded && trial(12).adaptive[7]==trial(12).point[7]
    @test trial(13).recovered==[fill(-170.,7);-190.]
    @test trial(14).adaptive[7]<trial(14).point[7]
    @test trial(15).adaptive[1]==-70
    mktempdir() do root
        path = joinpath(root,"trial.f64")
        @test_throws "unaligned" TrialCases.cases(path,d,inputs[:,1:2])
        @test_throws "clock history" TrialCases.history((;d...,full=[1,1]))
        @test TrialCases.cases(path,d,inputs)==(;view=1,n,pressure_excluded=1)
        @test filesize(path)==145n*sizeof(Float64)
        TrialCases.verify(path)
        d.s.view[1] = 0
        @test_throws "unaligned" TrialCases.cases(path,d,inputs)
    end
end
