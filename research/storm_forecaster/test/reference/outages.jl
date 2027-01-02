function outage_case(issue,kind;view=1)
    n = length(issue)
    arrived = copy(issue)
    arrived[kind.==5] .-= 60
    return (;issue,kind,arrived,view,mode=:default,ages=fill((5.,5.,5.,5.),n),
            level=zeros(n),last_level=ones(n),point=zeros(8,n),refs=ones(7,4,n),
            y=zeros(7,n),q=repeat(reshape(-3.:3.,7,1,1),1,8,n))
end
function outage_report(d)
    io = IOBuffer()
    result = R.outage_check(d;io)
    return result,String(take!(io))
end

# The first complete hour ends at minute 60. Keep the minute within
# each hour fixed so that the four quarter-hour groups stay distinct.
@testset "First complete outage issue" begin
    for minute in (0,5,10,55,61)
        io = IOBuffer()
        @test_throws "aligned five-minute outage issues" R.outage_check(outage_case([minute],[3]);io)
        @test position(io)==0
    end
    for minute in (60,65)
        _,report = outage_report(outage_case([minute],[3]))
        @test occursin("wind lost all 1h n=1 ",report)
    end
end

@testset "Outage coverage before rounding" begin
    n = 231
    d = outage_case(60 .* (1:n),fill(3,n))
    d.y[1,197:end] .= 3.
    d.y[2,171:200] .= 3.
    d.y[2,201:end] .= NaN
    d.y[3,170:199] .= 3.
    d.y[3,200:end] .= NaN
    a,report = outage_report(d)
    @test occursin(r"wind lost all 1h n=231 .* hits=196\n",report)
    @test occursin(r"wind lost all 2h n=200 .* hits=170\n",report)
    @test occursin(r"wind lost all 3h n=199 .* hits=169\n",report)
    @test round(100*196/231;digits=2)==84.85
    @test 100*170==85*200
    @test a.coverage==1
    # Change only one count at a time to identify the failed cell.
    d.y[1,197] = 0.
    @test first(outage_report(d)).coverage==0
    d.y[2,170] = 3.
    @test first(outage_report(d)).coverage==1
end

@testset "Cells with fewer than 50 cases decide together" begin
    # Four kinds of loss with 15 cases each. The references miss every outcome by 1 nT.
    d = outage_case(60 .* (1:60),repeat(1:4;inner=15))
    a,report = outage_report(d)
    @test (a.small_lost,a.large,a.joined_lost)==(0,0,0)
    # Each case lies in the cell of its kind and, for wind and plasma, in one of its age. It counts once.
    @test occursin("smaller cells joined 1h n=60 RMSE 0.0000000 best 1.0000000\n",report)
    d.point[1,1:15] .= 2.                 # one kind is lost, and all four together are as good as the references
    a,report = outage_report(d)
    @test a.small_lost==2 && a.joined_lost==0
    d.point[1,16] = .1
    a,report = outage_report(d)
    @test a.joined_lost==1 && !a.passed && occursin(r"smaller cells joined 1h n=60 .* LOSS\n",report)
    # A missing outcome leaves 49 cases, which are too few.
    d.y[1,50:60] .= NaN
    a,report = outage_report(d)
    @test a.joined_lost==0 && occursin(r"smaller cells joined 1h n=49 .* too few to decide\n",report)
    # With 50 cases a cell decides alone and no longer enters the joined ones.
    e = outage_case(60 .* (1:60),[fill(3,50);fill(4,10)])
    e.point[1,1:50] .= 1.5
    a,report = outage_report(e)
    @test (a.large_lost,a.small_lost,a.joined_lost)==(1,0,0) && occursin(r"smaller cells joined 1h n=10 .* too few to decide\n",report)
end

@testset "Quarter coverage, strict improvement and paired rows" begin
    m = 2001
    n = 4m+1
    issue = 60 .* (1:n) .+ [repeat([10,15,40,45];inner=m);10]
    d = outage_case(issue,[zeros(Int,n-1);3])
    d.q[:,1:2,1701:m] .+= 3
    d.q[:,3,1901:m] .+= 3
    d.q[:,4,1902:m] .+= 3
    d.q[:,:,m+1:end-1] .-= 2
    for offset in (m,2m,3m)
        d.q[:,:,offset+1:offset+101] .-= 1
    end
    d.q[:,:,end] .+= 3
    d.q[:,6:8,1:101] .+= 3
    d.refs[1,1,end] = 0
    d.refs[2,4,m] = NaN
    d.y[3,m] = NaN
    d.refs[6,2,m+1:2m] .= 0
    d.y[4,2m+1:3m] .= NaN
    d.y[7,3m+21:end-1] .= NaN
    d.point[2,end] = 2
    # The old descriptive report excluded a row with a missing reference.
    # Strict replay rejects that input. Also test the same paired sample by
    # masking its target and using an unused finite reference in that cell.
    @test_throws "invalid outage" outage_report(d)
    d.y[2,m] = NaN
    d.refs[2,4,m] = 1
    a,report = outage_report(d)
    for (q,h,hits,total) in ((1,1,1700,m),(1,4,1901,m),(4,7,0,20),(1,2,1700,m-1),(1,3,1900,m-1))
        @test occursin(Regex("quarter $q all $(h)h n=$total .* hits=$hits\n"),report)
    end
    @test occursin(r"quarter 2 all 6h n=2001 .* LOSS\n",report)
    @test occursin("missing comparison (\"quarter 3\", 4)",report)
    @test a.quarters==4
    @test iszero(a.coverage)
    @test (a.small_lost,a.small)==(1,6)
    @test occursin(r"wind lost all 2h n=1 .* LOSS\n",report)
    @test !occursin(r"wind lost all 1h .* LOSS\n",report)
    # Remove the three exceptional coverage counts and the single RMSE
    # tie one by one. This checks the membership as well as the total.
    d.q[:,1,1701] .-= 3.             # 1701/2001
    @test first(outage_report(d)).quarters==3
    d.q[:,4,1901] .+= 3.             # 1900/2001
    @test first(outage_report(d)).quarters==2
    d.q[:,7,3m+1:3m+18] .+= 1.       # 18/20
    @test first(outage_report(d)).quarters==1
    d.refs[6,2,m+1:2m] .= 1.
    @test first(outage_report(d)).quarters==0
end

@testset "Each lead retains all its own targets" begin
    d = outage_case(60 .* (1:36) .+ 5,zeros(Int,36);view=0)
    d.y[7,1:6] .= NaN
    _,report = outage_report(d)
    @test occursin("1h n=36 ",report)
    @test occursin("7h n=30 ",report)
end

@testset "Reject nonfinite points and invalid quantiles before scoring" begin
    d = outage_case(60 .* (1:30),fill(3,30))
    for (a,idx,value) in ((d.point,(1,2),NaN),(d.q,(2,1,1),Inf),(d.q,(6,7,2),1.))
        saved = a[idx...]
        a[idx...] = value
        message = isfinite(value) ? "unordered outage quantiles" : "invalid outage predictions"
        @test_throws message outage_report(d)
        a[idx...] = saved
    end
end

function outage_grid(extra)
    issue = 60 .* (1:47+extra) .+ [repeat([5,15,30,45];inner=10);zeros(Int,7+extra)]
    d = outage_case(issue,[zeros(Int,40);1:7;ones(Int,extra)])
    d.q[:,:,1:10:40] .+= 3.
    d.last_level[41:end] .= 0.
    if extra==1
        d.ages[end] = (240.,5.,5.,5.)
        d.last_level[[41,end]] .= 1.
        d.point[2,end] = 1.3
    end
    return d
end

@testset "Outage groups and invalid comparison inputs" begin
    d = outage_grid(0)
    check(data) = R.outage_check(data;io=devnull)
    @test check(d).passed
    z = outage_grid(1)
    @test check(z).small_lost==1 && check(z).passed
    for (row,index,value) in ((48,1,0.),(42,2,0.),(46,3,0.),(46,4,0.),
                              (48,1,NaN),(48,1,-5.),(48,3,2.5))
        damaged = deepcopy(z)
        damaged.ages[row] = Base.setindex(damaged.ages[row],value,index)
        @test_throws ErrorException check(damaged)
    end
    d.ages[41] = (5.,5.,5.,0.)
    @test check(d).passed
    for (field,value) in ((z.kind,8),(z.issue,77),(z.arrived,z.issue[end]+1),
                          (z.level,Inf),(z.refs,NaN),(z.last_level,NaN))
        last = field[end]
        field[end] = value
        @test_throws ErrorException check(z)
        field[end] = last
    end
    @test_throws ErrorException check(merge(z,(;view=0)))
    d.point[2,end] = 1.
    @test check(d).small_lost==1
    d.point[2,end] = 0.
    d.y[2,end] = NaN
    @test check(d).missing==1
    d.y[2,end] = 0.
    d.point[1,1:10] .= 1.
    @test check(d).quarters==1
end

@testset "Delayed Dst categories follow page receipt" begin
    lag = [1,3,8,24,72,240]
    d = outage_case(fill(60000,6),fill(5,6))
    d.arrived .= 60000 .- 60lag
    groups = R.outage_groups(d)
    for (j,a) in pairs(lag)
        @test groups["hourly Dst late $(60a) min"]==[j]
    end
end
