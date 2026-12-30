# The file reader requires 1131 paired starts. For two or more input
# hours, complete the last storm with identical copies of its final row.
# For a single hour, put padding in a separate, later storm.
const T0 = 10080000
const RELEASE = T0+7*24*60+6*60+125
const BLOCK_AGES = ((5,5,5),(1445,1445,5),(7200,7200,5),
                    (5,2885,5),(5,5,7200),(5,5,185))
function pairs_file(t;changed=false,missing=false,mismatch=false,separate=false,short=false)
    file = joinpath(HOME,"paired.csv")
    n = length(t)
    nrows = short ? 1 : 1131
    open(file,"w") do io
        println(io,"issue_min,scenario,lead_h,level_nt,field_min,plasma_min,index_min,",
                   "trial_nt,observed_nt,original_nt,last_nt,obrien_pred_nt,burton_pred_nt,obrien_nt,burton_nt")
        for j in 1:nrows
            clock = j<=n ? t[j] : t[end]+60*(j-n+(n==1 ? 240 : 0))
            for s in 1:6, h in 1:7
                f,p,i = BLOCK_AGES[s]
                level = separate && s==5 ? -20 : -60
                y = (changed && j>=4) || (mismatch && j==2 && s==3 && h==1) ? -80 : -50
                alt = separate && s==3 && h==4 ? -60 : -50
                last = missing && j==2 && s==1 && h==3 ? "NaN" : "-60"
                println(io,"$clock,$s,$h,$level,$f,$p,$i,-60,$y,$alt,$last,-60,-60,-60,-60")
            end
        end
    end
    return file
end

# Exercise the actual blocked replay with a synthetic page in place of
# the model archive. The sealed-data guard is tested without opening it.
module BlockReplay
using Dates, LinearAlgebra
using ..StormResearch: FIRST_TEST_HOUR, EMBARGO, require_assessment, CSV
const page = Ref{Any}()
const unsealed = Ref(false)
allow_post2019() = unsealed[]
checked_run(name) = nothing
replay(args...) = deepcopy(page[])
point_array(dir,n) = fill(-50.,8,n)
include(joinpath(@__DIR__,"..","..","native","blocks.jl"))
end
function block_example(file,arrived,level;malformed=false,issue=fill(RELEASE+60,length(level)))
    n = length(level)
    refs = malformed ? fill(-60.,7,4,n,6) : fill(-60.,7,4,n)
    BlockReplay.page[] = (;s=(;n),r=1:n,level,issue,arrived,point=fill(-60.,8,n),
                          last_level=fill(-60.,n),refs,ages=fill((5,5,5,5),n))
    return BlockReplay.blocked_replay(file).point[1:7,:]
end

# An independent convex solver. Project each gradient step onto the capped
# simplex and bound the remaining objective error by the linearization gap.
function projected_optimum(A,b)
    x = zeros(4)
    for _ in 1:10000
        g = 2 .* (A*x-b)
        gap = dot(g,x)-min(0.,minimum(g))
        gap <= 1e-11 && return x,gap
        x .-= g ./ (2tr(A))
        if sum(max.(x,0.)) > 1
            a,bound = 0.,maximum(x)
            for _ in 1:60
                v = (a+bound)/2
                if sum(max.(x .- v,0.))>1
                    a = v
                else
                    bound = v
                end
            end
            x .-= bound
        end
        x .= max.(x,0.)
    end
    error("projected solver failed to converge")
end

@testset "Historical whole-storm weights" begin
    @testset "Orthogonal and correlated predictors" begin
        for (b,truth) in (([-1.,.4,.1,0.],[0.,.4,.1,0.]),
                          ([1.,1.5,.2,-1.],[.25,.75,0.,0.]),(fill(-1.,4),zeros(4)))
            @test R.simplex(Matrix{Float64}(I,4,4),b) ≈ truth atol=1e-14 rtol=0
        end
        a = frozen("block.csv") # Seed 128, 10 predictor matrices and 10 right sides.
        @test size(a)==(4,90)
        for k in 1:10
            x = a[:,8k-7:8k]
            A = x*x'+I
            b = a[:,80+k]
            w = R.simplex(A,b)
            ref,gap = projected_optimum(A,b)
            loss(v) = dot(v,A*v)-2dot(v,b)
            @test gap<=1e-11
            @test loss(w) ≈ loss(ref) atol=1e-8 rtol=0
            @test all(>=(0.),w) && sum(w)<=1+1e-14
        end
    end
    @testset "Embargo and receipt" begin
        file = pairs_file([T0,T0+20*24*60])
        model = R.past_storms(file)
        @test first(model.ready)==RELEASE
        decimal = R.past_storms(pairs_file(Float64[T0,T0+20*24*60]))
        @test decimal==model
        @test all(iszero,model.weights[:,:,:,1])
        @test all(≈(1/11),model.weights[1,:,:,2])
        @test all(iszero,model.weights[2:4,:,:,2])
        # At release the new page sees the storm, the stale page still cannot.
        result = block_example(file,[RELEASE-1,RELEASE-1,RELEASE],fill(-60.,3);issue=[RELEASE-1,RELEASE+180,RELEASE])
        @test all(==(-60.),result[:,1:2])
        @test all(≈(-60+10/11),result[:,3])
        dir = write_split("query",[720,900],[1076,1800])
        write_rows([T0])
        write(joinpath(TABLE,"arrived.i64"),Int64[T0+1])
        @test_throws "arrival" R.metadata(dir)
    end
    @testset "Repeated hours and embargo boundaries" begin
        t = [T0,T0+60,T0+7*24*60+60,T0+35*24*60]
        m = R.past_storms(pairs_file(t))
        @test length(m.ready)==2
        @test m.ready[1]==RELEASE+7*24*60+60
        @test all(≈(1/11),m.weights[1,:,:,2])
        file = pairs_file(t;changed=true)
        other = R.past_storms(file)
        @test m.weights[:,:,:,1:2]==other.weights[:,:,:,1:2]
        @test m.weights[:,:,:,3]!=other.weights[:,:,:,3]
        @test all(==(-60.),block_example(file,t,fill(-60.,4);issue=t)[:,1:3])
    end
    @testset "Regimes and leads stay separate" begin
        m = R.past_storms(pairs_file([T0];separate=true))
        @test iszero(m.weights[1,4,3,2])
        @test all(iszero,m.weights[:,:,5,2])
        @test m.weights[1,5,3,2]>0
        @test m.weights[1,4,2,2]>0
        @test [R.regime(a...) for a in BLOCK_AGES]==1:6
    end
    @testset "Known level and receipt alone determine eligibility" begin
        file = pairs_file([T0])
        arrived = [RELEASE-1,RELEASE,RELEASE,RELEASE]
        result = block_example(file,arrived,[-60.,-50.,-49.,-51.])
        @test all(≈(-60+10/11),result[:,[2,4]])
        @test all(==(-60.),result[:,[1,3]])
        @test all(==(-60.),BlockReplay.page[].point)
        @test_throws "outage age" R.regime(5,NaN,5)
        @test_throws BoundsError block_example(file,arrived,zeros(4).-60;malformed=true)
    end
    @testset "Bad grids, missing predictors and date seals" begin
        t = [T0,T0+60]
        for bad in (reverse(t),t .+ 1,zero(t),t .+ 4000000)
            @test_throws "misaligned paired storm grid" R.past_storms(pairs_file(bad))
        end
        @test_throws "inconsistent observations" R.past_storms(pairs_file(t;mismatch=true))
        @test_throws "missing predictor" R.past_storms(pairs_file(t;missing=true))
        @test_throws "1131" R.past_storms(pairs_file(t;short=true))
        withenv("HOLD_SCORES"=>"1") do
            @test_throws "HOLD_SCORES" R.past_storms("absent")
        end
        BlockReplay.unsealed[] = true
        try
            @test_throws "sealed" BlockReplay.past_storms("absent")
        finally
            BlockReplay.unsealed[] = false
        end
    end
end
