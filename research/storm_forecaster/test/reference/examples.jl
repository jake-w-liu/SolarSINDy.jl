const R = StormResearch
const S = R.SF
const HOME = R.root()
const TABLE = R.table()
const Z = R.normal_z.(R.PROBS)
const RUNS = mkdir(joinpath(HOME,"runs"))

function write_rows(issue)
    t = issue .÷ 60 .- 1
    n = length(t)
    for (name,x) in (("issues.i64",issue),("arrived.i64",issue),("known_hours.i64",t),
                     ("kinds.i8",zeros(Int8,n)),("views.i8",zeros(Int8,n)),
                     ("wind_bin.i64",(issue .- 5) .÷ 5),("wind_size.f32",ones(Float32,n)))
        write(joinpath(TABLE,name),x)
    end
    return t
end

function write_split(name,train,test;kwargs...)
    dir = mkpath(joinpath(RUNS,name))
    write(joinpath(dir,"split.json"),R.JSON.json((;train,test,kwargs...)))
    return dir
end

# The reference examples use half a unit in the last compared decimal
# place for seven, nine and thirteen places (5e-8, 5e-10, 5e-14).
# Direct arithmetic permits 1e-14, or 1e-12 for normal-score transforms.
# The independent convex solver stops at an objective gap of 1e-11.
# Its historical comparison tolerance is 1e-8 in objective units.
# Two rounded Float32 Dst columns can differ by up to 2e-5 nT here.
#
# Frozen PCG64 samples use 256 strips for the standard normal draws.
# opinion.csv stores 25 six-row cases from seed 123 in nT.
# block.csv stores 80 predictor rows and 10 right sides from seed 128.
function frozen(file)
    rows = Iterators.drop(readlines(joinpath(@__DIR__,file)),1)
    return reduce(hcat, (parse.(Float64,split(line,',')) for line in rows))
end

@testset verbose=true "Historical research examples" begin
    @test R.STORE==joinpath(HOME,"archive") && !R.allow_post2019()
    include("splits.jl")
    include("calibration.jl")
    include("outages.jl")
    include("watches.jl")
    include("full.jl")
    include("experiment.jl")
    include("blocks.jl")
    include("trials.jl")
    include("dispatch.jl")
end
