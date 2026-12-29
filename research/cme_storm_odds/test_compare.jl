using Test, NPZ, Dates
include("compare.jl")
const M = OddsComparison
const R = M.R

function labels(names)
    width = maximum(length,names)
    header = "{'descr': '<U$width', 'fortran_order': False, 'shape': ($(length(names)),), }"
    io = IOBuffer()
    write(io,UInt8[0x93,0x4e,0x55,0x4d,0x50,0x59,1,0])
    write(io,htol(UInt16(sizeof(header))),header)
    for name in names,i in 1:width
        write(io,htol(i>length(name) ? UInt32(0) : UInt32(name[i])))
    end
    seekstart(io)
end

@testset "Archived CME controls and fixed issue order" begin
    @test M.issue_labels(labels(R.ISSUES.daily),:daily,3)==collect(R.ISSUES.daily)
    @test M.issue_labels(labels(R.EVENT_ISSUES),:realtime,3)==collect(R.EVENT_ISSUES)
    @test_throws ErrorException M.issue_labels(labels(reverse(R.ISSUES.daily)),:daily,3)
    @test_throws ErrorException M.issue_labels(labels(R.ISSUES.daily),:daily,2)
    @test_throws ErrorException M.issue_labels(labels(R.ISSUES.daily),:realtime,3)
    @test_throws ErrorException M.issue_labels(IOBuffer(),:daily,3)
    mktempdir() do dir
        cols = Dict{String,Any}("until"=>M.CUTOFF, "c_row"=>Int64[0])
        for name in (:t,:opens,:closes,:depth,:season,:recurrence,:in_progress,fieldnames(R.WindState)...)
            cols["w_"*String(name)] = [0.]
        end
        cols["w_closes"] = [24.]
        cols["w_depth"] = [41.]
        c = R.strong(0.)
        for name in fieldnames(R.Cloud)
            cols["c_"*String(name)] = [Float32(getfield(c,name))]
        end
        path = joinpath(dir,"random.npz")
        npzwrite(path,cols)
        row = only(M.read_table(dir,:random))
        @test row.depth==41. && row.clouds==[c]
        for (key,x) in (("c_row",[1]),("w_closes",[M.CUTOFF]),("until",M.CUTOFF+1.),("w_t",[0.,1.]))
            npzwrite(path,merge(cols,Dict{String,Any}(key=>x)))
            @test_throws ErrorException M.read_table(dir,:random)
        end
    end
end
