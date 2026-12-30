# julia --project=native test/anchor_reference.jl ARCHIVE_STORE BASELINE_ROOT
# Compare the historical one-hour issue labels with independently indexed Dst.
if !isdefined(@__MODULE__, :StormResearch)
    include(joinpath(@__DIR__,"..","storm.jl"))
end
module AnchorReference
using Dates
import ..StormResearch as R

function check(store,root;io=stdout)
    R.allow_post2019() && error("the development period must remain sealed")
    origin = Dates.value(Date(2014)-Date(R.EPOCH))*24
    hours = 7*24
    R.require_assessment(origin+hours-1)
    first = R.number(store,"history.bin")
    path = joinpath(store,"10.f64")
    n,extra = divrem(filesize(path),sizeof(Float64))
    extra==0 && origin+hours-n<=first<=origin-1 ||
        error("missing archive history for the first week of 2014")
    # Only the week itself and the hour immediately before it are needed.
    y = open(path) do file
        seek(file,sizeof(Float64)*(origin-first-1))
        read!(file,Vector{Float64}(undef,hours+1))
    end
    all(isfinite,y) || error("incomplete hourly Dst in the anchor comparison")
    return map(("A","C")) do run
        dir = joinpath(root,run)
        file = joinpath(dir,"operational","superlearner_rolling","learn_year_2014.csv")
        isfile(file) || error("missing full-hour baseline $file")
        source = R.annual_source(file,R.annual_checksums(dir))
        types = Dict(:issue_time_utc=>String,:model_step_hours=>Int,:latest_dst_nt=>Float64)
        rows = R.CSV.File(source;select=collect(keys(types)),types,strict=true,ntasks=1)
        current = previous = count = 0
        for row in rows
            row.model_step_hours==1 || continue
            R.utc_hour(row.issue_time_utc)==origin+count || error("expected consecutive UTC issue hours")
            count += 1
            v = row.latest_dst_nt
            !ismissing(v) && isfinite(v) || error("missing start level in $file")
            current += v==y[count+1]
            previous += v==y[count]
            count==hours && break
        end
        result = (;run,count,current,previous)
        println(io,result)
        current==hours && previous<current || error("mismatched hourly anchors in $file")
        result
    end
end

function main(args)
    length(args)==2 || error("use anchor_reference.jl ARCHIVE_STORE BASELINE_ROOT")
    return check(args...)
end
end

abspath(PROGRAM_FILE)==@__FILE__() && AnchorReference.main(ARGS)
