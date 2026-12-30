# julia --project=native diagnostics/annual_counts.jl BASELINE_ROOT
# Inventory the two historical exports directly. No intermediate pickle is needed.
if !isdefined(@__MODULE__, :StormResearch)
    include(joinpath(@__DIR__,"..","storm.jl"))
end
module AnnualCounts
import ..StormResearch as R
const EXTRA = (:superlearner_a_floor,:burton_full)
const FIELDS = (:issue_time_utc,:model_step_hours,R.OLD_COLUMNS...,EXTRA...)

function inventory(root;years=2014:2019,io=stdout)
    R.allow_post2019() && error("the development period must remain sealed")
    R.require_assessment(0)
    !isempty(years) && all(in(2014:2019),years) && allunique(years) ||
        error("expected distinct development years from 2014 to 2019")
    counts = Dict{Tuple{String,Int},Int}()
    absent = Dict(k=>0 for k in FIELDS[3:end])
    latest = -1
    for run in ("A","C")
        dir = joinpath(root,run)
        hashes = R.annual_checksums(dir)
        for year in years
            file = joinpath(dir,"operational","superlearner_rolling","learn_year_$year.csv")
            isfile(file) || error("missing full-hour baseline $file")
            source = R.annual_source(file,hashes)
            # The two unused historical columns are optional on a modern export.
            types = Dict{Symbol,Type}(k=>Float64 for k in FIELDS[3:end])
            types[:issue_time_utc] = String
            types[:model_step_hours] = Int
            rows = R.CSV.File(source;select=(i,k)->k in FIELDS,types,
                              validate=false,strict=true,ntasks=1)
            names = propertynames(rows)
            all(in(names),FIELDS[1:end-2]) || error("missing comparison column in $file")
            present = Set{Int}()
            for r in rows
                t = R.utc_hour(r.issue_time_utc)
                R.calyear(t)==year || error("wrong annual file for issue $t")
                target = t+R.HORIZON
                target<R.FIRST_TEST_HOUR || continue
                h = r.model_step_hours
                !ismissing(h) && h>0 || error("invalid forecast step")
                latest = max(latest,target)
                push!(present,h)
                counts[(run,h)] = get(counts,(run,h),0)+1
                for k in keys(absent)
                    v = k in names ? coalesce(r[k],NaN) : NaN
                    isinf(v) && error("infinite reference in $file")
                    absent[k] += isnan(v)
                end
            end
            all(in(present),R.LEADS) || error("missing baseline lead in $file")
        end
    end
    for ((run,h),rows) in sort!(collect(counts);by=first)
        println(io,(;run,h,rows))
    end
    println(io,(;last_target_hour=latest,missing_values=sort!(collect(absent);by=first)))
    return (;counts,absent,latest)
end

function main(args)
    length(args)==1 || error("use annual_counts.jl BASELINE_ROOT")
    inventory(only(args))
end
end

abspath(PROGRAM_FILE)==@__FILE__() && AnnualCounts.main(ARGS)
