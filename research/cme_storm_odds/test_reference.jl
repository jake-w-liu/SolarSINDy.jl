"""
Julia checks for the 37 named cases of the original CME odds chain.

Run from the package root with --project=. --check-bounds=yes. All inputs
are invented by default. With --data N, also perturb N windows from a local
archive. --raw DIR selects the archive and --until YYYY-MM-01 sets its
exclusive end. Both default to the original study settings. No downloads,
real service logs, forecast assessment or activation are needed.
"""
module OddsReference
using Test, Dates, LinearAlgebra, Statistics, Random, Logging, SHA, TOML, CSV, JSON
include("odds.jl")
const R = OddsResearch
const C = R.C
include("reference_tests/fixtures.jl")
include("reference_tests/windows.jl")
include("reference_tests/model.jl")
include("reference_tests/sources.jl")
include("reference_tests/annual.jl")
include("reference_tests/record.jl")
include("reference_tests/rehearsal.jl")
include("reference_tests/causality.jl")

function parse_options(args)
    usage = "test_reference.jl [--data N [--raw DIR] [--until YYYY-MM-01]]"
    iseven(length(args)) || error(usage)
    values = Dict{String,String}()
    for i in 1:2:length(args)
        k = args[i]
        k in ("--data","--raw","--until") && !haskey(values,k) || error(usage)
        values[k] = args[i+1]
    end
    n = parse(Int,get(values,"--data","0"))
    n>=0 && (n>0 || !haskey(values,"--until") && !haskey(values,"--raw")) || error(usage)
    stop = Date(get(values,"--until","2026-12-01"))
    day(stop)==1 && stop>=Date(2010,5) || error("choose a month boundary from May 2010 onward")
    raw = abspath(get(values,"--raw",R.RAW))
    (;n,raw,stop)
end

function main(args)
    local_options = parse_options(args)
    @testset verbose=true "CME reference checks" begin
        mktempdir() do folder
            raw = invent(folder)
            m = R.measurements(raw,STOP)
            cat = R.read_catalogue(raw,STOP)
            data = R.build(m,cat,R.hours(STOP))
            window_checks(raw,m,cat,data)
            model_checks()
            source_checks(raw)
            score_checks()
            direction_checks()
            annual_checks()
            catalogue_checks()
            outlook_checks(m,cat)
            rehearsal_checks(raw,m,cat)
            causal_checks(m,cat,local_options)
        end
    end
end
end

abspath(PROGRAM_FILE)==@__FILE__() && OddsReference.main(ARGS)
