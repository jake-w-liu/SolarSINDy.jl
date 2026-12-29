"""Julia preparation, fitting and verification of the CME storm probabilities."""
module OddsResearch
using CSV, Dates, Downloads, JSON, LinearAlgebra, Printf, SHA, Statistics, TOML

include(joinpath(@__DIR__, "..", "..", "src", "cme_storm_odds", "CMEStormOdds.jl"))
const C = CMEStormOdds
const HOME = abspath(get(ENV, "STORM_ODDS_HOME", "storm_odds_data"))
const RAW = abspath(get(ENV, "STORM_ODDS_RAW", joinpath(HOME, "raw")))
const SERVED = joinpath(@__DIR__, "..", "..", "deploy", "cme_storm_odds", "model_live.toml")
const FIRST = Date(2010)
const CHANGE = Date(2026, 3)
hours(t::Date) = C.hours(DateTime(t))
hours(t::AbstractString) = C.hours(timestamp(t))
timestamp(t) = DateTime(chopsuffix(t,"Z"))
const YEAR = 365 * 24
const CHOICES = hours(Date(2023))
const DEPTHS = (30., 50., 75., 100., 150., 200., 300.)
const AU = 1.495978707e8
const RS = 695700.
const MASKED = [(hours(a),hours(b)+24) for (a,b) in [
    ("2011-11-07","2011-11-10"), ("2012-01-22","2012-01-30"), ("2012-02-07","2012-02-13"),
    ("2012-05-11","2012-05-14"), ("2012-05-21","2012-05-30"), ("2013-05-08","2013-05-14"),
    ("2014-08-14","2014-08-19"), ("2015-04-24","2015-04-25"), ("2015-10-01","2015-10-01"),
    ("2015-10-15","2015-11-04"), ("2016-06-01","2016-06-15"), ("2016-08-11","2016-08-25"),
    ("2017-06-05","2017-06-07"), ("2017-07-03","2017-07-05"), ("2017-07-31","2017-09-14"),
    ("2025-02-15","2025-02-21"), ("2026-08-10","2026-08-10")]]
function turned(t)
    last = floor(t - 1.1)
    any(a <= last && last-2 < b for (a,b) in MASKED)
end
function validmean(x; minimum=1)
    n = 0
    total = 0.
    for v in x
        isfinite(v) || continue
        total += v
        n += 1
    end
    return n >= minimum ? total/n : NaN
end
known(x, default=0.) = isfinite(x) ? x : default
logistic(x) = inv(1 + exp(-clamp(x,-40.,40.)))
include("julia/archive.jl")
include("julia/windows.jl")
include("julia/likelihood.jl")
include("julia/model.jl")
include("julia/score.jl")
include("julia/quality.jl")
include("julia/fetch.jl")
include("julia/replay.jl")
include("julia/cli.jl")
end

abspath(PROGRAM_FILE) == @__FILE__() && OddsResearch.cli(ARGS)
