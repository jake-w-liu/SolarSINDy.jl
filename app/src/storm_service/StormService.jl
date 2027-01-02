"""
    StormService

Live service of the storm forecaster. Every five minutes it collects the newest data, issues a forecast for the next seven
hours, publishes it as one JSON file and compares earlier forecasts with the values that have become final. It then does the same
for the largest rate of change of the ground field in the next thirty minutes. Every half hour it also publishes the chances of a
storm for the next three days, from the coronal mass ejections that are under way.
"""
module StormService

using Dates, Downloads, JSON
using FileWatching.Pidfile: mkpidlock, PidlockedError
using SHA: sha256

include(joinpath(@__DIR__, "..", "..", "..", "src", "storm_forecaster", "StormForecaster.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "src", "dst_now", "DstNow.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "src", "cme_storm_odds", "CMEStormOdds.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "src", "cme_storm_odds", "LiveInputs.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "src", "ground_rates", "GroundRate.jl"))
using .StormForecaster, .DstNow
const SF = StormForecaster

include("downloads.jl")
include("stores.jl")
include("feeds.jl")
include("cycle.jl")
include("verification.jl")
include("products.jl")
include("outlook.jl")
include("ground.jl")
include("service.jl")

end
