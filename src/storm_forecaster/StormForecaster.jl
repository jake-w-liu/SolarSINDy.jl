"""
    StormForecaster

Forecasts of the storm index Dst for the next one to seven hours from five-minute solar wind at L1.

A two-part ring-current equation carries the present index forward with the wind that has already been
measured upstream and with many winds that may follow it, relative to the zero level of the last two weeks.
Boosted trees correct the mean of these runs. In deep storms the equation of O'Brien and McPherron gets a
share of the forecast several hours ahead. A second set of trees gives ranges and the odds of falling below
storm levels.
"""
module StormForecaster

using Dates
using SHA: sha256

include("storm_equation.jl")
include("history.jl")
include("sensors.jl")
include("noaa_feed.jl")
include("inputs.jl")
include("wind_spread.jl")
include("core_runs.jl")
include("zero_level.jl")
include("second_equation.jl")
include("issue_state.jl")
include("trees.jl")
include("distribution.jl")
include("station_model.jl")
include("ground_model.jl")
include("plasma_relaxation.jl")
include("forecaster.jl")
include("range_control.jl")

export StormHistory, KnownUntil, known_at, StormEquation, StormModel, StormForecast
export StationModel, load_station_model, GroundModel, load_ground_model
export load_storm_model, equation_only_model, forecast, STORM_LEVELS_NT, RangeControl, range_widths, learn!

end
