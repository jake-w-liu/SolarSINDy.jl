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
include("field_quality.jl")
include("history.jl")
include("sensors.jl")
include("ace_orbit.jl")
include("noaa_feed.jl")
include("snapshot_wind.jl")
include("inputs.jl")
include("wind_spread.jl")
include("core_runs.jl")
include("zero_level.jl")
include("second_equation.jl")
include("issue_state.jl")
include("outage_speed.jl")
include("trees.jl")
include("distribution.jl")
include("station_model.jl")
include("ground_model.jl")
include("plasma_relaxation.jl")
include("plasma_partition.jl")
include("crossing.jl")
include("quiet_feedback.jl")
include("wind_gap.jl")
include("delay_consensus.jl")
include("plasma_injection.jl")
include("index_trend.jl")
include("silence_alignment.jl")
include("dst_offset.jl")
include("ground_decline.jl")
include("forecaster.jl")
include("onset_priority.jl")
include("range_control.jl")

# Compile the service entry points with the package. The research scripts
# include this module directly and do not need to compile unused options.
if Base.generating_output()
    precompile(load_storm_model, (String,))
    precompile(load_station_model, (String,))
    precompile(load_ground_model, (String,))
    # A speed-only call can be the first request during a plasma outage.
    # Compile it independently of the fitted Dst model.
    precompile(forecast_outage_speed, (StormHistory, Int))
    for options in (NamedTuple{(:known,),Tuple{KnownUntil}},
                    NamedTuple{(:known,:window),Tuple{KnownUntil,WindWindow}},
                    NamedTuple{(:known,:extended_memory),Tuple{KnownUntil,Bool}},
                    NamedTuple{(:known,:window,:extended_memory),Tuple{KnownUntil,WindWindow,Bool}})
        precompile(Core.kwcall, (options, typeof(forecast_outage_speed), StormHistory, Int))
    end
    precompile(forecast_if_current, (StormModel, StormHistory, Int))
    for options in (NamedTuple{(:known,),Tuple{KnownUntil}},
                    NamedTuple{(:known,:wind_run,:workspace),Tuple{KnownUntil,WindRun,Workspace}},
                    NamedTuple{(:known,:wind_run,:workspace,:index_gap),Tuple{KnownUntil,WindRun,Workspace,Bool}})
        precompile(Core.kwcall, (options, typeof(forecast_if_current), StormModel, StormHistory, Int))
    end
    let args = (typeof(forecast), StormModel, StormHistory, Int)
        precompile(forecast, (StormModel, StormHistory, Int))
        for options in (NamedTuple{(:known,:wind_run,:workspace),Tuple{KnownUntil,WindRun,Workspace}},
                        NamedTuple{(:station_model,),Tuple{StationModel}},
                        NamedTuple{(:ground_model,),Tuple{GroundModel}},
                        NamedTuple{(:station_model,:ground_model),Tuple{StationModel,GroundModel}})
            precompile(Core.kwcall, (options, args...))
        end
    end
end

export StormHistory, KnownUntil, known_at, StormEquation, StormModel, StormForecast, DriverForecast
export forecast_if_current, forecast_outage_speed, forecast_with_onset_priority
export OutageWindModel, load_outage_wind_model
export StationModel, load_station_model, GroundModel, load_ground_model
export load_storm_model, equation_only_model, forecast, STORM_LEVELS_NT, RangeControl, range_widths, learn!

end
