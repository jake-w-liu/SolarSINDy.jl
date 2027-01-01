# Storm forecast API

The [storm forecaster](storm-forecaster.md) explains how to prepare the
input history, load a model and make a forecast. Use the [receipt replay
guide](storm-receipts.md) to process a sequence of time-stamped inputs.

```@docs
SolarSINDy.StormForecaster
SolarSINDy.StormForecaster.StormHistory
SolarSINDy.StormForecaster.KnownUntil
SolarSINDy.StormForecaster.known_at
SolarSINDy.StormForecaster.StormEquation
SolarSINDy.StormForecaster.StormModel
SolarSINDy.StormForecaster.load_storm_model
SolarSINDy.StormForecaster.StationModel
SolarSINDy.StormForecaster.load_station_model
SolarSINDy.StormForecaster.GroundModel
SolarSINDy.StormForecaster.load_ground_model
SolarSINDy.StormForecaster.equation_only_model
SolarSINDy.StormForecaster.forecast
SolarSINDy.StormForecaster.forecast_if_current
SolarSINDy.StormForecaster.forecast_with_onset_priority
SolarSINDy.StormForecaster.forecast_outage_speed
SolarSINDy.StormForecaster.OutageWindModel
SolarSINDy.StormForecaster.load_outage_wind_model
SolarSINDy.StormForecaster.StormForecast
SolarSINDy.StormForecaster.DriverForecast
SolarSINDy.StormForecaster.STORM_LEVELS_NT
SolarSINDy.StormForecaster.chance_of_lowest
SolarSINDy.StormForecaster.RangeControl
SolarSINDy.StormForecaster.range_widths
SolarSINDy.StormForecaster.learn!
```
