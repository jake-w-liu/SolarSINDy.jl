# The storm forecast service: every five minutes a forecast of Dst for the next seven hours and limits for the rate of change of the
# ground field in the next thirty minutes, every half hour the chances of a storm for three days.
#
#   julia --threads=2 --project=app app/storm_service.jl            runs until it is stopped
#   julia --threads=2 --project=app app/storm_service.jl --once     makes one forecast, prints it and ends
#
# `bin/solarsindy start storm` runs it in the background. The dashboard reads the files storm_forecast.json, ground_forecast.json
# and storm_outlook.json in the folder of the service.
# Settings (environment variables, all optional):
#   SOLARSINDY_STORM_DIR             folder for data, forecasts and logs (default var/storm_service)
#   SOLARSINDY_STORM_MODEL           folder of the trained model (default deploy/storm_forecaster)
#   SOLARSINDY_STORM_WATCH_CHANCE    chance of a storm class from which on a watch is given (default 0.2)
#   SOLARSINDY_OUTLOOK_MODEL         parameters of the outlook for three days (default deploy/cme_storm_odds/model_live.toml; "none": no outlook)
#   SOLARSINDY_GROUND_MODEL          model of the limits for the ground field (default deploy/ground_rates/model.txt; "none": no such limits)
include(joinpath(@__DIR__, "src", "storm_service", "StormService.jl"))

setting(name, default) = (value = strip(get(ENV, name, "")); isempty(value) ? default : String(value))

function run_storm_service(arguments)
    arguments in (String[], ["--once"]) || error("unknown arguments: $(join(arguments, ' ')). The only option is --once.")
    once = !isempty(arguments); root = normpath(joinpath(@__DIR__, ".."))
    folder = setting("SOLARSINDY_STORM_DIR", joinpath(root, "var", "storm_service")); model = setting("SOLARSINDY_STORM_MODEL", joinpath(root, "deploy", "storm_forecaster"))
    text = setting("SOLARSINDY_STORM_WATCH_CHANCE", string(StormService.WATCH_CHANCE)); chance = tryparse(Float64, text)
    chance !== nothing && 0 < chance < 1 || error("SOLARSINDY_STORM_WATCH_CHANCE must be a number between 0 and 1, not \"$text\"")
    optional(name, places...) = (value = setting(name, joinpath(root, "deploy", places...)); value == "none" ? nothing : value)
    s = StormService.Service(folder; model_folder=model, parameter_file=joinpath(root, "deploy", "dst_now", "dstnow_parameters.txt"), outlook_file=optional("SOLARSINDY_OUTLOOK_MODEL", "cme_storm_odds", "model_live.toml"),
        ground_file=optional("SOLARSINDY_GROUND_MODEL", "ground_rates", "model.txt"), watch_chance=chance)
    named(identity) = isempty(identity) ? "none" : identity
    println("storm service: model $(s.model.identity), outlook $(named(s.outlook.identity)), ground field $(named(s.ground.identity)), folder $folder"); flush(stdout)
    StormService.run_service(s; cycles=once ? 1 : typemax(Int), fail_fast=once, register_exit=atexit)
    once && println(read(joinpath(folder, StormService.PRODUCT_FILE), String))
    return nothing
end

abspath(PROGRAM_FILE) == @__FILE__() && run_storm_service(ARGS)
