# Run in a fresh process after instantiating the package environment.
# julia --startup-file=no --project=. research/storm_forecaster/test/latency.jl [MODEL_FOLDER]
# Load one model, then measure the first and subsequent calls separately.
using SolarSINDy, Dates, Statistics
const SF = SolarSINDy.StormForecaster

function sample()
    days = 40
    columns = [fill(v,288 * days) for v in (1.,2.,-2.,4.,500.,4.,1e5,1.6,-70.)]
    columns[9][end-15:end] .= -65.
    SF.StormHistory(DateTime(2015),columns...,0,fill(-70.,24 * days))
end

function check(path)
    h = sample()
    started = time_ns()
    model = Base.invokelatest(SF.load_storm_model,path)
    load_seconds = (time_ns()-started)/1e9
    issue = 5 * length(h.index)
    limits = SF.known_at(issue;plasma_delay=3000)
    wind = SF.WindRun(model.equation,h)
    ws = SF.Workspace()
    # Invoking the public API dynamically keeps its compilation inside the
    # measured interval even when Julia compiles this caller in advance.
    predict() = Base.invokelatest(SF.forecast,model,h,issue;known=limits,wind_run=wind,workspace=ws)
    started = time_ns()
    first_result = predict()
    first_seconds = (time_ns()-started)/1e9
    all(isfinite,first_result.hourly) || error("nonfinite first forecast")
    times = [begin
        started = time_ns()
        f = predict()
        elapsed = (time_ns()-started)/1e9
        f.hourly==first_result.hourly && f.lowest==first_result.lowest && f.odds==first_result.odds ||
            error("inconsistent repeated forecast")
        elapsed
    end for _ in 1:100]
    println((; load_seconds, first_seconds, median_seconds=median(times),
             p99_seconds=quantile(times,.99), slowest_repeat_seconds=maximum(times)))
    max(first_seconds,maximum(times)) < 1.0 || error("forecast took at least one second after loading")
end

function check_speed(extended_memory)
    h = sample()
    issue = 5 * length(h.v)
    known = SF.known_at(issue; plasma_delay=extended_memory ? 7205 : 2880)
    window = SF.WindWindow()
    function predict()
        if extended_memory
            return Base.invokelatest(SF.forecast_outage_speed,h,issue;known,window,extended_memory)
        end
        return Base.invokelatest(SF.forecast_outage_speed,h,issue;known)
    end
    started = time_ns()
    first_result = predict()
    first_seconds = (time_ns()-started)/1e9
    isnothing(first_result) && error("missing outage speed estimate")
    all(isfinite, first_result.hourly) || error("nonfinite outage speed")
    expected = extended_memory ? :extended_rotation : :rotation
    all(==(expected), first_result.source) || error("unexpected speed source")
    times = [begin
        started = time_ns()
        f = predict()
        elapsed = (time_ns()-started)/1e9
        f == first_result || error("inconsistent repeated speed estimate")
        elapsed
    end for _ in 1:100]
    println((; extended_memory, first_seconds, median_seconds=median(times),
             p99_seconds=quantile(times,.99), slowest_repeat_seconds=maximum(times)))
    max(first_seconds,maximum(times)) < 1.0 || error("speed forecast took at least one second after loading")
end

length(ARGS)<=1 || error("expected at most one model folder")
check(isempty(ARGS) ? normpath(@__DIR__, "..","..","..","deploy","storm_forecaster") : ARGS[1])
check_speed(false)
check_speed(true)
