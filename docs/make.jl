using Documenter
using SolarSINDy

DocMeta.setdocmeta!(SolarSINDy, :DocTestSetup, :(using SolarSINDy); recursive=true)

makedocs(
    sitename = "SolarSINDy.jl",
    authors = "Jake W. Liu",
    modules = [SolarSINDy],
    checkdocs = :exports,
    doctest = true,
    warnonly = false,
    format = Documenter.HTML(prettyurls=false, edit_link="main", search_size_threshold_warn=800 * 2^10),    # the search index is loaded only when a reader opens the search
    pages = [
        "Home" => "index.md",
        "Storm Forecast Service" => "storm-service.md",
        "Storm Forecaster" => "storm-forecaster.md",
        "Present Storm Level" => "present-storm-level.md",
        "Storm Odds of Coronal Mass Ejections" => "cme-storm-odds.md",
        "Rate of Change of the Ground Field" => "ground-rates.md",
        "Recorded Observations" => "storm-receipts.md",
        "API Reference" => [
            "Core API" => "api.md",
            "Storm Forecast API" => "storm-forecast-api.md",
            "Published Lund Dst Reference" => "lund-dst-reference.md",
            "Forecasting And Alarms" => "forecast-api.md",
            "Operational API" => "operational-api.md",
            "Super-Learner" => "superlearner-api.md",
            "Analog Ensemble Study API" => "analog-api.md",
        ],
        "Examples" => "examples.md",
        "Live Verification" => "live-verification.md",
        "EKF Overlay Decision" => "ekf-overlay-decision.md",
    ],
)
