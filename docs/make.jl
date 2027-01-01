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
    format = Documenter.HTML(prettyurls=false, edit_link="main"),
    pages = [
        "Home" => "index.md",
        "Storm Forecaster" => "storm-forecaster.md",
        "Recorded Observations" => "storm-receipts.md",
        "Present Storm Level" => "present-storm-level.md",
        "Storm Odds of Coronal Mass Ejections" => "cme-storm-odds.md",
        "Rate of Change of the Ground Field" => "ground-rates.md",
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
