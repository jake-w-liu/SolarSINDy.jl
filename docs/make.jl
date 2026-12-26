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
    format = Documenter.HTML(prettyurls=false),
    pages = [
        "Home" => "index.md",
        "Storm Odds of Coronal Mass Ejections" => "cme-storm-odds.md",
        "Rate of Change of the Ground Field" => "ground-rates.md",
        "API Reference" => [
            "Core API" => "api.md",
            "Interval-Mean Forecaster" => "interval-mean-forecaster.md",
            "Duration-Conditioned Forcing" => "duration-conditioned-forcing.md",
            "Archival Current-State Bridge" => "duration-current-state-stream.md",
            "Duration Point Training" => "man/b_duration_point_training.md",
            "Matched342 Numerical Primitives" => "matched-gbm-primitives.md",
            "Archival Source Formats" => "archive-formats.md",
            "Published Lund Dst Reference" => "lund-dst-reference.md",
            "Completed-Source Minute Replay" => "completed-minute-replay.md",
            "Completed-Source dB/dt Replay" => "completed-source-dbdt.md",
            "Shared Completed-Label Events" => "completed-label-events.md",
            "Completed-Source Refit Artifacts" => "completed-refit-artifacts.md",
            "Forecasting And Alarms" => "forecast-api.md",
            "Operational API" => "operational-api.md",
            "Super-Learner" => "superlearner-api.md",
            "Static Stack Driver And Arrival Models" => "static-stack-research-api.md",
            "Static Stack Error And Shadow Models" => "static-stack-errors-api.md",
            "Analog Ensemble Study API" => "analog-api.md",
        ],
        "Examples" => "examples.md",
        "Initial GBM Reference Research Tools" => "initial-reference.md",
        "Live Verification" => "live-verification.md",
        "EKF Overlay Decision" => "ekf-overlay-decision.md",
    ],
)
