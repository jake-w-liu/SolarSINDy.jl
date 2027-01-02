# SolarSINDy.jl

`SolarSINDy.jl` forecasts geomagnetic storms from live measurements of the solar wind and of the Earth's magnetic field, and
discovers equations for them from past measurements.

Operators who want to run the forecasts start with the page [Storm forecast service](storm-service.md). The page
[Storm forecaster](storm-forecaster.md) explains the method and its use from Julia, and [Present storm level](present-storm-level.md)
describes the estimate with which each forecast starts. [Storm odds of coronal mass ejections](cme-storm-odds.md) explains the
outlook for the next days. [Limits for the rate of change of the ground field](ground-rates.md) describes the forecast for the
next thirty minutes at magnetic observatories. The rest of this page is about the research part of the package and the hourly
monitor.

It is designed for research workflows around:

- synthetic storm generation
- sparse identification of nonlinear dynamics (SINDy)
- comparison against classical empirical Dst baselines
- OMNI2 ingestion and storm extraction
- rolling forecast utilities and storm alarms
- an Operational super-learner live product that retains the revised 20-candidate,
  11-active-term SINDy equation within a ten-expert super learner

## Package Scope

The package keeps the discovery equation auditable while providing a guarded,
supervised operational path for locked forecasts.

Core capabilities:

- discover sparse governing equations from storm data
- simulate discovered equations forward in time
- compare against `Burton`, `BurtonFull`, and `OBrienMcP`
- prepare cleaned storm windows from OMNI2 data
- run rolling Dst forecast utilities from saved coefficients
- serve super-learner forecasts with causal ten-expert weighting, depth-stratified
  conformal intervals, ballistically propagated L1 forcing, and explicit
  predecessor fallbacks

## Installation

From a local checkout:

```julia
using Pkg
Pkg.develop(path="SolarSINDy.jl")
```

## Quick Start

```julia
using SolarSINDy

swd, _ = generate_synthetic_storm(seed=42)
data, dDst = prepare_sindy_data(swd, 1.0; smooth_window=5)
lib = build_minimal_library()

ξ, active_terms, _ = sindy_discover(data, lib, dDst; λ=0.01)
Dst_pred = simulate_sindy(ξ, lib, swd, 1.0)

println(active_terms)
println(prediction_efficiency(Dst_pred, swd.Dst_star))
```

## Forecasting

The realtime forecasting example is not hidden in the validation pipeline. It is provided directly in:

- `examples/storm_monitor.jl`
- `examples/live_forecast_verify.jl`

The forecasting paths:

- fetch live solar wind data from NOAA SWPC
- load the versioned inertial-SINDy 20/11 discovery artifacts used by super-learner's sparse experts
- advance rolling forecasts with uncertainty bands
- emit configurable storm alarms

See the [Examples](examples.md) page for the monitor command and the
[Live Verification](live-verification.md) page for the prediction-to-observation
verification workflow.

## Validation Status

The package currently has deterministic automated tests for:

- SINDy discovery and forward simulation
- classical baselines
- forecast state evolution and alarms
- OMNI parsing, fill-value replacement, cleaning, and storm catalog extraction
- realtime hourly aggregation and forecast initialization

The `operational` alias selects the inertial-SINDy base operator from which the current
serving path constructs Operational super-learner. A complete cycle is labelled
`dst-superlearner+sindyfloor+conformal`; static stack and inertial-SINDy are explicit
fallback stages, not the normal served product. Historical SINDy core artifacts are
available only through an explicit version request. Run the complete package
suite and readiness audit before relying on regenerated results or deploying the
monitor.
