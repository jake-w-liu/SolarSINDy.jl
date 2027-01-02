# Space-Weather Threat Monitor

The web page and data interface of [`SolarSINDy.jl`](../). At the top it shows the forecast of the storm service:
the alert level and the watch, the Dst index of the last two days, and the forecast for the next seven hours with its
90% ranges and the chances of storm classes. Then follows the outlook for the next three days with the coronal mass
ejections that are on their way. Below it are the hourly forecast of the monitor with its record of past forecasts and
outcomes, the rate of change of the ground field, and the state of the space weather between the Sun and the Earth.

The page, the messages and `/api/alerts` use the forecast of the storm service while it is valid, which is 15 minutes
after its issue. When there is no valid one, they use the hourly forecast of the monitor and say so. The older forecast
names the method that made it in every row. A Julia backend with `HTTP.jl` serves the page, which needs no build step.

> Research tool, not an operational authority. For official alerts use **NOAA SWPC**.

## Quick start

```bash
bin/solarsindy start           # storm service, hourly monitor and dashboard, from the root of the clone
bin/solarsindy start dashboard # the dashboard alone
# or, attached to the terminal:
cd app
./run.sh                       # → http://127.0.0.1:8723  (open in your browser)
./desktop.sh                   # or: launch as a standalone desktop app window
```

First run instantiates the committed Julia environment. `run.sh` serves the
dashboard at the URL; `desktop.sh` additionally opens it as a standalone app window (Chrome/Edge
`--app`, with a default-browser fallback) while keeping the backend attached to the terminal
until you press Ctrl-C.

Configuration via environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `SWM_HOST` | `127.0.0.1` | bind address (`0.0.0.0` for LAN) |
| `SWM_PORT` | `8723` | port |
| `SWM_JULIA_THREADS` | `4` | Julia threads used by the shell launchers; one serialized upstream refresh can run while concurrent API requests remain responsive |
| `JULIA_NUM_THREADS` | `4` in Docker | Julia threads for the Docker or direct-Julia launch path; the shell launchers use `SWM_JULIA_THREADS` |
| `SOLARSINDY_STORM_DIR` | `../var/storm_service` | folder in which the storm service leaves `storm_forecast.json` |
| `SOLARSINDY_LOG` | `../var/monitor/live_forecast_log.csv` | path to the forecast log of the hourly monitor |
| `SOLARSINDY_GROUND_STATIONS` | `FRD,BOU,NEW,BSL,TUC` | observatories of the ground panel and the ground alert; the first one with current data is used |
| `SOLARSINDY_OPERATIONAL_OUTPUT_DIR` | `../validation/output/operational` | regenerated replay artifacts; complete artifacts take priority in the UI |
| `SOLARSINDY_OPERATIONAL_EVIDENCE_DIR` | (auto) | explicit replay-evidence override; missing artifacts fail closed |
| `SWM_WEBHOOK_URL` | (none) | optional Slack, Discord or generic JSON destination for alert transitions |
| `SWM_ALERT_STATE` | `alert_notify_state.json` next to the forecast log | file holding delivered warnings and decision times across restarts |

Offline use: `./vendor-plotly.sh` downloads Plotly locally; otherwise the page falls back to
the Plotly CDN automatically.

Messages: with `SWM_WEBHOOK_URL` set, the server looks at all sources every five minutes: the level and the watch of the
storm forecast, the notice of the outlook, the reports of the NOAA Space Weather Prediction Center and the rate of change
of the ground field. It sends a JSON message (`{text, level, reasons, stale, kind, ...}`) when the level that follows from
them changes, when a stronger storm becomes possible at the same level, and when the forecast fails or returns.
[The page on the service](../docs/src/storm-service.md) has the rules. A program that receives the messages should read
`kind` and `stale` together with `level` and `reasons`. While the page is open, the browser also shows a notification when
the level rises or the storm service fails, if the user has allowed it.

A record of the hourly monitor that is missing, incomplete or older than the newest one seen cannot end an alert. The
state then counts as unknown, and a stronger alert is still sent.

Keep the state file on persistent storage, and give each dashboard a file of its own. The server reads it a second time
when the first attempt fails. If the file is damaged, the state counts as unknown, and the next complete evaluation tells
the level, also when it is quiet. A failed write is repeated at a later poll. An abrupt end of the program before that can
lose the last entry.

The combined priority is for routing notifications. Dst storm classes and
ground dB/dt threshold bands retain their own physical definitions.

Docker: see the header of [`Dockerfile`](Dockerfile).

## API

All endpoints return JSON; the dashboard is served from the same origin.
New clients should read `threat.interval_lower_edge_min_dst_nt`. The value-equivalent
`threat.lower_bound_min_dst_nt` and `threat.worst_credible_dst_nt` keys remain temporarily for
compatibility with older clients.

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | complete-cycle health (`ok`, `no_log`, `unreadable`, `stale` or `incomplete`; an active outage overrides these with `outage`), log age, and server time |
| `GET /api/storm` | newest forecast of the storm service, its age, the state of the service, and in `summary` the alert level and the watch with their reasons |
| `GET /api/outlook` | newest outlook for the next three days and its age |
| `GET /api/status` | Dst threat level, lead time, calibration summary, SWPC upstream snapshot, and the state of the storm forecast |
| `GET /api/forecast` | latest cycle of the hourly monitor: forecast and 90% range for each hour |
| `GET /api/history?hours=72` | recent scored forecasts of the monitor (observed and forecast values) |
| `GET /api/swpc` | NOAA SWPC upstream: L1 solar wind, Kp, G/S/R scales, alerts |
| `GET /api/dbdt` | measured ground dB/dt; prefers adjusted data, then labeled uncorrected variation at the same station; chooses FRD/CMO or a separately identified available network location |
| `GET /api/dbdt?station=FRD` | exact station-specific response, allowing disclosed product fallback but never another station; unsupported stations or malformed query encodings return HTTP 400 |
| `GET /api/network` | current multi-station USGS dB/dt map |
| `GET /api/storm_replay` | storm-replay results from regenerated outputs or the bundled snapshot |
| `GET /api/alerts` | active alerts + combined overall alert level/reasons |

The live-source endpoints return the last complete cached snapshot immediately and refresh NOAA
or USGS data in the background. A cold cache therefore reports `available=false` until a later poll
rather than holding the dashboard request open on DNS, TLS, or a public-data outage.
For ground observations, `refresh_in_progress` distinguishes a pending fetch from a completed
availability check. Cached observation ages are recalculated on each response; stale geoelectric
estimates are withheld. The ground panel shows the observation timestamp and age;
network tooltips show each station's observation time. The map and single-station
panel refresh independently, so their latest observation times can differ.

## How forecasts are scored

The storm service compares every forecast with the value that Kyoto publishes later. The page shows the errors and the share of outcomes
inside the ranges for the last 30 days, and [the page on the service](../docs/src/storm-service.md) describes its files. The rest of this section is about
the hourly monitor:

- **No bare point forecasts.** Every forecast is shown with its served 90% target interval.
  A watch uses the deepest 90% lower edge across the served product and its predecessor
  safety stages, which is disclosed separately as the conservative alerting edge. It is
  not a one-sided confidence bound or a storm probability. The served-center shift and
  bounded online update do not retain the frozen-center distribution-free guarantee, so
  coverage is reported empirically.
- **Lead time is stated against physics.** Forecast steps use ballistically propagated L1 forcing
  when the corresponding upstream window has sufficient coverage, then regime-aware Bz/By
  relaxation beyond the measured L1 window. The genuine upstream lead
  for a *new* disturbance is the L1 advection time (~30–60 min). Multi-day
  confident-severity lead needs CME models not yet in this system.
- **Live evaluation is computed from the log.** Coverage and RMSE are recomputed from the
  scored rows every load. The matched RMSE table includes the effective served product, the inertial-SINDy
  frozen-tail ablation, SINDy core, persistence, Burton, Burton full, and O'Brien--McPherron on
  exactly the same observed targets. Counts and scores are also separated by exact served label,
  so earlier inertial-SINDy/static stack rows are not attributed to super-learner. No best method is highlighted before 48
  common rows mature, and the storm-row count remains visible so quiet-only evidence cannot be
  mistaken for storm skill.

## Threat scale

Threat level uses the standard **Dst storm-intensity classification**, whose primary division
points are **−50 / −100 / −200 nT**, with an extended minor tier at **−30 to −50 nT**:

| Level | Dst (nT) | Label |
|---|---|---|
| 0 | > −30 | Quiet |
| 1 | −30 to −50 | Minor storm |
| 2 | −50 to −100 | Moderate storm |
| 3 | −100 to −200 | Intense storm |
| 4 | < −200 | Extreme storm |

These thresholds follow the classifications used by
[Gonzalez et al. (1994)](https://doi.org/10.1029/93JA02867) and
[Loewe and Prölss (1997)](https://doi.org/10.1029/96JA04020).

## Data & provenance

- **Storm forecast**: a differential equation for the ring current, driven by the wind measured at L1 and by possible
  continuations of it, with regression trees that correct it. See [its method](../docs/src/storm-forecaster.md).
- **Hourly forecast**: **Operational super-learner**, a nonnegative ten-expert super learner with a
  SINDy-family weight floor and depth-stratified split-conformal target intervals. Its inputs
  include two inertial-SINDy predecessor forms, a causal analog forecast, static stack, persistence, three
  physical baselines, direct gradient boosting, and climatological relaxation. Static stack and
  inertial-SINDy remain explicit fail-closed fallbacks; the inertial-SINDy frozen-tail center remains a same-row
  ablation rather than the current served product.
- **Solar wind (L1)**: NOAA SWPC real-time products (`rtsw_wind_1m`, `rtsw_mag_1m`) for live
  issuance; the NASA OMNI archive (CDAWeb) is used for offline calibration and historical replay.
  For the upstream panel the newest usable primary reading takes precedence
  while it is at most 15 minutes old. If it is missing or stale, a current
  secondary reading from that product can be displayed. The API records the
  spacecraft and its `mag_active` or `plasma_active` flag, or null if unspecified.
  The panel can warn on a lone current speed or field reading. Forecast
  ingestion retains its primary-only policy. Conflicting copies of one
  source-minute or Kp interval are discarded. An invalid NOAA scale is unknown.
  **Dst**: Kyoto WDC (via NOAA SWPC `kyoto-dst`). **Ground dB/dt**: the provisional USGS
  adjusted near-real-time observatory product, with a same-station uncorrected variation
  fallback when adjusted measurements are missing, stale, malformed, or unreachable.
  `data_type`, `calibrated`, and `product_fallback` identify the selected product;
  products are never spliced into one series. Variation data do not produce a
  geoelectric estimate or a calibrated forecast. See the
  [USGS product descriptions](https://www.usgs.gov/tools/geomag-plots).
  The fixed-historical-residual FRD and CMO
  forecasts were trained on archival quasi-definitive ground data and bow-shock-shifted OMNI
  drivers. They are bundled for reproducibility but are not served against the newest unshifted
  L1 values. This fail-closed boundary avoids an unvalidated time-reference and ground-product
  transfer. The retrospective empirical exceedance scores are not per-issue probabilities.
  Archival quality control can revise the live magnetic vectors. Ground dB/dt is a GIC-hazard
  indicator; the displayed 18/42/66/90 nT/min values are the unit-converted
  [Pulkkinen et al. (2013)](https://doi.org/10.1002/swe.20056) threshold magnitudes, not a
  reproduction of that study's nonoverlapping 20-minute protocol or universal grid-risk
  categories. The optional electric-field value uses a generic 1-D reference
  ground and does not estimate GIC or grid impact without a site-specific conductivity model and
  network topology.
- Forecasts are **locked when issued and scored only after the target hour is observed** — the log
  is an honest, immutable track record.

## License

MIT — see [`LICENSE`](LICENSE). 100% open source; open data; dependencies are resolved from
the committed `Manifest.toml` by `Pkg.instantiate()` on first run.
