# SolarSINDy.jl

A geomagnetic storm drives electric currents through long conductors on the ground. It can overload transformers of the power
grid, and with them it can stop everything that depends on the grid, such as data centres and research facilities. This
package forecasts geomagnetic storms from live measurements of the solar wind and of the Earth's magnetic field. It runs as a
service, shows its forecasts on a web page, and can send a message when the danger rises.

| Question | Forecast | Horizon | New forecast |
|---|---|---|---|
| How strong will the storm be in the next hours? | index Dst for each of seven hours, with 90% ranges, chances of storm classes, an alert level and a watch | 1 to 7 hours | every 5 minutes |
| How quickly could the ground field change at a USGS station? | Upper limits on the largest one-minute change of the horizontal field, in nT/min, and probabilities of exceeding each threshold at 14 observatories | 30 minutes | every 5 minutes |
| How likely is a storm in the next days? | chances that Dst falls to −50, −100, −200 or −300 nT on each of the next three days and after each coronal mass ejection under way, and a notice of strong storms | 1 to 3 days | every 30 minutes |

The Dst forecast solves a differential equation for the energy of the ring current. The equation is driven by the solar wind that
has been measured at the point L1, 1.5 million kilometres in front of the Earth, and that is still on its way. For the hours after that the
forecast draws 64 possible continuations of the wind. Regression trees then correct what the equation leaves out. The
[method page](docs/src/storm-forecaster.md) explains every step.

Beyond seven hours the wind that causes a storm has not reached any spacecraft yet. The outlook for the next days therefore states
only chances. It uses the coronal mass ejections that NASA's observers have measured near the Sun, and the present state of the solar wind.
[Another page](docs/src/cme-storm-odds.md) describes this method and its tests.

> This is research software. The official warnings come from the
> [NOAA Space Weather Prediction Center](https://www.swpc.noaa.gov) and from the national services.

## Start

```bash
git clone https://github.com/jake-w-liu/SolarSINDy.jl.git
cd SolarSINDy.jl

bin/solarsindy setup     # once: check Julia and install the packages
bin/solarsindy start     # start the services and open http://127.0.0.1:8723
bin/solarsindy status    # what is running, and how old the newest forecast is
bin/solarsindy stop      # stop everything
```

The package needs Julia **1.13.5 or newer** and GNU Bash. Older versions of Julia are not supported. On Windows, install Git for Windows and use its Git Bash. The first forecast
appears about two minutes after the start, because the service first collects the measurements of the last four weeks.

The command starts three processes. A target such as `storm` limits a command to one of them.

| Target | Process |
|---|---|
| `storm` | the forecast of Dst for the next seven hours |
| `monitor` | an hourly forecast with an older method, which keeps a public record and replaces the first one when it fails |
| `dashboard` | the web page, the data interface and the messages |

Useful commands are `bin/solarsindy once storm`, which makes one forecast in the foreground, and `bin/solarsindy logs storm -f`,
which follows the log. `bin/solarsindy install-service` installs the processes on macOS so that they start again after a
failure. The folder [`deploy/`](deploy/) holds units for systemd on Linux and a Docker Compose file. `bin/solarsindy help`
and [`deploy/solarsindy.env.example`](deploy/solarsindy.env.example) list all settings.

| Setting | Meaning |
|---|---|
| `SWM_HOST`, `SWM_PORT` | address and port of the web page |
| `SWM_WEBHOOK_URL` | address that receives a message when a storm is expected, grows or has passed, and when the storm service fails |
| `SOLARSINDY_GROUND_STATIONS` | magnetic observatories near the facility for the ground alert (default `FRD,BOU,NEW,BSL,TUC`) |
| `SOLARSINDY_STORM_WATCH_CHANCE` | chance of a storm class from which on a watch is given (default 0.2) |
| `SOLARSINDY_STORM_DIR`, `SOLARSINDY_MONITOR_DIR` | folders for data, forecasts and logs |
| `SOLARSINDY_NO_OPEN=1` | do not open a browser |

The [operator page](docs/src/storm-service.md) explains the forecast files, the alert level and the watch, and what
happens when measurements are missing.

## How good the forecasts are

The Dst model is under evaluation. With reconstructed real-time inputs in 2014 to 2019, the root mean
square error was 2.80 nT at one hour and 8.33 nT at seven hours. These years informed the design.
In the 113 cases where Dst reached −100 nT or lower at seven hours, the error rose to 52.19 nT.
The O’Brien–McPherron equation with predicted wind gave 51.88 nT for those cases.

The [service manual](docs/src/storm-service.md) reports warning times, missing data and the limits
of ground forecasts during sudden disturbances. The [CME outlook](docs/src/cme-storm-odds.md)
explains the historical probability scores and the need for a prospective test.

The solar wind is measured only 30 to 60 minutes before it reaches the Earth. No method can know what follows, so the first hour is
forecast much better than the seventh, and the depth of an extreme storm is usually underestimated until its wind has
passed L1.

## Data and their conditions

The services read these public sources. Anyone who runs them has to respect the conditions of the owners.

| Source | Data | Conditions |
|---|---|---|
| NOAA Space Weather Prediction Center | solar wind at L1, copy of the quick-look Dst | public domain; the Dst values belong to the centre in Kyoto |
| U.S. Geological Survey | magnetic field at stations of the United States, index Dst4 | public domain |
| INTERMAGNET | magnetic field at the stations Kakioka, Güímar and Hyderabad | [CC BY-NC 4.0](https://tech-man.intermagnet.org/latest/chapters/intermagnet/condofuse.html); commercial use needs the permission of the institutes |
| World Data Center for Geomagnetism, Kyoto | index Dst | free for science; the centre [does not allow commercial applications](https://wdc.kugi.kyoto-u.ac.jp/wdc/Sec3.html) of its indices |
| NASA | archive of the solar wind (OMNI) and coronal mass ejections (DONKI) | public domain, with acknowledgement |

## Use as a Julia package

```julia
using Pkg
Pkg.add(url="https://github.com/jake-w-liu/SolarSINDy.jl")
```

The package began with the discovery of an equation for Dst by sparse regression (SINDy). This part is described in the
published paper and can be used on its own:

```julia
using SolarSINDy

swd, _ = generate_synthetic_storm(seed=42)
data, dDst = prepare_sindy_data(swd, 1.0; smooth_window=5)
lib = build_minimal_library()

ξ, active_terms, _ = sindy_discover(data, lib, dDst; λ=0.01)
Dst_pred = simulate_sindy(ξ, lib, swd, 1.0)
```

The module `SolarSINDy.StormForecaster` makes the forecasts of the storm service from any wind record. The
[method page](docs/src/storm-forecaster.md) has an example. `examples/storm_snapshot.jl` makes one forecast from a file of observations with
their times of receipt, and [another page](docs/src/storm-receipts.md) describes this file. The programs that train and test the
forecaster are in [`research/storm_forecaster/`](research/storm_forecaster/README.md). The manual describes further interfaces, among them ranges from past errors (`fit_conformal`), the download
and cleaning of the hourly NASA archive (`prepare_omni_data()`), and the one-hour network of
[Lundstedt et al. (2002)](docs/LUND_DST_2002_CONTRACT.md).

## The hourly monitor

The monitor issues a forecast for 1, 2, 3 and 6 hours once an hour and compares it with the value that Kyoto publishes
later. Its forecast combines ten methods with weights that were fitted to past forecasts (served identity
`dst-superlearner+sindyfloor+conformal`). When that combination cannot be formed, it falls back to a combination of six
methods and then to the sparse equation alone, and every row of its record names the method that made it. The dashboard uses
the monitor when the storm service has no valid forecast.

Its files are in `var/monitor/`. The record keeps every forecast as it was issued, and the raw answers of the data services
in `source_cache/issue_inputs/` grow by about 4 MB per forecast; move old ones elsewhere when space runs short. The monitor
trims `source_cache/external_dst_snapshots/` itself. Do not remove files there by hand, because new snapshots stop when a
file that the record names is missing. The page [Live Verification](docs/src/live-verification.md) describes the
rules of this record, and the two scripts below reproduce its forecasts without a network connection:

```bash
julia --project=. validation/operational/superlearner_serving_identity.jl
julia --project=. validation/operational/static_stack_served_identity.jl
```

They read tables that are not in the repository. The [examples page](docs/src/examples.md) names the scripts that make these tables
and their order.

## Processes and their identity

`bin/solarsindy` never stops or replaces a process that it cannot identify as its own. `status` returns 0 when all
processes run, 1 when some run, 2 when none runs and 3 when the identity of one is unknown. In the last case, look at the
files in `var/monitor/run/` before you change anything. [CLI_PROCESS_CONTRACT.md](CLI_PROCESS_CONTRACT.md) has the exact rules for each
operating system.

## Development

```bash
julia --project=. -e 'using Pkg; Pkg.test()'                                      # all tests
julia --project=. -e 'using Pkg; Pkg.test(test_args=["test_tables.jl"])'          # one test file
julia --project=docs -e 'using Pkg; Pkg.instantiate(); include("docs/make.jl")'   # manual
```

- `Pkg.test()` shares the test files out to several processes and shows the output of every file that failed. It uses up to
  four processes and about three gigabytes of memory for each. The variable `SOLARSINDY_TEST_JOBS` sets another number.
- The tests compare with independent results, such as closed solutions, conservation laws and calculations by hand. A few
  comparisons need tables that are generated under `validation/output/` and are not kept here. The run names them when they
  are absent, and fails with `SOLARSINDY_REQUIRE_LOCAL_ARTIFACTS=1`.
- The dashboard and the storm service have their own environment, `app/Project.toml`. Their tests run with the others.
- The programs that draw figures have an environment of their own, `validation/Project.toml`, so that the package does not
  load a plotting library.
- The package names the lowest version of every dependency that it was tested with. `app/` and `docs/` keep their lock files.
  The lock file of the package is made on each computer.
- The ensemble tables of the published paper were drawn with Julia 1.12.6. Later versions draw other random permutations from
  the same seed and therefore give other members of the ensemble.
- Files whose checksums are fixed must keep their exact bytes, also their line ends. The Git attributes take care of this.

```text
src/            package source: equation discovery, forecasters, live feeds
app/            web page, data interface, messages, start file of the storm service
bin/solarsindy  command for all services
deploy/         trained models and units for launchd, systemd and Docker
research/       programs that train the forecasters, and the bootstrap of the paper on coronal mass ejections
validation/     research and validation scripts
data/           coefficients, catalogues, ensemble draws
examples/       runnable examples and the hourly monitor
docs/           manual
var/            data, forecasts and logs of the running services (not tracked)
```

Please cite the package with [CITATION.cff](CITATION.cff).
