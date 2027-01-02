# server.jl — minimal, robust HTTP/JSON server for the Space-Weather Threat Monitor.
#
# Serves the static dashboard and a small JSON API over the locked-live forecast log.
# Built directly on HTTP.jl (already in the stack) — no web framework, no build step,
# single origin (dashboard + API share host:port, so no CORS gymnastics).
#
# Endpoints:
#   GET /                -> dashboard (public/index.html)
#   GET /<static>        -> public/<static>   (whitelisted extensions, traversal-guarded)
#   GET /api/health      -> log age + complete-cycle health, state of the storm service
#   GET /api/storm       -> newest forecast of the storm service (seven hours, ranges, odds, last two days)
#   GET /api/outlook     -> chances of a storm in the next three days and the CMEs on their way
#   GET /api/status      -> current threat status, lead time, calibration
#   GET /api/forecast    -> latest forecast cycle (point + 90% band per horizon)
#   GET /api/history?hours=72 -> recent verified track record
#   GET /api/alerts      -> active alerts derived from status
#
# Config via environment:
#   SWM_HOST (default 127.0.0.1)   SWM_PORT (default 8723)
#   SOLARSINDY_LOG (the live forecast log; if unset, auto-discovered — see default_log)
#   SOLARSINDY_STORM_DIR (folder of the storm service; default var/storm_service)

using HTTP, JSON, Dates

const APP_DIR    = normpath(joinpath(@__DIR__, ".."))      # SolarSINDy.jl/app
const PKG_ROOT   = normpath(joinpath(APP_DIR, ".."))       # the package root (SolarSINDy.jl)
const PUBLIC_DIR = joinpath(APP_DIR, "public")

include(joinpath(@__DIR__, "operational_paths.jl"))

function app_operational_evidence_dir(required_files::AbstractString...)
    output_override = strip(get(ENV, "SOLARSINDY_OPERATIONAL_OUTPUT_DIR", ""))
    output_dir = isempty(output_override) ?
        joinpath(PKG_ROOT, "validation", "output", "operational") : output_override
    return select_operational_evidence_dir(
        required_files...;
        output_dir=output_dir,
        paper_dir=joinpath(dirname(PKG_ROOT), "paper_dst_superlearner", "data", "source", "operational"),
        package_dir=joinpath(PKG_ROOT, "data", "operational_validation"),
    )
end

include(joinpath(@__DIR__, "forecast_api.jl"))
include(joinpath(@__DIR__, "swpc.jl"))
include(joinpath(@__DIR__, "geoelectric.jl"))
include(joinpath(@__DIR__, "dbdt.jl"))
include(joinpath(@__DIR__, "network.jl"))
include(joinpath(@__DIR__, "storm.jl"))

"""
    dashboard_dbdt_nowcast(; stations, wait_timeout)

Ground reading for the panel and for the alert: from the first station of `ground_stations()`, or from the next one that has
current data. The reading of a substitute names the station it stands in for (`stands_in_for`).
"""
function dashboard_dbdt_nowcast(; stations=ground_stations(), wait_timeout::Real=0.0,
                                nowcast_fn=usgs_dbdt, network_fn=usgs_network)
    chosen = nowcast_fn(; station=first(stations), wait_timeout=wait_timeout)
    get(chosen, :available, false) && return chosen
    # Ask only stations from which the map has current data. This avoids blind requests during an outage of the data centre.
    current = Set(String(row.station) for row in get(network_fn(; wait_timeout=0.0), :stations, []))
    for station in stations[2:end]
        station in current || continue
        candidate = nowcast_fn(; station=station, wait_timeout=wait_timeout)
        get(candidate, :available, false) && return merge(candidate, (stands_in_for=first(stations),))
    end
    return chosen
end

function claim_audit_status(log_path::AbstractString; reference::DateTime=now(UTC))
    path = joinpath(dirname(log_path), "superlearner_live_claim_status.json")
    isfile(path) || return (available=false, reason="assessment not yet available")
    try
        filesize(path) <= 1_048_576 || error("assessment exceeds size limit")
        assessment = JSON.parse(read(path, String))
        assessment.shadow_identity == SUPERLEARNER_CALIBRATION_SHADOW_MODEL_VERSION &&
            assessment.shadow_config_sha256 == SUPERLEARNER_CALIBRATION_SHADOW_CONFIG_SHA256 &&
            assessment.served_manifest_sha256 == SUPERLEARNER_CALIBRATION_SHADOW_SERVED_MANIFEST_SHA256 ||
            error("assessment identity does not match this deployment")
        freshness = _source_freshness(assessment.generated_utc, 180.0; reference=reference)
        freshness.stale && return (available=false, reason="assessment is stale or future-dated")
        assessment.integrity.gate_pass isa Bool &&
            assessment.integrity.violations isa AbstractVector &&
            all(x -> x isa AbstractString, assessment.integrity.violations) &&
            assessment.marginal.claim_ready isa Bool &&
            assessment.storm.claim_ready isa Bool || error("malformed assessment")
        !isempty(assessment.integrity.violations) && assessment.integrity.gate_pass &&
            error("integrity verdict contradicts recorded findings")
        for section in (assessment.marginal, assessment.storm)
            gates = collect(values(section.gates))
            !isempty(gates) && all(x -> x isa Bool, gates) &&
                section.claim_ready == all(gates) &&
                section.gates.integrity == assessment.integrity.gate_pass ||
                error("claim verdict contradicts its checks")
        end
        return (available=true, assessment=assessment)
    catch e
        e isa InterruptException && rethrow()
        return (available=false, reason="assessment cannot be verified")
    end
end

function _checked_trial_assessment(assessment,trial;reference::DateTime,fresh::Bool=true)
    assessment.shadow_identity==trial.identity &&
        assessment.shadow_config_sha256==trial.config_sha256 &&
        assessment.served_manifest_sha256==trial.served_manifest_sha256 ||
        error("assessment identity does not match its trial")
    generated=parse_dt(assessment.generated_utc)
    generated isa DateTime && generated<=reference || error("assessment date cannot be verified")
    fresh && _source_freshness(assessment.generated_utc,180.0;reference).stale &&
        error("assessment is stale or future-dated")
    assessment.integrity.gate_pass isa Bool && assessment.integrity.violations isa AbstractVector &&
        all(x->x isa AbstractString,assessment.integrity.violations) || error("malformed assessment integrity")
    !isempty(assessment.integrity.violations) && assessment.integrity.gate_pass &&
        error("integrity verdict contradicts its findings")
    for section in (assessment.marginal,assessment.storm)
        gates=collect(values(section.gates))
        !isempty(gates) && all(x->x isa Bool,gates) && section.claim_ready isa Bool &&
            section.claim_ready==all(gates) && section.gates.integrity==assessment.integrity.gate_pass ||
            error("claim verdict contradicts its checks")
    end
    assessment
end

function _read_trial_assessment(path)
    CalibrationShadowTrials.regular_file(path)
    filesize(path)<=1_048_576 || error("assessment exceeds size limit")
    JSON.parse(read(path,String))
end

"Additive status: old default API remains A3; a new trial and sealed findings are separate."
function versioned_shadow_status_payload(log_path::AbstractString;
        reference::DateTime=now(UTC),trial=nothing)
    legacy=nothing
    try
        trial===nothing && (trial=CalibrationShadowTrials.configured_trial())
        trial.legacy && return NamedTuple()
        seal=CalibrationShadowTrials.verify_legacy_seal(log_path,trial)
        sealed_at=parse_dt(seal.sealed_utc)
        sealed_at<=reference || error("legacy seal is future-dated")
        old=_checked_trial_assessment(_read_trial_assessment(seal.assessment),CalibrationShadowTrials.LEGACY_A3;
            reference=sealed_at,fresh=false)
        legacy=(historical=true,sealed_utc=seal.sealed_utc,seal_sha256=seal.receipt_sha256,assessment=old)
        paths=CalibrationShadowTrials.trial_paths(log_path,trial)
        active=_checked_trial_assessment(_read_trial_assessment(paths.status),trial;reference)
        active.trial_id==trial.trial_id && active.trial_start_utc==string(trial.start_utc)*"Z" &&
            active.legacy_seal_sha256==seal.receipt_sha256 || error("trial assessment seal binding mismatch")
        data=get_log(log_path)
        summary=_calibration_shadow_summary(verified_rows(data),_payload_cycle(data).cycle;trial)
        return (calibration_shadow_trial=(available=true,trial_id=trial.trial_id,
            start_utc=string(trial.start_utc)*"Z",collection=summary,assessment=active,legacy),)
    catch e
        e isa InterruptException && rethrow()
        return (calibration_shadow_trial=(available=false,
            reason="versioned trial evidence cannot be verified",legacy),)
    end
end

include(joinpath(@__DIR__, "notify.jl"))

# Resolve the live forecast log: $SOLARSINDY_LOG if set, otherwise the package's
# runtime-state location. Request handlers degrade gracefully before the first row exists.
function default_log()
    env = get(ENV, "SOLARSINDY_LOG", "")
    isempty(env) || return env
    return joinpath(PKG_ROOT, "var", "monitor", "live_forecast_log.csv")
end

const _CT = Dict(".html"=>"text/html; charset=utf-8", ".js"=>"application/javascript; charset=utf-8",
                 ".css"=>"text/css; charset=utf-8", ".json"=>"application/json; charset=utf-8",
                 ".svg"=>"image/svg+xml", ".png"=>"image/png", ".ico"=>"image/x-icon",
                 ".woff2"=>"font/woff2", ".map"=>"application/json")
content_type(path) = get(_CT, lowercase(splitext(path)[2]), "application/octet-stream")

# Response hardening carried by every response this server emits.
#
# The dashboard renders third-party feed text (NOAA product identifiers and alert summaries, the
# NOAA scale token) and log-written text (served labels, interval sources, station codes). Those are
# escaped where they are rendered; the policy here is the second line, bounding what injected markup
# could reach even if a sink were missed. Every source is the page's own origin: the scripts, the
# stylesheet, and the API the page fetches.
#
# `style-src` admits inline styles deliberately. The panels carry per-element style attributes for
# the threat-tier colours, and the plotting library writes its own style rules into the document at
# runtime; refusing them would leave the page rendered without its colour coding and without plots.
# `script-src` admits the plotting CDN because the page falls back to it when no vendored copy is
# present, which is the documented offline-first behaviour of this deployment.
#
# `connect-src 'self'` is the whole fetch surface, and it governs one request the page does not
# issue itself: the plotting library fetches the network panel's base map (a topojson file for the
# requested scope and resolution) at draw time, from its own default source, the plotting CDN. That
# request is not something an offline deployment could serve either, so the map is vendored beside
# the bundle (`public/vendor/topojson/`) and `app.js` points the library at this origin before the
# first plot is drawn. The policy therefore stays closed and the map is drawn from the same origin
# as the rest of the page. The pairing is asserted in the app test suite against the shipped bundle,
# so a bundle upgrade that changes the default source or the map name cannot pass silently.
const CONTENT_SECURITY_POLICY = join([
    "default-src 'self'",
    "base-uri 'none'",
    "object-src 'none'",
    "frame-ancestors 'none'",
    "form-action 'none'",
    # `blob:` is required for the plot toolbar's PNG export: the plotting library renders the chart
    # into a blob URL and loads it as an image before handing the file to the browser. Without it the
    # download silently fails with the library's own "problem downloading your snapshot" notice.
    "img-src 'self' data: blob:",
    "style-src 'self' 'unsafe-inline'",
    "script-src 'self' https://cdn.plot.ly",
    "connect-src 'self'",
], "; ")

const SECURITY_HEADERS = [
    "Content-Security-Policy" => CONTENT_SECURITY_POLICY,
    "X-Content-Type-Options" => "nosniff",
    "Referrer-Policy" => "no-referrer",
]

hardened_response(status::Int, headers, body) =
    HTTP.Response(status, vcat(SECURITY_HEADERS, collect(headers)), body)

json_response(obj; status::Int=200) =
    hardened_response(status, ["Content-Type" => "application/json; charset=utf-8",
                               "Cache-Control" => "no-store"], JSON.json(obj))

# Prepare the cold-cache replies before accepting polls. These constructors
# use local values only and never populate a cache or start a feed refresh.
precompile(Core.kwcall, (NamedTuple{(:station, :wait_timeout),Tuple{String,Float64}},
                          typeof(usgs_dbdt)))
precompile(json_response, (typeof(_pending_dbdt("FRD", true)),))
precompile(json_response, (typeof(_cached_network_response(Any[])),))
precompile(json_response, (typeof(_unavailable_swpc_snapshot()),))

function _safe_queryparams(query::AbstractString)
    params = try
        HTTP.queryparams(query)
    catch e
        e isa InterruptException && rethrow()
        return nothing
    end
    all(isvalid(key) && isvalid(value) for (key, value) in params) || return nothing
    return params
end

function serve_static(path::AbstractString)
    rel = lstrip(path, '/')
    isempty(rel) && (rel = "index.html")
    (occursin("..", rel) || occursin('\0', rel)) &&
        return hardened_response(403, [], "forbidden")
    file = normpath(joinpath(PUBLIC_DIR, rel))
    isfile(file) || return hardened_response(404, [], "not found")
    resolved = try
        realpath(file)
    catch e
        e isa InterruptException && rethrow()
        return hardened_response(404, [], "not found")
    end
    public_root = realpath(PUBLIC_DIR)
    relative = relpath(resolved, public_root)
    separator = string(Base.Filesystem.path_separator)
    confined = !isabspath(relative) && relative != ".." &&
               !startswith(relative, ".." * separator)
    (confined && isfile(resolved)) || return hardened_response(403, [], "forbidden")
    # Extension whitelist: only the known dashboard asset types are served. A stray file dropped
    # into public/ (editor backup, .DS_Store, a mis-copied config) is treated as "not found"
    # rather than leaked as application/octet-stream — this is the guard the endpoint documents.
    haskey(_CT, lowercase(splitext(resolved)[2])) || return hardened_response(404, [], "not found")
    return hardened_response(200, ["Content-Type" => content_type(resolved),
                                   "Cache-Control" => "no-store"], read(resolved))
end

"Answer of `/api/status`; `snap` is the last snapshot of the NOAA readings."
function status_payload(log_path::AbstractString, snap)
    return merge(hourly_status(log_path).status,
                 (upstream = snap, upstream_status = upstream_assessment(snap),
                  storm = storm_status(storm_state()),
                  claim_audit = claim_audit_status(log_path)),
                 versioned_shadow_status_payload(log_path))
end

"Answer of `/api/storm`: the forecast and, as `summary`, the fields of the banner, so that the banner does not depend on `/api/status`."
storm_payload() = (state = storm_state(); merge(state, (summary = storm_status(state),)))
"Answer of `/api/ground`: the limits for the ground field and, as `warning`, what they mean for the alert."
ground_payload() = (state = ground_state(); merge(state, (warning = ground_warning(state),)))

function api_handler(path::AbstractString, query::AbstractString, log_path::AbstractString)
    # The log is loaded lazily, only inside the branches that use it. /api/swpc, /api/dbdt,
    # /api/network, and /api/storm_replay have no log dependency and must stay up (and degrade
    # to their own available=false payloads) even when the forecast log is missing.
    if path == "/api/status"
        return json_response(status_payload(log_path, swpc_snapshot_cached_or_refresh()))
    elseif path == "/api/storm"
        return json_response(storm_payload())
    elseif path == "/api/outlook"
        return json_response(outlook_state())
    elseif path == "/api/ground"
        return json_response(ground_payload())
    elseif path == "/api/swpc"
        # Dashboard requests must not inherit third-party latency. A cold or expired cache starts
        # exactly one background refresh and returns the last snapshot (or unavailable) immediately;
        # the front-end's next poll observes the completed refresh.
        return json_response(swpc_snapshot_cached_or_refresh())
    elseif path == "/api/dbdt"
        q = _safe_queryparams(query)
        q === nothing && return json_response(
            (available=false, error="malformed query"); status=400,
        )
        requested_station = get(q, "station", nothing)
        station = uppercase(requested_station === nothing ? first(ground_stations()) : requested_station)
        # Whitelist against the known observatory set: bounds the _DBDT_CACHE and the outbound
        # USGS request rate against arbitrary station codes. The bundled front-end never sends a
        # station param.
        if requested_station !== nothing && !(station in network_stations())
            return json_response((available=false, error="unsupported station"); status=400)
        end
        # Without a query, another station of the list can stand in and is named. A query for one station never gets another one.
        nc = requested_station === nothing ?
             dashboard_dbdt_nowcast(; wait_timeout=0.0) :
             usgs_dbdt(; station=station, wait_timeout=0.0)
        return json_response(nc)
    elseif path == "/api/network"
        return json_response(usgs_network(; wait_timeout=0.0))
    elseif path == "/api/forecast"
        return json_response(build_forecast(get_log(log_path), log_path))
    elseif path == "/api/storm_replay"
        evidence_dir = app_operational_evidence_dir(
            "storm_replay_report.md", "storm_replay_scored.csv",
        )
        return json_response(build_storm_replay(log_path; evidence_dir=evidence_dir))
    elseif path == "/api/history"
        q = _safe_queryparams(query)
        q === nothing && return json_response(
            (available=false, error="malformed query"); status=400,
        )
        # Validate finiteness before clamping: parse(Float64, "NaN") succeeds and clamp(NaN,…)
        # returns NaN (never triggering the catch), which then throws in Hour(round(Int, NaN)).
        hours = try
            h = parse(Float64, get(q, "hours", "72"))
            isfinite(h) ? clamp(h, 1.0, 24.0 * 30) : 72.0
        catch e
            e isa InterruptException && rethrow()
            72.0
        end
        return json_response(build_history(get_log(log_path), hours))
    elseif path == "/api/alerts"
        hourly = hourly_status(log_path)
        snap = swpc_snapshot_cached_or_refresh()
        status = primary_status(hourly.status, storm_status(storm_state()))
        # An active outage sentinel forces the stale/unknown flag and adds an explicit reason, so a
        # dead or unloaded daemon (which the live layers cannot report) is not read as "quiet".
        # `compose_alert_state` is the same rule the webhook loop delivers on, so the endpoint and
        # the notification cannot disagree about whether the monitor is blind. The persisted
        # first-data marker is restored once per process for the same reason: without it a restart
        # into an outage would report the cycle-less log as a deployment that never served data.
        _load_alert_state!(_default_alert_state_path(log_path))
        outage = outage_state(log_path); notice = outlook_notice(outlook_state()); ahead = ground_warning(ground_state())
        composed = compose_alert_state(status, upstream_assessment(snap),
                                       dashboard_dbdt_nowcast(; wait_timeout=0.0), outage, notice, ahead)
        combined = _with_held_inputs(composed, now(UTC))          # the same held readings as in the messages
        return json_response(merge(build_alerts(hourly.table, status, notice),
                                   (overall_level = combined.level,
                                    overall_reasons = filter(!isempty, String[combined.reasons..., composed.cause]),
                                    overall_stale = combined.stale, overall_outage = outage)))
    else
        return json_response((error="unknown endpoint", path=path); status=404)
    end
end

# The issuance dead-man (in the daemon) and the external liveness watchdog both write an OUTAGE.md
# sentinel beside the forecast log when issuance stops or a process dies/unloads. Reading it here is
# what makes an outage visible on the dashboard even when the daemon is not running — the exact case
# the sentinel exists to cover, which nothing previously surfaced. `active` is the sentinel presence;
# the labeled Source/Detected UTC/Summary lines (emitted by both writers) are parsed best-effort.
function _outage_sentinel_path(log_path::AbstractString)
    joinpath(dirname(log_path), "OUTAGE.md")
end

function outage_state(log_path::AbstractString)
    sentinel = _outage_sentinel_path(log_path)
    isfile(sentinel) || return (active = false,)
    body = try
        read(sentinel, String)
    catch e
        e isa InterruptException && rethrow()
        return (active = true, source = nothing, detected_utc = nothing,
                summary = nothing, sentinel_age_min = nothing)
    end
    field(label) = begin
        m = match(Regex("(?m)^" * label * ":[ \t]*(.+?)[ \t]*\$"), body)
        m === nothing ? nothing : String(m.captures[1])
    end
    age_min = try
        round((time() - mtime(sentinel)) / 60; digits = 1)
    catch e
        e isa InterruptException && rethrow()
        nothing
    end
    return (active = true, source = field("Source"), detected_utc = field("Detected UTC"),
            summary = field("Summary"), sentinel_age_min = age_min)
end

function make_handler(log_path::AbstractString)
    return function (req::HTTP.Request)
        uri = HTTP.URI(req.target)
        path = uri.path
        # This server reads: it publishes a log the daemon writes and holds no state a request may
        # change. The method was previously ignored, so a POST, PUT or DELETE was answered with the
        # GET body and a 200 — a write that reads as accepted. Only retrieval is answered.
        method = uppercase(String(req.method))
        if method != "GET" && method != "HEAD"
            return hardened_response(405, ["Allow" => "GET, HEAD",
                                           "Content-Type" => "application/json; charset=utf-8",
                                           "Cache-Control" => "no-store"],
                                     JSON.json((error="method not allowed", method=method)))
        end
        try
            if path == "/api/health"
                ok = isfile(log_path)
                age = ok ? round((time() - mtime(log_path)) / 60; digits=1) : nothing
                cycle = ok ? try
                    latest_cycle(get_log(log_path))
                catch e
                    e isa InterruptException && rethrow()
                    DataFrame()
                end : DataFrame()
                # Deliberately the NEWEST issue hour, never the cycle the live payloads fell back
                # to. The fallback exists to restore availability, and health exists to state that
                # the newest issuance is not complete: reading the served cycle here would report a
                # healthy deployment while the daemon was failing to issue, and the six-cycle
                # issuance dead-man reads exactly this field.
                readable = !ok || log_parse_state(log_path).readable
                superseded = ok ? try
                    serving_cycle(get_log(log_path)).superseded
                catch e
                    e isa InterruptException && rethrow()
                    nothing
                end : nothing
                cycle_complete = ok && readable && superseded !== true && _valid_live_cycle(cycle)
                storm, outlook = storm_state(), outlook_state()
                cycle_state = ok && nrow(cycle) > 0 ? _cycle_staleness(cycle) : nothing
                cycle_stale = cycle_state !== nothing && (
                    cycle_state.stale || cycle_state.expired || cycle_state.invalid_future
                )
                outage = outage_state(log_path)
                # Which product the log says is being served, and how often the served/shadow stages
                # fell back over the trailing day. A fresh log that has silently reverted to the
                # previous served pipeline is not a healthy deployment, so the identity and the
                # fallback rate belong in the same payload as the freshness.
                served = ok ? try
                    build_served_health(get_log(log_path))
                catch e
                    e isa InterruptException && rethrow()
                    nothing
                end : nothing
                # Whether the newest bytes on disk actually parse. Everything else here is computed
                # from the cached frame plus the file's mtime, so a log the loader cannot read would
                # otherwise be reported as a fresh, complete, healthy cycle: the age is the mtime of
                # the very file that was rejected, and the cycle is one that may no longer be in it.
                # The absent-log case was already honest; the unreadable one was not, and the
                # container probe and the issuance dead-man both read this verdict.
                parse_state = ok ? log_parse_state(log_path) :
                    (readable=true, error_age_min=nothing, error_type=nothing,
                     serving_cached_copy=false)
                # The daemon rewrites the log every cycle, so a file mtime older than the
                # staleness window means it has stopped issuing — report "stale" (dashboard dot
                # turns red). A recent file is still unhealthy when its latest issue hour lacks
                # the complete, internally consistent 1/2/3/6 h product cycle. An active outage
                # sentinel (dead-man trip, or the watchdog detecting a dead/unloaded process)
                # dominates: it reports "outage" even when the log file mtime still looks fresh.
                # All of this is about the hourly monitor. The storm service has its own entry.
                status = getproperty(outage, :active) ? "outage" :
                         !ok ? "no_log" :
                         !parse_state.readable ? "unreadable" :
                         ((age !== nothing && age > STALE_CYCLE_HOURS * 60) || cycle_stale) ?
                             "stale" :
                         !cycle_complete ? "incomplete" : "ok"
                return json_response((status = status,
                                      log_age_min=age,
                                      log_readable=parse_state.readable,
                                      log_parse_error_age_min=parse_state.error_age_min,
                                      log_parse_error_type=parse_state.error_type,
                                      serving_cached_log_copy=parse_state.serving_cached_copy,
                                      cycle_complete=cycle_complete,
                                      superseded_cycle_incomplete=superseded,
                                      outage=outage,
                                      storm_service=(available=storm.available, reason=storm.reason, age_minutes=storm.age_minutes, in_use=storm.in_use,
                                                     outlook=(available=outlook.available, reason=outlook.reason, age_minutes=outlook.age_minutes)),
                                      served=served,
                                      server_time_utc=string(now(UTC)) * "Z"))
            elseif startswith(path, "/api/")
                return api_handler(path, uri.query === nothing ? "" : uri.query, log_path)
            else
                return serve_static(path)
            end
        catch e
            e isa InterruptException && rethrow()
            # Log the full exception server-side, but never echo it (and its absolute log path)
            # to clients — return a generic detail.
            @error "request failed" path=path exception=(e, catch_backtrace())
            return json_response((error="internal error",); status=500)
        end
    end
end

"""
    warmup(log_path) -> seconds

Compile and cache the log-backed endpoint paths (the `get_log` CSV parse plus the
forecast/status/history builders and their JSON serialization) before the listener opens.

On a fresh process, the first `get_log` JIT-compiles the CSV-parse specialization while
holding `_LOG_LOCK`; without this warm-up, the first log-backed request after a (re)start
holds the lock for tens of seconds and stalls every request queued behind it — including
`/api/health`, which also takes the lock (observed live on the production dashboard:
first `/api/forecast` >20 s with `/api/health` timing out behind it, then 0.14 s once
compiled). Running the same paths once before `HTTP.serve` binds converts that random
mid-life stall into up-front startup cost. On a cold process this first-call JIT of the
CSV/DataFrame/JSON paths can run from seconds to a few minutes; it reads as ordinary restart
downtime to the supervisors, but a restart that long keeps the listener closed long enough to
trip the external watchdog's outage/recovery cycle for a probe interval. Steady-state
per-cycle log reloads use the compiled path and complete quickly.

Deliberately NOT exercised: network-touching endpoints (`/api/alerts` SWPC refresh, the
dB/dt nowcast) — warm-up must never block startup on external feeds. When the log does not
exist yet (fresh install, daemon still warming), only the cheap empty-frame paths compile;
the first real parse then pays the one-time JIT cost when the log appears.

Never throws: a warm-up failure only costs the optimization, never the server.
"""
function warmup(log_path::AbstractString)
    t0 = time()
    try
        # The HTTP adapter specializes on the request body type. Compile the
        # bodyless GET path without dispatching a request or starting any I/O.
        precompile(make_handler(log_path), (typeof(HTTP.Request("GET", "/")),))
        # Compile the first pending network reply without starting a station refresh.
        json_response(_cached_network_response(Any[]))
        json_response(storm_payload())                 # first, because it does not need the log
        json_response(outlook_state())
        df = get_log(log_path)
        json_response(status_payload(log_path, _unavailable_swpc_snapshot()))      # without any request to NOAA
        json_response(build_forecast(df, log_path))
        json_response(build_history(df, 72.0))
        latest_cycle(df)
        outage_state(log_path)
    catch e
        e isa InterruptException && rethrow()
        @warn "endpoint warm-up failed; server starts anyway (first request may be slow)" exception=(e, catch_backtrace())
    end
    return round(time() - t0; digits=1)
end

"""
    bind_setting_from_env(name, default) -> String

Read a launchd/shell bind setting, rejecting an unsubstituted plist placeholder with a message that
names the file to repair. A hand-copied `com.example.solarsindy.dashboard.plist` whose
`__SWM_PORT__` was never replaced otherwise reaches `parse(Int, "__SWM_PORT__")`, and launchd turns
that `ArgumentError` into a sixty-second crash loop whose cause is one line of a stack trace.
"""
function bind_setting_from_env(name::AbstractString, default::AbstractString)
    value = strip(get(ENV, name, default))
    if startswith(value, "__") && endswith(value, "__")
        error("$name is still the launchd template placeholder $(value). Render the plist with " *
              "deploy/install_launchd.sh, or replace every placeholder listed in the template's " *
              "header comment before bootstrapping the job.")
    end
    isempty(value) && error("$name is empty; set it to a value or unset it to take the default " *
                            "$(default).")
    return String(value)
end

"Parse `SWM_PORT` with a message that distinguishes a bad value from an unrendered placeholder."
function port_from_env(; name::AbstractString = "SWM_PORT", default::AbstractString = "8723")
    raw = bind_setting_from_env(name, default)
    port = tryparse(Int, raw)
    (port === nothing || port < 1 || port > 65535) &&
        error("$name must be a TCP port between 1 and 65535, got $(repr(raw)).")
    return port
end

struct DashboardServer{S,F}
    server::S
    shutdown::F
end

Base.isopen(server::DashboardServer) = isopen(server.server)
HTTP.port(server::DashboardServer) = HTTP.port(server.server)
function Base.wait(server::DashboardServer)
    try
        wait(server.server)
    finally
        server.shutdown()
    end
end
function Base.close(server::DashboardServer)
    try
        close(server.server)
    finally
        server.shutdown()
    end
end
function HTTP.forceclose(server::DashboardServer)
    try
        HTTP.forceclose(server.server)
    finally
        server.shutdown()
    end
end

"""
    start_server(; host, port, log_path, blocking=true)

Start the dashboard server. Return a server handle when `blocking=false`.
Use `close`, `HTTP.forceclose`, `wait`, `isopen` and `HTTP.port` on the handle.
"""
function start_server(; host::AbstractString = bind_setting_from_env("SWM_HOST", "127.0.0.1"),
                        port::Integer = port_from_env(),
                        log_path::AbstractString = default_log(),
                        blocking::Bool = true)
    handler = make_handler(log_path)
    url = "http://$(host):$(port)"
    println("""
    ┌────────────────────────────────────────────────────────────────────┐
    │  Space-Weather Threat Monitor — open-source forecasting dashboard    │
    ├────────────────────────────────────────────────────────────────────┤
    │  Dashboard : $(rpad(url, 53)) │
    │  Log       : $(rpad(isfile(log_path) ? "found" : "MISSING: $(log_path)", 53)) │
    │  API       : /api/status  /api/forecast  /api/history  /api/alerts   │
    └────────────────────────────────────────────────────────────────────┘
    """)
    isfile(log_path) || @warn "Forecast log not found; API will report unavailable until the daemon writes it." log_path
    wsec = warmup(log_path)
    println("warm-up: log/endpoint paths compiled in $(wsec) s; opening listener")
    # Explicit flush: when stdout/stderr are files (nohup/launchd), Julia block-buffers BOTH,
    # so the banner, warm-up line, and `@warn`/`@error` diagnostics would otherwise stay invisible
    # until the buffer fills — which blinds crash forensics and readiness checks that read the log.
    flush(stdout)
    flush(stderr)
    # Keep the block-buffered file-backed streams draining while the server runs, so request-time
    # `@error`/`@warn` forensics (and HTTP.jl's readiness line) reach the log within seconds
    # instead of only at process exit, where a SIGKILL/OOM-kill would otherwise lose them entirely.
    flush_timer = Timer(2; interval=2) do timer
        isopen(timer) || return
        try
            flush(stdout)
            flush(stderr)
        catch
        end
    end
    server = nothing
    notify_timer = nothing
    shutdown = () -> begin
        close(flush_timer)
        notify_timer === nothing || close(notify_timer)
    end
    try
        ground_stations()                          # a wrong name in the setting stops the start, not the first request
        notify_timer = start_notify_loop(log_path) # no-op unless SWM_WEBHOOK_URL is set
        server = DashboardServer(HTTP.serve!(handler, host, port), shutdown)
        if blocking
            try
                wait(server)
            finally
                close(server)
            end
            return nothing
        end
        return server
    finally
        # A failed bind has no server handle to release its timers.
        server === nothing && shutdown()
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    start_server(; blocking=true)
end
