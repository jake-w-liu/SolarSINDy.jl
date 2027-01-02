# notify.jl — alert escalation + outbound webhook for the threat monitor.
#
# Combines the live layers (Dst forecast level, watch, notice of the outlook for the next days, SWPC
# upstream indicator, ground-dB/dt threshold band measured and forecast) into one application routing priority, and POSTs to a configured
# webhook when this level changes or when a source names a stronger storm than told so far at the same level (no
# per-poll spam). Slack/Discord/generic compatible (payload carries both a `text` field and the structured fields).
#
# A lost feed or dead forecast cycle is NOT treated as "quiet". Staleness of the primary Dst
# forecast is a first-class alert state ("monitoring data stale — alert state unknown"): the
# webhook never emits a "returned to quiet (all clear)" caused by an outage, and the all-clear
# text is produced only from a fresh cycle that actually shows quiet conditions. A log that has
# been emptied, truncated, rotated away or made unreadable carries no cycle at all, and an active
# outage sentinel reports a daemon the live layers cannot see; both reach the alert state as
# staleness, never as quiet. The same holds for a storm service that is in use and fails: the hourly
# forecast then stands in, but its quiet is no all-clear. A NOAA or ground input, the ground forecast or the outlook keeps
# an alert level for `INPUT_HOLD` after its last reading at that level. This ends the messages of a value
# that swings around its limit. If there is no current reading after that time, the state is unknown. After
# `INPUT_FORGET` the old reading says nothing about the present, and the other sources decide alone.
#
# The last delivered state (level + stale flag + what was told) and a first-data marker are persisted under var/ so
# a restart across a threat escalation still delivers the transition instead of silently
# re-baselining, and so an outage that spans a restart is not re-read as a cold start. The times of the last
# raised readings are kept with them, so that a restart cannot renew a hold. A saved state that cannot be read
# counts as unknown: the next evaluation with current data then tells the state, also when it is quiet.
#
# Config: SWM_WEBHOOK_URL (empty = disabled), SWM_ALERT_STATE (optional state-file override).
# Depends on HTTP, JSON, Dates.

using HTTP, JSON, Dates

# A stale status (issue time beyond the staleness threshold, or an expired cycle) must not
# escalate the webhook: its threat reflects a forecast issued hours-to-days ago, not now.
_status_stale(status) = hasproperty(status, :stale) && getproperty(status, :stale) == true

# Whether this deployment has ever served a usable forecast cycle. Set the first time
# `compute_alert_state` sees an available status and persisted with the delivered state, so the
# marker survives a restart. It is what separates "the feed died" from "no data yet": once a
# deployment has produced a cycle, a payload with no cycle at all is an outage, not a cold start.
const _SEEN_DATA = Ref{Bool}(false)
# Whether the state file on disk already records `seen_data = true`. The marker can flip without a
# delivered transition (a cold-start baseline followed by quiet data), so `maybe_notify!` persists it
# on that flip as well; this flag keeps that write to once per process.
const _SEEN_DATA_PERSISTED = Ref{Bool}(false)

# The primary Dst forecast layer is "blind" whenever an unavailable status is reported after this
# deployment has already served data. A cycle that exists but is not fresh (stale, expired, or
# degraded/incomplete) carries a forecast_issue_utc and is blind on that alone. A payload with NO
# cycle at all — an emptied, truncated, rotated-away or unreadable log — carries no issue time, and
# was previously read as "no data yet" and therefore as quiet: with a delivered level already on
# record that produced an explicit all-clear the physics never justified. The persisted
# first-data marker is what distinguishes the two, so a genuine cold start still baselines silently.
function _forecast_blind(status)
    getproperty(status, :available) == false || return false
    hasproperty(status, :unreadable) && return true          # there is a record, so this is no cold start
    hasproperty(status, :forecast_issue_utc) &&
        getproperty(status, :forecast_issue_utc) !== nothing && return true
    return _SEEN_DATA[]
end

# Fold the outage sentinel into a composed alert state. The issuance dead-man and the external
# liveness watchdog write it beside the forecast log when issuance stops or a process dies, which is
# precisely the case the live layers cannot report themselves: an active sentinel forces the
# stale/unknown flag so the transition can never be delivered as an all-clear.
function alert_state_with_outage(state, outage)
    getproperty(outage, :active) == true || return state
    reasons = String[state.reasons...]
    push!(reasons, "forecast monitor outage: " *
                   something(getproperty(outage, :summary), "issuance stopped (sentinel present)"))
    return merge(state, (reasons = reasons, stale = true))
end

"""Composed alert state of the live layers plus the outage sentinel.

The single rule shared by the alerts endpoint and the notify loop: neither may read a dead daemon as
quiet, and both must reach the same verdict from the same inputs. The sentinel is about the hourly
monitor, so it does not make the state unknown while the storm service supplies the forecast.
`notice` is the notice of the outlook for the next days, see `outlook_notice`, and `ahead` the forecast for the ground field, see `ground_warning`."""
compose_alert_state(status, upstream_status, dbdt, outage, notice=nothing, ahead=nothing) =
    alert_state_with_outage(compute_alert_state(status, upstream_status, dbdt, notice, ahead),
                            get(status, :served_product, nothing) == "storm forecaster" ? (active = false,) : outage)

# Overall alert state = max severity across the live layers, with human-readable reasons, plus
# - `stale`: the primary forecast feed has gone blind (see `_forecast_blind`) or the storm service has failed, with the `cause` of the latter;
# - `named`: the storm class or band that each source names (an expected storm, a watch and a notice of one class count differently in the level);
# - `inputs`: the level of each NOAA and ground input, of the ground forecast and of the outlook (`nothing` without a current one);
# - `remarks`: what makes the storm forecast weaker than usual, and a ground station that stands in for another one;
# - `forecast`: whether there is a forecast of Dst at all;
# - `incomplete`: the newest cycle of the hourly forecast is not complete and the one before it stands in. It can raise an alert but not end one;
# - `hourly_issue`: time of issue when the hourly forecast is the one in use. A record that has jumped back to an older cycle cannot end an alert either.
function compute_alert_state(status, upstream_status, dbdt, notice=nothing, ahead=nothing)
    level = 0; reasons = String[]; named = Dict{Symbol,Int}()
    name!(source, class, counts, texts...) = (level = max(level, counts); named[source] = class; append!(reasons, texts))
    getproperty(status, :available) == true && (_SEEN_DATA[] = true)
    storm_forecast = get(status, :served_product, nothing) == "storm forecaster"
    if getproperty(status, :available) == true && !_status_stale(status)
        th = status.threat
        th.level >= 1 && name!(:forecast, th.level, th.level, get(th, :reason, "Dst forecast $(th.label)"))
        th.watch && name!(:watch, th.watch_level, get(th, :watch_priority, th.watch_level),
                          get(th, :watch_reason, "the conservative 90% alerting edge reaches the $(th.watch_label) range"))
    end
    notice !== nothing && notice.class > expected_class(status) && name!(:notice, notice.class, notice.level, notice.reason)
    # The storm forecast already contains the field and the speed at L1. A single reading of them is then no reason of its own.
    counts(name) = !(storm_forecast && name in (:bz, :speed)); readings = get(something(upstream_status, (;)), :inputs, (;))
    raised = [name for (name, value) in pairs(readings) if something(value, 0) >= 1]
    texts = [reason for (name, reason) in zip(raised, get(something(upstream_status, (;)), :reasons, ())) if counts(name)]
    strongest = maximum((readings[name] for name in raised if counts(name)); init=0)
    isempty(texts) || name!(:noaa, strongest, strongest, texts...)
    ground = nothing
    if dbdt !== nothing && getproperty(dbdt, :available) == true
        # The largest value of 30 minutes: an evaluation every five minutes would miss most peaks in the newest minute.
        # The shared integer is an application notification priority only. It does not
        # physically cross-calibrate a dB/dt threshold band with a Dst storm class.
        ground = dbdt.max30_tier.level
        something(ground, 0) >= 1 && name!(:ground, ground, ground,
            "ground dB/dt of $(dbdt.max30_dbdt) nT/min at $(dbdt.station)$(haskey(dbdt, :stands_in_for) ? ", which stands in for $(dbdt.stands_in_for)," : "") within 30 minutes ($(lowercasefirst(dbdt.max30_tier.label)))")
    end
    ahead !== nothing && ahead.class >= 1 && name!(:ground_ahead, ahead.class, ahead.level, ahead.reason)
    remarks = storm_forecast ? String[status.remarks...] : String[]
    ground === nothing || !haskey(dbdt, :stands_in_for) || push!(remarks, "$(dbdt.station) stands in for the ground station $(dbdt.stands_in_for), which has no current data.")
    inputs = merge((; (name => counts(name) ? value : 0 for (name, value) in pairs(readings))...),
                   (ground = ground, ground_ahead = ahead === nothing ? nothing : ahead.level, outlook = notice === nothing ? nothing : notice.level))
    return (level = level, reasons = reasons, stale = _forecast_blind(status) || haskey(status, :lost), cause = get(status, :lost, ""),
            named = named, inputs = inputs, remarks = remarks,
            forecast = getproperty(status, :available) == true,
            incomplete = get(status, :superseded_cycle_incomplete, false) === true,
            hourly_issue = storm_forecast || getproperty(status, :available) != true ? nothing : _issue_time(status))
end
_issue_time(status) = (t = parse_dt(get(status, :forecast_issue_utc, nothing)); t isa DateTime ? t : nothing)

# ---- persistent delivered-state (survives restarts) ------------------------------------
# `_LAST_ALERT_LEVEL` is the last delivered alert level (-1 = nothing evaluated yet).
# `_LAST_ALERT_STALE` is whether the last delivered state was the
# stale/outage state. Both are committed only after successful delivery and mirrored to disk.
const _LAST_ALERT_LEVEL = Ref{Int}(-1)
const _LAST_ALERT_STALE = Ref{Bool}(false)
const _ALERT_STATE_LOADED = Ref{Bool}(false)
const _ALERT_STATE_LOCK = ReentrantLock()
const _ALERT_DELIVERY_LOCK = ReentrantLock()               # one evaluation and its delivery at a time; readers of the page need only the lock above
const _LATEST_HOURLY_ISSUE = Ref{Union{Nothing,DateTime}}(nothing)

# Inputs at an alert level within the last `INPUT_HOLD`: name => (highest level, time of the last reading at
# this level). Persisted with this time, so a restart does not renew the hold.
const _RAISED_INPUTS = Dict{Symbol,Tuple{Int,DateTime}}()
const INPUT_HOLD = Hour(3)      # the age at which a forecast cycle also counts as stale
const INPUT_FORGET = Hour(24)
const INPUT_NAMES = (scales = "the NOAA storm scale", kp = "Kp", bz = "Bz at L1", speed = "the wind speed at L1",
                     ground = "ground dB/dt", ground_ahead = "the ground forecast", outlook = "the outlook for the next days")
_input_name(name) = get(INPUT_NAMES, name, String(name))
_raised_levels() = Dict(name => first(entry) for (name, entry) in _RAISED_INPUTS)

# Times from before the clock was set back count as now; otherwise a hold would last longer by this change.
function _follow_clock!(held, at::DateTime)
    for (name, (level, seen)) in collect(held); seen > at && (held[name] = (level, at)); end
end

# Record the current readings in `raised`. Returns the raised inputs whose current reading is lower or missing: `held` while
# their last level still counts, `lost` when it no longer does and there is no reading, `gone` when they have been lost for so
# long that they are forgotten now.
function _track_inputs!(inputs, at::DateTime, raised=_RAISED_INPUTS)
    _follow_clock!(raised, at)
    gone = sort!([name for (name, (_, seen)) in raised if at - seen > INPUT_FORGET && get(inputs, name, nothing) === nothing])
    foreach(name -> delete!(raised, name), gone)
    for (name, level) in pairs(inputs)
        level === nothing && continue
        highest, seen = get(raised, name, (0, at))
        level >= max(highest, 1) || at - seen > INPUT_HOLD || continue
        level >= 1 ? (raised[name] = (Int(level), at)) : delete!(raised, name)
    end
    below = sort!([name for (name, (level, _)) in raised if something(get(inputs, name, nothing), -1) < level])
    recent = [at - last(raised[name]) <= INPUT_HOLD for name in below]
    return (held = below[recent], lost = below[.!recent], gone)
end

# Level, staleness and reasons together with the readings that are still held. The page and the messages use this one rule.
# The page reads a copy, because only the loop of the messages records readings.
function _with_held_inputs(state, at::DateTime, raised=lock(() -> copy(_RAISED_INPUTS), _ALERT_STATE_LOCK))
    below = _track_inputs!(hasproperty(state, :inputs) ? state.inputs : (;), at, raised)
    earlier(name) = ((level, seen) = raised[name]; "$(_input_name(name)) was at alert level $level $(round(Int, (at - seen) / Minute(1))) minutes ago")
    return (level = maximum((first(raised[name]) for name in below.held); init=state.level), lost = below.lost, gone = below.gone,
            stale = (hasproperty(state, :stale) && state.stale == true) || !isempty(below.lost), reasons = String[state.reasons; earlier.(below.held)])
end

# What the messages have told since the level last changed: source => (class, last time that the source named it).
# A danger that has been away for `TOLD_HOLD` counts as new when it comes back. Persisted with the times.
const _TOLD = Dict{Symbol,Tuple{Int,DateTime}}()
const TOLD_HOLD = Hour(6)
_told_class(source) = first(get(_TOLD, source, (0, DateTime(0))))

# Whether a source names a class at or above `level` that has not been told. The level alone does not show it: an
# expected intense storm and the additional chance of an extreme storm have the same level.
function _anything_new!(named, level, at::DateTime)
    _follow_clock!(_TOLD, at)
    for (source, (class, seen)) in collect(_TOLD)
        present = get(named, source, 0)
        if present >= class; _TOLD[source] = (class, at)
        elseif at - seen > TOLD_HOLD    # a weaker class that the source still names was told together with the stronger one
            present > 0 ? (_TOLD[source] = (present, at)) : delete!(_TOLD, source)
        end
    end
    return any(class >= level && class > _told_class(source) for (source, class) in named)
end

function reset_notify!()
    _LAST_ALERT_LEVEL[] = -1
    _LAST_ALERT_STALE[] = false
    _ALERT_STATE_LOADED[] = false
    _SEEN_DATA[] = false
    _SEEN_DATA_PERSISTED[] = false
    empty!(_RAISED_INPUTS)
    empty!(_TOLD)
    _STATE_UNSAVED[] = false
    _LATEST_HOURLY_ISSUE[] = nothing
    return nothing
end

# Default state-file location: $SWM_ALERT_STATE, else the state.json sibling of the forecast log
# under var/. Empty string disables disk persistence (used by unit tests, which stay in-memory).
function _default_alert_state_path(log_path::AbstractString)
    override = strip(get(ENV, "SWM_ALERT_STATE", ""))
    isempty(override) || return String(override)
    isempty(log_path) && return ""
    return joinpath(dirname(log_path), "alert_notify_state.json")
end

# Every field is checked before any of them is used. A level without the marker that distinguishes a first start from an
# outage could turn an empty record into an all-clear.
function _read_delivered_state(raw)
    d = JSON.parse(raw)
    d isa AbstractDict || throw(ArgumentError("invalid alert state"))
    whole(x, least) = x isa Integer && !(x isa Bool) && x >= least
    level = get(d, :level, nothing); stale = get(d, :stale, false)
    seen = get(d, :seen_data, true)                                            # files from before this marker belong to running installations
    whole(level, 0) && stale isa Bool && seen isa Bool || throw(ArgumentError("invalid delivered alert state"))
    # Older files hold only the time at which they were written, which is no earlier than the last reading.
    written = get(d, :updated_utc, nothing)
    time_of(clocks, name) = (stamp = clocks isa AbstractDict ? get(clocks, name, nothing) : written;
                             stamp isa AbstractString && endswith(stamp, "Z") ? something(tryparse(DateTime, chop(stamp)), DateTime(0)) : DateTime(0))
    function entries(values, clocks)
        found = get(d, values, Dict())
        found isa AbstractDict && all(x -> whole(x, 1), Base.values(found)) || throw(ArgumentError("invalid $values"))
        return Dict{Symbol,Tuple{Int,DateTime}}(Symbol(name) => (Int(x), time_of(get(d, clocks, nothing), name)) for (name, x) in pairs(found))
    end
    stamp = get(d, :latest_issue_utc, nothing); issue = stamp === nothing ? nothing : parse_dt(stamp)
    issue === nothing || issue isa DateTime || throw(ArgumentError("invalid time of the latest hourly forecast"))
    return (; level = Int(level), stale, seen, issue, raised = entries(:raised_inputs, :raised_input_utc), told = entries(:told, :told_utc))
end

# Load the persisted delivered state once for each process. Without a file the first evaluation tells a danger and stays
# silent when it is quiet. A file that cannot be read means that an alert may have been told and not ended. The state then
# counts as unknown, and the next evaluation with current data tells the present one.
function _load_alert_state!(state_path::AbstractString; read_fn::Function=read)
    lock(_ALERT_STATE_LOCK) do
        _ALERT_STATE_LOADED[] && return nothing
        if !isempty(state_path) && isfile(state_path)
            try
                raw = try
                    read_fn(state_path, String)
                catch e
                    e isa InterruptException && rethrow()
                    read_fn(state_path, String)                                # a reader of another program can block the file for a moment
                end
                saved = _read_delivered_state(raw)
                _LAST_ALERT_LEVEL[] = saved.level
                _LAST_ALERT_STALE[] = saved.stale
                _LATEST_HOURLY_ISSUE[] = saved.issue
                merge!(_RAISED_INPUTS, saved.raised)
                merge!(_TOLD, saved.told)
                # The marker is only ever raised, never cleared: this load can run after the first
                # available status of the process has already set it in memory.
                saved.seen && (_SEEN_DATA[] = true; _SEEN_DATA_PERSISTED[] = true)
            catch e
                e isa InterruptException && rethrow()
                _LAST_ALERT_LEVEL[] = 0; _LAST_ALERT_STALE[] = true; _SEEN_DATA[] = true
                @warn "could not read the saved alert state; the next current evaluation tells the state" state_path
            end
        end
        # Publish completion only after the persisted baseline and first-data marker
        # are restored. A second request/notify task must wait through a yielding read,
        # otherwise it can treat an existing deployment as a cold start during an outage.
        _ALERT_STATE_LOADED[] = true
    end
    return nothing
end

# Whether the newest state could not be saved. Every evaluation then tries again, and only the first failure is reported.
const _STATE_UNSAVED = Ref(false)

# Atomically persist the delivered-state (temp file + rename) so a crash mid-write cannot leave a
# truncated state file that would corrupt the restart baseline.
function _persist_alert_state(state_path::AbstractString, level::Int, stale::Bool)
    isempty(state_path) && return nothing
    reported = _STATE_UNSAVED[]; _STATE_UNSAVED[] = true
    times(held) = Dict(name => string(last(entry)) * "Z" for (name, entry) in held)
    try
        dir = dirname(state_path)
        isempty(dir) || isdir(dir) || mkpath(dir)
        tmp = state_path * ".tmp"
        seen = _SEEN_DATA[]
        open(tmp, "w") do io
            JSON.json(io, (level = level, stale = stale, seen_data = seen,
                             raised_inputs = _raised_levels(), raised_input_utc = times(_RAISED_INPUTS),
                             told = Dict(source => class for (source, (class, _)) in _TOLD), told_utc = times(_TOLD),
                             latest_issue_utc = jdt(_LATEST_HOURLY_ISSUE[]),
                             updated_utc = string(now(UTC)) * "Z"))
        end
        Base.Filesystem.rename(tmp, state_path)
        _STATE_UNSAVED[] = false
        seen && (_SEEN_DATA_PERSISTED[] = true)
    catch e
        e isa InterruptException && rethrow()
        reported || @warn "could not persist alert state" state_path error_type=string(nameof(typeof(e)))
    end
    return nothing
end

_webhook_host(url) = try
    host = HTTP.URI(url).host
    isempty(host) ? "?" : String(host)
catch e
    e isa InterruptException && rethrow()
    "?"
end

# Injectable transport so the success path is unit-testable without a network. Returns on
# success, throws on delivery failure (2xx enforced via status_exception).
_default_post(url, headers, body; http_post::Function=HTTP.post) =
    http_post(url, headers, body; read_idle_timeout=10, connect_timeout=10,
              retries=1, status_exception=true)

# Compose the operator-facing message for a delivered transition. `remarks` names missing data, which make a quiet
# forecast less certain. `only_notice`: all that was told was the notice for the next days. `forecast`: whether any forecast of Dst exists.
function _alert_message(kind::Symbol, level::Int, reasons::Vector{String}, prev_level::Int;
                        cause::AbstractString="the forecast feed has stopped updating",
                        remarks::Vector{String}=String[], only_notice::Bool=false, forecast::Bool=true)
    joined = isempty(reasons) ? "" : join(reasons, "; ")
    doubt = isempty(remarks) ? "" : " This is less certain than usual. " * join(remarks, " ")
    if kind === :stale_onset
        base = "Space-weather monitoring data is STALE — alert state unknown ($(cause))."
        prev_level >= 1 && (base *= " Last delivered level was L$(prev_level).")
        isempty(joined) || (base *= " Live layers: $(joined).")
        return base
    elseif kind === :stale_escalation
        return "Space-weather alert L$(level) while monitoring data is STALE: $(joined)"
    elseif kind === :restored
        return level == 0 ?
            "Space-weather monitoring restored; a fresh forecast cycle shows quiet conditions." * doubt :
            "Space-weather monitoring restored — alert L$(level): $(joined)"
    elseif kind === :allclear && !forecast
        return "The readings of NOAA and of the ground stations are below their limits again. There is no forecast of Dst yet, so this is no all-clear."
    elseif kind === :allclear
        return (only_notice ? "The notice for the next days has ended, and no storm is expected within the next hours." :
                              "Space weather returned to quiet (all clear).") * doubt
    else # :elevated
        return "Space-weather alert L$(level): $(joined)"
    end
end

"""
    maybe_notify!(state; url, now_utc, state_path, post_fn) -> NamedTuple

Fire the webhook only when the delivered alert state changes. `state` carries `level`, `reasons`,
and (optionally) the further fields of `compute_alert_state`. The transition semantics are:

- the first evaluation without a saved state fires only when it finds a danger;
- a forecast feed going stale fires a distinct "monitoring data stale" alert, never an all-clear;
- a raised NOAA or ground input, the ground forecast or the outlook keeps its level for `INPUT_HOLD`; if it has no data after that, the
  state is stale until `INPUT_FORGET` has passed;
- while stale, only a strict escalation of the live-layer level or a new danger fires again;
- a fresh cycle after staleness fires a "monitoring restored" transition;
- otherwise the webhook fires once per level change, and the all-clear text is emitted only from a
  fresh (non-stale) transition to level 0;
- at an unchanged level it fires when a source names a class that has not been told, see `_anything_new!`.

The delivered level+stale is committed (and persisted to `state_path`) only after successful
delivery, so a transient POST failure leaves the transition retryable. Network errors are caught
(never propagate into the caller). `post_fn(url, headers, body)` is injectable for testing.
"""
maybe_notify!(state; options...) = lock(() -> _notify_once!(state; options...), _ALERT_DELIVERY_LOCK)

function _notify_once!(state; url::AbstractString = get(ENV, "SWM_WEBHOOK_URL", ""),
                       now_utc::AbstractString = "",
                       state_path::AbstractString = "",
                       reference::DateTime = now(UTC),
                       post_fn = _default_post)
    # Lazily load persisted delivered-state the first time we run against a state file, so a
    # restart compares against the last delivered level instead of re-baselining.
    _load_alert_state!(state_path)

    raised_before = copy(_RAISED_INPUTS)
    field(name, otherwise) = hasproperty(state, name) ? getproperty(state, name) : otherwise
    now_held = lock(() -> _with_held_inputs(state, reference, _RAISED_INPUTS), _ALERT_STATE_LOCK)
    forecast_stale = field(:stale, false) == true
    issue = field(:hourly_issue, nothing); latest = _LATEST_HOURLY_ISSUE[]
    jumped_back = issue !== nothing && latest !== nothing && issue < latest <= reference
    issue !== nothing && (latest === nothing || latest > reference || issue > latest) && (_LATEST_HOURLY_ISSUE[] = issue)
    cur_level, cur_stale, reasons = now_held.level, now_held.stale, now_held.reasons
    prev_level = _LAST_ALERT_LEVEL[]
    prev_stale = _LAST_ALERT_STALE[]
    # While the newest cycle of the hourly forecast is incomplete or has gone from the record, the older one that stands in can
    # raise an alert. It cannot end an alert or an outage, so the state is then unknown.
    stands_in = !(field(:incomplete, false) || jumped_back) || !(prev_stale || cur_level < prev_level) ? "" :
        jumped_back ? "the forecast log has gone back to an earlier issue" : "the newest forecast cycle is incomplete, and the one before it stands in"
    isempty(stands_in) || (cur_stale = true; push!(reasons, stands_in))
    named = field(:named, Dict{Symbol,Int}())
    new_danger = _anything_new!(named, cur_level, reference)

    # commit helper: advance in-memory + persisted delivered-state together. What was told counts until the level changes.
    function commit!(lvl, stl)
        (lvl, stl) == (prev_level, prev_stale) || empty!(_TOLD)
        for (source, class) in named; class > _told_class(source) && (_TOLD[source] = (class, reference)); end
        _LAST_ALERT_LEVEL[] = lvl; _LAST_ALERT_STALE[] = stl
        return _persist_alert_state(state_path, lvl, stl)
    end

    # The very first evaluation, or the first one after the loss of the state file: quiet needs no message, a danger does.
    if prev_level == -1 && cur_level == 0
        commit!(cur_level, cur_stale)
        return (fired = false, changed = false, level = cur_level, stale = cur_stale, reasons,
                reason = "baseline set")
    end
    prev_level = max(prev_level, 0)

    # The first-data marker and the raised inputs can change without any delivered transition. Mirror
    # them to disk now, re-writing the unchanged delivered state, so that a restart keeps them. A state that could
    # not be saved earlier is written here as well.
    ((_SEEN_DATA[] && !_SEEN_DATA_PERSISTED[]) || _STATE_UNSAVED[] || _RAISED_INPUTS != raised_before || _LATEST_HOURLY_ISSUE[] != latest) &&
        _persist_alert_state(state_path, prev_level, prev_stale)

    # Decide whether a transition should be delivered and with what message.
    kind::Symbol = :none
    if cur_stale
        if !prev_stale
            kind = :stale_onset
        elseif cur_level > prev_level || new_danger
            kind = :stale_escalation      # live layer escalated while the forecast stays blind
        end
        # A stale->stale non-escalation, or any level drop while stale, is NOT an all-clear.
    else
        if prev_stale
            kind = :restored              # fresh cycle after an outage
        elseif cur_level != prev_level
            kind = cur_level == 0 ? :allclear : :elevated
        elseif new_danger
            kind = :elevated              # the same level, but a stronger storm than told so far
        end
    end
    delivered_level = cur_stale && prev_stale ? max(cur_level, prev_level) : cur_level      # the high-water mark of an outage, see below

    if kind === :none
        # No delivered transition. Deliberately do NOT mutate the stored level here: when kind is
        # :none the stale flag is unchanged, and the only way the level can differ is a drop below
        # the current episode's high-water while the forecast is stale. Keeping the high-water means
        # a re-crossing of a level already announced during this outage is not re-announced on
        # upstream flapping (mirroring the announce-once/escalate-only horizon-alarm semantics).
        return (fired = false, changed = false, level = cur_level, stale = cur_stale, reasons,
                reason = "no change")
    end

    if isempty(url)
        commit!(delivered_level, cur_stale)
        return (fired = false, changed = true, level = cur_level, stale = cur_stale, reasons,
                reason = "no webhook configured")
    end

    cause = !isempty(stands_in) ? stands_in : !isempty(field(:cause, "")) ? state.cause : forecast_stale || isempty(now_held.lost) ? "the forecast feed has stopped updating" :
        "no current data from $(join(_input_name.(now_held.lost), ", ")), last seen at an alert level"
    forgotten = String["$(uppercasefirst(_input_name(name))) gave its last reading, at an alert level, more than $(Dates.value(INPUT_FORGET)) hours ago." for name in now_held.gone]
    msg = _alert_message(kind, cur_level, reasons, prev_level; cause = cause, remarks = [field(:remarks, String[]); forgotten], forecast = field(:forecast, true),
                         only_notice = !isempty(_TOLD) && all(==(:notice), keys(_TOLD)))
    payload = Dict("text" => msg, "level" => cur_level, "reasons" => reasons,
                   "stale" => cur_stale, "kind" => string(kind),
                   "previous_level" => prev_level, "time_utc" => now_utc)
    try
        post_fn(url, ["Content-Type" => "application/json"], JSON.json(payload))
        commit!(delivered_level, cur_stale)     # commit only on successful delivery
        return (fired = true, level = cur_level, stale = cur_stale, reasons, kind = string(kind),
                previous_level = prev_level, message = msg)
    catch e
        e isa InterruptException && rethrow()
        # Leave the delivered-state at its previous value so the next poll re-attempts this
        # transition rather than swallowing it.
        @warn "alert webhook POST failed" error_type=string(nameof(typeof(e))) webhook_host=_webhook_host(url)
        return (fired = false, changed = true, level = cur_level, stale = cur_stale, reasons,
                error = "webhook delivery failed")
    end
end

"""
    notify_cycle!(log_path; url, state_path, ...) -> NamedTuple

One evaluation of the alert layers against the live log, folded through the outage sentinel and
delivered by `maybe_notify!`. This is the loop body, exposed as a function so the composed
state — including the sentinel, which the live layers cannot report — is exercised directly rather
than only inside a background task. The upstream and ground layers are injectable so an evaluation
can be driven without touching a third-party feed.
"""
function notify_cycle!(log_path::AbstractString;
                       url::AbstractString = "",
                       state_path::AbstractString = "",
                       now_utc::AbstractString = string(now(UTC)) * "Z",
                       post_fn = _default_post,
                       snapshot_fn = swpc_snapshot,
                       storm_fn = () -> storm_status(storm_state()),
                       notice_fn = () -> outlook_notice(outlook_state()),
                       ahead_fn = () -> ground_warning(ground_state()),
                       dbdt_fn = () -> dashboard_dbdt_nowcast(; wait_timeout = USGS_REFRESH_WAIT_S))
    # Restore the persisted delivered-state (and the first-data marker) BEFORE the layers are
    # composed: the marker decides whether a cycle-less status is an outage or a cold start, so
    # loading it after the composition would re-read the first evaluation of every restart as a
    # deployment that has never served anything.
    _load_alert_state!(state_path)
    status = primary_status(hourly_status(log_path).status, storm_fn())
    state = compose_alert_state(status, upstream_assessment(snapshot_fn()), dbdt_fn(),
                                outage_state(log_path), notice_fn(), ahead_fn())
    result = maybe_notify!(state; url = url, now_utc = now_utc, state_path = state_path,
                           post_fn = post_fn)
    return (state = merge(state, (level = result.level, stale = result.stale, reasons = result.reasons)), result = result)
end

# Background loop: re-evaluate the alert state every `interval` s and notify on transitions.
# No-op (returns nothing) when no webhook is configured, so it costs nothing by default.
# Close the returned Timer to stop polling. Cycles run sequentially; a cycle already
# in progress finishes normally, and elapsed ticks coalesce while it runs.
function start_notify_loop(log_path::AbstractString; interval::Real = 300,
                           cycle_fn::Function = notify_cycle!)
    url = get(ENV, "SWM_WEBHOOK_URL", "")
    isempty(url) && return nothing
    isfinite(interval) && interval > 0 ||
        throw(ArgumentError("notification interval must be finite and positive"))
    host = try
        HTTP.URI(url).host
    catch e
        e isa InterruptException && rethrow()
        "?"
    end
    state_path = _default_alert_state_path(log_path)
    _load_alert_state!(state_path)        # restore delivered-state before the first poll
    @info "alert webhook enabled" url_host=host interval_s=interval state_path=state_path
    return Timer(0; interval=interval) do timer
        isopen(timer) || return
        try
            cycle = cycle_fn(log_path; url = url, state_path = state_path,
                             now_utc = string(now(UTC)) * "Z")
            st, r = cycle.state, cycle.result
            getproperty(r, :fired) == true &&
                @info "alert webhook fired" level=st.level stale=st.stale kind=get(r, :kind, "")
        catch e
            e isa InterruptException && rethrow()
            @warn "notify loop iteration failed" exception = (e, catch_backtrace())
        end
    end
end
