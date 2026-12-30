# notify.jl — alert escalation + outbound webhook for the threat monitor.
#
# Combines the live layers (Dst forecast level, 90%-target-interval watch, SWPC upstream
# indicator, ground-dB/dt threshold band) into one application routing priority, and POSTs to a configured
# webhook ONLY on a level transition (no per-poll spam). Slack/Discord/generic compatible
# (payload carries both a `text` field and the structured fields).
#
# A lost feed or dead forecast cycle is NOT treated as "quiet". Staleness of the primary Dst
# forecast is a first-class alert state ("monitoring data stale — alert state unknown"): the
# webhook never emits a "returned to quiet (all clear)" caused by an outage, and the all-clear
# text is produced only from a fresh cycle that actually shows quiet conditions. A log that has
# been emptied, truncated, rotated away or made unreadable carries no cycle at all, and an active
# outage sentinel reports a daemon the live layers cannot see; both reach the alert state as
# staleness, never as quiet. A NOAA or ground input that last read at an alert level and then
# has no current reading keeps that level for `INPUT_HOLD`; after that the state is unknown.
#
# The last delivered state (level + stale flag) and a first-data marker are persisted under var/ so
# a restart across a threat escalation still delivers the transition instead of silently
# re-baselining, and so an outage that spans a restart is not re-read as a cold start.
#
# Config: SWM_WEBHOOK_URL (empty = disabled), SWM_ALERT_STATE (optional state-file override).
# Depends on HTTP, JSON, Dates.

using HTTP, JSON, Dates

# Live polls are ordered by their monotonic start time. A correction to
# the system clock can make a genuinely new UTC reading look older. Only
# an explicitly supplied reference also orders the observations by date.
struct _AlertPoll
    reference::DateTime
    started::UInt64
    explicit::Bool
end

function _alert_poll(reference=nothing)
    stamp = isnothing(reference) ? now(UTC) : reference
    return _AlertPoll(stamp, time_ns(), !isnothing(reference))
end

# A process can host several services. A state file identifies the
# deployment whose alerts, restart marker and in-flight writes it owns.
function _new_alert_context()
    return (seen=Ref(false), persisted=Ref(false), unsaved=Ref(false), level=Ref(-1), stale=Ref(false),
            loaded=Ref(false), raised=Dict{Symbol,Tuple{Int,DateTime}}(),
            latest_issue=Ref{Union{Nothing,DateTime}}(nothing),
            horizon_issues=Ref{Union{Nothing,NTuple{length(LIVE_CYCLE_HORIZONS),DateTime}}}(nothing),
            horizon_levels=Ref{Union{Nothing,NTuple{length(LIVE_CYCLE_HORIZONS),Int}}}(nothing),
            recovery_after=Ref{Union{Nothing,DateTime}}(nothing),
            state_lock=ReentrantLock(), delivery_lock=ReentrantLock(),
            latest_poll=Ref{Union{Nothing,_AlertPoll}}(nothing))
end

# Standalone helpers and the first service share the original default context.
const _PRIMARY_ALERTS = _new_alert_context()
const _ALERT_CONTEXTS = Dict{String,typeof(_PRIMARY_ALERTS)}()
const _ALERT_REGISTRY_LOCK = ReentrantLock()

function _alert_context(path::AbstractString)
    key = isempty(path) ? "" : abspath(path)
    return lock(_ALERT_REGISTRY_LOCK) do
        get!(_ALERT_CONTEXTS, key) do
            isempty(_ALERT_CONTEXTS) ? _PRIMARY_ALERTS : _new_alert_context()
        end
    end
end

# A stale status (issue time beyond the staleness threshold, or an expired cycle) must not
# escalate the webhook: its threat reflects a forecast issued hours-to-days ago, not now.
_status_stale(status) = hasproperty(status, :stale) && getproperty(status, :stale) == true

# Whether this deployment has ever served a usable forecast cycle. Set the first time
# `compute_alert_state` sees an available status and persisted with the delivered state, so the
# marker survives a restart. It is what separates "the feed died" from "no data yet": once a
# deployment has produced a cycle, a payload with no cycle at all is an outage, not a cold start.
const _SEEN_DATA = _PRIMARY_ALERTS.seen
# Whether the state file on disk already records `seen_data = true`. The marker can flip without a
# delivered transition (a cold-start baseline followed by quiet data), so `maybe_notify!` persists it
# on that flip as well; this flag keeps that write to once per process.
const _SEEN_DATA_PERSISTED = _PRIMARY_ALERTS.persisted

# The primary Dst forecast layer is "blind" whenever an unavailable status is reported after this
# deployment has already served data. A cycle that exists but is not fresh (stale, expired, or
# degraded/incomplete) carries a forecast_issue_utc and is blind on that alone. A payload with NO
# cycle at all — an emptied, truncated, rotated-away or unreadable log — carries no issue time, and
# was previously read as "no data yet" and therefore as quiet: with a delivered level already on
# record that produced an explicit all-clear the physics never justified. The persisted
# first-data marker is what distinguishes the two, so a genuine cold start still baselines silently.
function _forecast_blind(status, ctx=_PRIMARY_ALERTS)
    getproperty(status, :available) == false || return false
    hasproperty(status, :forecast_issue_utc) &&
        getproperty(status, :forecast_issue_utc) !== nothing && return true
    return ctx.seen[]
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
quiet, and both must reach the same verdict from the same inputs."""
function compose_alert_state(status, upstream_status, dbdt, outage; ctx=_PRIMARY_ALERTS)
    state = _live_alert_state(status, upstream_status, dbdt, outage, ctx)
    return _with_input_history(state, now(UTC); ctx).state
end

_live_alert_state(status, upstream_status, dbdt, outage, ctx) =
    alert_state_with_outage(compute_alert_state(status, upstream_status, dbdt; ctx), outage)

# A complete cycle is sorted by target. Keep its decision clocks for
# alert comparisons without adding fields to the public forecast payload.
function _alert_status(df)
    status = build_status(df)
    status.available || return status
    cycle = serving_cycle(df).cycle
    times = Tuple(cycle.issue_time_utc_dt)
    # Retain the class supported by each locked center and watch edge.
    # Observation revisions and verification fields do not enter either.
    levels = map(eachrow(cycle)) do row
        point = first(dst_threat_level(_severity_pred(row)))
        edge = first(dst_threat_level(_severity_ci05(row)))
        max(point, something(edge, point))
    end
    return merge(status, (horizon_issues=times, horizon_levels=Tuple(levels)))
end

# Overall alert state = max severity across the live layers, with human-readable reasons, plus a
# `stale` flag that is true when the primary forecast feed has gone blind (see `_forecast_blind`)
# and the level of each NOAA and ground input (`nothing` without a current reading).
function compute_alert_state(status, upstream_status, dbdt; ctx=_PRIMARY_ALERTS)
    level = 0; reasons = String[]
    getproperty(status, :available) == true && (ctx.seen[] = true)
    if getproperty(status, :available) == true && !_status_stale(status)
        th = status.threat
        if th.level >= 1; level = max(level, th.level); push!(reasons, "Dst forecast $(th.label)"); end
        if th.watch
            level = max(level, th.watch_level)
            push!(reasons, "the conservative 90% alerting edge reaches the $(th.watch_label) range")
        end
    end
    if upstream_status !== nothing && getproperty(upstream_status, :available) == true &&
       getproperty(upstream_status, :elevated) == true
        level = max(level, 1); append!(reasons, upstream_status.reasons)
    end
    ground = nothing
    if dbdt !== nothing && getproperty(dbdt, :available) == true
        dl = ground = dbdt.current_tier.level
        if dl !== nothing && dl >= 1
            # The shared integer is an application notification priority only. It does not
            # physically cross-calibrate a dB/dt threshold band with a Dst storm class.
            level = max(level, dl)
            push!(reasons, "ground dB/dt threshold band $(dbdt.current_tier.label) ($(dbdt.current_dbdt) nT/min)")
        end
    end
    inputs = merge(get(something(upstream_status, (;)), :inputs, (;)), (ground = ground,))
    state = (level = level, reasons = reasons, stale = _forecast_blind(status, ctx), inputs = inputs)
    if status.available && !_status_stale(status) && hasproperty(status, :forecast_issue_utc)
        issue = parse_dt(status.forecast_issue_utc)
        if !ismissing(issue)
            state = merge(state, (forecast_issue=issue, horizon_issues=get(status, :horizon_issues, nothing),
                                  horizon_levels=get(status, :horizon_levels, nothing)))
        end
    end
    if hasproperty(status, :superseded_cycle_incomplete) && status.superseded_cycle_incomplete === true
        return merge(state, (superseded_cycle_incomplete=true,))
    end
    return state
end

# ---- persistent delivered-state (survives restarts) ------------------------------------
# `_LAST_ALERT_LEVEL` is the last delivered alert level (-1 = uninitialized baseline; do not
# fire on the first evaluation). `_LAST_ALERT_STALE` is whether the last delivered state was the
# stale/outage state. Both are committed only after successful delivery and mirrored to disk.
const _LAST_ALERT_LEVEL = _PRIMARY_ALERTS.level
const _LAST_ALERT_STALE = _PRIMARY_ALERTS.stale
const _ALERT_STATE_LOADED = _PRIMARY_ALERTS.loaded
const _ALERT_STATE_LOCK = _PRIMARY_ALERTS.state_lock
# Only writers need to wait for a webhook response. Dashboard readers
# use the shorter state lock above for local registration and lookup.
const _ALERT_DELIVERY_LOCK = _PRIMARY_ALERTS.delivery_lock

# Inputs whose last current reading was at an alert level: name => (level, time of that reading).
# Retain the last alerting poll time across restarts so the hold cannot renew itself.
const _RAISED_INPUTS = _PRIMARY_ALERTS.raised
const INPUT_HOLD = Hour(3)      # the age at which a forecast cycle also counts as stale
_raised_levels(ctx=_PRIMARY_ALERTS) = Dict(name => first(entry) for (name, entry) in ctx.raised)

# An API read can consult the last alerting reading, but cannot renew its
# lifetime. Only a poll that actually receives a reading updates its clock.
function _with_input_history(state, at::DateTime; record::Bool=false, ctx=_PRIMARY_ALERTS)
    inputs = hasproperty(state, :inputs) ? state.inputs : (;)
    return lock(ctx.state_lock) do
        changed = false
        if record
            before = copy(ctx.raised)
            for (name, level) in pairs(inputs)
                level === nothing && continue
                level >= 1 ? (ctx.raised[name] = (Int(level), at)) : delete!(ctx.raised, name)
            end
            changed = before != ctx.raised
        end
        # The writer keeps pending rows on retry. The maximum decision
        # time of a coherent cycle can stay unchanged or advance when the
        # remaining horizons arrive. A strictly earlier maximum indicates
        # a rollback even within one issue hour.
        issue = get(state, :forecast_issue, nothing)
        latest = ctx.latest_issue[]
        rolled_back = issue !== nothing && latest !== nothing && issue < latest
        # A retry preserves each locked horizon. The maximum can stay
        # unchanged while one target regresses. Compare the four decision
        # times in target order and retain the latest seen for each target.
        times = get(state, :horizon_issues, nothing)
        prior = ctx.horizon_issues[]
        levels = get(state, :horizon_levels, nothing)
        previous_levels = ctx.horizon_levels[]
        locked_level = 0
        newest = issue
        if times !== nothing && prior !== nothing && floor(issue, Hour) == floor(latest, Hour)
            rolled_back |= any(times .< prior)
            if levels !== nothing && previous_levels !== nothing
                # The writer appends missing horizons on retry and leaves
                # issued rows locked. Only a new decision for that target
                # or the end of its forecast hour can retire its warning.
                for i in eachindex(times)
                    if times[i] == prior[i] && levels[i] < previous_levels[i] &&
                       floor(issue, Hour) + Hour(LIVE_CYCLE_HORIZONS[i] + 1) > at
                        locked_level = max(locked_level, previous_levels[i])
                    end
                end
                levels = map(times, prior, levels, previous_levels) do t, old_t, current, old
                    t > old_t ? current : t < old_t ? old : max(old, current)
                end
            end
            times = max.(times, prior)
            newest = maximum(times)
        end
        updated = times !== nothing && (times != prior || levels != previous_levels)
        if record && newest !== nothing && (latest === nothing || newest > latest || (newest == latest && updated))
            ctx.latest_issue[] = newest
            ctx.horizon_issues[] = times
            ctx.horizon_levels[] = levels
            changed = true
        end
        level = state.level
        reasons = String[state.reasons...]
        lost = Symbol[]
        for name in sort!(collect(keys(ctx.raised)))
            get(inputs, name, nothing) === nothing || continue
            last_level, seen = ctx.raised[name]
            if at - INPUT_HOLD <= seen <= at
                level = max(level, last_level)
                push!(reasons, "last $(name) reading was at an alert level, no current data")
            else
                push!(lost, name)
                push!(reasons, "no current $(name) data after an alert")
            end
        end
        stale = (hasproperty(state, :stale) && state.stale) || !isempty(lost)
        # The preceding complete forecast can still raise an alert. Wait
        # for the newest cycle before downgrading one or announcing recovery.
        # Apply this after any held observations have contributed their level.
        if ctx.stale[] || level < ctx.level[]
            if get(state, :superseded_cycle_incomplete, false)
                stale = true
                push!(reasons, "newest forecast cycle incomplete, using the preceding cycle")
            elseif rolled_back
                stale = true
                reason = floor(issue, Hour) == floor(latest, Hour) ?
                    "forecast log has reverted to an earlier issue in the same hour" :
                    "forecast log has reverted to an earlier issue hour"
                push!(reasons, reason)
            end
        end
        if locked_level > level
            stale = true
            push!(reasons, "a locked forecast weakened without a new issue time")
        end
        # If the saved history was unreadable, an existing quiet cycle
        # may predate a warning we could not restore. Keep the state
        # unknown through restarts until the next complete, current issue.
        after = ctx.recovery_after[]
        if after !== nothing
            if issue === nothing || !(after < issue <= at) || rolled_back ||
               get(state, :superseded_cycle_incomplete, false)
                stale = true
                push!(reasons, "saved alert history unavailable, awaiting a new complete forecast")
            elseif record && !stale
                ctx.recovery_after[] = nothing
                changed = true
            end
        end
        return (state=merge(state, (; level, reasons, stale)), lost=lost, changed=changed)
    end
end

# Older files recorded only the write time, an upper bound on the time
# of the last reading. A missing or malformed clock cannot support a hold.
function _restored_input_time(data, name)
    clocks = get(data, :raised_input_utc, nothing)
    stamp = clocks === nothing ? get(data, :updated_utc, nothing) :
            clocks isa AbstractDict ? get(clocks, name, nothing) : nothing
    stamp isa AbstractString && endswith(stamp, "Z") || return DateTime(0)
    return something(tryparse(DateTime, chop(stamp)), DateTime(0))
end

function reset_notify!()
    lock(_ALERT_REGISTRY_LOCK) do
        empty!(_ALERT_CONTEXTS)
    end
    _LAST_ALERT_LEVEL[] = -1
    _LAST_ALERT_STALE[] = false
    _ALERT_STATE_LOADED[] = false
    _SEEN_DATA[] = false
    _SEEN_DATA_PERSISTED[] = false
    empty!(_RAISED_INPUTS)
    _PRIMARY_ALERTS.unsaved[] = false
    _PRIMARY_ALERTS.latest_poll[] = nothing
    _PRIMARY_ALERTS.latest_issue[] = nothing
    _PRIMARY_ALERTS.horizon_issues[] = nothing
    _PRIMARY_ALERTS.horizon_levels[] = nothing
    _PRIMARY_ALERTS.recovery_after[] = nothing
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

# Validate every field before restoring any of them. Publishing a delivered
# level without the marker that distinguishes a cold start from an outage
# can turn an empty log into an all-clear.
function _read_delivered_state(raw)
    data = JSON.parse(raw)
    data isa AbstractDict || throw(ArgumentError("invalid alert state"))
    level = get(data, :level, nothing)
    stale = get(data, :stale, false)
    # State files that predate the marker belong to running deployments.
    seen = get(data, :seen_data, true)
    inputs = get(data, :raised_inputs, Dict())
    level isa Integer && !(level isa Bool) && level >= 0 &&
        stale isa Bool && seen isa Bool && inputs isa AbstractDict ||
        throw(ArgumentError("invalid delivered alert state"))
    raised = Dict{Symbol,Tuple{Int,DateTime}}()
    for (name, value) in pairs(inputs)
        value isa Integer && !(value isa Bool) && value >= 1 ||
            throw(ArgumentError("invalid raised input level"))
        raised[Symbol(name)] = (Int(value), _restored_input_time(data, name))
    end
    # An hour-only marker gives a lower bound until the next fresh poll.
    # Reject contradictory copies before publishing any saved state.
    marker = get(data, :latest_issue_hour_utc, nothing)
    hour = marker === nothing ? nothing : parse_dt(marker)
    hour === nothing || (seen && hour isa DateTime && floor(hour, Hour) == hour && jdt(hour) == marker) ||
        throw(ArgumentError("invalid alert issue hour"))
    stamp = get(data, :latest_issue_utc, marker)
    issue = stamp === nothing ? nothing : parse_dt(stamp)
    issue === nothing || (seen && issue isa DateTime && jdt(issue) == stamp) ||
        throw(ArgumentError("invalid alert issue time"))
    hour === nothing || (issue !== nothing && floor(issue, Hour) == hour) ||
        throw(ArgumentError("conflicting alert issue times"))
    saved = get(data, :horizon_issue_times_utc, nothing)
    times = nothing
    if saved !== nothing
        saved isa AbstractVector && length(saved) == length(LIVE_CYCLE_HORIZONS) ||
            throw(ArgumentError("invalid number of alert horizon times"))
        times = Tuple(parse_dt(t) for t in saved)
        all(i -> times[i] isa DateTime && jdt(times[i]) == saved[i], eachindex(times)) &&
            maximum(times) == issue && floor(minimum(times), Hour) == floor(issue, Hour) &&
            issue - minimum(times) <= _CYCLE_TOL || throw(ArgumentError("invalid alert horizon times"))
    end
    levels = get(data, :horizon_alert_levels, nothing)
    if levels !== nothing
        times !== nothing && levels isa AbstractVector && length(levels) == length(times) &&
            all(x -> x isa Integer && !(x isa Bool) && 0 <= x < length(THREAT_LABELS), levels) ||
            throw(ArgumentError("invalid alert horizon levels"))
        levels = Tuple(Int.(levels))
    end
    marker = get(data, :recovery_after_utc, nothing)
    after = marker === nothing ? nothing : parse_dt(marker)
    after === nothing || (seen && stale && after isa DateTime && jdt(after) == marker) ||
        throw(ArgumentError("invalid alert recovery time"))
    return (level=Int(level), stale=stale, seen=seen, raised=raised, issue_hour=hour,
            issue=issue, horizon_issues=times, horizon_levels=levels, recovery_after=after)
end

# Load the persisted delivered-state into the in-memory Refs. Best-effort: a missing or corrupt
# file leaves the baseline uninitialized so the first live evaluation re-baselines rather than
# firing spuriously. Each deployment restores once.
function _load_alert_state!(state_path::AbstractString; read_fn::Function=read, ctx=_alert_context(state_path))
    lock(ctx.state_lock) do
        ctx.loaded[] && return nothing
        if !isempty(state_path) && isfile(state_path)
            try
                # Retry a transient local read before replacing the saved
                # state. A format error cannot be fixed by rereading it.
                raw = try
                    read_fn(state_path, String)
                catch e
                    e isa InterruptException && rethrow()
                    read_fn(state_path, String)
                end
                restored = _read_delivered_state(raw)
                ctx.level[] = restored.level
                ctx.stale[] = restored.stale
                ctx.latest_issue[] = restored.issue
                ctx.horizon_issues[] = restored.horizon_issues
                ctx.horizon_levels[] = restored.horizon_levels
                ctx.recovery_after[] = restored.recovery_after
                merge!(ctx.raised, restored.raised)
                if restored.seen
                    ctx.seen[] = true
                    ctx.persisted[] = true
                end
            catch e
                e isa InterruptException && rethrow()
                # An unreadable existing file cannot establish a clean first start.
                ctx.seen[] = true
                ctx.recovery_after[] = now(UTC)
                @warn "could not load persisted alert state; awaiting a new complete forecast" state_path
            end
        end
        # Publish completion only after the persisted baseline and first-data marker
        # are restored. A second request/notify task must wait through a yielding read,
        # otherwise it can treat an existing deployment as a cold start during an outage.
        ctx.loaded[] = true
    end
    return ctx
end

# Atomically persist the delivered-state (temp file + rename) so a crash mid-write cannot leave a
# truncated state file that would corrupt the restart baseline.
function _persist_alert_state(state_path::AbstractString, level::Int, stale::Bool, ctx=_PRIMARY_ALERTS)
    isempty(state_path) && return nothing
    already_reported = ctx.unsaved[]
    ctx.unsaved[] = true
    try
        dir = dirname(state_path)
        isempty(dir) || isdir(dir) || mkpath(dir)
        tmp = state_path * ".tmp"
        seen = ctx.seen[]
        issue = ctx.latest_issue[]
        times = ctx.horizon_issues[]
        open(tmp, "w") do io
            JSON.json(io, (level = level, stale = stale, seen_data = seen,
                             latest_issue_utc = jdt(issue),
                             horizon_issue_times_utc = times === nothing ? nothing : jdt.(times),
                             horizon_alert_levels = ctx.horizon_levels[],
                             recovery_after_utc = jdt(ctx.recovery_after[]),
                             latest_issue_hour_utc = issue === nothing ? nothing : jdt(floor(issue, Hour)),
                             raised_inputs = _raised_levels(ctx),
                             raised_input_utc = Dict(name => string(last(entry)) * "Z"
                                                     for (name, entry) in ctx.raised),
                             updated_utc = string(now(UTC)) * "Z"))
        end
        Base.Filesystem.rename(tmp, state_path)
        ctx.unsaved[] = false
        seen && (ctx.persisted[] = true)
    catch e
        e isa InterruptException && rethrow()
        already_reported || @warn "could not persist alert state" state_path error_type=string(nameof(typeof(e)))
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

# Compose the operator-facing message for a delivered transition.
function _alert_message(kind::Symbol, level::Int, reasons::Vector{String}, prev_level::Int;
                        cause::AbstractString="the forecast feed has stopped updating")
    joined = isempty(reasons) ? "" : join(reasons, "; ")
    if kind === :stale_onset
        base = "Space-weather monitoring data is STALE — alert state unknown ($(cause))."
        prev_level >= 1 && (base *= " Last delivered level was L$(prev_level).")
        isempty(joined) || (base *= " Live layers: $(joined).")
        return base
    elseif kind === :stale_escalation
        return "Space-weather alert L$(level) while monitoring data is STALE: $(joined)"
    elseif kind === :restored
        return level == 0 ?
            "Space-weather monitoring restored; a fresh forecast cycle shows quiet conditions." :
            "Space-weather monitoring restored — alert L$(level): $(joined)"
    elseif kind === :allclear
        return "Space weather returned to quiet (all clear)."
    else # :elevated
        return "Space-weather alert L$(level): $(joined)"
    end
end

"""
    maybe_notify!(state; url, now_utc, state_path, post_fn) -> NamedTuple

Fire the webhook only when the delivered alert state changes. `state` carries `level`, `reasons`,
and (optionally) `stale`. The transition semantics are:

- first evaluation sets a baseline without firing;
- a forecast feed going stale fires a distinct "monitoring data stale" alert, never an all-clear;
- a raised NOAA or ground input that loses its data keeps its level for `INPUT_HOLD` and then
  makes the state stale;
- while stale, only a strict escalation of the live-layer level fires again;
- a fresh cycle after staleness fires a "monitoring restored" transition;
- otherwise the webhook fires once per level change, and the all-clear text is emitted only from a
  fresh (non-stale) transition to level 0.

The delivered level+stale is committed (and persisted to `state_path`) only after successful
delivery, so a transient POST failure leaves the transition retryable. Network errors are caught
(never propagate into the caller). `post_fn(url, headers, body)` is injectable for testing.
"""
function maybe_notify!(state; url::AbstractString = get(ENV, "SWM_WEBHOOK_URL", ""),
                       now_utc::AbstractString = "",
                       state_path::AbstractString = "",
                       reference::Union{Nothing,DateTime} = nothing,
                       post_fn = _default_post)
    poll = _alert_poll(reference)
    return _notify_with_history!(_ -> state, url, now_utc, state_path, poll, post_fn).result
end

# A later call must compare with the result of an in-flight delivery.
# This also keeps a failed attempt retryable by the next waiting writer.
function _notify_with_history!(compose, url, now_utc, state_path, poll, post_fn)
    ctx = _alert_context(state_path)
    return lock(ctx.delivery_lock) do
        _load_alert_state!(state_path; ctx)
        # A slow input request can finish after a later poll already decided
        # what to deliver. Discard it before it can change any input clocks,
        # clear a newer warning, or interfere with a retry after a failed POST.
        latest = ctx.latest_poll[]
        if latest !== nothing && (poll.started < latest.started ||
                                  (poll.explicit && poll.reference < latest.reference))
            level, stale = ctx.level[], ctx.stale[]
            return (state=(; level, stale, reasons=String[], inputs=(;)),
                    result=(; fired=false, changed=false, level, stale, reason="superseded poll"))
        end
        state = compose(ctx)
        history = _with_input_history(state, poll.reference; record=true, ctx)
        ctx.latest_poll[] = poll
        result = _deliver_transition!(state, history, url, now_utc, state_path, post_fn, ctx)
        return (state=history.state, result=result)
    end
end

function _deliver_transition!(state, history, url, now_utc, state_path, post_fn, ctx)
    forecast_stale = hasproperty(state, :stale) && getproperty(state, :stale) == true
    cur_level = history.state.level
    cur_stale = history.state.stale
    reasons = history.state.reasons
    prev_level = ctx.level[]
    prev_stale = ctx.stale[]

    # commit helper: advance in-memory + persisted delivered-state together.
    commit! = (lvl, stl) -> (ctx.level[] = lvl; ctx.stale[] = stl;
                             _persist_alert_state(state_path, lvl, stl, ctx))

    if prev_level == -1
        commit!(cur_level, cur_stale)
        return (fired = false, changed = false, level = cur_level, stale = cur_stale,
                reason = "baseline set")
    end

    # The issue time, first-data marker or raised inputs can change without a transition. Mirror
    # them to disk now, re-writing the unchanged delivered state, so that a restart keeps them.
    # A delivered transition can outlast a failed disk write. Retry the
    # local save on the next poll even when the webhook has nothing to send.
    (ctx.unsaved[] || (ctx.seen[] && !ctx.persisted[]) || history.changed) &&
        _persist_alert_state(state_path, prev_level, prev_stale, ctx)

    # Decide whether a transition should be delivered and with what message.
    kind::Symbol = :none
    if cur_stale
        if !prev_stale
            kind = :stale_onset
        elseif cur_level > prev_level
            kind = :stale_escalation      # live layer escalated while the forecast stays blind
        end
        # A stale->stale non-escalation, or any level drop while stale, is NOT an all-clear.
    else
        if prev_stale
            kind = :restored              # fresh cycle after an outage
        elseif cur_level != prev_level
            kind = cur_level == 0 ? :allclear : :elevated
        end
    end

    if kind === :none
        # No delivered transition. Deliberately do NOT mutate the stored level here: when kind is
        # :none the stale flag is unchanged, and the only way the level can differ is a drop below
        # the current episode's high-water while the forecast is stale. Keeping the high-water means
        # a re-crossing of a level already announced during this outage is not re-announced on
        # upstream flapping (mirroring the announce-once/escalate-only horizon-alarm semantics).
        return (fired = false, changed = false, level = cur_level, stale = cur_stale,
                reason = "no change")
    end

    if isempty(url)
        commit!(cur_level, cur_stale)
        return (fired = false, changed = true, level = cur_level, stale = cur_stale,
                reason = "no webhook configured")
    end

    msg = forecast_stale || isempty(history.lost) ?
        _alert_message(kind, cur_level, reasons, prev_level) :
        _alert_message(kind, cur_level, reasons, prev_level;
                       cause="no current data from $(join(history.lost, ", ")), last seen at an alert level")
    payload = Dict("text" => msg, "level" => cur_level, "reasons" => reasons,
                   "stale" => cur_stale, "kind" => string(kind),
                   "previous_level" => prev_level, "time_utc" => now_utc)
    try
        post_fn(url, ["Content-Type" => "application/json"], JSON.json(payload))
        commit!(cur_level, cur_stale)     # commit only on successful delivery
        return (fired = true, level = cur_level, stale = cur_stale, kind = string(kind),
                previous_level = prev_level, message = msg)
    catch e
        e isa InterruptException && rethrow()
        # Leave the delivered-state at its previous value so the next poll re-attempts this
        # transition rather than swallowing it.
        @warn "alert webhook POST failed" error_type=string(nameof(typeof(e))) webhook_host=_webhook_host(url)
        return (fired = false, changed = true, level = cur_level, stale = cur_stale,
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
                       dbdt_fn = () -> dashboard_dbdt_nowcast(; wait_timeout = USGS_REFRESH_WAIT_S))
    # Record the poll order before either feed can yield. Fetches need no
    # writer lock. The winning poll sees the latest log and restored marker
    # when it composes the state that will drive the transition.
    poll = _alert_poll()
    snapshot = snapshot_fn()
    ground = dbdt_fn()
    return _notify_with_history!(url, now_utc, state_path, poll, post_fn) do ctx
        status = _alert_status(_alert_log(log_path))
        _live_alert_state(status, upstream_assessment(snapshot), ground, outage_state(log_path), ctx)
    end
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
