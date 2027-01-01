# The controller learns exclusively from issued, full-hour forecasts.
# Each bit represents one target hour. Keep only the first mature value
# seen for each hour, including when the minimum must wait for a late page.
const RangeValues = NTuple{S.TARGET_COUNT,Float64}
const RangeCounts = NTuple{S.TARGET_COUNT,Int}
const ALL_HOURS = UInt8((1 << S.FORECAST_HOURS) - 1)

struct PendingRange
    issue::DateTime
    low::RangeValues
    high::RangeValues
    learned::UInt8
    expired::UInt8
    lowest::Float64
    raw::Union{Nothing,S.HourlyResiduals}
end

"""
    RangeReplay(config::SnapshotModel; quiet_bias=false)

Start an independent, chronological replay of interval updates. Pass the
state to [`forecast_receipts`](@ref) and keep the returned `replay` for
the next issue. Treat the state, model, and receipt cache as read-only.
Starting a new replay resets all eight width factors to one. A restart
can recover them by replaying the issue times and receipt hashes in order.

The optional `quiet_bias=true` uses a fitted model's mature hourly
errors to correct quiet-period means. It leaves the intervals, probabilities
and storm threshold decisions unchanged. This development option uses
only full-hour forecasts that were actually issued in this sequence.
"""
struct RangeReplay
    config::SnapshotModel
    cache::Union{Nothing,ReceiptCache}
    log_width::RangeValues
    learned::RangeCounts
    expired::RangeCounts
    pending::Vector{PendingRange}
    quiet::Union{Nothing,S.QuietHistory}
    previous_sha256::String
    sha256::String
    history_sha256::String

    function RangeReplay(config,cache,log_width,learned,expired,pending,quiet,previous,digest)
        # The public replay hash pins issues and output. Separately check
        # the mutable fields that can change a later update without
        # changing the current forecast.
        history = bytes2hex(sha256(history_bytes(pending,quiet)))
        new(config,cache,log_width,learned,expired,pending,quiet,previous,digest,history)
    end
end

# Use the exact copies checked here. A retry must not share the queue or
# quiet history with the earlier step.
function verified_feedback(replay::RangeReplay)
    length(replay.pending)<=PENDING_LIMIT || checkpoint_error()
    pending = copy(replay.pending)
    quiet = isnothing(replay.quiet) ? nothing : copy(replay.quiet)
    bytes2hex(sha256(history_bytes(pending,quiet)))==replay.history_sha256 ||
        throw(ArgumentError("storm replay history changed after issue"))
    return (;replay.log_width,replay.learned,replay.expired,pending,quiet)
end

function RangeReplay(config::SnapshotModel; quiet_bias::Bool=false)
    verify_model(config)
    if quiet_bias && (isempty(config.model.quantiles) || isempty(config.model.corrections))
        throw(ArgumentError("quiet feedback requires a fitted model"))
    end
    history = quiet_bias ? S.QuietHistory() : nothing
    version = quiet_bias ? "SolarSINDy.range-replay.quiet.v1" : "SolarSINDy.range-replay.v1"
    # Pin the output mode even when the first forecast is withheld.
    # Preserve the seed of existing replays when the option is off.
    config.report_driving && (version *= "+driving")
    identity = (version,config.model.identity,
                config.model_sha256,config.parameters_sha256)
    seed = bytes2hex(sha256(JSON.json(identity)))
    zero_count = ntuple(_->0,S.TARGET_COUNT)
    return RangeReplay(config,nothing,ntuple(_->0.,S.TARGET_COUNT),
                       zero_count,zero_count,PendingRange[],history,seed,seed)
end

function issued_range(issued, forecast, raw)
    at(j) = j==S.TARGET_COUNT ? forecast.lowest : forecast.hourly[j]
    low = ntuple(j->at(j).q05_nt,S.TARGET_COUNT)
    high = ntuple(j->at(j).q95_nt,S.TARGET_COUNT)
    return PendingRange(issued,low,high,0x00,0x00,Inf,raw)
end

function learn_ranges(replay, history, issue)
    control = S.RangeControl(collect(replay.log_width))
    learned = collect(replay.learned)
    expired = collect(replay.expired)
    pending = PendingRange[]
    quiet = replay.quiet  # private copy from verified_feedback
    # Receipt snapshots contain only screened, mature Dst here. A first
    # publication cannot mature by waiting in memory. A later response
    # must supply that hour with enough age on its own page.
    for row in replay.pending
        observed, lost, lowest = row.learned, row.expired, row.lowest
        for h in 1:S.FORECAST_HOURS
            bit = UInt8(1) << (h-1)
            iszero((observed | lost) & bit) || continue
            hour = row.issue + Hour(h-1)
            j = div(minutes(hour,history.origin),60) - history.first_hour + 1
            if j<1
                # The corresponding UTC hour has left the history.
                lost |= bit
                expired[h] += 1
            elseif j<=length(history.dst) && minutes(issue,hour)>=D.MATURE_MIN
                y = history.dst[j]
                isfinite(y) || continue
                S.learn!(control,h,row.low[h],row.high[h],y)
                if !isnothing(quiet)
                    S.record_quiet!(quiet,row.issue,h,row.raw[h],y,issue)
                end
                observed |= bit
                learned[h] += 1
                lowest = min(lowest,y)
            end
        end
        if (observed | lost) != ALL_HOURS
            push!(pending,PendingRange(row.issue,row.low,row.high,observed,lost,lowest,row.raw))
        elseif iszero(lost)
            S.learn!(control,S.TARGET_COUNT,row.low[end],row.high[end],lowest)
            learned[end] += 1
        else
            # A partial minimum would bias the score toward quiet hours.
            expired[end] += 1
        end
    end
    return (;log_width=Tuple(control.log_width), learned=Tuple(learned),
            expired=Tuple(expired), pending, quiet)
end

"""
    forecast_receipts(replay::RangeReplay, dir, issued;
                      expected_sha256=nothing, expected_replay_sha256=nothing)

Issue a forecast with delayed range feedback. Return `result`, `cache`
and the next `replay`. A full-hour forecast enters the queue only if
issued. Later issues use the first mature quick-look Dst seen for each
hour. The minimum updates only after all seven values arrive. Missing
values expire when their UTC hour leaves the retained history.

Identical repeats do not update the state. A backward issue or a change
in the overlapping receipt history raises an error. To reproduce a run,
use the same model, append-only archive and sequence of issues. The
receipt hash pins one inventory. The replay hash also checks the
sequence, model, output and accumulated updates. A failed call leaves `replay`
usable for a retry. Altering a pending forecast or quiet history in memory
invalidates that replay. No files are written.
"""
function forecast_receipts(replay::RangeReplay,dir,issued;
                           expected_sha256=nothing,expected_replay_sha256=nothing)
    config = replay.config
    feedback_state = verified_feedback(replay)
    step = receipt_snapshot(config,dir,issued,replay.cache,expected_sha256;adaptive=true)
    cache = step.cache
    issue = cache.issued
    repeat_issue = !isnothing(replay.cache) && issue==replay.cache.issued
    # The receipt API has no station estimates. Never learn from one if
    # an additional source is introduced in the future.
    s = step.snapshot
    isnothing(s.station) && isnothing(s.level_station) && isnothing(s.index_station) ||
        throw(ArgumentError("range updates require observed Dst"))
    state = repeat_issue ? feedback_state : learn_ranges(feedback_state,s.history,issue)
    widths = exp.(state.log_width)
    request = isnothing(state.quiet) ? nothing : S.QuietRequest(state.quiet)
    packet = predict_snapshot(config,s,collect(widths),request)
    if !repeat_issue && floor(issue,Hour)==issue && !isnothing(packet.forecast)
        raw = isnothing(request) ? nothing : something(request.raw)
        push!(state.pending,issued_range(issue,packet.forecast,raw))
    end
    # Include the actual point, ranges and probabilities. A model identity
    # can stay fixed when the forecast code or arithmetic changes. A retry
    # must still reproduce the original packet and must not extend the chain.
    previous = repeat_issue ? replay.previous_sha256 : replay.sha256
    fields = (previous,step.receipts.sha256,packet,widths,state.learned,
              state.expired,length(state.pending))
    if !isnothing(request)
        # Bind the fit before any correction, including on a retry.
        # The bins also cover observations too late to affect this issue.
        q = request.history
        fields = (fields,request.raw,request.shifts,Dates.value(q.through),
                  Dates.value(q.latest_late),q.days,q.totals,q.hours)
    end
    digest = bytes2hex(sha256(JSON.json(fields)))
    repeat_issue && digest!=replay.sha256 &&
        throw(ArgumentError("repeated forecast differs from the saved issue"))
    isnothing(expected_replay_sha256) || expected_replay_sha256==digest ||
        throw(ArgumentError("range replay differs from the expected sequence"))
    next = RangeReplay(config,cache,state.log_width,state.learned,state.expired,state.pending,state.quiet,previous,digest)
    feedback = (;widths, learned=state.learned, expired=state.expired,
                pending=length(state.pending), sha256=digest)
    if !isnothing(request)
        feedback = merge(feedback,(quiet_shifts_nt=request.shifts,))
    end
    result = merge(packet,(;receipts=step.receipts, feedback))
    return (;result,cache,replay=next)
end
