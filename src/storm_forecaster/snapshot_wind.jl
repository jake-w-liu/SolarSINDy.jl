# Use the same UTC-day boundaries, calibration and causal merge as
# research/storm_forecaster/realtime.jl.
const SNAPSHOT_WINDOW_DAYS = 27
const SNAPSHOT_BINS_PER_DAY = 1440 ÷ STEP_MINUTES
const SNAPSHOT_WIND_COLUMNS = (:bx,:by,:bz,:b,:v,:n,:t)
const SNAPSHOT_WIND_SOURCES = (:field_from,:plasma_from,:density_from)

snapshot_minutes(origin, issue) = fld(Int128(Dates.value(issue)) - Dates.value(origin), 60_000)

# Keep whole bins covering the last 59 minutes and the 14 minutes
# preceding the earliest check for a stuck feed. This also covers
# the eight preceding bins of field strength needed to test shocks.
const SNAPSHOT_TAIL = STEP_MINUTES * cld(FLAG_WINDOW_MIN + REPEATED_VALUES - 2, STEP_MINUTES)
const SNAPSHOT_MEMORY = (SNAPSHOT_WINDOW_DAYS - 1 + FLUX_MEMORY_DAYS) * SNAPSHOT_BINS_PER_DAY
const SnapshotColumns = NamedTuple{SNAPSHOT_WIND_COLUMNS, NTuple{7,Vector{Float64}}}
struct SnapshotSensor
    tail::SensorRecords
    checks::SensorChecks
    measured::SnapshotColumns
end
struct SnapshotState
    origin::DateTime
    bins::Int
    sensors::Dict{String,SnapshotSensor}
end

# Bound padding from untrusted dates even when no records arrive.
# The pairwise turn checks use O(spacecraft^2) storage and work.
const SNAPSHOT_MAX_DAYS = 366
const SNAPSHOT_MAX_CRAFT = 16
const SNAPSHOT_MAX_SENSOR_DAYS = 4 * SNAPSHOT_MAX_DAYS

function snapshot_bins(minutes)
    0 <= minutes <= 1440 * SNAPSHOT_MAX_DAYS ||
        throw(ArgumentError("wind interval must span zero through 366 days"))
    return Int(minutes ÷ STEP_MINUTES)
end

function check_snapshot_state(state)
    state.bins in SNAPSHOT_BINS_PER_DAY:SNAPSHOT_BINS_PER_DAY:SNAPSHOT_MEMORY ||
        throw(ArgumentError("invalid number of retained wind bins"))
    length(state.sensors) <= SNAPSHOT_MAX_CRAFT || throw(ArgumentError("too many retained spacecraft"))
    for (name,prior) in state.sensors
        name == spacecraft_name(name) || throw(ArgumentError("invalid retained spacecraft name"))
        check_sensor_shape(prior.tail,SNAPSHOT_TAIL)
        all(x->length(x)==state.bins,prior.measured) ||
            throw(DimensionMismatch("retained wind columns differ in length"))
        c = prior.checks
        0 <= c.age <= SPEED_LEVEL_MEMORY_BINS+1 &&
            length(c.speeds) < max(FALL_CONFIRMATIONS,RISE_CONFIRMATIONS) &&
            length(c.densities) < RISE_CONFIRMATIONS && length(c.recent) <= FLUX_LEVEL_VALUES ||
            throw(ArgumentError("invalid retained sensor checks"))
    end
end

function snapshot_inputs(records, origin, state, bins)
    length(records) <= SNAPSHOT_MAX_CRAFT || throw(ArgumentError("too many spacecraft"))
    sources = Dict{String,SensorRecords}()
    for (key,r) in records
        check_sensor_shape(r)
        name = spacecraft_name(key)
        haskey(sources,name) && throw(ArgumentError("each spacecraft must appear only once"))
        sources[name] = r
    end
    if !isnothing(state)
        origin == state.origin || throw(ArgumentError("wind state must end at the supplied origin"))
        check_snapshot_state(state)
        for name in keys(state.sensors)
            haskey(sources,name) || (sources[name] = SensorRecords(0))
        end
    end
    length(sources) <= SNAPSHOT_MAX_CRAFT || throw(ArgumentError("too many spacecraft"))
    length(sources)*cld(bins,SNAPSHOT_BINS_PER_DAY) <= SNAPSHOT_MAX_SENSOR_DAYS ||
        throw(ArgumentError("too many spacecraft-days in one wind interval"))
    return sources
end

# A separate destination also keeps the caller's records unchanged.
function snapshot_measurements(source::SensorRecords, name::String, origin, bins, field, plasma, latitude, state)
    check_sensor_shape(source)
    prior = isnothing(state) ? nothing : get(state.sensors,name,nothing)
    offset = isnothing(prior) ? 0 : SNAPSHOT_TAIL
    r = SensorRecords(offset + STEP_MINUTES * bins)
    if !isnothing(prior)
        for key in fieldnames(SensorRecords)
            copyto!(getfield(r,key), 1, getfield(prior.tail,key), 1, offset)
        end
    end
    checks = isnothing(prior) ? SensorChecks() : copy(prior.checks)

    nfield = min(length(source.bx), STEP_MINUTES * field)
    nplasma = min(length(source.bx), STEP_MINUTES * plasma)
    for key in (:bx,:by,:bz,:b,:field_good)
        copyto!(getfield(r,key), offset+1, getfield(source,key), 1, nfield)
    end
    for key in (:v,:n,:t,:plasma_good,:plasma_sent)
        copyto!(getfield(r,key), offset+1, getfield(source,key), 1, nplasma)
    end
    name == "ACE" && omit_early_ace!(r,origin,offset)
    s = check_sensor_chunk(r,offset÷STEP_MINUTES+1,checks,false,
                           get(TEMPERATURE_SCALE,name,1.),get(SPEED_SCALE,name,1.))
    if name == "ACE" && field > 0
        # The earlier daily product had an additional spin-phase error.
        last = fld(snapshot_minutes(origin,DateTime(2004,8,24)), STEP_MINUTES)
        angles = Vector{Float64}(undef,field)
        for j in eachindex(angles)
            hour = (j-1) ÷ STEPS_PER_HOUR + 1
            lat = isnothing(latitude) ? NaN : get(latitude,hour,NaN)
            angles[j] = ace_turn(abs(lat)<=90 ? lat : NaN) + (j<=last ? 32.4 : 0.)
        end
        turn_back!(view(s.by,1:field), view(s.bz,1:field), angles)
    end
    if !isnothing(state)
        # History is checked but not density-calibrated. Reconstruct the
        # ten-day medians on precisely the same UTC boundaries.
        s = isnothing(prior) ? map(x->vcat(fill(NaN,state.bins),x),s) : map(vcat,prior.measured,s)
    end
    return s, checks, r
end

"""
    snapshot_state(records, origin::DateTime, until::DateTime; state=nothing, ace_latitude=nothing)

Retain wind checks from complete UTC days in `[origin,until)`. The
returned state can seed `snapshot_wind` or `snapshot_state` starting at
`until`. Supply records as in `snapshot_wind`, including only readings
and positions received by the time of use. Wait until both cutoffs
have reached `until`. Absent minutes remain missing. If the reported
history is later revised, restart from before that revision.

The state retains each sensor's exact speed level, unfinished checks,
last twelve accepted fluxes, recent raw context and up to 36 days of
five-minute means for calibration and merging. A later call leaves
the state unchanged. Treat the state's contents as read-only.
The same interval and spacecraft limits apply as in `snapshot_wind`.
Use successive calls for longer histories.
"""
function snapshot_state(records::AbstractDict{K,SensorRecords}, origin::DateTime, until::DateTime;
                        state::Union{Nothing,SnapshotState}=nothing,
                        ace_latitude::Union{Nothing,AbstractVector{<:Real}}=nothing) where {K<:Union{Symbol,AbstractString}}
    origin == DateTime(Date(origin)) && until == DateTime(Date(until)) && origin < until ||
        throw(ArgumentError("wind state requires one or more whole UTC days"))
    isnothing(ace_latitude) || Base.require_one_based_indexing(ace_latitude)
    bins = snapshot_bins(snapshot_minutes(origin,until))
    sources = snapshot_inputs(records,origin,state,bins)
    retained = min(SNAPSHOT_MEMORY,bins + (isnothing(state) ? 0 : state.bins))
    sensors = Dict{String,SnapshotSensor}()
    for (name,source) in sources
        s,checks,r = snapshot_measurements(source,name,origin,bins,bins,bins,ace_latitude,state)
        sensors[name] = retained_sensor(r,checks,s,retained)
    end
    return SnapshotState(until,retained,sensors)
end

function retained_sensor(r,checks,s,retained)
    tail = SensorRecords((getfield(r,k)[end-SNAPSHOT_TAIL+1:end] for k in fieldnames(SensorRecords))...)
    return SnapshotSensor(tail,checks,map(x->x[end-retained+1:end],s))
end

function snapshot_sensor(source, name, origin, bins, field, plasma, latitude, state, sensors)
    s,checks,r = snapshot_measurements(source,name,origin,bins,field,plasma,latitude,state)
    if !isnothing(sensors)
        sensors[name] = retained_sensor(r,checks,s,min(SNAPSHOT_MEMORY,length(s.v)))
    end
    medians = flux_medians(s.v,s.n; usual=get(USUAL_MEDIAN_FLUX,name,NaN))
    corrected = calibrated_density.(s.v,s.n,medians)
    return merge(s,(n=corrected,)), medians
end

"""
    snapshot_wind(records, origin::DateTime, issue::DateTime; known, ace_latitude=nothing, state=nothing)

Five-minute solar wind through the last complete bin at `issue`.
Each key names a spacecraft. Each value is a `SensorRecords` beginning
at UTC midnight `origin`. Supply only data that had arrived by issue.
The field and plasma limits in `known` default to `known_at` with five
minutes of delay. Short records are padded as missing. The result
contains `bx, by, bz, b, v, n, t, p` for `StormHistory` and three source
vectors `field_from, plasma_from, density_from`. A source is zero when
missing, 255 for a mean, or a one-based index in sorted `names`.

Only past measurements enter each bin. Disputed speeds and densities
are withheld without retrospective restoration. The density calibration
uses the preceding ten UTC days, and the spacecraft selection uses the
preceding twenty. The merge uses up to twenty-six days before each UTC
day. Shorter histories can give different results. To resume earlier
checks, supply a `snapshot_state` ending at `origin`. The returned
bins and `known` limits still start at `origin`. Names include earlier
sensors even when they have stopped reporting.

To limit memory, a call spans at most 366 days and admits up to 16
spacecraft, including retained sensors. The number of spacecraft times
the days of input, counting any partial day, must not exceed 1,464.

For ACE, `ace_latitude` is an optional vector of orbital latitude in
degrees at the start of each UTC hour, starting at `origin`. Supply
only positions known at the time. Missing positions use the mean turn.
"""
function snapshot_wind(records::AbstractDict{K,SensorRecords}, origin::DateTime, issue::DateTime;
                       known::KnownUntil=known_at(snapshot_minutes(origin,issue)),
                       state::Union{Nothing,SnapshotState}=nothing,
                       ace_latitude::Union{Nothing,AbstractVector{<:Real}}=nothing) where {K<:Union{Symbol,AbstractString}}
    return build_snapshot_wind(records,origin,issue,known,state,ace_latitude,nothing)
end

# When a replay seals whole days, the sensor checks for the wind and
# for the state have identical inputs and cutoffs. Retain their values
# before density calibration so each sensor needs only one pass.
function completed_wind(records, origin::DateTime, until::DateTime; state=nothing, ace_latitude=nothing)
    until==DateTime(Date(until)) && until>origin ||
        throw(ArgumentError("wind state requires one or more whole UTC days"))
    n = snapshot_minutes(origin,until)
    known = known_at(n;wind_delay=0)
    sensors = Dict{String,SnapshotSensor}()
    wind = build_snapshot_wind(records,origin,until,known,state,ace_latitude,sensors)
    retained = min(SNAPSHOT_MEMORY,length(wind.v) + (isnothing(state) ? 0 : state.bins))
    return wind, SnapshotState(until,retained,sensors)
end

function build_snapshot_wind(records,origin,issue,known,state,ace_latitude,sensors)
    origin == DateTime(Date(origin)) || throw(ArgumentError("wind origin must be UTC midnight"))
    elapsed = snapshot_minutes(origin,issue)
    bins = snapshot_bins(elapsed)
    field, plasma = clamp(known.field,0,bins), clamp(known.plasma,0,bins)
    isnothing(ace_latitude) || Base.require_one_based_indexing(ace_latitude)
    sources = snapshot_inputs(records,origin,state,bins)
    names = sort!(collect(keys(sources)))
    history = isnothing(state) ? 0 : state.bins
    history > 0 && max(field,plasma) > 0 && min(known.field,known.plasma) < 0 &&
        throw(ArgumentError("wind state extends beyond a measurement cutoff"))
    wind = NamedTuple{SNAPSHOT_WIND_COLUMNS}(ntuple(_->fill(NaN,bins),7))
    source = NamedTuple{SNAPSHOT_WIND_SOURCES}(ntuple(_->zeros(Int,bins),3))
    out = merge(wind,source)
    if !isempty(names) && bins > 0
        day = SNAPSHOT_BINS_PER_DAY
        # Padding fixes the end of the settlement window at the preceding
        # UTC midnight, even for an issue partway through today.
        padded = cld(bins,day) * day
        products = [snapshot_sensor(sources[name], name, origin, padded, field, plasma, ace_latitude, state, sensors)
                    for name in names]
        for stop in history+day:day:history+padded
            first = stop-history-day+1
            # The merge for a UTC day only returns observations from that
            # day. Sensor checks and calibration have already run on the
            # full history. An empty day cannot supply a value or a source.
            today = stop-day+1:stop
            any(p -> any(x -> any(isfinite,view(x,today)), p[1]), products) || continue
            window = max(1,stop-day*SNAPSHOT_WINDOW_DAYS+1):stop
            part = [map(x->view(x,window), p[1]) for p in products]
            misfits = [density_misfit(p[2][stop]) for p in products]
            merged = merge_spacecraft_since(names,part,length(window)-day+1; density_misfits=misfits,look_ahead=false)
            for key in keys(out)
                copyto!(out[key],first,merged[key],length(window)-day+1,min(day,bins-first+1))
            end
        end
    end
    return merge(out,(p=dynamic_pressure.(out.n,out.v),names=names))
end
