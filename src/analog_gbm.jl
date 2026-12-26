# Inputs and targets of the boosted models in the Operational analog ensemble driver-continuation study.
# `boosted_trees.jl` fits and evaluates the trees.
#
# Two parts, both subject to the caller's explicit availability contract:
#   * the direct-GBM feature block, which extends the 18 ADC features with the
#     Dst and VBs lag ladder required by plan section 5;
#   * the GDC regression targets: driver variables at record t+k-1 expressed as
#     increments relative to record t-1.
#
# Hourly-record conventions (OMNI record tagged tau covers [tau, tau+1)):
#   * API state/origin label t: Dst is read at t and drivers end at t-1;
#     actual-issue use requires an available Dst state. For unchanged raw OMNI
#     means the conditional earliest issue is t+1, with the old wind stale;
#   * ADC feature lag j (j = 0..6) is driver record t-1-j, so VBs lag L is
#     record t-1-L;
#   * Dst lag j is the record tagged t-j;
#   * future(k) is record t+k-1, which is what the GDC models regress on.
# Raw target tags, completed target hours and actual issuance leads are distinct;
# use `archive_dst_provenance` for an explicitly declared legacy archive export.

"Dst lag hours appended to the ADC block for the direct-GBM comparator."
const DIRECT_GBM_DST_LAG_HOURS = (1, 2, 3, 4, 5, 6, 12, 24)

"VBs lag steps appended to the ADC block; lag L is driver record t-1-L."
const DIRECT_GBM_VBS_LAG_STEPS = (1, 2, 3)

"Column names of the direct-GBM extra block, in matrix order."
const DIRECT_GBM_EXTRA_FEATURE_NAMES = (
    "dst_lag1", "dst_lag2", "dst_lag3", "dst_lag4", "dst_lag5", "dst_lag6",
    "dst_lag12", "dst_lag24", "vbs_lag1", "vbs_lag2", "vbs_lag3",
)

"Total direct-GBM feature count: 18 ADC features plus the 11 extra lags."
const DIRECT_GBM_FEATURE_COUNT = 29

const _ANALOG_FRAME_COLUMNS = (:time_utc, :V, :Bz, :By, :n, :Pdyn, :Dst)

"""
    _analog_frame_index(frame) -> Dict{DateTime,Int}

Map each hourly record tag to its row. Duplicate tags are rejected because a
duplicate would make the lag lookup order-dependent and therefore
non-reproducible.
"""
function _analog_frame_index(frame)
    for column in _ANALOG_FRAME_COLUMNS
        hasproperty(frame, column) || throw(ArgumentError(
            "hourly frame is missing column :$column",
        ))
    end
    times = getproperty(frame, :time_utc)
    index = Dict{DateTime,Int}()
    sizehint!(index, length(times))
    for i in eachindex(times)
        tag = times[i]
        tag isa DateTime || throw(ArgumentError(
            "hourly frame time_utc must hold DateTime values",
        ))
        haskey(index, tag) && throw(ArgumentError(
            "hourly frame has a duplicate time_utc entry at $tag",
        ))
        index[tag] = i
    end
    return index
end

"Finite value of `column` at record tag `tag`, or NaN when absent/missing/non-finite."
@inline function _analog_record_value(column, index::Dict{DateTime,Int}, tag::DateTime)
    row = get(index, tag, 0)
    row == 0 && return NaN
    value = column[row]
    (value isa Real && !(value isa Bool)) || return NaN
    numeric = Float64(value)
    return isfinite(numeric) ? numeric : NaN
end

"Southward coupling proxy VBs = V * max(0, -Bz) / 1000 in mV/m."
@inline function _analog_vbs(speed::Float64, bz::Float64)
    (isnan(speed) || isnan(bz)) && return NaN
    return speed * max(0.0, -bz) / 1000.0
end

"""
    direct_gbm_extra_features(frame, issue_times) -> (Xextra, ok)

Build the direct-GBM extra block: Dst at records t-1..t-6, t-12, t-24 followed
by VBs at driver records t-2, t-3, t-4 (VBs lags 1..3). `frame` is the hourly
driver/Dst frame (`time_utc`, `V`, `Bz`, `By`, `n`, `Pdyn`, `Dst`; NaN marks a
missing value).

Every column uses records strictly earlier than the issue hour, so the block is
invariant to any frame value at or after the issue time. Rows whose required
records are absent or non-finite are returned as all-NaN with `ok = false`.
"""
function direct_gbm_extra_features(frame, issue_times::AbstractVector{DateTime})
    index = _analog_frame_index(frame)
    dst_column = getproperty(frame, :Dst)
    speed_column = getproperty(frame, :V)
    bz_column = getproperty(frame, :Bz)
    rows = length(issue_times)
    cols = length(DIRECT_GBM_EXTRA_FEATURE_NAMES)
    X = fill(NaN, rows, cols)
    ok = falses(rows)
    buffer = Vector{Float64}(undef, cols)
    for i in 1:rows
        issue = issue_times[i]
        complete = true
        slot = 0
        for lag in DIRECT_GBM_DST_LAG_HOURS
            slot += 1
            value = _analog_record_value(dst_column, index, issue - Hour(lag))
            buffer[slot] = value
            complete &= !isnan(value)
        end
        for lag in DIRECT_GBM_VBS_LAG_STEPS
            slot += 1
            record = issue - Hour(1 + lag)
            value = _analog_vbs(
                _analog_record_value(speed_column, index, record),
                _analog_record_value(bz_column, index, record),
            )
            buffer[slot] = value
            complete &= !isnan(value)
        end
        complete || continue
        ok[i] = true
        for j in 1:cols
            X[i, j] = buffer[j]
        end
    end
    return X, ok
end

"""
    direct_gbm_feature_names() -> Vector

Ordered names of the 29 direct-GBM columns: the ADC schema `ANALOG_FEATURE_NAMES`
followed by `DIRECT_GBM_EXTRA_FEATURE_NAMES`, converted to the element type used
by the ADC schema.
"""
function direct_gbm_feature_names()
    isdefined(@__MODULE__, :ANALOG_FEATURE_NAMES) || throw(ArgumentError(
        "direct_gbm_feature_names requires ANALOG_FEATURE_NAMES from analog_features.jl",
    ))
    base = collect(ANALOG_FEATURE_NAMES)
    names = eltype(base) <: Symbol ?
        vcat(base, Symbol.(collect(DIRECT_GBM_EXTRA_FEATURE_NAMES))) :
        vcat(String.(base), String.(collect(DIRECT_GBM_EXTRA_FEATURE_NAMES)))
    return names
end

"""
    direct_gbm_features(frame, issue_times) -> (X, ok)

Direct-GBM design matrix: the 18 ADC features of `analog_feature_matrix` followed by
the 11 columns of `direct_gbm_extra_features`, 29 columns in total. A row is
usable only when both blocks are complete; unusable rows are all-NaN.
"""
function direct_gbm_features(frame, issue_times::AbstractVector{DateTime})
    isdefined(@__MODULE__, :analog_feature_matrix) || throw(ArgumentError(
        "direct_gbm_features requires analog_feature_matrix from analog_features.jl",
    ))
    adc, adc_ok = analog_feature_matrix(frame, issue_times)
    extra, extra_ok = direct_gbm_extra_features(frame, issue_times)
    size(adc, 1) == size(extra, 1) || throw(DimensionMismatch(
        "ADC and extra feature blocks disagree on row count",
    ))
    X = hcat(Matrix{Float64}(adc), extra)
    size(X, 2) == DIRECT_GBM_FEATURE_COUNT || throw(ArgumentError(
        "direct-GBM design matrix must have $DIRECT_GBM_FEATURE_COUNT columns, " *
        "found $(size(X, 2))",
    ))
    ok = BitVector(undef, length(adc_ok))
    for i in eachindex(ok)
        ok[i] = adc_ok[i] & extra_ok[i]
        ok[i] && continue
        for j in axes(X, 2)
            X[i, j] = NaN
        end
    end
    return X, ok
end

"""
    gbm_driver_targets(frame, issue_times, k) -> (bz, by, dlogv, dlogn)

Boosted driver-continuation targets for model step `k`: `Bz` and `By` at record
t+k-1, and the log increments of `V` and `n` from record t-1 to record t+k-1.
Entries whose records are absent, non-finite, or non-positive where a logarithm
is required are returned as NaN; finiteness is the row-usability flag.
"""
function gbm_driver_targets(frame, issue_times::AbstractVector{DateTime}, k::Integer)
    Int(k) >= 1 || throw(ArgumentError("GDC target step k must be at least 1"))
    index = _analog_frame_index(frame)
    speed_column = getproperty(frame, :V)
    bz_column = getproperty(frame, :Bz)
    by_column = getproperty(frame, :By)
    density_column = getproperty(frame, :n)
    rows = length(issue_times)
    bz = fill(NaN, rows)
    by = fill(NaN, rows)
    dlogv = fill(NaN, rows)
    dlogn = fill(NaN, rows)
    offset = Hour(Int(k) - 1)
    for i in 1:rows
        issue = issue_times[i]
        base = issue - Hour(1)
        target = issue + offset
        bz[i] = _analog_record_value(bz_column, index, target)
        by[i] = _analog_record_value(by_column, index, target)
        speed_base = _analog_record_value(speed_column, index, base)
        speed_target = _analog_record_value(speed_column, index, target)
        density_base = _analog_record_value(density_column, index, base)
        density_target = _analog_record_value(density_column, index, target)
        if speed_base > 0 && speed_target > 0
            dlogv[i] = log(speed_target) - log(speed_base)
        end
        if density_base > 0 && density_target > 0
            dlogn[i] = log(density_target) - log(density_base)
        end
    end
    return (bz, by, dlogv, dlogn)
end
