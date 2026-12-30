# superlearner_serving.jl — Operational super-learner served forecast: the deployable artifact bundle and
# the pure center-forming functions the live engine and the offline identity oracle share.
#
# What super-learner is (rolling-origin study `superlearner_decision.csv`, research plan Amendment A3): a non-negative
# least-squares super-learner over ten causal experts, fitted per (model step, issue-time regime,
# ring-current depth bin) with a 0.60 mass floor on the SINDy family, where the family now counts the
# fixed static stack because that product is itself a composition of the deployed SINDy
# operators. There is no boosted residual layer, no innovation chain and no point-forecast guard: the
# static stack entered the stack as an expert, so the optimiser recovers the physics composition in
# the deep cells where it is best instead of a hard minimum imposing it. Intervals are split-conformal
# half-widths stratified by (step, depth bin).
#
# The guard machinery is retained and is driven by the bundle's own `guard.json`, so a later bundle
# whose selection rule returns a guarded variant can be served by this same code path without a source
# change; the currently deployed bundle records `guard_applied = false` and the loader refuses any
# bundle whose guard record and guard reference disagree.
#
# Point forecast versus alerting. Depth safety did not leave the product with the guard: the published
# severity and watch state are taken through `superlearner_serving_depth_safe_center`, the deepest of the super-learner
# center, the static stack center and the inertial-SINDy served center. The stack may blend toward a
# shallower state, and that must never lower a warning either predecessor would have raised.
#
# Why the center lives here rather than in the engine. The rolling-origin study scored super-learner on an
# hourly OMNI archive; the live engine forms it from a minute-cadence L1 feed mapped to Earth-arrival
# hours. Those two environments genuinely disagree about how an hour of solar wind is measured and
# about nothing else, so every stage downstream of that disagreement is written once, here, and driven
# by both. `validation/operational/superlearner_serving_identity.jl` drives these functions with archive
# inputs and requires the scored fold table to be reproduced to 1e-9 nT.
#
# Expert order (fixed; the stack weight columns are read in this order):
#   1 served_inertial_sindy   2 frozen_inertial_sindy   3 t1r_analog        <- SINDy family, with expert 10, carrying 0.60
#   4 persistence   5 burton        6 burton_full
#   7 obrien        8 direct_gbm    9 climatology
#  10 static_stack                                       <- the fixed 2010-2017 regime stack
#
# Time convention (unchanged from `analog_features.jl`): the anchor is the newest observed
# Dst hour `t`, the freshest driver record is the one tagged `t-1` covering `[t-1, t)`, and rollout
# step `k` targets `t+k`.

import SHA
import JSON

"Model steps the super-learner product supports, in artifact column order."
const SUPERLEARNER_SERVING_MODEL_STEPS = (1, 2, 3, 4, 6, 7)

"Slot of a model step in the super-learner per-step artifact vectors; 0 marks an unsupported step."
const SUPERLEARNER_SERVING_STEP_SLOT = let slots = zeros(Int, maximum(SUPERLEARNER_SERVING_MODEL_STEPS))
    for (slot, step) in enumerate(SUPERLEARNER_SERVING_MODEL_STEPS)
        slots[step] = slot
    end
    Tuple(slots)
end

"""
    SUPERLEARNER_SERVED_IDENTITY

Served-pipeline identity of the super-learner product. It names every stage that can move the published
center: the frozen 20-candidate/11-active SINDy core, the ten-expert super-learner with the
SINDy-family mass floor, and the conformal interval. There is no guard stage in this identity because
the deployed bundle serves the stack center unmodified; a bundle that loads under a different identity
is a different model and is refused.
"""
const SUPERLEARNER_SERVED_IDENTITY = "dst-superlearner+sindyfloor+conformal"

"""
    SUPERLEARNER_SERVED_GUARD_IDENTITY_TOKEN
    SUPERLEARNER_SERVED_GUARDED_IDENTITY

Identity suffix a bundle must carry when its own `guard.json` enables the point-forecast guard. The
guard is a stage that moves the published center, so by the identity's own contract it has to be
named; without this token a guard-on bundle would go out under the unguarded identity, and every
consumer that pins that string — the readiness audit's `EXPECTED_SUBHOURLY`, the live engine's served
label, the deployed manifest — would report a model that is not the one being served. The currently
deployed bundle records `guard_applied = false` and therefore keeps [`SUPERLEARNER_SERVED_IDENTITY`](@ref)
unchanged.
"""
const SUPERLEARNER_SERVED_GUARD_IDENTITY_TOKEN = "+depthguard(static_stack)"
"Full model identity for a super-learner bundle with its point-forecast depth guard enabled."
const SUPERLEARNER_SERVED_GUARDED_IDENTITY = SUPERLEARNER_SERVED_IDENTITY * SUPERLEARNER_SERVED_GUARD_IDENTITY_TOKEN

"""
    superlearner_served_identity(guard_applied) -> String

Identity a bundle must record for the guard state it declares.
"""
superlearner_served_identity(guard_applied::Bool) =
    guard_applied ? SUPERLEARNER_SERVED_GUARDED_IDENTITY : SUPERLEARNER_SERVED_IDENTITY

"Study variant name of the served center, as the bundle records it and the study scored it."
const SUPERLEARNER_SERVED_VARIANT = "superlearner_e"

"""
    SUPERLEARNER_SERVED_GUARDED_VARIANT

Study variant whose conformal strata band a guarded center. A guard changes the center, so the
half-widths calibrated on the unguarded residuals no longer describe it; a guard-on bundle must ship
the guarded variant's strata and is banded from them.
"""
const SUPERLEARNER_SERVED_GUARDED_VARIANT = "superlearner_f"

"""
    superlearner_served_conformal_variant(guard_applied) -> String

Conformal variant the served interval is read from for the guard state a bundle declares.
"""
superlearner_served_conformal_variant(guard_applied::Bool) =
    guard_applied ? SUPERLEARNER_SERVED_GUARDED_VARIANT : SUPERLEARNER_SERVED_VARIANT

"Driver assumption recorded with a super-learner served row."
const SUPERLEARNER_SERVED_DRIVER_ASSUMPTION =
    "ballistically_propagated_l1_then_ten_expert_nnls_superlearner_with_sindy_family_floor_over_" *
    "served_frozen_analog_and_the_static_regime_stack_then_depth_stratified_conformal_interval"

"""
    SUPERLEARNER_SERVING_EXPERTS

The ten super-learner experts in fixed weight-column order. The first three and the last are the
SINDy family that carries the mass floor: `static_stack` is the fixed 2010–2017 regime stack over the
deployed SINDy operators, so counting it in the family keeps the floor's meaning while letting the
optimiser use that composition where it is strongest.
"""
const SUPERLEARNER_SERVING_EXPERTS = (
    :served_inertial_sindy, :frozen_inertial_sindy, :t1r_analog,
    :persistence, :burton, :burton_full, :obrien, :direct_gbm, :climatology,
    :static_stack,
)
"Number of experts in the ordered super-learner serving ensemble."
const SUPERLEARNER_SERVING_EXPERT_COUNT = length(SUPERLEARNER_SERVING_EXPERTS)

"Expert indices carrying the SINDy-family mass floor (served, frozen, analog, static stack)."
const SUPERLEARNER_SERVING_SINDY_FAMILY = (1, 2, 3, SUPERLEARNER_SERVING_EXPERT_COUNT)

"Expert slot of the static stack; it is also the guard reference when a bundle enables a guard."
const SUPERLEARNER_SERVING_STATIC_EXPERT = SUPERLEARNER_SERVING_EXPERT_COUNT

"SINDy-family mass floor of the served (floor-constrained) stack."
const SUPERLEARNER_SERVING_SINDY_FLOOR = 0.60

"Issue-time regimes of `static_stack_regime`, and the pooled fallback label."
const SUPERLEARNER_SERVING_REGIMES = (:quiet, :active_deepening, :recovery)
"Fallback regime label used when a more specific serving cell is unavailable."
const SUPERLEARNER_SERVING_POOLED = :pooled

"Ring-current depth bins of the stack cells and the conformal strata."
const SUPERLEARNER_SERVING_DEPTH_BINS = (:shallow, :moderate, :deep)

"Upper edge of the moderate depth bin (nT); above it a row is shallow."
const SUPERLEARNER_SERVING_DEPTH_MODERATE_NT = -30.0

"Upper edge of the deep depth bin (nT); at or below it a row is deep."
const SUPERLEARNER_SERVING_DEPTH_DEEP_NT = -70.0

"""
Deepening-cell thresholds. They label the deepening state that is logged with every served row, and
they are the thresholds a bundle's optional point-forecast guard would act in.
"""
const SUPERLEARNER_SERVING_GUARD_RATE_NT_PER_H = -15.0
"Dst threshold in nT for the coupling-driven branch of the deepening classification."
const SUPERLEARNER_SERVING_GUARD_DEPTH_NT = -50.0

"""
Guard reference the served code path accepts when a bundle enables the point-forecast guard, and the
value `guard.json` must record when it does not.
"""
const SUPERLEARNER_SERVING_GUARD_REFERENCE = "static_stack"
"Guard-reference label required when a bundle disables the point-forecast guard."
const SUPERLEARNER_SERVING_GUARD_REFERENCE_NONE = "none"

"Nominal coverage of the served conformal interval."
const SUPERLEARNER_SERVING_COVERAGE = 0.90

"Physical projection applied to every reported super-learner Dst center (nT)."
const SUPERLEARNER_SERVING_DST_FLOOR_NT = -2000.0
"Upper projection bound on the reported super-learner Dst center, in nT."
const SUPERLEARNER_SERVING_DST_CEIL_NT = 50.0

"Tolerance on the shipped stack weights' unit mass."
const SUPERLEARNER_SERVING_WEIGHT_SUM_ATOL = 1e-9

"Tolerance on the shipped-versus-recomputed analog standardisation (feature units)."
const SUPERLEARNER_SERVING_STATS_ATOL = 1e-9

"Deepest Dst lag the direct-GBM design reads, so the live Dst history has to reach back this far."
const SUPERLEARNER_SERVING_DST_LAG_MAX_H = maximum(DIRECT_GBM_DST_LAG_HOURS)

"Driver-history depth the super-learner feature blocks need: the analog run-length window covers the rest."
const SUPERLEARNER_SERVING_DRIVER_LAGS_H = ANALOG_SOUTH_RUN_CAP_H

"Stack-weight variant the served center reads: the ten-expert floor-constrained fit."
const SUPERLEARNER_SERVING_STACK_VARIANT = "L1e"

"Files every super-learner bundle must carry, independent of which steps were fitted."
const SUPERLEARNER_SERVING_REQUIRED_FILES = (
    "stack_weights.csv", "conformal.csv", "climatology_tau.csv", "t1r_calibration.csv",
    "analog_frame.csv", "analog_origins.csv", "analog_feature_stats.csv",
    "guard.json", "selected.json",
)

"Per-step direct-GBM artifact name."
superlearner_serving_direct_file(step::Integer) = "direct_gbm_step$(Int(step)).bson"

"Identity string of the analog sub-artifact, so a analog ensemble deployment can never be mistaken for it."
const SUPERLEARNER_SERVING_ANALOG_IDENTITY = "superlearner-analog+ADC(magnetic,K25)+T1rcal"

"Analog ensemble configuration of expert E3, fixed by the study."
const SUPERLEARNER_SERVING_ANALOG_K = 25
"Feature-weight scheme used by the super-learner analog expert."
const SUPERLEARNER_SERVING_ANALOG_WEIGHT_SET = :magnetic

# ---------------------------------------------------------------------------
# Cell geometry, depth bins and the guard
# ---------------------------------------------------------------------------

"""
    superlearner_serving_depth_bin(latest_dst) -> Symbol

Depth bin of a causal issue-time ring-current value. The edges are closed from below
(`latest <= -30` is at least moderate) so a row sitting exactly on an edge belongs to the deeper
bin, which is the safe direction for a guard and for an interval. A non-finite value is treated as
`:shallow`, which is the neutral cell: it selects the coarsest evidence rather than promoting an
unmeasured state into the deep stratum, and the caller has already refused to serve on a non-finite
anchor Dst.
"""
function superlearner_serving_depth_bin(latest_dst::Real)
    value = Float64(latest_dst)
    isfinite(value) || return :shallow
    value <= SUPERLEARNER_SERVING_DEPTH_DEEP_NT && return :deep
    value <= SUPERLEARNER_SERVING_DEPTH_MODERATE_NT && return :moderate
    return :shallow
end

"""
    superlearner_serving_cell_chain(step, regime, depth) -> Vector{Tuple{Int,Symbol,Symbol}}

Cell keys a row may use, from the most specific to the coarsest: its own `(regime, depth)` cell, the
regime-pooled cell over every depth, then the fully pooled cell. This is the only place the fallback
order is written down, and it restates the study's chain exactly.
"""
superlearner_serving_cell_chain(step::Integer, regime::Symbol, depth::Symbol) =
    Tuple{Int,Symbol,Symbol}[
        (Int(step), regime, depth),
        (Int(step), regime, SUPERLEARNER_SERVING_POOLED),
        (Int(step), SUPERLEARNER_SERVING_POOLED, SUPERLEARNER_SERVING_POOLED),
    ]

"""
    superlearner_serving_cell_grid(step) -> Vector{Tuple{Int,Symbol,Symbol}}

Every cell key the stack may hold at one model step, in the order the weight table writes them, so a
reader does not depend on dictionary order.
"""
function superlearner_serving_cell_grid(step::Integer)
    keys = Tuple{Int,Symbol,Symbol}[(Int(step), SUPERLEARNER_SERVING_POOLED, SUPERLEARNER_SERVING_POOLED)]
    for regime in SUPERLEARNER_SERVING_REGIMES
        push!(keys, (Int(step), regime, SUPERLEARNER_SERVING_POOLED))
        for depth in SUPERLEARNER_SERVING_DEPTH_BINS
            push!(keys, (Int(step), regime, depth))
        end
    end
    return keys
end

"""
    superlearner_serving_deepening(dst_delta_1h_nt, coupling_active_mvm, latest_dst) -> Bool

Deepening cell of the depth-safe guard: a one-hour fall steeper than `-15` nT/h, or active coupling
with the ring current already at or below `-50` nT. A non-finite rate is neutral, matching the gated
coupling convention, so a driver or Dst gap cannot invent a deepening cell.
"""
function superlearner_serving_deepening(dst_delta_1h_nt::Real, coupling_active_mvm::Real,
                               latest_dst::Real)
    rate = Float64(dst_delta_1h_nt)
    coupling = Float64(coupling_active_mvm)
    latest = Float64(latest_dst)
    isfinite(rate) && rate < SUPERLEARNER_SERVING_GUARD_RATE_NT_PER_H && return true
    return isfinite(coupling) && coupling > 0.0 && isfinite(latest) &&
           latest <= SUPERLEARNER_SERVING_GUARD_DEPTH_NT
end

"""
    superlearner_serving_guard(reference, center, dst_delta_1h_nt, coupling_active_mvm, latest_dst)

The guarded center: in a deepening cell the served center is `min(center, reference)`, so the stack
can deepen the published forecast but can never make it shallower than the static stack; elsewhere
it is `center`. This is the arithmetic of the study's guarded variants (`superlearner_d`, `superlearner_f`). The deployed
super-learner bundle records `guard_applied = false` and this function is then never reached from
[`superlearner_serving_center`](@ref); it stays here so a bundle whose selection returns a guarded variant is
servable by the same code path, and so the arithmetic remains under test either way.
"""
superlearner_serving_guard(reference::Real, center::Real, dst_delta_1h_nt::Real,
                  coupling_active_mvm::Real, latest_dst::Real) =
    superlearner_serving_deepening(dst_delta_1h_nt, coupling_active_mvm, latest_dst) ?
        min(Float64(center), Float64(reference)) : Float64(center)

# ---------------------------------------------------------------------------
# Artifact types
# ---------------------------------------------------------------------------

"""
    SuperlearnerServingCell

One fitted super-learner cell: the ten non-negative weights of a `(model step, regime, depth bin)`
population, the row count they were fitted on, and the SINDy-family mass the floor constrains.
"""
struct SuperlearnerServingCell
    model_step_hours::Int
    regime::Symbol
    depth::Symbol
    n_rows::Int
    weights::Vector{Float64}
    sindy_family_mass::Float64
end

"""
    SuperlearnerServingStratum

One conformal stratum: the half-width of a `(model step, depth bin)` population, the residual count
behind it, the guaranteed finite-sample coverage floor, and whether the bin used its own quantile or
the step's pooled fallback.
"""
struct SuperlearnerServingStratum
    model_step_hours::Int
    depth::Symbol
    half_width_nt::Float64
    n::Int
    coverage_floor::Float64
    source::String
end

"""
    SuperlearnerServingArtifacts

Everything the super-learner center needs, loaded once and immutable afterwards: the analog sub-artifact
(archive, standardisation and the refit ridge correction of expert E3), the super-learner cells, the
per-step direct increment-GBM models, the climatology timescale, the conformal strata, the guard and
selection records, and the bundle manifest with its own digest.

`served_variant` is the study variant the bundle publishes and `guard_applied` is that bundle's own
point-forecast guard switch, read from `guard.json` rather than assumed, so the served arithmetic
follows the deployed artifact instead of a source constant.

`analog` is a `AnalogServingArtifacts` built in process from this bundle's own files. Reusing that type
is deliberate: the analog retrieval and the member rollout are the analog ensemble code path, and super-learner changes
only *which* archive and *which* refit calibration they use. Its `lat_weights` and `e_layers` fields
are inert here — super-learner reads the T1r center directly, and the bundle ships neither a blend nor an
error layer — so they are filled with the identity and never consulted.
"""
struct SuperlearnerServingArtifacts
    dir::String
    manifest::DataFrame
    manifest_sha256::String
    selection::Dict{String,Any}
    guard::Dict{String,Any}
    analog::AnalogServingArtifacts
    cells::Dict{Tuple{Int,Symbol,Symbol},SuperlearnerServingCell}
    conformal::Dict{Tuple{Int,Symbol},SuperlearnerServingStratum}
    climatology_tau_hours::Float64
    direct_models::Dict{Int,Any}
    direct_labels::Dict{Int,String}
    direct_feature_names::Vector{String}
    fold_year::Int
    training_max_target_utc::DateTime
    oof_pool_years::Vector{Int}
    served_variant::String
    guard_applied::Bool
    guard_reference::String
    identity::String
end

Base.show(io::IO, art::SuperlearnerServingArtifacts) = print(
    io, "SuperlearnerServingArtifacts(", art.identity, ", fold=", art.fold_year,
    ", origins=", length(art.analog.origins), ", cells=", length(art.cells),
    ", dir=", art.dir, ")",
)

# ---------------------------------------------------------------------------
# Manifest verification
# ---------------------------------------------------------------------------

"""
    _superlearner_manifest_text(value) -> String

Text of a manifest cell. An empty CSV field reads back as `missing`, and a manifest legitimately
carries empty values (a row that records only a count), so the reader coerces rather than throwing on
a field it does not need.
"""
_superlearner_manifest_text(value) = value === missing ? "" : String(value)

"Rows of a super-learner manifest whose `entry_type` matches `kind`."
_superlearner_manifest_rows(manifest::DataFrame, kind::AbstractString) =
    [r for r in eachrow(manifest) if _superlearner_manifest_text(r.entry_type) == String(kind)]

"The single manifest row `(kind, name)`, or `nothing`."
function _superlearner_manifest_row(manifest::DataFrame, kind::AbstractString, name::AbstractString)
    hits = [r for r in _superlearner_manifest_rows(manifest, kind)
            if _superlearner_manifest_text(r.name) == String(name)]
    isempty(hits) && return nothing
    length(hits) == 1 || throw(ArgumentError(
        "super-learner manifest repeats the entry ($kind, $name)",
    ))
    return hits[1]
end

"Value of the single manifest row `(kind, name)`, or `nothing`."
function _superlearner_manifest_value(manifest::DataFrame, kind::AbstractString, name::AbstractString)
    row = _superlearner_manifest_row(manifest, kind, name)
    row === nothing && return nothing
    return _superlearner_manifest_text(row.value)
end

"Parse a `key=value;key=value` manifest value field."
function _superlearner_manifest_pairs(value::AbstractString)
    out = Dict{String,String}()
    for piece in split(String(value), ';')
        isempty(strip(piece)) && continue
        parts = split(piece, '=', limit = 2)
        length(parts) == 2 || continue
        out[strip(String(parts[1]))] = strip(String(parts[2]))
    end
    return out
end

"""
    superlearner_serving_verify_manifest(dir; manifest = nothing) -> DataFrame

Check every `sha256` row of `dir/manifest.csv` against the file it names, and check that every
required artifact — the fixed list plus one direct-GBM model per supported model step — carries such
a row. A missing row is as much a failure as a wrong digest: an unlisted file would be served without
provenance.
"""
function superlearner_serving_verify_manifest(dir::AbstractString; manifest = nothing)
    directory = String(dir)
    path = joinpath(directory, "manifest.csv")
    table = manifest === nothing ?
        read_table(path; types = Dict("value" => String, "name" => String,
                                               "entry_type" => String)) : manifest
    for column in ("entry_type", "name", "count", "value")
        column in names(table) || throw(ArgumentError(
            "super-learner manifest $path lacks the $column column",
        ))
    end
    hashed = Set{String}()
    for row in _superlearner_manifest_rows(table, "sha256")
        name = _superlearner_manifest_text(row.name)
        file = joinpath(directory, name)
        digest = analog_serving_file_sha256(file)
        digest == _superlearner_manifest_text(row.value) || error(
            "super-learner serving artifact $name fails its manifest digest: expected $(row.value), " *
            "computed $digest",
        )
        size = Int(round(Float64(row.count)))
        filesize(file) == size || error(
            "super-learner serving artifact $name has $(filesize(file)) bytes but the manifest records $size",
        )
        push!(hashed, name)
    end
    required = vcat(collect(String, SUPERLEARNER_SERVING_REQUIRED_FILES),
                    [superlearner_serving_direct_file(step) for step in SUPERLEARNER_SERVING_MODEL_STEPS])
    for name in required
        name in hashed || error(
            "super-learner manifest $path has no sha256 entry for the required artifact $name",
        )
    end
    return table
end

"""
    superlearner_serving_manifest_hashed_names(manifest) -> Set{String}

Artifact names the manifest carries a `sha256` row for. Only these have been digest-verified, so any
file a configuration record names must be checked against this set before it is parsed.
"""
superlearner_serving_manifest_hashed_names(manifest::DataFrame) =
    Set{String}(_superlearner_manifest_text(row.name) for row in _superlearner_manifest_rows(manifest, "sha256"))

# ---------------------------------------------------------------------------
# Reading the bundle
# ---------------------------------------------------------------------------

"Read the shipped analog standardisation table into `(mean, sd)` in feature order."
function _superlearner_serving_read_stats(path::AbstractString)
    table = read_table(path)
    String.(table.feature_name) == String.(collect(ANALOG_FEATURE_NAMES)) || error(
        "shipped analog feature statistics are not in the analog ensemble feature order: $path",
    )
    return (mean = Float64.(table.feature_mean), sd = Float64.(table.feature_sd))
end

"""
    _superlearner_serving_column_names(path) -> Vector{String}

Column names of a bundle CSV, read without parsing any row. A typed `CSV.read` refuses an unknown
column name in its `types` argument before the loader's own required-column checks can run, so the
header is inspected first and every missing column is reported by name.
"""
_superlearner_serving_column_names(path::AbstractString) =
    String.(propertynames(read_table(path; limit = 0)))

"""
    _superlearner_serving_read_cells(path, fold_year) -> Dict

Read the served super-learner cells from `stack_weights.csv`. Only the served variant's rows are read,
because that is the fit the served center uses; a bundle may legitimately ship the other fitted stacks
for comparison and they must not be able to reach the served center. Every cell is checked for
non-negativity, unit mass and the SINDy-family floor, and the fully pooled cell of every model step
must exist so a row always has a fallback to walk to.

The `expert_set` column — the pipe-joined expert names the cell was fitted on — and its `n_experts`
companion are mandatory, and must name exactly the served experts in the served order. Without them a
nine-expert row and a ten-expert row are indistinguishable once both are widened to the shared weight
schema, and a nine-expert cell would be served with a hard zero on the static stack. Both columns are
checked against the header before the typed read, so a bundle that omits either is refused by name
rather than by an unnamed parser error.

`fold_year` must equal the fold the selection record names, so a bundle cannot pair one fold's
selection with another fold's weights.
"""
function _superlearner_serving_read_cells(path::AbstractString, fold_year::Integer)
    for column in ("fold_year", "variant", "model_step_hours", "regime", "depth_bin", "n_rows",
                   "expert_set", "n_experts")
        column in _superlearner_serving_column_names(path) || error("$path lacks the $column column")
    end
    table = read_table(path; types = Dict("variant" => String, "regime" => String,
                                                   "depth_bin" => String,
                                                   "expert_set" => String))
    weight_columns = [Symbol("w_", expert) for expert in SUPERLEARNER_SERVING_EXPERTS]
    for column in weight_columns
        String(column) in names(table) || error(
            "$path lacks the weight column $(String(column)); the expert order is " *
            join(String.(collect(SUPERLEARNER_SERVING_EXPERTS)), ", "),
        )
    end
    expected_set = join(String.(collect(SUPERLEARNER_SERVING_EXPERTS)), "|")
    cells = Dict{Tuple{Int,Symbol,Symbol},SuperlearnerServingCell}()
    for r in 1:nrow(table)
        String(table.variant[r]) == SUPERLEARNER_SERVING_STACK_VARIANT || continue
        step = Int(table.model_step_hours[r])
        step in SUPERLEARNER_SERVING_MODEL_STEPS || error(
            "$path holds an unsupported model step $step",
        )
        Int(table.fold_year[r]) == Int(fold_year) || error(
            "$path holds a served cell at step $step from fold $(table.fold_year[r]); the bundle " *
            "selects fold $(Int(fold_year))",
        )
        String(table.expert_set[r]) == expected_set || error(
            "$path fitted the $(SUPERLEARNER_SERVING_STACK_VARIANT) cell at step $step on the experts " *
            "$(table.expert_set[r]); the served set is $expected_set",
        )
        Int(table.n_experts[r]) == SUPERLEARNER_SERVING_EXPERT_COUNT || error(
            "$path records $(table.n_experts[r]) experts in a served cell at step $step; the " *
            "served stack has $(SUPERLEARNER_SERVING_EXPERT_COUNT)",
        )
        regime = Symbol(String(table.regime[r]))
        depth = Symbol(String(table.depth_bin[r]))
        key = (step, regime, depth)
        haskey(cells, key) && error("$path repeats the cell $key")
        weights = Float64[Float64(table[r, column]) for column in weight_columns]
        all(w -> isfinite(w) && w >= 0.0, weights) || error(
            "$path holds a negative or non-finite weight in cell $key",
        )
        total = sum(weights)
        abs(total - 1.0) <= SUPERLEARNER_SERVING_WEIGHT_SUM_ATOL || error(
            "$path cell $key has weight mass $total; a served stack must be a convex combination",
        )
        family = sum(weights[j] for j in SUPERLEARNER_SERVING_SINDY_FAMILY)
        family >= SUPERLEARNER_SERVING_SINDY_FLOOR - SUPERLEARNER_SERVING_WEIGHT_SUM_ATOL || error(
            "$path cell $key carries SINDy-family mass $family below the served floor " *
            "$(SUPERLEARNER_SERVING_SINDY_FLOOR)",
        )
        cells[key] = SuperlearnerServingCell(step, regime, depth, Int(table.n_rows[r]), weights, family)
    end
    isempty(cells) && error(
        "$path holds no $(SUPERLEARNER_SERVING_STACK_VARIANT) cell; the served center has no weights",
    )
    for step in SUPERLEARNER_SERVING_MODEL_STEPS
        haskey(cells, (step, SUPERLEARNER_SERVING_POOLED, SUPERLEARNER_SERVING_POOLED)) || error(
            "$path has no pooled cell at step $step; a row could then find no cell to use",
        )
    end
    for (key, _) in cells
        step, regime, depth = key
        (regime === SUPERLEARNER_SERVING_POOLED || regime in SUPERLEARNER_SERVING_REGIMES) || error(
            "$path holds the unknown regime $(regime) at step $step",
        )
        (depth === SUPERLEARNER_SERVING_POOLED || depth in SUPERLEARNER_SERVING_DEPTH_BINS) || error(
            "$path holds the unknown depth bin $(depth) at step $step",
        )
    end
    return cells
end

"""
    _superlearner_serving_read_conformal(path, variant, fold_year) -> Dict

Read the served conformal strata from `conformal.csv`, keeping only the served variant's rows. Every
model step must carry its pooled stratum and all three depth bins, so a row always resolves to a
half-width without inventing one. `fold_year` must equal the fold the selection record names, so a
bundle cannot band one fold's center with another fold's residual quantiles.
"""
function _superlearner_serving_read_conformal(path::AbstractString, variant::AbstractString,
                                     fold_year::Integer)
    for column in ("fold_year", "variant", "model_step_hours", "depth_bin", "half_width_nt", "n",
                   "coverage_floor")
        column in _superlearner_serving_column_names(path) || error("$path lacks the $column column")
    end
    # `source` is optional (see below); `validate = false` lets the typed read accept a table
    # that omits it instead of rejecting the unknown `types` key.
    table = read_table(path; types = Dict("variant" => String, "depth_bin" => String,
                                                   "source" => String),
                     validate = false)
    strata = Dict{Tuple{Int,Symbol},SuperlearnerServingStratum}()
    for r in 1:nrow(table)
        String(table.variant[r]) == String(variant) || continue
        step = Int(table.model_step_hours[r])
        step in SUPERLEARNER_SERVING_MODEL_STEPS || error("$path holds an unsupported model step $step")
        Int(table.fold_year[r]) == Int(fold_year) || error(
            "$path bands variant $variant at step $step from fold $(table.fold_year[r]); the " *
            "bundle selects fold $(Int(fold_year))",
        )
        depth = Symbol(String(table.depth_bin[r]))
        key = (step, depth)
        haskey(strata, key) && error("$path repeats the conformal stratum $key")
        half = Float64(table.half_width_nt[r])
        (isfinite(half) && half > 0.0) || error(
            "$path stratum $key has half-width $half; an interval needs a positive finite width",
        )
        coverage = Float64(table.coverage_floor[r])
        (isfinite(coverage) && 0.0 < coverage < 1.0) || error(
            "$path stratum $key records the coverage floor $coverage",
        )
        source = "source" in names(table) ? String(table.source[r]) : ""
        strata[key] = SuperlearnerServingStratum(step, depth, half, Int(table.n[r]), coverage, source)
    end
    isempty(strata) && error("$path holds no conformal stratum for variant $variant")
    for step in SUPERLEARNER_SERVING_MODEL_STEPS
        haskey(strata, (step, SUPERLEARNER_SERVING_POOLED)) || error(
            "$path has no pooled conformal stratum at step $step",
        )
        for depth in SUPERLEARNER_SERVING_DEPTH_BINS
            haskey(strata, (step, depth)) || error(
                "$path has no $(depth) conformal stratum at step $step",
            )
        end
    end
    return strata
end

"""
Read the climatology relaxation timescale (hours) of the bundle.

The record also carries the fold and the training cutoff it was estimated on; both must agree with the
selection record, so a timescale fitted on a different fold or a longer training window cannot be
paired with this bundle's stack.
"""
function _superlearner_serving_read_tau(path::AbstractString, fold_year::Integer,
                               training_max_target::DateTime)
    table = read_table(path)
    for column in ("tau_hours", "fold_year", "training_max_target_utc")
        column in names(table) || error("$path lacks the $column column")
    end
    nrow(table) == 1 || error("$path must hold exactly one row, found $(nrow(table))")
    tau = Float64(table.tau_hours[1])
    (isfinite(tau) && tau > 0.0) || error("$path records the non-physical timescale $tau h")
    Int(table.fold_year[1]) == Int(fold_year) || error(
        "$path records fold $(table.fold_year[1]); the bundle selects fold $(Int(fold_year))",
    )
    # CSV.jl auto-detects the cutoff as a `DateTime`; a bundle written with a quoted or offsetless
    # string parses as text, so both spellings are accepted and compared as instants.
    raw_cutoff = table.training_max_target_utc[1]
    recorded = raw_cutoff isa DateTime ? raw_cutoff : DateTime(String(raw_cutoff))
    recorded == training_max_target || error(
        "$path was estimated to the training cutoff $recorded; the bundle records " *
        "$training_max_target",
    )
    return tau
end

"""
    _superlearner_serving_read_direct(dir, hashed) -> (models, labels)

Read the per-step direct increment-GBM models. Every model must have been fitted on the 29-column
design in `direct_gbm_feature_names()` order, and every file must carry a verified manifest digest;
without that check a manifest whose model digests were removed would still serve those models.
"""
function _superlearner_serving_read_direct(dir::AbstractString,
                                  hashed::Union{Nothing,AbstractSet{String}},
                                  labels_by_step::Dict{Int,String})
    expected = String.(direct_gbm_feature_names())
    models = Dict{Int,Any}()
    labels = Dict{Int,String}()
    for step in SUPERLEARNER_SERVING_MODEL_STEPS
        name = superlearner_serving_direct_file(step)
        hashed === nothing || name in hashed || error(
            "the direct-GBM model at $(step) h names $name, which carries no verified manifest " *
            "digest; refusing to serve an unverified expert",
        )
        path = joinpath(dir, name)
        isfile(path) || error("super-learner direct-GBM artifact is missing: $path")
        model = gbm_load(path)
        stored = model.names
        stored == expected || error(
            "the direct-GBM model at $(step) h was fitted on $(stored); the served design is " *
            "$(expected)",
        )
        models[step] = model
        labels[step] = get(labels_by_step, step, "")
    end
    return (models = models, labels = labels)
end

"Driver lookup of the shipped analog frame; a record enters only when every channel is finite."
_superlearner_serving_frame_lookup(frame::DataFrame) = analog_serving_frame_lookup(frame)

# The builder limits the last target, including the seven-hour continuation,
# to the start of the fold minus the study's 168-hour embargo.
const _SUPERLEARNER_EMBARGO_HOURS = 168

function _superlearner_serving_calendar(selection, guard, manifest)
    fold_year = get(selection, "fold_year", nothing)
    valid_year(y) = y isa Integer && !(y isa Bool) && y > 0
    valid_year(fold_year) || error("super-learner bundle records no fold year")
    fold = _superlearner_manifest_row(manifest, "fold", "year")
    fold !== nothing && fold.count == fold_year ||
        error("super-learner manifest fold disagrees with the selection record")
    cutoff = DateTime(String(selection["training_max_target_utc"]))
    embargo = _SUPERLEARNER_EMBARGO_HOURS
    floor(cutoff, Hour) == cutoff && cutoff <= DateTime(fold_year, 1, 1) - Hour(embargo) ||
        error("super-learner training target cutoff $cutoff violates the hourly fold embargo")
    for record in (selection, guard)
        get(record, "pool_target_embargo_hours", embargo) == embargo ||
            error("super-learner pool target embargo disagrees with the study")
        if haskey(record, "pool_target_cutoff_utc")
            DateTime(String(record["pool_target_cutoff_utc"])) == cutoff ||
                error("super-learner pool target cutoff disagrees with the training cutoff")
        end
    end
    get(selection, "embargo_hours", embargo) == embargo ||
        error("super-learner training embargo disagrees with the study")

    # Older fixture bundles record only the cutoff. When a window is
    # supplied, both endpoints and all independent copies must agree.
    if haskey(selection, "training_first_issue_utc") || haskey(selection, "training_last_issue_utc")
        start = DateTime(String(get(selection, "training_first_issue_utc", "")))
        stop = DateTime(String(get(selection, "training_last_issue_utc", "")))
        floor(start, Hour) == start && floor(stop, Hour) == stop &&
            start <= stop <= cutoff - Hour(maximum(SUPERLEARNER_SERVING_MODEL_STEPS)) ||
            error("super-learner issue window is invalid for the training cutoff")
    end
    for key in ("training_max_target_utc", "training_first_issue_utc", "training_last_issue_utc")
        value = _superlearner_manifest_value(manifest, "window", key)
        if value !== nothing
            haskey(selection, key) && DateTime(value) == DateTime(String(selection[key])) ||
                error("super-learner manifest disagrees with $key")
        end
    end
    window = _superlearner_manifest_row(manifest, "window", "embargo_hours")
    window === nothing || window.count == embargo ||
        error("super-learner manifest records an invalid training embargo")

    function pool(prefix, label)
        years = get(selection, "$(prefix)_pool_years", nothing)
        years isa AbstractVector && !isempty(years) ||
            error("super-learner bundle records no $label pool years")
        all(valid_year, years) && allunique(years) ||
            error("super-learner bundle records invalid or duplicate $label pool years")
        maximum(years) < fold_year || error(
            "super-learner bundle records the $label pool year $(maximum(years)) at or after its " *
            "fold year $fold_year",
        )
        row = _superlearner_manifest_row(manifest, "pool", "$(prefix)_years")
        if row !== nothing
            row.count == length(years) && _superlearner_manifest_text(row.value) == join(years, ";") ||
                error("super-learner manifest disagrees with the $label pool years")
        end
        return Int.(years)
    end
    oof = pool("oof", "out-of-fold")
    issubset(pool("conformal", "conformal"), oof) ||
        error("super-learner conformal pool contains a year outside the out-of-fold pool")
    return Int(fold_year), cutoff, oof
end

"""
    load_superlearner_serving_artifacts(dir; core, verify_hashes = true) -> SuperlearnerServingArtifacts

Load and verify a super-learner deployment bundle.

Every shipped file is checked against its SHA-256 in `manifest.csv` before it is parsed. The analog
archive is then rebuilt rather than trusted: the issue-time features of every shipped origin are
recomputed from the shipped hourly frame, each origin is re-checked against the eligibility rule the
study used (a complete causal history and seven continuable driver records), the origin count and
window are compared with what the builder recorded, and the feature standardisation is recomputed and
compared with the shipped table to `SUPERLEARNER_SERVING_STATS_ATOL`. The stack weights are checked for
non-negativity, unit mass, the served expert set and the SINDy-family floor; the conformal grid is
checked for completeness; the guard record must restate the package's own thresholds and must agree
with itself about whether a guard acts and against what; and the selected variant must be the one this
identity publishes. A bundle that fails any of these does not load, so it cannot produce a first
forecast either.
"""
function load_superlearner_serving_artifacts(dir::AbstractString;
                                    core = load_operational_core(OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION),
                                    verify_hashes::Bool = true)
    directory = abspath(String(dir))
    isdir(directory) || error("super-learner deployment directory not found: $directory")
    manifest_path = joinpath(directory, "manifest.csv")
    isfile(manifest_path) || error("super-learner deployment bundle has no manifest.csv: $directory")
    manifest = read_table(manifest_path;
                        types = Dict("entry_type" => String, "name" => String, "value" => String))
    verify_hashes && superlearner_serving_verify_manifest(directory; manifest = manifest)
    hashed = verify_hashes ? superlearner_serving_manifest_hashed_names(manifest) : nothing

    selection = Dict{String,Any}(JSON.parse(
        read(joinpath(directory, "selected.json"), String); dicttype=Dict{String,Any}))
    guard = Dict{String,Any}(JSON.parse(
        read(joinpath(directory, "guard.json"), String); dicttype=Dict{String,Any}))
    variant = String(get(selection, "served_variant", ""))
    variant == SUPERLEARNER_SERVED_VARIANT || error(
        "super-learner bundle records the served variant $(repr(variant)); the published product is " *
        "$(SUPERLEARNER_SERVED_VARIANT)",
    )
    # The guard is a bundle-level switch, not a source constant, so both fields are read and they must
    # agree: an enabled guard without its reference would serve unguarded while claiming otherwise, and
    # a disabled guard that still names a reference is a record nobody can act on. The switch is read
    # before the identity because the identity a bundle must carry depends on it.
    haskey(guard, "guard_applied") || error(
        "super-learner guard record does not say whether the point-forecast guard acts",
    )
    guard_applied = Bool(guard["guard_applied"])
    guard_reference = String(get(guard, "guard_reference", ""))
    if guard_applied
        guard_reference == SUPERLEARNER_SERVING_GUARD_REFERENCE || error(
            "super-learner guard record enables the guard against $(repr(guard_reference)); the served guard " *
            "is taken against $(SUPERLEARNER_SERVING_GUARD_REFERENCE)",
        )
    else
        guard_reference == SUPERLEARNER_SERVING_GUARD_REFERENCE_NONE || error(
            "super-learner guard record disables the guard but names the reference $(repr(guard_reference)); " *
            "an inactive guard must record $(repr(SUPERLEARNER_SERVING_GUARD_REFERENCE_NONE))",
        )
    end
    # The two records that carry the switch must say the same thing. A selection record claiming an
    # unguarded product beside a guard record that enables the guard is a bundle whose disclosure and
    # whose behaviour disagree, and nothing downstream could tell which one was served.
    haskey(selection, "guard_applied") || error(
        "super-learner selection record does not say whether the point-forecast guard acts",
    )
    Bool(selection["guard_applied"]) == guard_applied || error(
        "super-learner selection record says guard_applied = $(Bool(selection["guard_applied"])) while the " *
        "guard record says $(guard_applied); the two records disagree about the served center",
    )
    # A guard moves the published center, so the identity has to name it. Without this a guard-on
    # bundle would load under the unguarded identity every downstream consumer pins.
    expected_identity = superlearner_served_identity(guard_applied)
    String(get(selection, "identity", "")) == expected_identity || error(
        "super-learner bundle records identity $(repr(get(selection, "identity", ""))); this build serves " *
        "$(expected_identity)",
    )
    Bool(get(selection, "residual_applied", false)) == false || error(
        "super-learner bundle records a boosted residual layer; the served variant carries none",
    )
    String(get(selection, "stack_variant", SUPERLEARNER_SERVING_STACK_VARIANT)) ==
        SUPERLEARNER_SERVING_STACK_VARIANT || error(
        "super-learner bundle records the stack variant $(repr(get(selection, "stack_variant", ""))); the " *
        "served center reads $(SUPERLEARNER_SERVING_STACK_VARIANT)",
    )
    Float64(get(guard, "deepening_rate_nt_per_h_strict_below", NaN)) ==
        SUPERLEARNER_SERVING_GUARD_RATE_NT_PER_H || error(
        "super-learner guard record uses a deepening rate threshold this build does not serve",
    )
    Float64(get(guard, "deepening_depth_nt_at_or_below_with_active_coupling", NaN)) ==
        SUPERLEARNER_SERVING_GUARD_DEPTH_NT || error(
        "super-learner guard record uses a deepening depth threshold this build does not serve",
    )
    Float64(get(guard, "sindy_family_floor", NaN)) == SUPERLEARNER_SERVING_SINDY_FLOOR || error(
        "super-learner guard record uses a SINDy-family floor this build does not serve",
    )
    Float64(get(guard, "depth_bin_moderate_nt_at_or_below", NaN)) ==
        SUPERLEARNER_SERVING_DEPTH_MODERATE_NT || error(
        "super-learner guard record uses a moderate depth edge this build does not serve",
    )
    Float64(get(guard, "depth_bin_deep_nt_at_or_below", NaN)) == SUPERLEARNER_SERVING_DEPTH_DEEP_NT ||
        error("super-learner guard record uses a deep depth edge this build does not serve")
    Float64(get(guard, "conformal_coverage", NaN)) == SUPERLEARNER_SERVING_COVERAGE || error(
        "super-learner guard record uses a conformal coverage this build does not serve",
    )
    order = String[String(name) for name in get(guard, "expert_order", String[])]
    order == String.(collect(SUPERLEARNER_SERVING_EXPERTS)) || error(
        "super-learner guard record lists the expert order $(order); the served order is " *
        "$(String.(collect(SUPERLEARNER_SERVING_EXPERTS)))",
    )
    family = String[String(name) for name in
                    get(guard, "sindy_family", [String(SUPERLEARNER_SERVING_EXPERTS[j])
                                                for j in SUPERLEARNER_SERVING_SINDY_FAMILY])]
    family == [String(SUPERLEARNER_SERVING_EXPERTS[j]) for j in SUPERLEARNER_SERVING_SINDY_FAMILY] || error(
        "super-learner guard record puts the mass floor on $(family); the served floor group is " *
        "$([String(SUPERLEARNER_SERVING_EXPERTS[j]) for j in SUPERLEARNER_SERVING_SINDY_FAMILY])",
    )

    # The fold and the training cutoff are read before the artifact tables, because every one of those
    # tables has to be checked against them: a bundle assembled from two folds' files would otherwise
    # load and serve a center whose weights, band and climatology came from different fits.
    fold_year, training_max_target, pool_years =
        _superlearner_serving_calendar(selection, guard, manifest)

    # A guarded center is not the center the unguarded residuals were quantiled on, so a guard-on
    # bundle is banded from the guarded variant's strata and must ship them.
    conformal_variant = superlearner_served_conformal_variant(guard_applied)
    cells = _superlearner_serving_read_cells(joinpath(directory, "stack_weights.csv"), fold_year)
    conformal = _superlearner_serving_read_conformal(joinpath(directory, "conformal.csv"),
                                            conformal_variant, fold_year)
    tau = _superlearner_serving_read_tau(joinpath(directory, "climatology_tau.csv"), fold_year,
                                training_max_target)
    # The guard record carries an informational copy of the timescale; if it disagrees with the served
    # one, the bundle's own disclosure describes a relaxation the product does not use.
    haskey(guard, "climatology_tau_hours") && (
        Float64(guard["climatology_tau_hours"]) == tau || error(
            "super-learner guard record states the climatology timescale " *
            "$(Float64(guard["climatology_tau_hours"])) h; the served table holds $tau h",
        )
    )
    direct_labels = Dict{Int,String}()
    for step in SUPERLEARNER_SERVING_MODEL_STEPS
        value = _superlearner_manifest_value(manifest, "direct_gbm", "step$(step)")
        value === nothing || (direct_labels[step] = value)
    end
    direct = _superlearner_serving_read_direct(directory, hashed, direct_labels)

    calibration = read_inertial_sindy_calibration(joinpath(directory, "t1r_calibration.csv"))
    frame = read_table(joinpath(directory, "analog_frame.csv");
                     types = Dict("time_utc" => DateTime))
    issorted(frame.time_utc) || error("the shipped analog frame is not chronological")
    lookup = _superlearner_serving_frame_lookup(frame)
    origins_table = read_table(joinpath(directory, "analog_origins.csv");
                             types = Dict("origin_time_utc" => DateTime))
    origins = collect(DateTime, origins_table.origin_time_utc)
    issorted(origins) || error("the shipped analog origins are not chronological")
    allunique(origins) || error("the shipped analog origins repeat a timestamp")
    length(origins) >= SUPERLEARNER_SERVING_ANALOG_K || error(
        "the shipped analog archive holds $(length(origins)) origins, fewer than K = " *
        "$(SUPERLEARNER_SERVING_ANALOG_K)",
    )
    archive_row = _superlearner_manifest_row(manifest, "analog_archive", "origins")
    archive_row === nothing && error("super-learner manifest records no analog_archive origin count")
    expected_origins = Int(round(Float64(archive_row.count)))
    length(origins) == expected_origins || error(
        "the shipped analog archive holds $(length(origins)) origins but the builder recorded " *
        "$expected_origins",
    )
    bounds = _superlearner_manifest_pairs(_superlearner_manifest_text(archive_row.value))
    haskey(bounds, "first") && DateTime(bounds["first"]) == first(origins) || error(
        "the shipped analog archive starts at $(first(origins)); the manifest records " *
        "$(get(bounds, "first", "?"))",
    )
    haskey(bounds, "last") && DateTime(bounds["last"]) == last(origins) || error(
        "the shipped analog archive ends at $(last(origins)); the manifest records " *
        "$(get(bounds, "last", "?"))",
    )

    features, ok = analog_feature_matrix(frame, origins)
    all(ok) || error(
        "$(count(!, ok)) shipped analog origins do not have a complete causal history in the " *
        "shipped frame; the archive cannot be rebuilt",
    )
    continuable = analog_origin_ok(lookup, origins)
    all(continuable) || error(
        "$(count(!, continuable)) shipped analog origins cannot supply a seven-step driver " *
        "continuation from the shipped frame",
    )
    stats = analog_feature_stats(features)
    shipped = _superlearner_serving_read_stats(joinpath(directory, "analog_feature_stats.csv"))
    worst = max(maximum(abs.(stats.mean .- shipped.mean)), maximum(abs.(stats.sd .- shipped.sd)))
    worst <= SUPERLEARNER_SERVING_STATS_ATOL || error(
        "the rebuilt analog standardisation disagrees with the shipped table by $worst; the " *
        "deployed archive is not the fitted archive",
    )

    # The newest shipped analog origin, continued the full seven steps, must still land inside the
    # training window the bundle names; an archive that reaches past it would let the analog expert
    # retrieve a neighbour whose continuation the selection never saw.
    last(origins) + Hour(ANALOG_MAX_STEP) <= training_max_target || error(
        "the shipped analog archive ends at $(last(origins)), whose $(ANALOG_MAX_STEP) h " *
        "continuation reaches past the recorded training cutoff $training_max_target",
    )

    analog = AnalogServingArtifacts(
        directory, frame, lookup, origins, features,
        analog_standardize(features, stats.mean, stats.sd), stats.mean, stats.sd,
        SUPERLEARNER_SERVING_ANALOG_WEIGHT_SET, analog_weights(SUPERLEARNER_SERVING_ANALOG_WEIGHT_SET),
        SUPERLEARNER_SERVING_ANALOG_K, ANALOG_EXCLUSION_HOURS, calibration,
        ones(Float64, length(ANALOG_SERVING_MODEL_STEPS)),
        AnalogServingELayer[
            AnalogServingELayer(step, :identity, "", analog_serving_e_cap(step), String[], nothing,
                             nothing)
            for step in ANALOG_SERVING_MODEL_STEPS
        ],
        Dict{String,Any}("family" => "T1r", "safeguards" => false,
                         "k" => SUPERLEARNER_SERVING_ANALOG_K,
                         "params" => Dict{String,Any}(
                             "weight_set" => String(SUPERLEARNER_SERVING_ANALOG_WEIGHT_SET))),
        core, SUPERLEARNER_SERVING_ANALOG_IDENTITY,
    )
    return SuperlearnerServingArtifacts(
        directory, manifest, analog_serving_file_sha256(manifest_path), selection, guard, analog,
        cells, conformal, tau, direct.models, direct.labels,
        String.(direct_gbm_feature_names()), fold_year, training_max_target,
        sort(pool_years), variant, guard_applied, guard_reference, expected_identity,
    )
end

# ---------------------------------------------------------------------------
# Expert E3 — analog raw core and the refit ridge correction
# ---------------------------------------------------------------------------

"""
    superlearner_serving_analog_features(art, anchor_time, driver_history, dst_anchor, dst_prev)

Issue-time analog key of the super-learner archive. This is `analog_serving_features` evaluated against the super-learner
bundle's own frame statistics: the feature definitions are shared with the analog ensemble path, and only the
standardisation and the archive differ.
"""
superlearner_serving_analog_features(art::SuperlearnerServingArtifacts, anchor_time::DateTime, driver_history,
                            dst_anchor::Real, dst_prev::Real) =
    analog_serving_features(art.analog, anchor_time, driver_history, dst_anchor, dst_prev)

"""
    superlearner_serving_analog_members(art, features; anchor_time, issue_drv, anchor_dst_star,
                               model_steps, step_driver)

Analog ensemble raw core of expert E3 at `model_steps` hours: the K = 25 magnetic-weighted archive
origins nearest to `features`, each rolled through the frozen SINDy core with the origin's archived
driver continuation. Shared with the analog ensemble path, evaluated against the super-learner archive.
"""
superlearner_serving_analog_members(art::SuperlearnerServingArtifacts, features::AbstractVector{<:Real};
                           anchor_time::DateTime, issue_drv, anchor_dst_star::Real,
                           model_steps::Integer, step_driver) =
    analog_serving_members(art.analog, features; anchor_time = anchor_time, issue_drv = issue_drv,
                        anchor_dst_star = anchor_dst_star, model_steps = model_steps,
                        step_driver = step_driver)

"""
    superlearner_serving_t1r_center(art; raw_reported, latest_dst, anchor_drivers, memory, baselines,
                           model_steps, anchor_time) -> NamedTuple

Expert E3: the analog raw core corrected by this bundle's refit of the deployed inertial-SINDy ridge layer and
projected to the physical range, `clamp(raw + correction, -2000, 50)`, taking no inertial-SINDy safeguard. That
is the `t1r_analog` column of the study's fold tables, formed by the same arithmetic.
"""
function superlearner_serving_t1r_center(art::SuperlearnerServingArtifacts; raw_reported::Real, latest_dst::Real,
                                anchor_drivers, memory, baselines, model_steps::Integer,
                                anchor_time::DateTime)
    features = analog_serving_t1r_features(art.analog, raw_reported, latest_dst, anchor_drivers,
                                        memory, baselines, Int(model_steps), anchor_time)
    correction = operational_inertial_sindy_correction(art.analog.calibration, features)
    center = clamp(Float64(raw_reported) + correction, SUPERLEARNER_SERVING_DST_FLOOR_NT,
                   SUPERLEARNER_SERVING_DST_CEIL_NT)
    return (raw_reported = Float64(raw_reported), correction = correction, center = center)
end

# ---------------------------------------------------------------------------
# Expert E8 — direct increment-GBM
# ---------------------------------------------------------------------------

"""
    superlearner_serving_direct_frame(anchor_time, driver_history, dst_history) -> DataFrame

Hourly frame the direct-GBM design is read from: one row per hour from `anchor - 24` to `anchor`, the
driver channels taken from the at-Earth hourly means of `driver_history` (entry `j` is the record
tagged `anchor - j`, `nothing` for an hour with no measured L1 coverage), and `Dst` taken from
`dst_history`, a map from an hour to the observed Dst at that hour.

The frame exists so the live path can call `direct_gbm_features` — the same package function the
study's design matrix came from — instead of restating 29 feature definitions. Twenty-four hours of
Dst are carried because the design reads `dst_lag24`; the driver channels are carried for the
run-length window only, which is the deepest driver lag any super-learner feature reads.
"""
function superlearner_serving_direct_frame(anchor_time::DateTime, driver_history, dst_history::AbstractDict)
    lags = length(driver_history)
    lags >= ANALOG_HISTORY_LAGS_H || throw(ArgumentError(
        "the super-learner direct design needs at least $(ANALOG_HISTORY_LAGS_H) driver records, got $lags",
    ))
    span = max(lags, SUPERLEARNER_SERVING_DST_LAG_MAX_H)
    times = DateTime[anchor_time - Hour(j) for j in span:-1:0]
    n = length(times)
    V = fill(NaN, n); Bz = fill(NaN, n); By = fill(NaN, n)
    density = fill(NaN, n); pdyn = fill(NaN, n); dst = fill(NaN, n)
    for j in 1:lags
        record = driver_history[j]
        record === nothing && continue
        row = span - j + 1
        V[row] = Float64(record.V)
        Bz[row] = Float64(record.Bz)
        By[row] = Float64(record.By)
        density[row] = Float64(record.n)
        pdyn[row] = Float64(record.Pdyn)
    end
    for (row, time) in enumerate(times)
        value = get(dst_history, time, nothing)
        value === nothing && continue
        numeric = Float64(value)
        isfinite(numeric) && (dst[row] = numeric)
    end
    return DataFrame(time_utc = times, V = V, Bz = Bz, By = By, n = density, Pdyn = pdyn,
                     Dst = dst)
end

"""
    superlearner_serving_direct_features(art, anchor_time, driver_history, dst_history; analog_features)

The 29-column direct-GBM design of one anchor, built from the live hourly means and the observed Dst
lag ladder through `direct_gbm_features`.

`analog_features`, when given, is the analog key computed by `superlearner_serving_analog_features`; its 18
values must equal the first 18 columns of the design exactly. Both blocks describe the same issue-time
state, so a disagreement means the two paths saw different hourly means, and the expert is refused
rather than served from an inconsistent state.

Returns `(features, ok, reason)`; `ok = false` leaves the design non-finite and names the missing
input, which is what the log records when no direct center is available.
"""
function superlearner_serving_direct_features(art::SuperlearnerServingArtifacts, anchor_time::DateTime,
                                     driver_history, dst_history::AbstractDict;
                                     analog_features = nothing)
    frame = superlearner_serving_direct_frame(anchor_time, driver_history, dst_history)
    X, ok = direct_gbm_features(frame, [anchor_time])
    values = vec(Matrix{Float64}(X)[1, :])
    if !ok[1]
        reason = if get(dst_history, anchor_time, nothing) === nothing
            "missing_anchor_dst"
        else
            missing_lag = findfirst(
                lag -> !(get(dst_history, anchor_time - Hour(lag), nothing) isa Real) ||
                       !isfinite(Float64(get(dst_history, anchor_time - Hour(lag), NaN))),
                collect(DIRECT_GBM_DST_LAG_HOURS),
            )
            if missing_lag !== nothing
                "missing_dst_lag$(DIRECT_GBM_DST_LAG_HOURS[missing_lag])"
            else
                bad_driver = findfirst(
                    j -> driver_history[j] === nothing,
                    1:min(length(driver_history),
                          ANALOG_HISTORY_LAGS_H + maximum(DIRECT_GBM_VBS_LAG_STEPS)),
                )
                bad_driver === nothing ? "incomplete_direct_design" :
                    "missing_driver_lag$(bad_driver)"
            end
        end
        return (features = values, ok = false, reason = reason)
    end
    if analog_features !== nothing
        key = Float64.(collect(analog_features))
        length(key) == ANALOG_FEATURE_COUNT || throw(DimensionMismatch(
            "the analog key has $(length(key)) entries, expected $(ANALOG_FEATURE_COUNT)",
        ))
        for j in 1:ANALOG_FEATURE_COUNT
            values[j] == key[j] || error(
                "the super-learner direct design and the analog key disagree on feature " *
                "$(ANALOG_FEATURE_NAMES[j]) at $(anchor_time): $(values[j]) versus $(key[j])",
            )
        end
    end
    return (features = values, ok = true, reason = "ok")
end

"""
    superlearner_serving_direct_center(art, features, model_steps) -> Float64

Expert E8: the fitted increment of `model_steps` hours added back to the design's own anchor Dst,
`dst0`. The model regresses `Dst(t+h) - Dst(t)`, so inverting it with any other anchor would change
what the expert predicts; the anchor therefore comes from the feature vector the model was scored on.
"""
function superlearner_serving_direct_center(art::SuperlearnerServingArtifacts, features::AbstractVector{<:Real},
                                   model_steps::Integer)
    step = Int(model_steps)
    haskey(art.direct_models, step) || throw(ArgumentError(
        "the super-learner bundle carries no direct-GBM model at $(step) h",
    ))
    design = Float64.(collect(features))
    length(design) == DIRECT_GBM_FEATURE_COUNT || throw(DimensionMismatch(
        "the super-learner direct design has $(length(design)) entries, expected " *
        "$(DIRECT_GBM_FEATURE_COUNT)",
    ))
    all(isfinite, design) || throw(ArgumentError(
        "the super-learner direct design must be finite; check `ok` before scoring",
    ))
    increment = gbm_predict(art.direct_models[step], reshape(design, 1, length(design)))[1]
    return increment + design[analog_feature_index(:dst0)]
end

# ---------------------------------------------------------------------------
# Expert E9 — climatology-relaxed persistence
# ---------------------------------------------------------------------------

"""
    superlearner_serving_climatology_center(art, latest_dst, model_steps) -> Float64

Expert E9: `Dst(t) · exp(-h/tau)`, with the recovery timescale fitted on the bundle's training
window. This restates the study's climatology comparator exactly.
"""
superlearner_serving_climatology_center(art::SuperlearnerServingArtifacts, latest_dst::Real, model_steps::Integer) =
    Float64(latest_dst) * exp(-Int(model_steps) / art.climatology_tau_hours)

# ---------------------------------------------------------------------------
# The served center
# ---------------------------------------------------------------------------

"""
    superlearner_serving_cell(art, model_steps, regime, depth) -> NamedTuple

The stack cell a row uses, found by walking `superlearner_serving_cell_chain`. Returns the cell, its position
on the chain and whether a coarser cell had to be used, so a log can record why a center moved.
"""
function superlearner_serving_cell(art::SuperlearnerServingArtifacts, model_steps::Integer, regime::Symbol,
                          depth::Symbol)
    chain = superlearner_serving_cell_chain(model_steps, regime, depth)
    for (position, key) in enumerate(chain)
        cell = get(art.cells, key, nothing)
        cell === nothing && continue
        return (cell = cell, position = position, used_pooled_fallback = position > 1)
    end
    error("the super-learner stack has no cell for step $(Int(model_steps)) on the chain $(chain)")
end

"""
    superlearner_serving_interval(art, model_steps, depth, center) -> NamedTuple

Conformal interval of a served center: the `(step, depth bin)` half-width, with the step's pooled
stratum as the fallback. The endpoints are the center plus and minus the half-width, unprojected,
which is what the study scored coverage on.
"""
function superlearner_serving_interval(art::SuperlearnerServingArtifacts, model_steps::Integer, depth::Symbol,
                              center::Real)
    step = Int(model_steps)
    stratum = get(art.conformal, (step, depth), nothing)
    if stratum === nothing
        stratum = get(art.conformal, (step, SUPERLEARNER_SERVING_POOLED), nothing)
        stratum === nothing &&
            error("the super-learner conformal strata lack step $step at depth $(depth)")
    end
    value = Float64(center)
    return (half_width_nt = stratum.half_width_nt, lo_nt = value - stratum.half_width_nt,
            hi_nt = value + stratum.half_width_nt, stratum = stratum)
end

"""
    superlearner_serving_center(art; model_steps, latest_dst, dst_delta_1h_nt, vbsouth_mvm, experts)
        -> NamedTuple

Served super-learner center of one `(anchor, model step)` row.

`experts` is a named tuple carrying the ten expert centers under the names of
[`SUPERLEARNER_SERVING_EXPERTS`](@ref); the static stack is one of them, so it is not passed separately.
The issue-time regime comes from the observed Dst, its one-hour rate and the gated coupling proxy,
exactly as the static stack's regime does; the depth bin comes from the observed Dst alone. The row's
cell weights form the L1 center, which the deployed bundle publishes unchanged, and the conformal
stratum of the row's `(step, depth)` supplies the interval. If the loaded bundle enables the
point-forecast guard, the center is additionally taken no shallower than the static stack expert in a
deepening cell.

Returns the served center, the unguarded L1 center, whether the guard acted, whether the physical
projection acted, the cell identity, the weights, the regime and depth labels, and the interval, so a
caller can log every stage that moved the number.

`projection_applied` is the last of those stages: the center is taken through
`clamp(·, -2000, 50)` nT, which is inert on every row the study scored but would act on an anchor
state above roughly `+52` nT. It is reported rather than left implicit, because a projected center is
otherwise indistinguishable from an unprojected one and the `center == l1_center` identity of an
unguarded bundle holds only where the projection did not act.
"""
function superlearner_serving_center(art::SuperlearnerServingArtifacts; model_steps::Integer, latest_dst::Real,
                            dst_delta_1h_nt::Real, vbsouth_mvm::Real, experts)
    step = Int(model_steps)
    step in SUPERLEARNER_SERVING_MODEL_STEPS || throw(ArgumentError(
        "the super-learner product does not cover a $(step) h model step; supported steps are " *
        join(SUPERLEARNER_SERVING_MODEL_STEPS, ", "),
    ))
    values = Vector{Float64}(undef, SUPERLEARNER_SERVING_EXPERT_COUNT)
    for (j, name) in enumerate(SUPERLEARNER_SERVING_EXPERTS)
        haskey(experts, name) || throw(ArgumentError(
            "the super-learner expert panel is missing $(name)",
        ))
        value = Float64(getproperty(experts, name))
        isfinite(value) || throw(ArgumentError(
            "every super-learner expert center must be finite; $(name) is $(value)",
        ))
        values[j] = value
    end
    reference = values[SUPERLEARNER_SERVING_STATIC_EXPERT]
    latest = Float64(latest_dst)
    isfinite(latest) || throw(ArgumentError("the super-learner cell needs a finite issue-time Dst"))
    coupling = static_stack_serving_coupling_active(vbsouth_mvm, dst_delta_1h_nt)
    rate = isfinite(Float64(dst_delta_1h_nt)) ? Float64(dst_delta_1h_nt) : 0.0
    regime = static_stack_regime(latest, rate, coupling)
    depth = superlearner_serving_depth_bin(latest)
    resolved = superlearner_serving_cell(art, step, regime, depth)
    cell = resolved.cell
    l1 = 0.0
    for j in 1:SUPERLEARNER_SERVING_EXPERT_COUNT
        l1 += cell.weights[j] * values[j]
    end
    isfinite(l1) || throw(ArgumentError("the super-learner stack center became non-finite"))
    guarded = art.guard_applied ? superlearner_serving_guard(reference, l1, rate, coupling, latest) : l1
    center = clamp(guarded, SUPERLEARNER_SERVING_DST_FLOOR_NT, SUPERLEARNER_SERVING_DST_CEIL_NT)
    interval = superlearner_serving_interval(art, step, depth, center)
    return (center = center, raw_center = guarded, l1_center = l1,
            guard_applied = guarded != l1, guard_enabled = art.guard_applied,
            projection_applied = center != guarded,
            deepening_cell = superlearner_serving_deepening(rate, coupling, latest),
            guard_reference = reference, regime = regime, depth_bin = depth,
            cell_regime = cell.regime, cell_depth = cell.depth,
            used_pooled_fallback = resolved.used_pooled_fallback,
            regime_cell = "$(cell.regime)/$(cell.depth)",
            weights = NamedTuple{SUPERLEARNER_SERVING_EXPERTS}(Tuple(cell.weights)),
            sindy_family_mass = cell.sindy_family_mass,
            coupling_active_mvm = coupling, model_step_hours = step,
            half_width_nt = interval.half_width_nt, ci05_nt = interval.lo_nt,
            ci95_nt = interval.hi_nt, conformal_source = interval.stratum.source,
            conformal_n = interval.stratum.n)
end
