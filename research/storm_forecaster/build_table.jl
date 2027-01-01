# Writes the training and test tables of the storm forecaster.
#
#   build_table.jl wind    OUT               inputs and targets of the wind continuation
#   build_table.jl targets OUT               times of issue and the Dst of the next seven hours
#   build_table.jl main    RUN               inputs of the corrections and equation runs, from the files of the run folder: equation
#                                            (coefficients), driver.f32 and pressure.f32 (predicted wind of every row), wind_spread.txt (its distribution)
#
# For the rows marked in served.u8 the packaged wind models hold, because all of their parts left these rows out. There the predicted wind is made
# anew from wind.trees and pressure.trees as in the service. The rounded values of the files would move a few inputs across the limit of a tree.
#
# One row is one time of issue. Rows of kind 0 have all data. In the other rows data are lost on purpose, so
# that the trees learn what to do then. Everything is written as raw little-endian arrays, one row after
# the other, with the names of the columns in text files.
include(joinpath(@__DIR__, "build_table_core.jl"))

include(joinpath(@__DIR__, "table_rows.jl")); include(joinpath(@__DIR__, "received_view.jl"))

"Workspace that also records the names of the inputs."
function naming_workspace(); ws = SF.Workspace(SF.naming_writer(), SF.naming_writer()); fill!(ws.hours, 1.0); return ws; end

# One row each. Every variable of a row lives in these functions, so that the threads share nothing but the arrays they write.
function wind_row!(X, size, W, P, i, ws, h, q, wind_run, issue, known, driver, root_pressure, scales=nothing)
    state = SF.prepare!(ws, h, q, wind_run, issue, known)
    @views X[:, i] .= ws.wind_inputs.values[1:Base.size(X, 1)]
    # The service starts the continuation at the newest *available* field bin, which
    # can precede the allowed cutoff by hours. With no such bin there is no label.
    size[i] = state.size; j = state.known.field
    if !isnothing(scales)
        scales[1,i] = state.size
        scales[2,i] = SF.measured_pressure(ws.window)
    end
    hour(x, k) = 0 < j && j + 12k <= length(x) ? SF.trailing_mean(x, 12, 0, 0.5, j + 12k) : NaN
    for k in 1:7; W[k, i] = hour(driver, k); P[k, i] = hour(root_pressure, k); end
    return j
end
target_row!(Y, i, h, issue) = for k in 1:7; Y[k, i] = SF.rolling_hour(h, issue + 60k; least=10); end
function main_row!(X, R, S, O, level, i, ws, h, q, wind_run, issue, known, W, P, served, wind_models, spread)
    state = SF.prepare!(ws, h, q, wind_run, issue, known)
    if served[i] == 0x01
        SF.predict_wind!(ws, wind_models, state)
    else
        @views ws.hours .= W[:, i]
        @views ws.pressures .= P[:, i]
    end
    SF.main_inputs!(ws, h, q, wind_run, state, spread)
    @views X[:, i] .= ws.inputs.values[1:Base.size(X, 1)]
    @views R[:, i] .= ws.runs.base
    @views S[:, i] .= ws.runs.spread
    @views O[:, i] .= ws.second
    level[i] = state.level
    return nothing
end

# V*Bs and the square root of the pressure of the wind that was measured later, from the archive or, in its gaps, from the received data
pick(a, b) = [isfinite(x) ? x : y for (x, y) in zip(a, b)]
"Closes gaps of up to two hours with the last value before them."
function hold_two_hours!(x)
    age = 10^6; last = NaN
    for j in eachindex(x); if isfinite(x[j]); last = x[j]; age = 0; else; age += 1; age <= 24 && (x[j] = last); end; end
    return x
end
later_driver(h, received) = hold_two_hours!(pick(h.v, received.v)) .* max.(-pick(h.bz, received.bz), 0) .* 1e-3
later_root_pressure(h, received) = sqrt.(hold_two_hours!(pick(h.p, received.p)))

function main(stage, out)
    stage in ("wind", "targets", "main") || error("expected wind, targets or main")
    InputStore.ready(out)
    stage == "targets" && verify_target_destination(out)
    boundary = string(allow_post2019() ? typemax(Int) : FIRST_TEST_HOUR - 1)
    archive = stage == "wind" ? wind_archive_id() : nothing
    # Only the preliminary, station-independent tables may omit the estimates.
    preliminary = stage != "main" && get(ENV, "STORM_ANY_START_ROWS", "0") == "1"
    estimates = preliminary ? nothing : read_estimates()
    rows = preliminary ? table_rows() : table_rows(estimates)
    h = table_history(rows)
    received = received_history(h, estimates); H = (h, received.late)
    n = length(rows); mkpath(out); t0 = time(); naming = naming_workspace(); names = String[]
    # Preserve deterministic row IDs in both scopes. Unreleased rows never
    # receive a target or forecast. Rebuild all tables after release.
    active = allow_post2019() ? eachindex(rows) : findall(r -> last_target_hour(r.issue) < FIRST_TEST_HOUR, rows)
    if stage == "wind"
        q = SF.DEFAULT_EQUATION; runs = map(x -> SF.WindRun(q, x), H); SF.prepare!(naming, h, q, runs[1], rows[1].issue, rows[1].known); names = naming.wind_inputs.names
        X = fill(NaN32, length(names), n); wind_bin = zeros(Int64, n); vb = fill(NaN32, n); W = fill(NaN32, 7, n); P = fill(NaN32, 7, n)
        scales = fill(NaN,2,n)
        driver = later_driver(h, received.late); root_pressure = later_root_pressure(h, received.late)
        each_row((ws, _, a) -> (i = active[a]; r = rows[i]; c = r.view + 1; wind_bin[i] = wind_row!(X, vb, W, P, i, ws, H[c], q, runs[c], r.issue, r.known, driver, root_pressure, scales)), length(active))
        publish_wind_table(out, archive, "wind_bin.i64"=>wind_bin, "wind_inputs.f32"=>X,
            "wind_names.txt"=>join(names,'\n'), "wind_size.f32"=>vb,
            "wind_targets.f32"=>W, "pressure_targets.f32"=>P, "wind_last_hour.txt"=>boundary;scales)
    elseif stage == "targets"
        # the received view is judged on the values that users saw, in the version of the time of issue
        shown = shown_dst(h); early, late = StormHistory(h, shown.early), StormHistory(h, shown.late); Y = fill(NaN32, 7, n)
        each_row((_, _, a) -> (i = active[a]; r = rows[i]; target_row!(Y, i, r.view == 0 ? h : is_early(h, r.issue) ? early : late, r.issue)), length(active))
        # In the received view this is when the last quick-look value became available.
        arrived = [r.kind == TableRows.dst_late ? r.moment - 60r.late : r.moment for r in rows]
        marker = StationReceipt.target_marker(REALTIME_STORE,SHOWN_STORE,out,Y,STORE)
        InputStore.publish(out, "targets.f32"=>Y, "issues.i64"=>[r.issue for r in rows],
            "known_hours.i64"=>[r.known.hour for r in rows], "kinds.i8"=>[Int8(Int(r.kind)) for r in rows],
            "views.i8"=>[r.view for r in rows], "arrived.i64"=>arrived, "targets_last_hour.txt"=>boundary, marker...)
    else
        q = SF.StormEquation(parse.(Float64, split(read(joinpath(out, "equation"), String), ','))...); runs = map(x -> SF.WindRun(q, x), H); W = reshape(collect(reinterpret(Float32, read(joinpath(out, "driver.f32")))), 7, n); spread = SF.read_wind_spread(joinpath(out, "wind_spread.txt"))
        P = reshape(collect(reinterpret(Float32, read(joinpath(out, "pressure.f32")))), 7, n); served = read(joinpath(out, "served.u8")); length(served) == n || error("served.u8 does not belong to these rows")
        trees(name) = SF.read_ensembles(joinpath(out, "$name.trees"), name, SF.FORECAST_HOURS); none = SF.equation_only_model(q)
        wind_models = SF.StormModel(none.identity, q, trees("wind"), trees("pressure"), nothing, none.corrections, none.second, none.quantiles, none.probabilities, none.widening, none.tail)
        SF.main_inputs!(naming, h, q, runs[1], SF.prepare!(naming, h, q, runs[1], rows[1].issue, rows[1].known)); names = naming.inputs.names
        X = fill(NaN32, length(names), n); R = fill(NaN32, 8, n); S = fill(NaN32, 8, n); O = fill(NaN32, 8, n); level = fill(NaN32, n)
        each_row((ws, v, a) -> (i = active[a]; r = rows[i]; main_row!(X, R, S, O, level, i, ws, r.view == 0 ? h : seen_by!(v, r), q, runs[r.view+1], r.issue, r.known, W, P, served, wind_models, spread)), length(active); state=() -> ReceivedView(received, estimates))
        InputStore.publish(out, "inputs.f32"=>X, "names.txt"=>join(names,'\n'),
            "base.f32"=>R, "spread.f32"=>S, "second.f32"=>O, "level.f32"=>level,
            "main_last_hour.txt"=>boundary)
    end
    @printf("%s: %d eligible of %d rows%s in %.0f s\n", stage, length(active), n, isempty(names) ? "" : " with $(length(names)) inputs", time() - t0)
end
abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS...)
