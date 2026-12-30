# Shared by the research scripts: the module, the archive reader and the stored history.
include(joinpath(@__DIR__, "..", "..", "src", "storm_forecaster", "StormForecaster.jl")); using .StormForecaster
const SF = StormForecaster
for n in (:StormHistory, :L1_DISTANCE_RE, :BOW_SHOCK_DISTANCE_RE, :EARTH_RADIUS_KM); @eval const $n = SF.$n; end
include(joinpath(@__DIR__, "archive.jl"))
include(joinpath(@__DIR__, "input_store.jl"))
using Random, Printf, LinearAlgebra

const STORE = get(ENV, "STORM_ARCHIVE_STORE", joinpath(get(ENV, "STORM_HOME", pwd()), "archive"))
# Assessment is limited to development data until the frozen protocol is released.
allow_post2019() = get(ENV, "STORM_ALLOW_POST2019", "0") == "1"
hold_scores() = get(ENV, "HOLD_SCORES", "0") == "1"
const FIRST_TEST_HOUR = Dates.value(Date(2020) - Date(1995)) * 24
last_target_hour(issue) = cld(issue, 60) + SF.FORECAST_HOURS - 1
within_scope(issue) = last_target_hour(issue) < FIRST_TEST_HOUR || allow_post2019()
function require_assessment(last_hour)
    hold_scores() && error("HOLD_SCORES=1 disables assessment")
    last_hour < FIRST_TEST_HOUR || allow_post2019() || error("post-2019 assessment is sealed")
    return nothing
end

include(joinpath(@__DIR__,"archive_store.jl"))
include(joinpath(@__DIR__,"wind_axis.jl"))

# Run selection must happen before dereferencing any stored evaluation output.
function stored_history(;store=STORE,axis=archive_choice(),hours=FIRST_TEST_HOUR)
    # Only first use of an empty virtual store can precede the archive.
    create = axis === :virtual_l1 && !InputStore.exists(joinpath(store,"history.bin"))
    verify_archive_axis(store,axis;hours=create ? nothing : hours)
    if !isfile(joinpath(store,"history.bin"))
        axis === :virtual_l1 || error("build the measured archive in a separate folder first")
        found = filter(name -> InputStore.exists(joinpath(store,name)), ARCHIVE_FILES)
        isempty(found) || error("$store holds $(join(found, ", ")) but no history.bin, so it is not the store of the archive. Nothing was written.")
        h = read_archive(get(ENV,"STORM_ARCHIVE",joinpath(get(ENV,"STORM_HOME",pwd()),"omni")),1995,2026)
        isnothing(hours) || virtual_span(length(h.index),h.first_hour,length(h.dst),hours)
        publish_archive(store,h)
        return h
    end
    column(k) = collect(reinterpret(Float64,read(joinpath(store,"$k.f64"))))
    return StormHistory(DateTime(1995),(column(k) for k in 1:9)...,parse(Int,read(joinpath(store,"history.bin"),String)),column(10))
end

"Runs `work(workspace, state, i)` for all rows; each task has its own workspace and state and takes the next free block of rows."
function each_row(work, n; state=() -> nothing)
    next = Threads.Atomic{Int}(1); block = 2000
    @sync for _ in 1:Threads.nthreads()
        Threads.@spawn begin
            ws = SF.Workspace(); own = state()
            while true
                first = Threads.atomic_add!(next, block); first > n && break
                for i in first:min(first + block - 1, n); work(ws, own, i); end
            end
        end
    end
end
