# The measured-axis archive is built separately. Historical unmarked
# stores are read only under the original virtual-L1 convention.
using SHA: sha256
const ARCHIVE_MARKER = "archive_axis.toml"
const ARCHIVE_TIMING = "omni_timing.i32"
const ARCHIVE_REFERENCE = "measured_reference.toml"
paired_archive(folder) = InputStore.exists(joinpath(folder,ARCHIVE_REFERENCE))
const ARCHIVE_FILES = (ntuple(k -> "$k.f64",10)...,"history.bin")

function archive_choice()
    name = get(ENV,"STORM_ARCHIVE_AXIS","virtual_l1")
    name in ("virtual_l1","measured") || throw(ArgumentError("expected STORM_ARCHIVE_AXIS=virtual_l1 or measured"))
    name == "measured" && allow_post2019() && error("the measured archive requires a sealed later period")
    return Symbol(name)
end

function archive_manifest(hash,axis;paired=false)
    names = axis === :measured ? (ARCHIVE_FILES...,ARCHIVE_TIMING) :
            paired ? (ARCHIVE_FILES...,ARCHIVE_REFERENCE) : ARCHIVE_FILES
    io = IOBuffer()
    println(io,"version = 1\naxis = \"",axis,"\"\norigin = \"1995-01-01T00:00:00\"\n[sha256]")
    for name in names
        println(io,"\"",name,"\" = \"",bytes2hex(hash(name)),"\"")
    end
    return String(take!(io))
end

# Historical stores may extend beyond the development period. Their wind
# and hourly records must both reach the requested cutoff.
function virtual_span(bins,first_hour,n,hours)
    bins % 12 == 0 && 0 < hours <= bins ÷ 12 && first_hour <= 0 && first_hour+n >= hours ||
        error("incomplete virtual L1 archive for the requested period")
    return nothing
end

function verify_virtual_span(folder,hours)
    first = joinpath(folder,"history.bin")
    isfile(first) || error("missing archive history at $folder")
    offset = tryparse(Int,strip(read(first,String)))
    isnothing(offset) && error("invalid archive hour offset")
    files = ntuple(i -> joinpath(folder,"$i.f64"),10)
    all(isfile,files) || error("missing archive column")
    n = filesize(files[1])
    dst = filesize(files[10])
    n%8 == dst%8 == 0 && all(i -> filesize(files[i]) == n,2:9) ||
        error("inconsistent virtual archive lengths")
    return virtual_span(n÷8,offset,dst÷8,hours)
end

function measured_span(bins,first_hour,n,hours)
    0 < hours <= FIRST_TEST_HOUR && bins == 12hours && first_hour <= 0 && first_hour + n == hours ||
        error("incomplete measured archive for the requested period")
    return nothing
end

function verify_archive_axis(folder,axis=archive_choice(); hours=nothing)
    axis in (:virtual_l1,:measured) || throw(ArgumentError("unknown archive axis"))
    InputStore.ready(folder)
    marker = joinpath(folder,ARCHIVE_MARKER)
    timing = joinpath(folder,ARCHIVE_TIMING)
    paired = paired_archive(folder)
    paired && (axis !== :virtual_l1 || allow_post2019()) &&
        error("a paired virtual archive requires virtual L1 mode with the later period sealed")
    axis === :virtual_l1 && !isnothing(hours) && verify_virtual_span(folder,hours)
    if !InputStore.exists(marker)
        axis === :virtual_l1 && !paired && !InputStore.exists(timing) && return nothing
        error("missing archive axis marker at $folder")
    end
    isfile(marker) && !islink(marker) || error("invalid archive axis marker at $folder")
    axis === :virtual_l1 && InputStore.exists(timing) && error("measured timing table in virtual L1 store $folder")
    expected = archive_manifest(axis;paired) do name
        path = joinpath(folder,name)
        isfile(path) && !islink(path) || error("missing or linked archive file $path")
        open(sha256,path)
    end
    read(marker,String) == expected || error("wrong axis or changed archive files at $folder")
    if (axis === :measured || paired) && !isnothing(hours)
        bytes(i) = filesize(joinpath(folder,"$i.f64"))
        offset = parse(Int,read(joinpath(folder,"history.bin"),String))
        measured_span(bytes(9) ÷ 8,offset,bytes(10) ÷ 8,hours)
        all(i -> bytes(i) == 8*12hours,1:9) && bytes(10)%8 == 0 && (paired || filesize(timing) == 36*12hours) ||
            error("wrong archive or timing record length")
    end
    return nothing
end

function archive_entries(h,clock;reference=nothing)
    h.origin == DateTime(1995) || error("the archive must start in 1995")
    fields = (h.bx,h.by,h.bz.data,h.b.data,h.v.data,h.n,h.t,h.p.data,h.index,h.dst,string(h.first_hour))
    entries = Dict{String,Any}(zip(ARCHIVE_FILES,fields))
    axis = isnothing(clock) ? :virtual_l1 : :measured
    if axis === :measured
        clock isa Matrix{Int32} && size(clock)==(9,length(h.bx)) || error("invalid OMNI timing table")
        entries[ARCHIVE_TIMING] = clock
    elseif !isnothing(reference)
        entries[ARCHIVE_REFERENCE] = reference
    end
    entries[ARCHIVE_MARKER] = archive_manifest(axis;paired=!isnothing(reference)) do name
        x = entries[name]
        sha256(x isa String ? codeunits(x) : reinterpret(UInt8,vec(x)))
    end
    return entries
end

function publish_archive(folder,h,clock=nothing;reference=nothing)
    isnothing(clock) || isnothing(reference) || error("mixed measured and virtual archive")
    InputStore.exists(joinpath(folder,ARCHIVE_TIMING)) && error("found measured timing table at $folder")
    paired_archive(folder) && error("found paired archive at $folder")
    entries = archive_entries(h,clock;reference)
    InputStore.publish(folder,collect(pairs(entries))...;fresh=true)
    return nothing
end

function build_measured_archive(source,folder,last_year=2019)
    1995 <= last_year <= 2019 || throw(ArgumentError("expected a development year from 1995 through 2019"))
    InputStore.exists(folder) && (!isdir(folder) || islink(folder) || !isempty(readdir(folder))) &&
        error("choose a new or empty folder for the measured archive")
    h,clock = archive_data(source,1995,last_year,:measured,true)
    hours = 24 * Dates.value(Date(last_year+1)-Date(1995))
    measured_span(length(h.index),h.first_hour,length(h.dst),hours)
    publish_archive(folder,h,clock)
    return nothing
end

# Both projections use the same rows. Require the measured projection,
# including its timing table, to reproduce every reference checksum.
function build_virtual_archive(source,measured,folder,last_year=2019)
    1995 <= last_year <= 2019 || throw(ArgumentError("expected a development year from 1995 through 2019"))
    allow_post2019() && error("paired control requires a sealed later period")
    InputStore.exists(folder) && (!isdir(folder) || islink(folder) || !isempty(readdir(folder))) &&
        error("choose a new or empty folder for the paired archive")
    hours = 24 * Dates.value(Date(last_year+1)-Date(1995))
    verify_archive_axis(measured,:measured;hours)
    reference = read(joinpath(measured,ARCHIVE_MARKER),String)
    function compare(h,clock)
        archive_entries(h,clock)[ARCHIVE_MARKER] == reference ||
            error("the raw prefix does not reproduce the measured archive")
    end
    h,_ = archive_data(source,1995,last_year,:virtual_l1,true;verify_reference=compare)
    measured_span(length(h.index),h.first_hour,length(h.dst),hours)
    publish_archive(folder,h;reference)
    return nothing
end

# Historical tables can have a shorter schedule. Cover every active
# target and both split bounds, including the last training horizon.
function required_archive_hours(final,split=nothing;store=STORE)
    (archive_choice() === :measured || paired_archive(store)) && return FIRST_TEST_HOUR
    stop = allow_post2019() ? typemax(Int) : FIRST_TEST_HOUR
    last = isnothing(split) ? -1 : max(split["train"][2]+SF.FORECAST_HOURS,split["test"][2])
    for hour in final
        0 <= hour < stop && (last = max(last,hour))
    end
    0 <= last < stop || error("no valid archive interval")
    return last+1
end

function table_history(rows)
    hours = required_archive_hours(last_target_hour(r.issue) for r in rows)
    return stored_history(;hours)
end
