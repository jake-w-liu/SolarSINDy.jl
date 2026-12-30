# Bind a development wind table to one archive and to every wind column.
# Keep the existing unmarked virtual tables usable without rewriting them.
const WIND_AXIS_MARKER = "wind_axis.toml"
const WIND_AXIS_FILES = ("wind_bin.i64","wind_inputs.f32","wind_names.txt","wind_size.f32",
                         "wind_targets.f32","pressure_targets.f32","wind_last_hour.txt")

function wind_archive_id(store=STORE)
    archive_choice() === :virtual_l1 && !paired_archive(store) && return nothing
    InputStore.ready(store)
    marker = joinpath(store,ARCHIVE_MARKER)
    isfile(marker) && !islink(marker) || error("missing development archive marker")
    return bytes2hex(open(sha256,marker))
end

function wind_manifest(hash,archive)
    io = IOBuffer()
    println(io,"version = 1\naxis = \"",archive_choice(),"\"\narchive_sha256 = \"",archive,"\"\n[sha256]")
    for name in WIND_AXIS_FILES
        println(io,"\"",name,"\" = \"",hash(name),"\"")
    end
    return String(take!(io))
end

function publish_wind_table(folder,archive,entries::Pair...; store=STORE, install=hardlink)
    InputStore.ready(folder)
    archive == wind_archive_id(store) || error("archive changed during table construction")
    if isnothing(archive)
        InputStore.exists(joinpath(folder,WIND_AXIS_MARKER)) && error("marked wind table requires its original archive")
        return InputStore.publish(folder,entries...;install)
    end
    data = Dict{String,Any}(entries)
    Set(keys(data)) == Set(WIND_AXIS_FILES) || error("incomplete marked wind table")
    record = wind_manifest(archive) do name
        x = data[name]
        bytes2hex(sha256(x isa String ? codeunits(x) : reinterpret(UInt8,vec(x))))
    end
    return InputStore.publish(folder,entries...,WIND_AXIS_MARKER=>record;install)
end

function verify_wind_axis(folder,store=STORE; hashes=nothing)
    InputStore.ready(folder)
    marker = joinpath(folder,WIND_AXIS_MARKER)
    archive = wind_archive_id(store)
    if isnothing(archive)
        InputStore.exists(marker) && error("marked wind table requires its original archive")
        return nothing
    end
    isfile(marker) && !islink(marker) || error("missing wind table marker")
    expected = wind_manifest(archive) do name
        path = joinpath(folder,name)
        isfile(path) && !islink(path) || error("missing or linked wind column $name")
        isnothing(hashes) ? bytes2hex(open(sha256,path)) : hashes[abspath(path)]
    end
    expected == read(marker,String) || error("wrong archive or changed wind table")
    InputStore.ready(folder)
    return nothing
end
