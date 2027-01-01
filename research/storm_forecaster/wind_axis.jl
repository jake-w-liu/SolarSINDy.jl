# Bind a development wind table to one archive and to every wind column.
# Keep the existing unmarked virtual tables usable without rewriting them.
const WIND_AXIS_MARKER = "wind_axis.toml"
const WIND_SCALE_FILES = ("wind_scales.toml","wind_scales.f64")
const WIND_AXIS_FILES = ("wind_bin.i64","wind_inputs.f32","wind_names.txt","wind_size.f32",
                         "wind_targets.f32","pressure_targets.f32","wind_last_hour.txt")

function wind_archive_id(store=STORE)
    archive_choice() === :virtual_l1 && !paired_archive(store) && return nothing
    InputStore.ready(store)
    marker = joinpath(store,ARCHIVE_MARKER)
    isfile(marker) && !islink(marker) || error("missing development archive marker")
    return bytes2hex(open(sha256,marker))
end

function wind_manifest(hash,archive;precise=false)
    io = IOBuffer()
    version = precise ? 2 : 1
    println(io,"version = $version\naxis = \"",archive_choice(),"\"\narchive_sha256 = \"",archive,"\"\n[sha256]")
    names = precise ? (WIND_AXIS_FILES...,first(WIND_SCALE_FILES)) : WIND_AXIS_FILES
    for name in names
        println(io,"\"",name,"\" = \"",hash(name),"\"")
    end
    return String(take!(io))
end

function wind_scale_manifest(hash)
    io = IOBuffer()
    println(io,"version = 1\ncolumns = [\"vb_now\", \"p_now\"]\n[sha256]")
    for name in (WIND_AXIS_FILES...,last(WIND_SCALE_FILES))
        println(io,"\"",name,"\" = \"",hash(name),"\"")
    end
    return String(take!(io))
end

function wind_scale_group(folder)
    InputStore.ready(folder)
    present = map(name -> InputStore.exists(joinpath(folder,name)),WIND_SCALE_FILES)
    all(present) || !any(present) || error("incomplete wind scale group")
    return (;exact=all(present),names=WIND_SCALE_FILES)
end

function check_wind_scales(values,names,X,vb)
    n = length(vb)
    eltype(values) === Float64 && size(values)==(2,n) && size(X)==(length(names),n) ||
        error("misaligned wind scales")
    iv = only(findall(==("vb_now"),names))
    ip = only(findall(==("p_now"),names))
    upper = SF.VALID_RANGE[5][2]*SF.VALID_RANGE[4][2]*1e-3
    for i in 1:n
        v,p = values[1,i],values[2,i]
        (isnan(v) || 0 < v <= upper) && (isnan(p) || 0 <= p <= SF.PRESSURE_MAXIMUM_NPA) ||
            error("unsupported wind measurement at row $i")
        isequal(Float32(v),vb[i]) && isequal(Float32(v),X[iv,i]) &&
            isequal(Float32(p),X[ip,i]) || error("wind scales disagree with row $i")
    end
    return nothing
end

function publish_wind_table(folder,archive,entries::Pair...; scales=nothing, store=STORE, install=hardlink)
    InputStore.ready(folder)
    archive == wind_archive_id(store) || error("archive changed during table construction")
    if isnothing(archive)
        InputStore.exists(joinpath(folder,WIND_AXIS_MARKER)) && error("marked wind table requires its original archive")
    end
    saved = wind_scale_group(folder)
    saved.exact && isnothing(scales) && error("cannot mix precise and legacy wind scales")
    data = Dict{String,Any}(entries)
    if !isnothing(archive) || !isnothing(scales)
        Set(keys(data)) == Set(WIND_AXIS_FILES) || error("incomplete marked wind table")
    end
    hashes = Dict{String,String}()
    function hash(name)
        return get!(hashes,name) do
            x = data[name]
            bytes2hex(sha256(x isa String ? codeunits(x) : reinterpret(UInt8,vec(x))))
        end
    end
    if !isnothing(scales)
        length(data["wind_bin.i64"]) == length(data["wind_size.f32"]) || error("misaligned wind bins")
        check_wind_scales(scales,split(data["wind_names.txt"],'\n'),data["wind_inputs.f32"],data["wind_size.f32"])
        marker,file = WIND_SCALE_FILES
        data[file] = scales
        data[marker] = wind_scale_manifest(hash)
        entries = (entries...,file=>scales,marker=>data[marker])
    end
    if !isnothing(archive)
        record = wind_manifest(hash,archive;precise=!isnothing(scales))
        entries = (entries...,WIND_AXIS_MARKER=>record)
    end
    return InputStore.publish(folder,entries...;install)
end

function verify_wind_axis(folder,store=STORE; hashes=nothing, details=false)
    InputStore.ready(folder)
    marker = joinpath(folder,WIND_AXIS_MARKER)
    archive = wind_archive_id(store)
    scales = wind_scale_group(folder)
    cache = Dict{String,String}()
    function hash(name)
        return get!(cache,name) do
            path = joinpath(folder,name)
            isfile(path) && !islink(path) || error("missing or linked wind column $name")
            isnothing(hashes) ? bytes2hex(open(sha256,path)) : hashes[abspath(path)]
        end
    end
    if isnothing(archive)
        InputStore.exists(marker) && error("marked wind table requires its original archive")
    else
        isfile(marker) && !islink(marker) || error("missing wind table marker")
        wind_manifest(hash,archive;precise=scales.exact)==read(marker,String) ||
            error("wrong archive or changed wind table")
    end
    if scales.exact
        record = joinpath(folder,first(scales.names))
        bytes = filesize(joinpath(folder,"wind_bin.i64"))
        bytes > 0 && bytes % 8 == 0 && filesize(joinpath(folder,last(scales.names))) == 2bytes ||
            error("wrong length for wind scales")
        isfile(record) && !islink(record) && wind_scale_manifest(hash)==read(record,String) ||
            error("invalid precision record or changed wind scales")
    end
    InputStore.ready(folder)
    return details ? scales : nothing
end

# Targets can be written before or after wind. Check a pre-existing
# wind group before adding any files to its folder.
function verify_target_destination(folder,store=STORE)
    names = (WIND_AXIS_MARKER,WIND_AXIS_FILES...,WIND_SCALE_FILES...)
    any(name -> InputStore.exists(joinpath(folder,name)),names) || return nothing
    return verify_wind_axis(folder,store)
end
