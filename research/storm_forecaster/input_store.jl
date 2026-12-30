"""
Write a complete group of forecast inputs to a new or empty destination.
An identical group may be replayed. Incomplete or differing files are left
intact. A writer stopped before completion leaves a marker that readers reject.
"""
module InputStore

using SHA: sha256

const MARKER = ".inputs-pending"
exists(file) = ispath(file) || islink(file)

function ready(folder)
    exists(joinpath(folder,MARKER)) &&
        error("input store busy or interrupted at $folder, use a fresh folder if the writer stopped")
    return nothing
end

function same(a,b)
    isfile(a) && !islink(a) && filesize(a)==filesize(b) &&
        open(sha256,a)==open(sha256,b)
end

function stage(path,values,writer)
    written = open(path,"w") do io
        n = writer(io,values)
        flush(io)
        return n
    end
    written==sizeof(values)==filesize(path) || error("short write for $path")
end

function publish(folder, entries::Pair...; writer=write, install=hardlink, fresh=false)
    names = first.(entries)
    !isempty(entries) && allunique(names) && all(k->occursin(r"\A[A-Za-z0-9][A-Za-z0-9_.-]*\z",k),names) ||
        throw(ArgumentError("expected distinct input filenames"))
    dest = abspath(folder)
    islink(dest) && error("linked output folder $dest")
    mkpath(dest)
    ready(dest)
    # mkdir excludes another writer. Never clean a marker we failed to acquire.
    lock = mkdir(joinpath(dest,MARKER))
    files = joinpath.(Ref(dest),names)
    parts = joinpath.(Ref(lock),names)
    linked = Int[]
    cleanup = true
    try
        present = exists.(files)
        if any(present) && (fresh || !all(present))
            error("existing or incomplete inputs in $dest, use a new folder")
        end
        for (i,pair) in pairs(entries)
            stage(parts[i],last(pair),writer)
        end
        if all(present)
            all(i->same(files[i],parts[i]),eachindex(files)) ||
                error("different or linked inputs in $dest, use a new folder")
        else
            # Hard links on the same volume make publication exclusive.
            # A concurrent creator cannot be overwritten by a rename.
            for i in eachindex(files)
                install(parts[i],files[i])
                push!(linked,i)
            end
        end
    catch
        # Preserve the marker on any rollback failure. Only undo links
        # created here and still pointing at our own staged files.
        cleanup = false
        for i in reverse(linked)
            if exists(files[i])
                !islink(files[i]) && samefile(files[i],parts[i]) ||
                    error("input changed during rollback at $(files[i])")
                rm(files[i])
            end
        end
        cleanup = true
        rethrow()
    finally
        if cleanup
            for path in parts
                isfile(path) && !islink(path) && rm(path)
            end
            rm(lock)
        end
    end
    return nothing
end
end
