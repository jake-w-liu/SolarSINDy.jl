module TestWorkers

"Build the command for one test worker, preserving the parent's heap hint."
function command(runner, folder; project=Base.active_project(),
                 hint=Base.JLOptions().heap_size_hint,
                 environment=get(ENV,"JULIA_HEAP_SIZE_HINT",""))
    # Base.julia_cmd() does not forward --heap-size-hint. A command-line
    # hint takes precedence over the environment. Julia parses suffixes
    # and percentages in the latter when it starts the child.
    value = iszero(hint) ? environment : string(hint)
    option = isempty(value) ? String[] : ["--heap-size-hint=$value"]
    return `$(Base.julia_cmd()) --threads=1 $option --project=$project $runner --share $folder`
end

"Claim a test directory. Only a directory created by another worker is a normal collision."
function claim(folder)
    try
        mkdir(folder)
    catch e
        e isa Base.IOError && e.code == Base.UV_EEXIST && isdir(folder) && !islink(folder) || rethrow()
        return false
    end
    return true
end

function count_jobs(requested, files)
    1 <= requested <= files || throw(ArgumentError("SOLARSINDY_TEST_JOBS must be between 1 and $files"))
    return requested
end

end
