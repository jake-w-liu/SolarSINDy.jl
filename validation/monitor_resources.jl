# The live monitor soak and the isolated resource tests use the same counters.
@static if Sys.iswindows()
    # Win32 PROCESS_MEMORY_COUNTERS: DWORD fields followed by SIZE_T fields.
    # WorkingSetSize is the current resident footprint, not the lifetime peak.
    struct _WindowsMemoryCounters
        cb::UInt32
        page_faults::UInt32
        peak_working_set::UInt
        working_set::UInt
        quota_peak_paged::UInt
        quota_paged::UInt
        quota_peak_nonpaged::UInt
        quota_nonpaged::UInt
        pagefile::UInt
        peak_pagefile::UInt
    end
    _current_process_handle() =
        ccall((:GetCurrentProcess, "kernel32"), Ptr{Cvoid}, ())
end

function _rss_bytes()
    @static if Sys.iswindows()
        size = UInt32(sizeof(_WindowsMemoryCounters))
        counters = Ref(_WindowsMemoryCounters(size, 0, 0, 0, 0, 0, 0, 0, 0, 0))
        ok = ccall((:GetProcessMemoryInfo, "psapi"), Cint,
                   (Ptr{Cvoid}, Ref{_WindowsMemoryCounters}, UInt32),
                   _current_process_handle(), counters, size)
        ok != 0 || error("GetProcessMemoryInfo failed during resource audit")
        return Int(counters[].working_set)
    end
    try
        return 1024 * parse(Int, strip(read(`ps -o rss= -p $(getpid())`, String)))
    catch
        return missing
    end
end

isdefined(@__MODULE__, :_kernel_handle_count) || include(joinpath(@__DIR__, "monitor_windows_resources.jl"))

function _fd_count()
    @static if Sys.iswindows()
        return _windows_file_handle_count()
    end
    path = isdir("/proc/$(getpid())/fd") ? "/proc/$(getpid())/fd" : "/dev/fd"
    return length(readdir(path))
end
