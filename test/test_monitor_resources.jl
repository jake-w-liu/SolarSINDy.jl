module MonitorResourceTests
using Test

@static if Sys.iswindows()
    # GetProcessHandleCount includes every handle in the process. Run
    # these exact checks outside the worker shared with servers, timers
    # and unrelated finalizers. An assertion failure exits nonzero.
    script = joinpath(@__DIR__, "monitor_resource_measurements.jl")
    cmd = `$(Base.julia_cmd()) --startup-file=no --threads=1 --check-bounds=yes --project=@stdlib $script`
    @testset "Windows process resource checks" begin
        @test success(run(ignorestatus(cmd)))
    end
else
    include("monitor_resource_measurements.jl")
end
end
