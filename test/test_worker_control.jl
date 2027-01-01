using Test
include("worker_control.jl")

@testset "Test worker resources and directory claims" begin
    @test TestWorkers.count_jobs(1,3) == 1
    @test TestWorkers.count_jobs(3,3) == 3
    for n in (-1,0,4)
        @test_throws ArgumentError TestWorkers.count_jobs(n,3)
    end
    mktempdir() do dir
        claimed = joinpath(dir,"work folder")
        @test TestWorkers.claim(claimed)
        @test !TestWorkers.claim(claimed)
        conflict = joinpath(dir,"not a directory")
        write(conflict,"intact")
        @test_throws Base.IOError TestWorkers.claim(conflict)
        @test read(conflict,String) == "intact"
        @test_throws Base.IOError TestWorkers.claim(joinpath(dir,"missing","next"))

        runner = joinpath(dir,"worker probe.jl")
        write(runner,"""
        @assert Threads.nthreads(:default) == 1
        @assert length(ARGS) == 2 && ARGS[1] == "--share" && isdir(ARGS[2])
        @assert isfile(Base.active_project())
        print(Base.JLOptions().heap_size_hint)
        """)
        launch(;kw...) = TestWorkers.command(runner,claimed;kw...)
        flags(cmd) = filter(a->startswith(a,"--heap-size-hint="),cmd.exec)
        @test isempty(flags(launch(hint=0,environment="")))
        @test flags(launch(hint=0,environment="25%")) == ["--heap-size-hint=25%"]
        @test flags(launch(hint=0,environment="256M --threads=8")) == ["--heap-size-hint=256M --threads=8"]
        explicit = launch(hint=UInt64(517)*1024^2,environment="256M")
        @test flags(explicit) == ["--heap-size-hint=542113792"]
        @test parse(UInt64,read(explicit,String)) == 517*1024^2
        @test parse(UInt64,read(launch(hint=0,environment="768M"),String)) == 768*1024^2
    end
end
