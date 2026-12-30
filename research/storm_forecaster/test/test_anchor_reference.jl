using Test, Dates
include("anchor_reference.jl")
@testset "First-week hourly anchors" begin
    @test_throws "ARCHIVE_STORE" AnchorReference.main(["only-one-folder"])
    withenv("HOLD_SCORES"=>"1") do
        @test_throws "HOLD_SCORES" AnchorReference.check("absent","absent")
    end
    mktempdir() do home
        archive = mkdir(joinpath(home,"archive"))
        path = joinpath(archive,"history.bin")
        write(path,"166559")
        write(joinpath(archive,"10.f64"),Float64.(0:168))
        function annual(run;count=168,shift=0,gap=0,offset=0)
            folder = mkpath(joinpath(home,run,"operational","superlearner_rolling"))
            open(joinpath(folder,"learn_year_2014.csv"),"w") do file
                println(file,"issue_time_utc,model_step_hours,latest_dst_nt")
                for j in 1:count
                    t = DateTime(2014)+Hour(j-1+(j==37 ? gap : 0))+Minute(offset)
                    println(file,t,"Z,2,-999")
                    println(file,t,"Z,1,",j+shift)
                end
            end
        end
        check() = AnchorReference.check(archive,home;io=devnull)
        annual("A")
        @test_throws "missing full-hour" check()
        annual("C")
        @test check()==map(r->(;run=r,count=168,current=168,previous=0),("A","C"))
        annual("C";shift=-1)
        @test_throws "mismatched hourly" check()
        annual("C";count=167)
        @test_throws "mismatched hourly" check()
        annual("C";gap=-1)
        @test_throws "consecutive" check()
        annual("C";offset=5)
        @test_throws "whole UTC" check()
        annual("C")
        write(path,"166560")
        @test_throws "missing archive" check()
        write(path,"166559")
        write(joinpath(archive,"10.f64"),fill(1.,169))
        @test_throws "mismatched hourly" check()
    end
end
