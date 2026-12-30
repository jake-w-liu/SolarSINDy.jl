using Test
include(joinpath(@__DIR__,"..","diagnostics","annual_counts.jl"))
@testset "Annual controls and the seven-hour boundary" begin
    @test_throws "BASELINE_ROOT" AnnualCounts.main(String[])
    @test_throws "development" AnnualCounts.inventory("absent";years=2013:2014)
    @test_throws "development" AnnualCounts.inventory("absent";years=[2014,2014])
    withenv("HOLD_SCORES"=>"1") do
        @test_throws "HOLD_SCORES" AnnualCounts.main(["absent"])
    end
    mktempdir() do folder
        function writeannual(run,columns;leads=(1,2,3,4,6,7),year=2019,value=4.)
            dir = mkpath(joinpath(folder,run,"operational","superlearner_rolling"))
            open(joinpath(dir,"learn_year_2019.csv"),"w") do io
                println(io,join(columns,','))
                for k in leads, hour in 16:17
                    println(io,"$year-12-31T$hour:00:00Z,$k,",value,repeat(",1.",length(columns)-3))
                end
            end
        end
        fields = AnnualCounts.FIELDS
        readannual() = AnnualCounts.inventory(folder;years=2019:2019,io=devnull)
        writeannual("A",fields;value=NaN)
        @test_throws "missing full-hour" readannual()
        writeannual("C",fields[1:end-2])
        row = readannual()
        @test row.latest==219143
        @test sum(values(row.counts))==12 && all(isone,values(row.counts))
        @test row.absent[:superlearner_e]==6 && row.absent[:persistence]==0
        @test row.absent[:superlearner_a_floor]==row.absent[:burton_full]==6
        writeannual("C",fields;leads=(1,))
        @test_throws "missing baseline lead" readannual()
        writeannual("C",fields[1:end-3])
        @test_throws "missing comparison" readannual()
        writeannual("C",fields;year=2018)
        @test_throws "wrong annual" readannual()
        writeannual("C",fields;value=Inf)
        @test_throws "infinite reference" readannual()
    end
end
