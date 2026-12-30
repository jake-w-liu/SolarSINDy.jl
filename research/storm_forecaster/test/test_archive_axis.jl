module ArchiveAxisTests
using Test, Dates
include(joinpath(@__DIR__, "..", "build_table_core.jl"))
function fixture(folder)
    open(joinpath(folder, "omni_5min1995.asc"), "w") do io
        for j in 1:24
            row = fill(1.0,42)
            row[1:4] = [1995,1,div(j-1,12),mod(j-1,12)*5]
            row[5:13] = [60,60,8,7,13,0,17,1.25,300]
            row[14:19] = [80,j,2,3,4,-j]
            row[22] = 400
            row[26:28] = [4,80000,1.5]
            row[32] = 42
            row[42] = -80+j
            j==2 && (row[10]=301)
            j==3 && (row[10]=-1)
            j in 5:7 && (row[10]=999999)
            j==8 && (row[10]=-300)
            j==24 && (row[10]=-301)
            println(io,join(row," "))
        end
    end
    open(joinpath(folder, "omni2_all_years.dat"), "w") do io
        for j=0:1
            row=fill(1,41)
            row[1:3]=[1995,1,j]
            row[41]=-80+j
            println(io,join(row," "))
        end
    end
end
@testset "Measured and simulated archive axes" begin
    mktempdir() do root
        fixture(root)
        a=read_archive(root,1995,1995)
        b=read_archive(root,1995,1995;axis=:virtual_l1)
        c=read_archive(root,1995,1995;axis=:measured)
        @test isequal(a.bx,b.bx)
        @test !isequal(a.bx,c.bx)
        @test a.origin==b.origin==c.origin==DateTime(1995)
        @test a.index==b.index==c.index==collect(-79.:-56.)
        @test a.dst==b.dst==c.dst==[-80.,-79.]
        @test c.bx[1:6]==[1.5,1.5,1.5,3.5,3.5,3.5]
        @test all(isnan,c.bx[7:8])
        @test c.bx[9]==8.5 && c.bx[24]==23.
        @test_throws ArgumentError read_archive(root,1995,1995;axis=:guess)
        @test_throws ArgumentError read_archive(root,1995,2020;axis=:measured)
        @test_throws ArgumentError read_archive(root,1994,1995;axis=:measured)
    end
end
@testset "A measurement is never rounded to an earlier bin" begin
    for lag in (-601,-600,-599,-301,-300,-299,-1,0,1,299,300,301,599,600,601)
        j=measurement_bin(100,Float64(lag))
        elapsed=30000-lag
        @test 300(j-1)<elapsed<=300j
    end
    for lag in (NaN,Inf,-Inf,999999.,floatmax(),-floatmax())
        @test measurement_bin(100,lag)==0
    end
    @test measurement_bin(1,300.)==0
end

@testset "Archive identity and raw timing" begin
    mktempdir() do root
        fixture(root)
        measured=joinpath(root,"measured")
        simulated=joinpath(root,"simulated")
        @test_throws ErrorException stored_history(;store=measured,axis=:measured)
        @test !ispath(measured)
        @test_throws ArgumentError build_measured_archive(root,measured,2020)
        @test_throws ErrorException build_measured_archive(root,root,1995)
        @test_throws "incomplete measured archive" build_measured_archive(root,measured,1995)
        @test !ispath(measured)
        tiny,clock=archive_data(root,1995,1995,:measured,true)
        @test isnothing(publish_archive(measured,tiny,clock))
        @test_throws "incomplete measured archive" stored_history(;store=measured,axis=:measured)
        @test_throws "incomplete measured archive" stored_history(;store=measured,axis=:measured,hours=1)
        @test_throws ErrorException build_measured_archive(root,measured,1995)
        @test_throws ErrorException stored_history(;store=measured,axis=:virtual_l1)
        h=stored_history(;store=measured,axis=:measured,hours=2)
        a=read_archive(root,1995,1995;axis=:measured)
        @test isequal(a.bx,h.bx) && isequal(a.dst,h.dst)
        @test h.first_hour==0
        c=reshape(reinterpret(Int32,read(joinpath(measured,ARCHIVE_TIMING))),9,:)
        @test c[:,2]==[60,60,8,7,13,301,17,125,300]
        @test c[6,3]==-1 && c[6,5]==999999
        @test c[6,24]==-301
        marker=joinpath(measured,ARCHIVE_MARKER)
        @test occursin("axis = \"measured\"",read(marker,String))
        withenv("STORM_ARCHIVE_AXIS"=>"measured") do
            @test isequal(stored_history(;store=measured,hours=2).by,h.by)
        end
        withenv("STORM_ARCHIVE_AXIS"=>"unrecognized") do
            @test_throws ArgumentError stored_history(;store=measured)
        end
        for name in (ARCHIVE_FILES...,ARCHIVE_MARKER,ARCHIVE_TIMING)
            path=joinpath(measured,name)
            bytes=read(path)
            rm(path)
            @test_throws ErrorException stored_history(;store=measured,axis=:measured,hours=2)
            @test_throws ErrorException stored_history(;store=measured,axis=:virtual_l1)
            @test !ispath(path)
            write(path,bytes .⊻ 0x01)
            @test_throws ErrorException stored_history(;store=measured,axis=:measured,hours=2)
            write(path,bytes)
        end
        @test verify_archive_axis(measured,:measured)===nothing
        v=read_archive(root,1995,1995)
        publish_archive(simulated,v)
        @test isequal(stored_history(;store=simulated,axis=:virtual_l1,hours=2).bx,v.bx)
        @test_throws ErrorException stored_history(;store=simulated,axis=:measured)
        # The same unmarked user archive remains readable only as virtual L1.
        rm(joinpath(simulated,ARCHIVE_MARKER))
        @test isequal(stored_history(;store=simulated,axis=:virtual_l1,hours=2).bx,v.bx)
        @test_throws ErrorException stored_history(;store=simulated,axis=:measured)
        write(joinpath(simulated,ARCHIVE_TIMING),UInt8[1])
        @test_throws ErrorException stored_history(;store=simulated,axis=:virtual_l1)
    end
end

@testset "Unmarked and marked virtual archives reach the declared end" begin
    mktempdir() do folder
        h=StormHistory(DateTime(1995),(ones(36) for _=1:9)...,-1,fill(-5.,4))
        publish_archive(folder,h)
        for marked in (true,false)
            marked || rm(joinpath(folder,ARCHIVE_MARKER))
            @test isnothing(verify_archive_axis(folder,:virtual_l1;hours=2))
            @test isnothing(verify_archive_axis(folder,:virtual_l1;hours=3))
            @test_throws "incomplete virtual" verify_archive_axis(folder,:virtual_l1;hours=4)
            @test_throws "incomplete virtual" stored_history(;store=folder,axis=:virtual_l1)
        end
        for k in (1,9,10)
            path=joinpath(folder,"$k.f64")
            original=read(path)
            write(path,original[1:end-8])
            @test_throws ErrorException stored_history(;store=folder,axis=:virtual_l1,hours=3)
            write(path,original)
        end
        rm(joinpath(folder,"history.bin"))
        @test_throws "missing archive" verify_archive_axis(folder,:virtual_l1;hours=3)
    end
end

@testset "An arrival cutoff is applied before reconstructing wind time" begin
    # The last arrival before a file cutoff is three bins ahead of its
    # inferred measurement. The two carried values leave one empty bin.
    # Extending the file first would bring later arrivals into all three.
    shift=fill(900.,27)
    wind=Float64.(101:127)
    function through(n)
        bins=archive_bins(shift[1:n],fill(225.,n),fill(400.,n),:measured)
        archive_values(wind[1:n],bins)
    end
    prefix=through(24)
    extended=through(27)[1:24]
    @test prefix[1:21]==extended[1:21]
    @test prefix[22:23]==[124.,124.] && isnan(prefix[24])
    @test extended[22:24]==[125.,126.,127.]
end
@testset "No dependence on later nominal measurements" begin
    n=120
    shift=repeat([-601.,-600.,-599.,-1.,0.,1.,299.,300.,301.,NaN],12)
    x=Float64.(1:n)
    bins=archive_bins(shift,zeros(n),fill(400.,n),:measured)
    @test bins==archive_bins(shift,fill(230.,n),fill(700.,n),:measured)
    projected=archive_values(x,bins)
    for k=1:n
        mask=[isfinite(shift[i]) && 300i-shift[i]<=300k for i=1:n]
        censored=archive_values(ifelse.(mask,x,NaN),bins)
        extreme=archive_values(ifelse.(mask,x,1e7),bins)
        @test isequal(projected[1:k],censored[1:k]) && isequal(projected[1:k],extreme[1:k])
    end
end
end
