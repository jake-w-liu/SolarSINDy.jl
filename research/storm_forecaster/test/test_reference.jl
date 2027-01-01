# Independent Julia checks of the historical research examples. Use --project=native.
module ReferenceExamples
using Test, Dates, LinearAlgebra, Statistics

# Configure every store before loading the reader, which takes its paths at startup.
haskey(ENV,"STORM_ALLOW_POST2019") && error("run these checks with STORM_ALLOW_POST2019 unset")
mktempdir() do dir
    # The synthetic training record uses the original virtual L1 time axis.
    withenv("STORM_ARCHIVE_AXIS"=>"virtual_l1",
            "STORM_HOME"=>dir, "STORM_TABLE"=>mkdir(joinpath(dir,"table")),
            "STORM_ARCHIVE_STORE"=>mkdir(joinpath(dir,"archive")),
            "STORM_REALTIME_STORE"=>mkdir(joinpath(dir,"received")),
            "STORM_SHOWN_STORE"=>mkdir(joinpath(dir,"shown")),
            "HOLD_SCORES"=>"0") do
        include(joinpath(@__DIR__,"..","storm.jl"))
        include("reference/examples.jl")
    end
end
end
