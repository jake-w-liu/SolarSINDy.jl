include(joinpath(@__DIR__,"build_table_core.jl"))
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) in (2,3) || error("usage: build_measured_archive.jl OMNI_FOLDER NEW_STORE [LAST_YEAR]")
    last_year = length(ARGS)==3 ? parse(Int,ARGS[3]) : 2019
    build_measured_archive(ARGS[1],ARGS[2],last_year)
    verify_archive_axis(ARGS[2],:measured)
    println("Verified measured archive through ",last_year," in ",ARGS[2])
end
