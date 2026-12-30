include(joinpath(@__DIR__,"build_table_core.jl"))
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) in (3,4) || error("usage: build_virtual_archive.jl OMNI_FOLDER MEASURED_STORE NEW_STORE [LAST_YEAR]")
    last_year = length(ARGS)==4 ? parse(Int,ARGS[4]) : 2019
    build_virtual_archive(ARGS[1],ARGS[2],ARGS[3],last_year)
    verify_archive_axis(ARGS[3],:virtual_l1;hours=24Dates.value(Date(last_year+1)-Date(1995)))
    println("Verified paired virtual archive through ",last_year," in ",ARGS[3])
end
