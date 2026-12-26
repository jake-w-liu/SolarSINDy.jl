dir=popfirst!(ARGS)
stage=popfirst!(ARGS)
root=ENV["STORM_HOME"]; run_dir=joinpath(root,"runs","synthetic")
basename(root)=="fixture" || error("A separate synthetic fixture is required")
if stage=="check"
    # Load the verification script with the same synthetic issue table.
    filename=joinpath(dir,"check_package.jl")
    source=replace(read(filename,String), "const ROUNDING =" => "include($(repr(joinpath(@__DIR__, "fixture_rows.jl"))))\nconst ROUNDING =")
    append!(ARGS,[run_dir,joinpath(root,"model")])
    include_string(Main,source,filename)
else
    include(joinpath(dir,stage=="references" ? "references.jl" : "build_table.jl"))
    include("fixture_rows.jl")
    if stage=="references"
        main(run_dir,joinpath(run_dir,"driver.f32"))
    else
        main(stage,stage=="main" ? run_dir : ENV["STORM_TABLE"])
    end
end
