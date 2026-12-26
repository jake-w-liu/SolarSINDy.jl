# Tests of the programs behind the comparison of coronal mass ejections in geocentric coordinates.
module CMEGSMBootstrapPackageTests

const FOLDER = joinpath(@__DIR__, "..", "research", "cme_gsm_bootstrap")

include(joinpath(FOLDER, "test_bootstrap_indices.jl"))
include(joinpath(FOLDER, "test_cme_gsm_labels.jl"))
include(joinpath(FOLDER, "test_cdf_minute_reader.jl"))
CMEGSMLabelsTests.run_generated_population_fixture()

end
