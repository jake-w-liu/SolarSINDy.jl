# Rebuild a private paired sample for the blocked correction experiment.
# The output includes observations. Write only to a new scratch directory.
include(joinpath(@__DIR__, "check_outages.jl"))

function write_rows(model, new_folder)
    allow_post2019() && error("keep the later assessment sealed")
    require_assessment(FIRST_TEST_HOUR - 1)
    mkdir(new_folder)
    mktemp(new_folder) do path, io
        println(io, "issue_min,scenario,lead_h,level_nt,driver_mv_m,error_nt,field_min,plasma_min,index_min,dst_min,original_nt,trial_nt,last_nt,obrien_nt,obrien_pred_nt,burton_nt,burton_pred_nt,observed_nt")
        function capture(issue, scenario, start, predictions, truth)
            for lead in 1:7
                row = (issue, scenario, lead, start.level, start.driver, start.error, start.ages...,
                       predictions[lead, :]..., truth[lead])
                println(io, join(row, ','))
            end
        end
        paired_storms(model; record=capture)
        close(io)
        mv(path, joinpath(new_folder, "pairs.csv"))
    end
end

abspath(PROGRAM_FILE) == @__FILE__() && write_rows(ARGS...)
