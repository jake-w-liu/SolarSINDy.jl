# Compare the sixth-hour point on the same minute-index outages, including
# the forecasts left unchanged. These are development results.
include("check_station_response.jl")
module IndexGapCheck
using Statistics
import ..StormResearch, ..StationResponseCheck
const R = StormResearch

function check(name, view)
    R.allow_post2019() && error("index gap check requires a sealed assessment")
    R.require_assessment(R.FIRST_TEST_HOUR-1)
    dir = R.checked_run(name)
    # The other outage fits do not apply to these rows. Use the same
    # recovery mode on both sides, including for the storm exclusion run.
    firstyear = R.held(R.masks_for(dir).spec) ? 1995 : 2014
    a = R.replay(dir,firstyear,2019,view,:recovery)
    b = R.replay(dir,firstyear,2019,view,:recovery;index_gap=true)
    a.r == b.r && a.q == b.q && a.equation == b.equation &&
        a.point[[1:5;7],:] == b.point[[1:5;7],:] || error("mismatched replays")
    b.point[8,:] == min.(a.point[8,:],b.point[6,:]) || error("inconsistent minimum")
    for limit in R.SF.STORM_LEVELS_NT
        (a.point[6,:] .<= limit) == (b.point[6,:] .<= limit) || error("threshold crossed")
    end
    rows = R.outage_groups(a)["minute index lost"]
    for cell in (:all,:start,:observed)
        i = R.comparison_rows(a,rows,6,cell)
        isempty(i) && error("no paired observations for $cell")
        y = a.y[6,i]
        rmse(v) = sqrt(mean(abs2,v-y))
        best = minimum(rmse,(a.last_level[i],eachrow(a.refs[6,:,i])...))
        before,after = a.point[6,i],b.point[6,i]
        result = StationResponseCheck.paired(a.issue[i],before-y,after-y)
        println((;name,view,cell,changed=count(before.!=after),best,result...))
    end
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)==1 || error("expected the run name")
    for view in (1,0)
        IndexGapCheck.check(only(ARGS),view)
    end
end
