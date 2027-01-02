# Errors on the storms that a run left out of its training. Both views and
# all seven leads appear beside the best of the five reference forecasts.
function exclusion_errors(dir; io=stdout)
    allow_post2019() && error("development diagnostics require a sealed assessment")
    require_assessment(FIRST_TEST_HOUR-1)
    held(specification(dir)) || error("wrong split for this diagnostic")
    for view in (0,1)
        d = replay(dir,1995,2019,view,:default)
        for h in 1:7
            rows = comparison_rows(d,d.full,h,:all)
            isempty(rows) && error("missing paired errors at lead $h")
            (;model,best) = outage_comparison(d,h,rows)
            println(io,(;fit=basename(dir),view,h,n=length(rows),model,best))
        end
    end
    return nothing
end
