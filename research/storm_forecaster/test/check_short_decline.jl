# Reproduce the short decline coefficients from a run trained through
# 2006, then check a different model's forecasts on the 2014–19 split.
include(joinpath(@__DIR__,"check_ground_decline.jl"))
module ShortDeclineCheck
using Dates, Statistics
import ..StormResearch, ..DeclineCheck, ..SilenceCheck
const R = StormResearch
const S = R.SF
const M = R.TableRows
const START = DeclineCheck.START
const STOP = DeclineCheck.STOP

# The exporter concatenates the five equally weighted forests. Select
# the forest that did not see this year's group and undo the averaging.
function fold_model(m,k,opinions)
    function part(a)
        iszero(a.base) && !isempty(a.root) && length(a.root)%5==0 ||
            error("expected five concatenated forests")
        n = length(a.root)÷5
        S.TreeEnsemble(a.name,a.root[k*n+1:(k+1)*n],a.input,a.threshold,a.missing_left,
                       a.missing_zero,a.left,a.right,5f0.*a.leaf,0.)
    end
    S.StormModel("fold $k",m.equation,part.(m.wind),part.(m.pressure),m.spread,
                 part.(m.corrections),opinions[k+1],m.quantiles,m.probabilities,
                 m.widening,m.tail,m.hourly_curve)
end

function points(ws,m,data,wind,t,limits,stored=nothing)
    state = S.prepare!(ws,data,m.equation,wind,t,limits)
    S.predict_wind!(ws,m,state)
    if !isnothing(stored)
        for (a,b) in ((ws.hours,stored.driver),(ws.pressures,stored.pressure))
            for j in 1:7
                (isnan(a[j]) && isnan(b[j])) || abs(a[j]-b[j])<=1.e-4*max(1.,abs(b[j])) ||
                    error("wind differs from training at minute $t")
            end
            # During training the wind is stored once in single precision.
            a .= b
        end
    end
    S.main_inputs!(ws,data,m.equation,wind,state,m.spread,m.hourly_curve)
    x = @view ws.inputs.values[1:ws.inputs.count]
    isnothing(stored) || isequal(x,stored.inputs) || error("different predictors at minute $t")
    depth = state.level-S.zero_at(state.zero,t)
    return ntuple(3) do h
        w = S.opinion_weight(m.second,h,depth)
        p = ws.runs.base[h]+S.evaluate_on_checked_row(m.corrections[h],x)
        clamp(p+w*(ws.second[h]-p),S.LOWEST_DST_NT,S.HIGHEST_DST_NT)
    end
end

function least_slope(x,y,groups)
    length(unique(groups))>=2 || error("need more than one calibration period")
    least = Inf
    for k in unique(groups)
        keep = groups .!= k
        mass = sum(abs2,x[keep])
        mass>0 || error("no change outside the omitted period")
        least = min(least,sum(x[keep].*y[keep])/mass)
    end
    return least
end

function calibration(name,folder)
    R.allow_post2019() && error("use the sealed development scope")
    R.require_assessment(R.FIRST_TEST_HOUR-1)
    dir = R.checked_run(name)
    model = first(R.verified_package(dir,folder))
    s,_,_,_,globalfit,parts = R.opinion_fits(dir)
    !R.held(s.spec) && s.spec["train"]==[720,105000] && s.spec["test"]==[105192,166559] &&
        maximum(s.final[s.train])+R.EMBARGO<minimum(s.anchor[s.test]) &&
        maximum(s.issue[s.train])+420<DeclineCheck.FIT_END &&
        maximum(s.issue[s.test])+420<=START && model.second==globalfit ||
        error("expected the calibration split ending in 2013")
    models = [fold_model(model,k,parts) for k in 0:4]
    names,x = R.features(dir,"",s.n)
    ages = map(k->R.feature(names,k),R.AGE_NAMES)
    travel = R.feature(names,"travel")
    sd = R.feature(names,"level_error")
    level = R.column(dir,"level.f32",Float32,s.n)
    point = R.point_array(dir,s.n)
    observed = R.matrix(R.table(),"targets",7,s.n)
    driver = R.matrix(dir,"driver",7,s.n)
    pressure = R.matrix(dir,"pressure",7,s.n)
    h = R.stored_history()
    e = R.read_estimates()
    rows = R.table_rows(e)
    R.verify_issue_rows(rows)
    ws = S.Workspace()
    gain = fill(Inf,3)
    for v in 0:1
        reader = v==0 ? nothing : R.ReceivedView(R.received_history(h,e),e)
        wind = S.WindRun(model.equation,v==0 ? h : reader.late)
        for kind in (M.wind_late,M.wind_lost)
            times = Int[]
            rates = Float64[]
            corrections = NTuple{3,Float64}[]
            residuals = NTuple{3,Float64}[]
            for i in findall(s.train)
                r = rows[i]
                r.view==v && r.kind==kind && iszero(x[sd,i]) || continue
                t = r.issue
                age = map(k->5Int(x[k,i]),ages)
                S.short_decline_start(t,r.known,age,x[sd,i],level[i],x[travel,i]) || continue
                data = v==0 ? h : R.seen_by!(reader,r)
                known = S.newest_known(data,r.known,t)
                S.elapsed_minutes(t,known)==Tuple(age) || error("different ages at minute $t")
                a = S.IndexReadings(data.index)
                j = known.index
                # Fit on all ten-minute declines. The additional five-
                # and fifteen-minute tests apply only at forecast time.
                j>=3 && all(isfinite,@view a[j-2:j]) && a[j]<a[j-2] || continue
                slope = max(-50.,6*(a[j]-a[j-2]))
                nominal = S.known_at(t)
                c = r.known
                restored = S.KnownUntil(nominal.field,nominal.plasma,c.index,c.hour,c.level_error)
                fit = models[s.fold[i]+1]
                stored = (;inputs=view(x,:,i),driver=view(driver,:,i),pressure=view(pressure,:,i))
                before = points(ws,fit,data,wind,t,c,stored)
                after = points(ws,fit,data,wind,t,restored)
                all(k->abs(before[k]-point[k,i])<.001,1:3) || error("forecast differs at minute $t")
                push!(rates,slope)
                push!(times,t)
                push!(corrections,ntuple(k->after[k]-before[k],3))
                push!(residuals,ntuple(k->Float64(observed[k,i])-point[k,i],3))
            end
            println((;v,kind,starts=length(times)))
            years = [year(R.EPOCH+Minute(t-60)) for t in times]
            rotations = fld.(times,27*1440)
            for z in (corrections,residuals), k in 1:3
                y = getindex.(z,k)
                gain[k] = min(gain[k],least_slope(rates,y,years),least_slope(rates,y,rotations))
            end
        end
    end
    println("Three fitted gains ",gain)
    maximum(abs.(gain.-S.SHORT_DECLINE_GAIN))<1.e-10 ||
        error("coefficients differ from the measured calibration run")
    return gain
end

# Keep yearly reversals visible even when the pooled error falls.
function changes(issue,kind,old,new,y)
    function show_delta(group,idx)
        keep = [(h,i) for i in idx for h in 1:7 if isfinite(y[h,i])]
        isempty(keep) && return
        a = [old[h,i]-y[h,i] for (h,i) in keep]
        b = [new[h,i]-y[h,i] for (h,i) in keep]
        rmse(x) = sqrt(mean(abs2,x))
        println((;group,starts=length(idx),points=length(keep),
                 rmse_change=rmse(b)-rmse(a),mae_change=mean(abs,b)-mean(abs,a)))
    end
    for k in sort(unique(kind))
        show_delta("outage $k",findall(==(k),kind))
    end
    years = year.(R.EPOCH .+ Minute.(issue .- 60))
    changed = vec(any(old.!=new;dims=1))
    for yr in sort(unique(years[changed]))
        show_delta("changed $yr",findall(changed .& (years .== yr)))
    end
end

function original(dir,v,folder,gap,opts)
    run(on) = R.replay(dir,2014,2019,v,:recovery;opts...,wind_gap=gap,
                       silence_model=folder,short_decline=on)
    a,b = run(false),run(true)
    for key in (:r,:issue,:kind,:y,:q,:refs,:last_level,:level,:ages,:range_sd,:error_sd,
                :equation,:lag_slopes,:lag_inputs,:tail,:gap_checksum)
        isequal(getproperty(a,key),getproperty(b,key)) || error("changed $key")
    end
    for j in eachindex(a.r)
        old,new = view(a.point,:,j),view(b.point,:,j)
        check(old,new,a.level[j])
        old==new || a.kind[j] in (1,3) || error("changed a different type of outage")
    end
    outages = findall(!iszero,a.kind)
    issued = filter(i->R.available_at_issue(a.ages[i],a.error_sd[i]),outages)
    changes(a.issue[outages],a.kind[outages],a.point[1:7,outages],b.point[1:7,outages],a.y[:,outages])
    for (label,I) in (("all outages",outages),("issued outages",issued))
        DeclineCheck.report(label,a.issue[I],a.level[I],a.point[1:7,I],b.point[1:7,I],a.y[:,I])
    end
end

function check(a,b,level)
    SilenceCheck.points(a,b)
    all(b.<=a) && maximum(a.-b)<=1.96 && a[4:7]==b[4:7] ||
        error("invalid short decline correction")
    level> -50 || a==b || error("changed active storm")
    all(i->a[i]==b[i] || b[i]> -100,1:7) || error("changed a severe forecast")
end

# Use ordinary between-hour rows with their original station receipts.
# Exclude every original outage time in either view. The cutoff rotates
# through the UTC day in 25-hour steps. Compare a separate 25-day loss.
function interruptions(rows,v,long)
    used = Set(r.issue for r in rows if START<=r.issue<STOP && r.kind!=M.none)
    cases = R.TableRow[]
    for r in rows
        t = r.issue
        r.view==v && r.kind==M.none && !iszero(mod(t,60)) && START<=t && t+420<=STOP &&
            t ∉ used && R.same_dst_version(R.EPOCH+Minute(t),R.EPOCH+Minute(t+419)) || continue
        R.within_scope(t) && r.moment==t && iszero(r.late) || error("bad issue time")
        last = long ? t-25*1440-5 : t-mod(t-START,1500)-5
        cut = fld(last,5)
        cut<=min(r.known.field,r.known.plasma) || error("wind after issue")
        c = S.KnownUntil(cut,cut,r.known.index,r.known.hour,r.known.level_error)
        kind = long ? M.wind_lost : M.wind_late
        push!(cases,R.TableRow(t,kind,r.view,c,r.moment,r.late,r.estimate))
    end
    !isempty(cases) && allunique(r.issue for r in cases) || error("invalid schedule")
    return sort!(cases;by=r->r.issue)
end

function paired(v,model,h,e,rows,opts,mode)
    cases = mode=="hours" ? DeclineCheck.schedule(rows,v) : interruptions(rows,v,mode=="long")
    reader = v==0 ? nothing : R.ReceivedView(R.received_history(h,e),e)
    wind = S.WindRun(model.equation,v==0 ? h : reader.late)
    ws = S.Workspace()
    n = length(cases)
    old,new = zeros(7,n),zeros(7,n)
    level = zeros(n)
    issued = falses(n)
    for (i,r) in pairs(cases)
        data = v==0 ? h : R.seen_by!(reader,r)
        arrival = R.station_forecast_options(e,r,data)
        kw = (;opts...,arrival...,wind_run=wind,workspace=ws,
              plasma_recovery=true,silence_alignment=true)
        a = S.forecast_if_current(model,data,r.issue;kw...)
        b = S.forecast_if_current(model,data,r.issue;kw...,short_decline=true)
        isnothing(a)==isnothing(b) || error("forecast availability changed")
        isnothing(a) && continue
        issued[i] = true
        check([a.hourly;a.lowest],[b.hourly;b.lowest],Float32(a.level))
        for key in (:time,:ages,:level,:equation,:low,:median,:high,:driver,:driving,:odds)
            isequal(getproperty(a,key),getproperty(b,key)) || error("changed $key")
        end
        level[i] = Float32(a.level)
        old[:,i] = a.hourly
        new[:,i] = b.hourly
        if i%10000==0
            println("Checked ",i," of ",n)
            flush(stdout)
        end
    end
    # Look up the verification targets only after the forecasts.
    shown = R.shown_dst(h)
    early,late = R.StormHistory(h,shown.early),R.StormHistory(h,shown.late)
    version(t) = v==0 ? h : R.is_early(h,t) ? early : late
    issue = [r.issue for r in cases[issued]]
    y = Float64[Float32(S.rolling_hour(version(t),t+60k;least=10)) for k in 1:7,t in issue]
    println(mode," issued ",length(issue),", withheld ",n-length(issue))
    changes(issue,[Int(r.kind) for r in cases[issued]],old[:,issued],new[:,issued],y)
    DeclineCheck.report("Issued forecasts",issue,level[issued],old[:,issued],new[:,issued],y)
end

function evaluation(mode,name,v,folder,gap,station,ground)
    R.allow_post2019() && error("use the sealed development scope")
    R.require_assessment(R.FIRST_TEST_HOUR-1)
    v in (0,1) || error("expected data view 0 or 1")
    mode in ("original","hours","rotating","long") || error("unknown schedule")
    dir = R.checked_run(name)
    R.verified_package(dir,folder)
    s = R.masks_for(dir)
    !R.held(s.spec) && any(s.train) && maximum(s.issue[s.train])+420<=START ||
        error("expected a chronological training split ending by 2014")
    opts = (;station_model=S.load_station_model(station),station_response=true,
            ground_model=v==0 ? S.load_ground_model(ground) : nothing,
            index_gap=true,index_trend=true,plasma_relaxation=v==0,plasma_partition=v==0,
            delay_consensus=true,plasma_injection=true,dst_lag=true,dst_offset=true,ground_decline=true)
    mode=="original" && return original(dir,v,folder,gap,opts)
    h = R.stored_history()
    h.origin==R.EPOCH || error("unexpected history epoch")
    e = R.read_estimates()
    rows = R.table_rows(e)
    R.verify_issue_rows(rows)
    model = S.load_storm_model(folder;wind_gap=gap)
    paired(v,model,h,e,rows,opts,mode)
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    if length(ARGS)==3 && ARGS[1]=="calibrate"
        ShortDeclineCheck.calibration(ARGS[2],ARGS[3])
    elseif length(ARGS)==7
        ShortDeclineCheck.evaluation(ARGS[1],ARGS[2],parse(Int,ARGS[3]),ARGS[4:end]...)
    else
        error("use calibrate RUN MODEL or SCHEDULE RUN VIEW MODEL WIND STATION GROUND")
    end
end
