# Refit the two seventh-hour weights after withholding 48 h of plasma
# at ordinary archive issues. This is supplementary to the outage check.
if !isdefined(@__MODULE__, :StormResearch)
    include(joinpath(@__DIR__,"..","storm.jl"))
end

module PartitionCheck
using Dates, Statistics
import ..StormResearch
const R = StormResearch
const S = R.SF
minute(y) = Dates.value(Date(y)-Date(R.EPOCH))*1440
# The quantile forests use different, paired-year folds from the point trees.
# The serialized leaves include the 1/RFOLDS ensemble factor.
function held_range(a,f)
    n=R.RFOLDS
    rounds=150
    length(a.root)==rounds*n && iszero(a.base) && 0<=f<n ||
        error("unexpected quantile fold layout in $(a.name)")
    roots=a.root[rounds*f+1:rounds*(f+1)]
    return S.TreeEnsemble(a.name,roots,a.input,a.threshold,a.missing_left,
        a.missing_zero,a.left,a.right,n .* a.leaf,a.base)
end

function split_models(m,opinion)
    wind=[R.held_forest.(m.wind,f,200) for f in 0:R.FOLDS-1]
    pressure=[R.held_forest.(m.pressure,f,200) for f in 0:R.FOLDS-1]
    correction=[R.held_forest.(m.corrections,f,300) for f in 0:R.FOLDS-1]
    quantile=[held_range.(m.quantiles,f) for f in 0:R.RFOLDS-1]
    return [S.StormModel("point fold $f, range fold $g",m.equation,
        wind[f],pressure[f],m.spread,correction[f],opinion[f],quantile[g],
        m.probabilities,m.widening,m.tail,m.hourly_curve) for f in 1:R.FOLDS, g in 1:R.RFOLDS]
end

function paired(dir,folder)
    R.verify_replay_files(dir;activity=true)
    s = R.masks_for(dir)
    R.held(s.spec) || s.spec["train"][2]*60<minute(2014) ||
        error("expected training through 2013")
    m = S.load_storm_model(folder)
    m.hourly_curve == R.training_curve(first(R.training_record(dir))["inputs"]) ||
        error("hourly interpolation mismatch")
    ranges = R.read_ranges(dir,s)
    ranges["probabilities"]==m.probabilities && ranges["widening"]==m.widening && ranges["tail"]==m.tail ||
        error("range calibration mismatch")
    _,_,_,_,global_fit,opinion = R.opinion_fits(dir)
    all(file->R.digest(joinpath(dir,file))==R.digest(joinpath(folder,file)),R.MODEL_FILES[2:end]) &&
        global_fit==m.second && m.equation==S.StormEquation(parse.(Float64,split(R.textfile(dir,"equation"),','))...) ||
        error("model mismatch")
    models = split_models(m,opinion)
    h = R.stored_history()
    run = S.WindRun(m.equation,h)
    control = S.WindRun(S.DEFAULT_EQUATION,h)
    y = R.matrix(R.table(),"targets",7,s.n)
    level = R.column(dir,"level.f32",Float32,s.n)
    names,x = R.features(dir,"",s.n)
    field,index,dst,sd,driver = R.feature.(Ref(names),
        ("field_age","index_age","dst_age","level_error","driver_now"))
    rows = findall(i->(s.train[i] || s.test[i]) && s.view[i]==0 && s.kind[i]==0 &&
        level[i]<=-50 && x[field,i]<=2 && x[index,i]<=2 && x[dst,i]<12 && x[sd,i]==0 &&
        all(isfinite,@view y[:,i]),eachindex(s.issue))
    n = length(rows)
    all(R.within_scope,s.issue[rows]) && n>0 || error("invalid development rows")
    p,main,tail,last = zeros(n),zeros(n),zeros(n),zeros(n)
    wind,refs = zeros(7,n),zeros(7,4,n)
    R.each_row(n) do ws,_,j
        i = rows[j]
        rangefold = mod(s.years[i]÷2,R.RFOLDS)
        model = s.train[i] ? models[1+s.fold[i],1+rangefold] : m
        t = s.issue[i]
        k = S.known_at(t;plasma_delay=48*60)
        f = S.forecast(model,h,t;known=k,wind_run=run,workspace=ws,plasma_relaxation=true)
        Float32(f.level)==level[i] && f.ages[2]>1800 || error("incorrect start or gap")
        p[j] = f.hourly[7]
        use = S.use_partition(f.level,ws.inputs.values[driver],k.level_error,f.ages)
        wind[:,j] .= f.driver
        R.reference_row!(refs,last,j,ws,h,S.DEFAULT_EQUATION,control,t,k,wind)
        use || return
        if Float32(f.low[7])<=-100
            tail[j] = f.low[7]-p[j]
        else
            z = S.partition_seventh(h,fld(t-f.ages[1],5),fld(t-f.ages[3],5),f.level,f.ages[3])
            isnothing(z) && return
            d = z-p[j]
            main[j] = d*(refs[7,2,j]-p[j])>0 ? d : d/2
        end
    end
    return (;issue=s.issue[rows],train=s.train[rows],y=Float64.(y[7,rows]),p,main,tail,
             refs=hcat(last,permutedims(refs[7,:,:])),stress=R.held(s.spec))
end

function corrected(p,change)
    q = clamp(p+change,S.LOWEST_DST_NT,S.HIGHEST_DST_NT)
    return S.changes_storm_class(p,q) ? p : q
end

function fit(a,rows)
    all(a.train[rows]) && all(iszero,a.main.*a.tail) || error("invalid calibration sample")
    periods = [filter(i->minute(y)<=a.issue[i]<minute(y+3),rows) for y in 1995:3:2019]
    filter!(!isempty,periods)
    severe = [filter(i->a.y[i]<=-100,b) for b in periods]
    filter!(!isempty,severe)
    isempty(severe) && error("no severe targets")
    groups = vcat(periods,[reduce(vcat,severe)],severe)
    # The two increments have disjoint support. Their changes in SSE add.
    relative(x,y) = iszero(y) ? (iszero(x) ? 0. : Inf) : x/y-1
    function change(delta)
        q = corrected.(a.p,delta)
        [relative(sum(abs2,q[b]-a.y[b]),sum(abs2,a.p[b]-a.y[b])) for b in groups]
    end
    core = [change(a.main*i/32) for i in 0:32]
    risk = [change(a.tail*j/128) for j in 0:8]
    best = (0.,0.)
    worst = 0.
    for i in 0:32, j in 0:8
        z = core[i+1]+risk[j+1]
        maximum(z)<=1.e-12 || continue
        score = maximum(z[1:length(periods)+1])
        if score<worst
            best,worst = (i/32,j/128), score
        end
    end
    return (;best,worst)
end

function report(a,rows,weights)
    x,z = weights
    q = corrected.(a.p[rows],x*a.main[rows]+z*a.tail[rows])
    y,p = a.y[rows],a.p[rows]
    severe = y.<=-100
    rms(e) = isempty(e) ? missing : sqrt(mean(abs2,e))
    return (;n=length(y),changed=count(q.!=p),old=rms(p-y),new=rms(q-y),
        severe=count(severe),old_severe=rms((p-y)[severe]),new_severe=rms((q-y)[severe]))
end

function check(name,folder)
    R.allow_post2019() && error("requires a sealed later assessment")
    R.require_assessment(R.FIRST_TEST_HOUR-1)
    a = paired(R.checked_run(name),folder)
    tr = findall(a.train)
    fitted = fit(a,tr)
    println((;fit=fitted,training=report(a,tr,fitted.best)))
    if !a.stress
        for year in 2001:3:2013
            stop = minute(year)-60*(R.HORIZON+1+R.EMBARGO)
            prior = fit(a,filter(i->a.issue[i]<stop,tr))
            validation = filter(i->minute(year)<=a.issue[i]<minute(year+3),tr)
            println((;year,weights=prior.best,validation=report(a,validation,prior.best)))
        end
    end
    println((;stress=a.stress,weights=fitted.best,test=report(a,findall(.!a.train),fitted.best)))
    return a
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)==2 || error("usage: check_plasma_partition.jl RUN MODEL_FOLDER")
    PartitionCheck.check(ARGS...)
end
