# Offline L1 wind comparison. The first argument selects "rolling" (retrain
# every three years through 2013) or the frozen model file for 2014–2019.
# Then give the axis, virtual_l1, measured or received, and its input folder.
# The reference fit always uses STORM_ARCHIVE_STORE in virtual L1 mode.
module OutageWindCheck
using Dates, Random, Statistics
include("fit_outage_wind.jl")
const T = OutageWindFit
const S = T.SF
const END_TIME = DateTime(2020)
const DELAYS = (2880,5760,7205,8640,10080,12960)
const Hours = NTuple{7,Float64}
const GROUPS = (:all,:low_field,:high_field,:unflagged,:flagged,:observed_slow,
                :observed_fast,:rising_field,:falling_field,:mixed_bz,:hot,:cold,:supported)

struct Trial
    day::Int
    field::Float64
    held::Float64
    thermal::Int
    rising::Bool
    falling::Bool
    mixed::Bool
    supported::Bool
    original::Hours
    proposed::Hours
    observed::Hours
    truth_speed::Hours
end

# A retrospective split only. Average log(T/T_expected(V)) over the
# last six plasma slots at the magnetic endpoint. Missing temperature
# remains unclassified. Neither T nor V here is available for prediction.
function thermal_class(h, stop)
    total=0.0
    n=0
    for j in stop-5:stop
        v, temp = h.v[j], h.t[j]
        isfinite(v) && isfinite(temp) || continue
        normal=1e3*(v<500 ? (.031v-5.1)^2 : .51v-142.)
        total+=log(temp/max(normal,1e3))
        n+=1
    end
    return n>=3 ? Int(total>=0) : -1
end

function select(q, j, key)
    key===:all && return true
    key===:low_field && return q.field<15
    key===:high_field && return q.field>=15
    key===:unflagged && return q.held<600
    key===:flagged && return q.held>=600
    key===:observed_slow && return q.truth_speed[j]<600
    key===:observed_fast && return q.truth_speed[j]>=600
    key===:rising_field && return q.rising
    key===:falling_field && return q.falling
    key===:mixed_bz && return q.mixed
    key===:hot && return q.thermal==1
    key===:cold && return q.thermal==0
    key===:supported && return q.supported
    error("unknown group")
end

function collect_trials!(rows, h, first, last, model)
    window=S.WindWindow()
    for date in first:Hour(12):last
        date+Hour(7)<END_TIME || error("target outside development")
        issue=T.minutes(date)-T.minutes(h.origin)
        day=T.minutes(date)÷1440
        for delay in DELAYS
            known=S.known_at(issue;plasma_delay=delay)
            forecast(extended,wind_model)=S.forecast_outage_speed(h,issue;
                known,window,extended_memory=extended,wind_model,include_pressure=!isnothing(wind_model))
            standard=forecast(false,nothing)
            fitted=forecast(false,model)
            isnothing(standard)==isnothing(fitted) || error("changed eligibility")
            isnothing(standard) && continue
            long=delay>7200
            extension=long ? forecast(true,nothing) : standard
            extended=long ? forecast(true,model) : fitted
            k=S.newest_known(h,known,issue)
            field=S.hour_mean(h.b,k.field)
            x=S.outage_profile(h,k,standard)
            present=!isnothing(x)
            # Only now, after all predictions, consult masked measurements.
            actual=ntuple(j->T.mean_hour(h.v,issue÷5+12j),7)
            thermal=thermal_class(h,k.field)
            fitted.pressure_npa==extended.pressure_npa || error("memory changed pressure")
            # Unsupported values stay at 2 nPa only in the all-request
            # score. The supported group counts issued pressures alone.
            p0=ntuple(_->S.QUIET_PRESSURE_NPA,7)
            issued=!isnothing(fitted.pressure_npa)
            p=issued ? fitted.pressure_npa : p0
            y=ntuple(j->T.mean_hour(h.p,issue÷5+12j),7)
            push!(rows[(delay,:pressure)],Trial(day,field,standard.baseline,thermal,
                present && x[7]>=log(1.5),present && x[8]>=log(1.5),present && x[13]>0,
                issued,p0,p,y,actual))
            for (mode,base,fit) in ((:standard,standard,fitted),(:extended,extension,extended))
                mode===:extended && !long && continue
                b,a=base.hourly,fit.hourly
                (b.>=600)==(a.>=600) || error("changed fast-wind flag")
                if field>=15 || standard.baseline>=600 || !present
                    a==b || error("changed protected forecast")
                end
                push!(rows[(delay,mode)],Trial(day,field,standard.baseline,thermal,
                    present && x[7]>=log(1.5),present && x[8]>=log(1.5),present && x[13]>0,
                    present,b,a,actual,actual))
            end
        end
    end
end

# UTC blocks use a single origin in every series. Draw complete blocks
# with replacement, preserving lead, sample and method pairing. The
# count "reversals" drops one block at a time and tests the RMSE sign.
rmse_delta(c,a,n) = n==0 ? NaN : (sqrt(a)-sqrt(c))/sqrt(n)
showvalue(x)=round(x,digits=6)
function uncertainty(z)
    nb=size(z,2)
    nb<2 && return (;nb,ci=(NaN,NaN),reversals=0)
    c,a,n=vec(sum(z,dims=2))
    reversals=count(i->a-z[2,i]>c-z[1,i]+1e-9,1:nb)
    if z[1,:]==z[2,:]
        return (;nb,ci=(0.,0.),reversals)
    end
    rng=Xoshiro(20261230)
    runs=zeros(10000)
    for r in eachindex(runs)
        cr=ar=nr=0.
        @inbounds for k in 1:nb
            i=rand(rng,1:nb)
            cr+=z[1,i];ar+=z[2,i];nr+=z[3,i]
        end
        runs[r]=rmse_delta(cr,ar,nr)
    end
    return (;nb,ci=Tuple(showvalue.(quantile(runs,[.025,.975]))),reversals)
end

function compare(trials, key, mode)
    n=zeros(Int,7);better=copy(n);worse=copy(n);aligned=copy(n)
    missed=copy(n);false_alarm=copy(n);above=copy(n);below=copy(n)
    before=zeros(7);after=zeros(7)
    blocks=map(span->zeros(3,1+last(trials).day÷span),(27,35))
    for q in trials
        for j in 1:7
            select(q,j,key) || continue
            y=q.observed[j]
            b=q.original[j];a=q.proposed[j]
            c=(b-y)^2;d=(a-y)^2
            n[j]+=1;better[j]+=d<c;worse[j]+=d>c
            aligned[j]+=(a-b)*(y-b)>0
            above[j]+=a>b;below[j]+=a<b
            missed[j]+=mode!==:pressure && a<600 && y>=600
            false_alarm[j]+=mode!==:pressure && a>=600 && y<600
            before[j]+=c;after[j]+=d
            for (z,span) in zip(blocks,(27,35))
                i=1+q.day÷span
                z[1,i]+=c;z[2,i]+=d;z[3,i]+=1
            end
        end
    end
    total=sum(n)
    total>0 || return (;key,n)
    confidence=map(z->uncertainty(z[:,z[3,:].>0]),blocks)
    return (;key,n,before=showvalue.(sqrt.(before./n)),after=showvalue.(sqrt.(after./n)),
        bylead=showvalue.(rmse_delta.(before,after,n)),
        control=showvalue(sqrt(sum(before)/total)),fit=showvalue(sqrt(sum(after)/total)),
        difference=showvalue(rmse_delta(sum(before),sum(after),total)),
        days27=first(confidence),days35=last(confidence),
        above,below,aligned,better,worse,missed,false_alarm)
end

function report(axis, rows, requested)
    for ((delay,mode),forecasts) in sort(collect(rows),by=first)
        paired=filter(q->all(isfinite,q.observed),forecasts)
        available=length(forecasts)
        complete=length(paired)
        supported=count(q->q.supported,paired)
        changed=count(q->q.original!=q.proposed,paired)
        println((;axis,delay,mode,requested,available,complete,supported,changed))
        for key in GROUPS
            isempty(paired) && break
            println((;axis,delay,mode,compare(paired,key,mode)...))
        end
        flush(stdout)
    end
end

function controls()
    T.allow_post2019() && error("use the sealed development configuration")
    T.require_assessment(T.FIRST_TEST_HOUR-1)
    T.BLAS.set_num_threads(1)
end

function load_models(source)
    controls()
    if source=="rolling"
        T.archive_choice()===:virtual_l1 || error("train on the virtual L1 clock")
        data=T.samples(T.STORE)
        return [T.fit(data;available=DateTime(y)) for y in 1998:3:2013]
    end
    T.InputStore.ready(dirname(abspath(source)))
    m=S.load_outage_wind_model(source)
    m.available==T.AVAILABLE || error("expected a fit frozen at the start of 2014")
    return [m]
end

function paired(models,axis,folder)
    controls()
    if axis===:received
        T.InputStore.ready(folder)
        sizes=ntuple(k->filesize(joinpath(folder,"$k.f64")),8)
        all(==(first(sizes)),sizes) && first(sizes)%96==0 &&
            first(sizes)>=96*T.FIRST_TEST_HOUR || error("incomplete received wind")
        filesize(joinpath(folder,"sources.u8"))==3*(first(sizes)÷8) || error("missing source identifiers")
    else
        T.verify_archive_axis(folder,axis;hours=T.FIRST_TEST_HOUR)
    end
    start=first(models).available
    stop=start<T.AVAILABLE ? T.AVAILABLE : END_TIME
    axis===:received && (start=max(start,DateTime(2001,10,1)))
    rows=Dict((delay,mode)=>Trial[] for delay in DELAYS for mode in (:standard,:extended,:pressure)
              if mode!==:extended || delay>7200)
    for y in year(start):year(stop)-1
        lower=max(start,DateTime(y))
        upper=DateTime(y+1)
        h=T.segment(folder,lower,upper;temperature=true)
        model=last(filter(m->m.available<=lower,models))
        collect_trials!(rows,h,lower,upper-Hour(12),model)
    end
    requested=(T.minutes(stop)-T.minutes(start))÷720
    return (;axis,rows,requested)
end

function run(args=ARGS)
    length(args)==3 || error("expected rolling or model file, axis, input folder")
    models=load_models(args[1])
    for m in models
        println((;m.available,m.speed_rows,m.pressure_rows,m.speed_rmse,m.checksum))
    end
    report(paired(models,Symbol(args[2]),args[3])...)
end
end
abspath(PROGRAM_FILE)==@__FILE__() && OutageWindCheck.run()
