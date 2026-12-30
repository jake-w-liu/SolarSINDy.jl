# Invented records for the five months ending just before 1 June 2010.
# Column numbers below are one-based and independent of the reader's tables.
const ISSUE_DT = DateTime(2010,5,10,12,30)
const ISSUE = C.hours(ISSUE_DT)
const OPENS, CLOSES = ISSUE+18, ISSUE+54
const STOP = Date(2010,6)
const NAME = "2010-05-08T00:00:00-CME-001"
const MAY = Date(2010,5)
const SPECIAL = (
    dst=(-30,-60,-90,-300,-10), bt=(6,-999.9,8,10,80), speed=(400,500,600,700,2000),
    bz=(0,-4,2,-8,-70), ions=(1,1,10,100,100000))
const ORDINARY = (;dst=-10,bt=5,speed=420,bz=1,ions=.1)
const WILD = (;dst=400,bt=99,speed=3000,bz=-90,ions=1e6)

function reading(k,t,late)
    late && return WILD[k]
    Date(t)==Date(2010,5,10) && 8<=hour(t)<=12 && return SPECIAL[k][hour(t)-7]
    k==:dst && OPENS-654.48-24 <= C.hours(t) < CLOSES-654.48+24 && return -40
    k==:dst && DateTime(2010,2)<=t<DateTime(2010,2,5,4) && return -60
    ORDINARY[k]
end
function row(io,n,cells...)
    a = fill("0",n)
    for (k,v) in cells
        a[k] = string(v)
    end
    println(io,join(a,' '))
end
function invent_omni(raw,after)
    folder = mkpath(joinpath(raw,"omni"))
    for y in (2009,2010)
        open(joinpath(folder,"omni2_$y.dat"),"w") do io
            for t in DateTime(y):Hour(1):DateTime(y+1)-Hour(1)
                field = t+Day(45)>after ? 99 : y==2009 ? 5 : 7
                row(io,55,1=>y,2=>dayofyear(t),3=>hour(t),9=>field,41=>reading(:dst,t,t+Hour(2)>after))
            end
        end
    end
    open(joinpath(folder,"omni_5min2010.asc"),"w") do io
        for t in DateTime(2010):Minute(5):DateTime(2011)-Minute(5)
            # Each five-minute average covers the interval starting at its stamp.
            wind = t+Minute(5)>after ? "60 0 0 0 0 -50 0 0 1500" : "7 0 0 0 0 -3 0 0 450"
            println(io,"2010 ",dayofyear(t),' ',hour(t),' ',minute(t)," 0 0 0 0 0 0 0 0 0 ",wind)
        end
    end
end
function invent_month(raw,d,after)
    stamps = DateTime(d):Hour(1):DateTime(d+Month(1))-Hour(1)
    for (name,n,cols) in (("epam",16,(15=>:ions,)),("swepam",10,(9=>:speed,)),("mag",13,(10=>:bz,11=>:bt)))
        open(joinpath(raw,"ace",Dates.format(d,"yyyymm")*"_ace_$(name)_1h.txt"),"w") do io
            println(io,":Data_list: invented\n# YR MO DA HHMM")
            for t in stamps
                late = t+Minute(66)>after
                row(io,n,1=>year(t),2=>month(t),3=>day(t),4=>100hour(t),(i=>reading(k,t,late) for (i,k) in cols)...)
            end
        end
    end
    special = Dict(DateTime(2010,5,12,10)=>-123, ISSUE_DT+Hour(18)-Minute(1)=>-400, ISSUE_DT+Hour(54)=>-500)
    minutes = [lpad(string(k),2,'0') for k in 0:59]
    open(joinpath(raw,"symh","symh_$(Dates.format(d,"yyyymm")).csv"),"w") do io
        for stamp in stamps
            prefix = Dates.format(stamp,dateformat"yyyy-mm-ddTHH:")
            for i in 0:59
                t = stamp+Minute(i)
                value = get(special,t,after<t<ISSUE_DT+Hour(17) ? 450 : -15)
                println(io,prefix,minutes[1+i],":00.000Z,",value)
            end
        end
    end
end

function analysis(number,version,filed,speed,angle;marked=true)
    Dict{String,Any}("associatedCMEID"=>NAME, "link"=>"https://example.invalid/CMEAnalysis/$number/-1",
        "versionId"=>version, "submissionTime"=>filed, "time21_5"=>"2010-05-08T06:00Z", "latitude"=>-3.,
        "longitude"=>10., "speed"=>speed, "halfAngle"=>angle, "featureCode"=>"LE", "isMostAccurate"=>marked)
end
function simulation(number,ended,arrival)
    cone = Dict{String,Any}("CMEID"=>NAME, "time21_5"=>"2010-05-08T06:00Z", "latitude"=>-3.,
        "longitude"=>10., "speed"=>600., "halfAngle"=>40., "isMostAccurate"=>true)
    Dict{String,Any}("simulationID"=>"run $number", "modelCompletionTime"=>ended,
        "estimatedShockArrivalTime"=>arrival, "isEarthGB"=>false, "cmeInputs"=>[cone])
end
function catalogue_rows(wild=false)
    analyses = [analysis(1,1,"2010-05-08T09:00Z",600.,40.), analysis(2,1,"2010-05-12T00:00Z",1500.,60.)]
    runs = [simulation(1,"2010-05-08T10:00Z","2010-05-11T01:42Z"),
            simulation(2,"2010-05-10T07:31Z","2010-05-11T20:00Z")]
    if wild
        analyses[2] = analysis(2,1,"2010-05-12T00:00Z",5000.,90.)
        push!(analyses,analysis(1,9,"2010-05-11T00:00Z",5900.,90.))
        runs[2]["estimatedShockArrivalTime"] = "2010-05-20T00:00Z"
    end
    cmes = [(activityID=NAME,versionId=1,startTime="2010-05-08T00:00Z",linkedEvents=nothing,cmeAnalyses=analyses[1:1])]
    (;cmes,cmes_latest=cmes,analyses,simulations=runs)
end
function invent(raw;wild=false)
    after = wild ? ISSUE_DT : DateTime(9999)
    invent_omni(raw,after)
    mkpath(joinpath(raw,"ace"))
    mkpath(joinpath(raw,"symh"))
    for month in 1:5
        invent_month(raw,Date(2010,month),after)
    end
    for (k,x) in pairs(catalogue_rows(wild))
        folder = mkpath(joinpath(raw,"donki",String(k)))
        for month in 1:5
            write(joinpath(folder,"2010-0$month.json"),month==5 ? JSON.json(x) : "[]")
        end
    end
    raw
end
function forecast_window(m,cat,t=ISSUE,a=OPENS,b=CLOSES;archived=false,historical=false)
    R.window(m,t,a,b,R.windstate(m,t;historical),R.underway(cat,t);archived)
end
# A value comparison which includes every predictor, including all of the cloud
# columns, even when an input is missing. Only the target may change.
function same_inputs(a,b)
    all(isequal(getfield(a,k),getfield(b,k)) for k in fieldnames(R.Window) if k!=:depth)
end
