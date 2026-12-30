"""
Read-only checks on locally generated CME results.

julia --project=. research/cme_storm_odds/check_results.jl parameters FILE OTHER
julia --project=. research/cme_storm_odds/check_results.jl calibration|summary SCORE_DIR
    [--published TABLES_DIR CATALOGUE_IDS]

Calibration pools version 2.1 launch forecasts for real-time and catalogue
events. Summary gives counts, skill and gain by population and issue.
By default both commands use all eligible annual predictions. The
optional historical subset requires the matching window tables and an
explicit file of published catalogue IDs. No inputs are downloaded.
"""
module OddsResults
using CSV, Statistics
include("odds.jl")
const R = OddsResearch
include("julia/check_file.jl")
const BINS = [0.,.05,.1,.2,.3,.4,.5]
const TABLE_END = R.hours("2026-06-30T21:46")
const HEADER = "kind,issue,t,opens,depth,method,p30,p50,p75,p100,p150,p200,p300"

# Retain the original zero-based labels for the numeric TOML comparison.
function numbers(content,prefix="")
    values = Dict{String,Float64}()
    for (name,x) in content
        if x isa AbstractDict
            merge!(values,numbers(x,"$prefix$name."))
        elseif !(x isa AbstractString)
            for (i,v) in enumerate(x isa AbstractVector ? x : (x,))
                R.finitevalue(v) || error("invalid parameter in $prefix$name")
                values["$prefix$name[$(i-1)]"] = v
            end
        end
    end
    values
end
function compare(path,other)
    a,b = checked_file(path),checked_file(other)
    x,y = numbers(a.content),numbers(b.content)
    keys(x)==keys(y) || error("parameter names differ $(sort!(collect(symdiff(keys(x),keys(y)))))")
    function relative(k)
        den = max(abs(x[k]),abs(y[k]),1e-300)
        delta = abs(x[k]-y[k])
        isfinite(delta) ? delta/den : abs(x[k]/den-y[k]/den)
    end
    worst = argmax(relative,sort!(collect(keys(x))))
    a.sha==R.filehash(path) && b.sha==R.filehash(other) || error("parameter file changed during comparison")
    println(length(x)," numbers, largest relative difference ",relative(worst)," at ",worst)
    (;n=length(x),parameter=worst,difference=relative(worst))
end

function classes(odds,depth)
    length(odds)==length(depth)>0 || error("expected equal nonempty samples")
    all(x->0<=x<=1,odds) && all(isfinite,depth) || error("invalid probabilities or outcomes")
    bins = searchsortedlast.(Ref(BINS),odds)
    map(eachindex(BINS)) do i
        ids = findall(==(i),bins)
        n = length(ids)
        storms = count(j->depth[j]>100,ids)
        (;low=BINS[i],high=i==length(BINS) ? 1. : BINS[i+1],n,storms,
         average=n==0 ? NaN : mean(odds[ids]),frequency=n==0 ? NaN : storms/n)
    end
end
struct AnnualRow
    kind::String
    issue::String
    t::Float64
    opens::Float64
    depth::Float64
    probabilities::NTuple{length(R.METHODS),NTuple{length(R.DEPTHS),Float64}}
end

function annual_rows(path)
    open(readline,path)==HEADER || error("unexpected annual score header")
    rows = AnnualRow[]
    group = Vector{NTuple{length(R.DEPTHS),Float64}}(undef,length(R.METHODS))
    n = 0
    previous = nothing
    for row in CSV.File(path;strict=true,ntasks=1)
        n+=1
        index = mod1(n,length(R.METHODS))
        expected = R.METHODS[index]
        row.method==expected || error("missing or out-of-order annual method at row $n")
        key = (row.kind,row.issue,row.t,row.opens,row.depth)
        if expected==first(R.METHODS)
            previous=key
        else
            previous==key || error("annual forecast methods refer to different windows at row $n")
        end
        p = (row.p30,row.p50,row.p75,row.p100,row.p150,row.p200,row.p300)
        # The control regression fits each threshold independently. Its
        # curves may cross even when every probability is valid.
        all(x->0<=x<=1,p) && (expected=="regression" || issorted(p;rev=true)) ||
            error("invalid annual odds at row $n")
        any(k->row.kind==String(k) && row.issue in R.ISSUES[k],keys(R.ISSUES)) ||
            error("unknown annual population or issue at row $n")
        all(isfinite,(row.t,row.opens,row.depth)) && row.t<=row.opens || error("invalid window at row $n")
        group[index] = p
        if index==length(R.METHODS)
            push!(rows,AnnualRow(row.kind,row.issue,row.t,row.opens,row.depth,Tuple(group)))
        end
    end
    n%length(R.METHODS)==0 || error("incomplete final forecast in $path")
    rows
end
const V21 = findfirst(==("version 2.1"),R.METHODS)
const REFERENCE = findfirst(==("reference"),R.METHODS)
islaunch(w) = w.issue=="launch" && w.kind in ("catalogue","realtime")
launch_rows(path) = [(;w.kind,w.t,w.opens,w.depth,p=w.probabilities[V21][4]) for w in annual_rows(path) if islaunch(w)]

# The score file omits event identities. Check each ordered window, including
# its outcome, against the table before applying the original display cuts.
function historical_subset(rows,folder,list;launches=false)
    ids = Set(split(read(list,String)))
    isempty(ids) && error("empty catalogue ID file")
    selected = filter(w->w.kind=="daily",rows)
    for kind in ("catalogue","realtime")
        scores = filter(w->w.kind==kind,rows)
        windows = CSV.File(joinpath(folder,"$(kind)_windows.csv");strict=true,ntasks=1)
        i = 0
        for w in windows
            launches && w.issue!="launch" && continue
            w.t>=R.CHOICES && isfinite(w.depth) || continue
            i+=1
            i<=length(scores) || error("too few $kind annual scores")
            s = scores[i]
            (s.issue,s.t,s.opens,s.depth)==(w.issue,w.t,w.opens,w.depth) || error("mismatched $kind $(w.issue) tables at $i")
            isfinite(w.start) && w.start<=w.t || error("invalid $kind launch time at $i")
            keep = kind=="catalogue" ? w.id in ids : w.start<=TABLE_END
            keep && push!(selected,s)
        end
        i==length(scores) || error("too many $kind annual scores")
    end
    selected
end

function selected_rows(folder,published;launches=false)
    path = joinpath(folder,"probabilities.csv")
    files = [path]
    if !isnothing(published)
        tables,ids = published
        append!(files,[ids,joinpath(tables,"realtime_windows.csv"),joinpath(tables,"catalogue_windows.csv")])
    end
    before = R.filehash.(files)
    rows = annual_rows(path)
    launches && filter!(islaunch,rows)
    !isnothing(published) && (rows=historical_subset(rows,published...;launches))
    before==R.filehash.(files) || error("inputs changed during annual score check")
    isempty(rows) && error("no matching annual probabilities")
    rows
end

function calibration(folder;published=nothing)
    rows = selected_rows(folder,published;launches=true)
    result = classes([r.probabilities[V21][4] for r in rows],[r.depth for r in rows])
    println("lower_bound,upper_bound,forecasts,mean_probability,storms_over_100,observed_fraction")
    for c in result
        println(join((c.low,c.high,c.n,c.average,c.storms,c.frequency),','))
    end
    result
end

function score_summary(folder;published=nothing)
    rows = selected_rows(folder,published)
    results = NamedTuple[]
    for kind in keys(R.ISSUES), issue in R.ISSUES[kind]
        group = filter(r->r.kind==String(kind) && r.issue==issue,rows)
        isempty(group) && continue
        starts = getfield.(group,:opens)
        observed = [count(r->r.depth>level,group) for level in (50,100,200)]
        for (label,levels) in (("50",2:2),("100",4:4),("ranked",1:7))
            function losses(index)
                [sum(abs2(r.probabilities[index][j]-(r.depth>R.DEPTHS[j])) for j in levels) for r in group]
            end
            reference = losses(REFERENCE)
            own = losses(V21)
            for (index,method) in pairs(R.METHODS)
                index==REFERENCE && continue
                expected = [sum(r->r.probabilities[index][j],group) for j in (2,4,6)]
                stats = R.block_score(starts,losses(index),own,reference)
                # block_score returns the method's skill minus version 2.1.
                # Report version 2.1 minus the method, reversing both endpoints.
                push!(results,(;kind,issue,method,n=length(group),observed50=observed[1],expected50=expected[1],
                      observed100=observed[2],expected100=expected[2],observed200=observed[3],expected200=expected[3],
                      depth=label,skill=stats.skill,low=stats.skill_interval[1],high=stats.skill_interval[2],
                      v21_minus_method=-stats.gain,low_gain=-stats.gain_interval[2],high_gain=-stats.gain_interval[1]))
            end
        end
    end
    println(join(keys(first(results)),','))
    for row in results
        println(join(values(row),','))
    end
    results
end
function main(args)
    length(args)==3 && args[1]=="parameters" && return compare(args[2],args[3])
    if !isempty(args) && args[1] in ("calibration","summary")
        f = args[1]=="summary" ? score_summary : calibration
        length(args)==2 && return f(args[2])
        length(args)==5 && args[3]=="--published" && return f(args[2];published=(args[4],args[5]))
    end
    error("use parameters FILE OTHER or calibration|summary SCORE_DIR [--published TABLES_DIR CATALOGUE_IDS]")
end
end

abspath(PROGRAM_FILE)==@__FILE__() && OddsResults.main(ARGS)
