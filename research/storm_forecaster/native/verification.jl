# The measured pressure can be exactly zero. Compare the corresponding
# zero predictions directly instead of dividing by a zero normalization.
function wind_difference(a,b,now)
    return maximum(eachindex(a,b)) do i
        x,y = a[i],b[i]
        isnan(x) && isnan(y) && return 0.
        isfinite(x) && isfinite(y) && isfinite(now) && now >= 0 || return Inf
        if iszero(now)
            return iszero(x) && iszero(y) ? 0. : Inf
        end
        return max(abs(x-y)-eps(y),0.)/now
    end
end

# A valid package manifest establishes internal consistency. Check that
# the same bytes and the calibration belong to the selected training run.
function verify_model_components(dir,z,files)
    for name in MODEL_FILES[2:end]
        bytes2hex(sha256(files[name])) == digest(joinpath(dir,name)) ||
            error("packaged $name differs from the training run")
    end
    fields = SF.read_fields(IOBuffer(files["model.txt"]),"model.txt")
    numbers(name) = SF.field_numbers(fields,name)
    for (key,file) in (("equation","equation"),("second_opinion","second_opinion.txt"))
        numbers(key) == parse.(Float64,split(textfile(dir,file),',')) ||
            error("packaged $key differs from the training run")
    end
    for key in ("probabilities","widening","tail")
        expected = key=="tail" ? [z[key]] : z[key]
        numbers(key) == expected || error("packaged $key differs from the training run")
    end
    split(fields["inputs"],',') == readlines(joinpath(dir,"names.txt")) ||
        error("packaged inputs differ from the training run")
    return nothing
end

# Historical and native packages need not use the same random sampler.
# The row IDs must select distinct held forecasts. Check the complete
# point and all seven quantiles against the recorded stage outputs.
function verification_sample(dir,z,n)
    for name in ("check_rows.i64","check_values.f32")
        islink(joinpath(dir,name)) && error("linked package verification input")
    end
    rows = column(dir,"check_rows.i64",Int64,4000)
    allunique(rows) || error("expected 4000 distinct verification rows")
    offsets = searchsortedfirst.(Ref(z["rows"]),rows)
    all(i -> offsets[i]<=length(z["rows"]) && z["rows"][offsets[i]]==rows[i],eachindex(rows)) ||
        error("verification rows outside the held sample")
    pick = rows .+ 1
    data = reshape(column(dir,"check_values.f32",Float32,64*4000),8,8,:)
    all(isfinite,data) && data[1,:,:] == held_points(dir,n,z["rows"])[:,pick] &&
        data[2:8,:,:] == permutedims(z["q"][offsets,:,:],(3,2,1)) ||
        error("verification data differ from the training run")
    return pick,data
end

# Old virtual tables have no precision receipt. In both formats the
# original training record binds the column order used by wind.trees
# and pressure.trees, including when the run moves to another host.
function verify_wind_inputs(training,fields,folder=table())
    curve = SF.model_curve(fields)
    curve==training_curve(training) || error("packaged interpolation differs from the training run")
    InputStore.ready(folder)
    name = "wind_names.txt"
    hashes = [v for (k,v) in training["files"] if last(split(k,('/','\\')))==name]
    path = joinpath(folder,name)
    length(hashes)==1 && isfile(path) && !islink(path) ||
        error("missing or ambiguous training input $name")
    bytes = read(path)
    bytes2hex(sha256(bytes))==only(hashes) || error("changed training input $name")
    split(fields[SF.wind_key(curve)],',')==readlines(IOBuffer(bytes)) ||
        error("packaged wind inputs differ from the training run")
    return nothing
end

function verify_history_sources(saved;received=true)
    inputs = saved["inputs"]["files"]
    archive = ["history.bin"; ["$i.f64" for i in 1:10]]
    verify_source_group(inputs,STORE,"history.bin",archive,"archive")
    if received
        shown = collect(StationReceipt.shown())
        realtime = [["$i.f64" for i in 1:8]; collect(StationReceipt.starts())]
        verify_source_group(inputs,SHOWN_STORE,first(shown),shown,"shown")
        verify_source_group(inputs,REALTIME_STORE,first(StationReceipt.starts()),realtime,"received")
    end
    return nothing
end

function verified_package(dir,folder)
    verify_replay_files(dir)
    saved,_ = training_record(dir)
    verify_history_sources(saved)
    s = masks_for(dir)
    z = read_ranges(dir,s)
    files,_ = SF.checked_model_files(folder,:error)
    verify_model_components(dir,z,files)
    fields = SF.read_fields(IOBuffer(files["model.txt"]),"model.txt")
    verify_wind_inputs(saved["inputs"],fields)
    pick,data = verification_sample(dir,z,s.n)
    return SF.parse_storm_model!(files),pick,data
end

# The older standalone commands take a directory. Also accept the same
# short run names as storm.jl, unless both locations would be plausible.
function diagnostic_run(value)
    !isempty(strip(value)) || error("supply a run directory or name")
    path = abspath(value)
    split = joinpath(path,"split.json")
    if isfile(split)
        if basename(value)==value
            named = joinpath(root(),"runs",value)
            isfile(joinpath(named,"split.json")) && !samefile(path,named) &&
                error("ambiguous run name, supply a directory path")
        end
    else
        path = checked_run(value)
    end
    !islink(path) && !islink(joinpath(path,"split.json")) || error("linked run or split")
    return path
end

# Content checks authenticate the saved columns. The row generator used
# to reconstruct history must also enumerate them in the same order.
function verify_issue_rows(rows,folder=table())
    n = length(rows)
    issue = column(folder,"issues.i64",Int64,n)
    kind = column(folder,"kinds.i8",Int8,n)
    view = column(folder,"views.i8",Int8,n)
    arrived = column(folder,"arrived.i64",Int64,n)
    known = column(folder,"known_hours.i64",Int64,n)
    for (i,r) in pairs(rows)
        # Preliminary tables can precede station estimates. Only the
        # archive view always has the same hour limit at both stages.
        issue[i]==r.issue && kind[i]==Int(r.kind) && view[i]==r.view &&
            arrived[i]==r.moment-60r.late && (r.view==1 || known[i]==r.known.hour) ||
            error("reconstructed issue differs from the training table at row $i")
    end
    return nothing
end

# The training archive stores seven quantiles for each of the eight targets.
# Recover marginal probabilities in normal-score space with the calibration
# grid and erfc, independently of the service's approximations and inversion.
function verification_probability(q, tail, k, x)
    x == -Inf && return 0.
    x == Inf && return 1.
    j = searchsortedlast(view(q,:,k),x)
    if j > 0 && q[j,k] == x
        return PROBS[j]
    elseif 0 < j < 7
        fraction = (x-q[j,k])/(q[j+1,k]-q[j,k])
        return normal_cdf(ZSCORE[j]+fraction*(ZSCORE[j+1]-ZSCORE[j]))
    end
    # Beyond an end knot, r = w + tail*w^2. Scaling by sqrt(r)
    # avoids a cancellation near the knot and overflow in tail*r.
    edge, next, direction = j==0 ? (1,2,-1.) : (7,6,1.)
    r = (x-q[edge,k])/(q[edge,k]-q[next,k])*abs(ZSCORE[edge]-ZSCORE[next])
    root = sqrt(r)
    h = .5/root
    w = iszero(tail) ? r : root/(h+hypot(h,sqrt(tail)))
    return normal_cdf(ZSCORE[edge]+direction*w)
end

# At the grid knots let S be the sum of the hourly CDFs and B the largest
# of all eight raw CDFs. A crossing adds mass at most as fast as S.
# Therefore S-C is the running maximum of S-B, starting at zero. Between
# knots apply this lower bound on the overlap to B interpolated in S.
function verification_limits(q, tail)
    size(q)==(7,8) && all(isfinite,q) && all(>(0),diff(q;dims=1)) &&
        isfinite(tail) && tail>=0 || error("invalid verification knots")
    points = [-Inf; collect(SF.STORM_LEVELS_NT); vec(minimum(q;dims=2)); Inf]
    knots = sort!(unique!(points .+ 0.))  # coalesce both signs of zero
    marginals(x) = ntuple(k -> verification_probability(q,tail,k,x),8)
    values = marginals.(knots)
    total(p) = sum(p[1:7])
    mass = total.(values)
    raw = maximum.(values)
    overlap = accumulate(max,mass .- raw)
    function crossing(x)
        x == Inf && return 1.
        j = searchsortedlast(knots,x)
        h = marginals(x)
        s = total(h)
        span = mass[j+1]-mass[j]
        t = span>0 ? clamp((s-mass[j])/span,0.,1.) : 0.
        b = raw[j]+t*(raw[j+1]-raw[j])
        return max(maximum(h[1:7]),min(b,s-overlap[j]))
    end
    function limits(k)
        v = clamp.(q[k,:],SF.LOWEST_DST_NT,SF.HIGHEST_DST_NT)
        lo, hi = minimum(v), minimum(view(v,1:7))
        # Bracket in nT. No quantile or inverse from the service enters here.
        if crossing(lo) >= PROBS[k]
            hi = lo
        else
            while hi-lo > 1e-10
                x = (lo+hi)/2
                if crossing(x) >= PROBS[k]
                    hi = x
                else
                    lo = x
                end
            end
        end
        v[end] = hi
        return v
    end
    odds = [verification_probability(q,tail,k,x) for x in SF.STORM_LEVELS_NT, k in 1:8]
    odds[:,end] .= crossing.(SF.STORM_LEVELS_NT)
    return (;low=limits(2),median=limits(4),high=limits(6),odds)
end

verification_limits(X,j,tail) = verification_limits(Float64.(X[2:8,:,j]),tail)

function verification_limits(X,m,j,tail)
    m in (3,5,7) || throw(ArgumentError("expected the 5%, 50% or 95% limit"))
    return verification_limits(X,j,tail)[m ÷ 2]
end

function range_differences(f, expected)
    return (maximum(abs.(f.low .- expected.low)),
            maximum(abs.(f.median .- expected.median)),
            maximum(abs.(f.high .- expected.high)))
end

# A nearby tree threshold can explain a change in the raw knots. It cannot
# explain reporting limits or odds inconsistent with the actual forecast.
function verify_reported_ranges(f, tail, tolerance)
    all(d->d.tail==tail,f.distributions) || error("unexpected distribution tail")
    current = verification_limits([d.values[k] for k in 1:7, d in f.distributions],tail)
    all(x->x<=tolerance,range_differences(f,current)) ||
        error("forecast limits disagree with its own quantiles")
    # The grid is identical. The independent CDF and crossing
    # calculations allow only floating-point evaluation differences.
    maximum(abs.(f.odds .- current.odds)) <= 1e-11 ||
        error("forecast odds disagree with its own quantiles")
    return nothing
end

# When a threshold moved on rounding, the recomputed raw knots must agree
# with the training archive. Reapply the service's crossing rule as well.
function rounded_ranges_match(d, X, j, expected, tolerance)
    maximum(abs(d[k].values[q]-X[q+1,k,j]) for k in 1:8, q in 1:7) <= tolerance || return false
    grid = SF.crossing_grid(d)
    for (p,m,reference) in ((.05,3,expected.low),(.5,5,expected.median),(.95,7,expected.high))
        limits = [clamp(SF.quantile_of(u,p),SF.LOWEST_DST_NT,SF.HIGHEST_DST_NT) for u in d]
        raw = clamp.(X[m,:,j],SF.LOWEST_DST_NT,SF.HIGHEST_DST_NT)
        maximum(abs.(limits .- raw)) <= tolerance || return false
        abs(SF.lowest_limit(d,limits,p,grid)-reference[end]) <= tolerance || return false
    end
    return true
end

# A service input one Float32 step from a training split can follow a
# different branch. Replay that row with the recorded inputs, checking
# the means, raw quantiles and projected limits at the same tolerance.
function rounded_forecast_matches(saved, j, i, x, value, known, expected, tolerance)
    (;dir,model,data) = saved
    function row(name,k)
        open(joinpath(dir,name)) do io
            seek(io,4k*(i-1))
            return read!(io,Vector{Float32}(undef,k))
        end
    end
    names = split(read(joinpath(dir,"names.txt"),String))
    y = row("inputs.f32",length(names))
    # A missing predictor can be valid on both sides. An infinite one
    # would otherwise satisfy Inf <= Inf in the relative error check.
    matches(a,b) = isnan(a) && isnan(b) ||
        isfinite(a) && isfinite(b) && abs(a-b)<=1e-5*max(1,abs(b))
    length(x)==length(y) && all(k->matches(x[k],y[k]),eachindex(y)) || return false
    final = Float64.(data[1,:,j])
    maximum(abs.(value .- final)) <= tolerance || return false
    base = Float64.(row("base.f32",8))
    spread = Float64.(row("spread.f32",8))
    second = Float64.(row("second.f32",8))
    level = Float64(only(row("level.f32",1)))
    zero_ = Float64(y[feature(names,"zero_level")])
    point = [base[k]+model.corrections[k](y) for k in 1:8]
    for k in 1:7
        point[k] += SF.opinion_weight(model.second,k,level-zero_)*(second[k]-point[k])
    end
    clamp!(point,SF.LOWEST_DST_NT,SF.HIGHEST_DST_NT)
    point[end] = minimum(point)
    maximum(abs.(point .- final)) <= tolerance || return false
    error_sd = y[feature(names,"level_error")]
    uncertain = isfinite(error_sd) ? SF.unlearned_level_error(known) : 0.
    d = [SF.with_added_error(SF.error_distribution(model,y,k,final[k],zero_,level,
         SF.storm_size(k,level-zero_,base[k]-zero_,spread[k],spread[7])),uncertain) for k in 1:8]
    return rounded_ranges_match(d,data,j,expected,tolerance)
end

function verified_reconstruction(source,folder; archive_only=false)
    dir = diagnostic_run(source)
    model,pick,data = verified_package(dir,folder)
    estimates = archive_only ? nothing : read_estimates()
    rows = archive_only ? table_rows() : table_rows(estimates)
    verify_issue_rows(rows)
    h = table_history(rows)
    return (;dir,model,pick,data,rows,h,estimates)
end
