const RFOLDS = 3
const QUANTILE_SETTINGS = "$COMMON objective=quantile learning_rate=0.07 num_leaves=16 min_data_in_leaf=250 feature_fraction=0.3 bagging_fraction=0.6 lambda_l2=5"

function point_array(dir,n)
    stored = matrix(dir,"final",8,n)
    # A NaN can mark an unused row. Infinity must never turn into a
    # plausible finite point at either physical bound.
    any(isinf,stored) && error("infinite stored point forecast")
    point = clamp.(Float64.(stored), -2000.,100.)
    for i in 1:n
        point[8,i] = minimum(@view point[:,i])
    end
    return point
end

# A package compares 4,000 rows to the serving code. A missing point
# on any other held row is still invalid. Unused rows may carry NaNs.
function held_points(dir,n,rows)
    values = point_array(dir,n)
    for row in rows
        row isa Integer && 0<=row<n || error("invalid held point index")
        all(isfinite,@view values[:,row+1]) || error("invalid held point at row $row")
    end
    return values
end

function range_data(dir)
    s = masks_for(dir)
    names, x = features(dir,"",s.n)
    zero = Float64.(x[feature(names,"zero_level"),:])
    level = Float64.(column(dir,"level.f32",Float32,s.n))
    error_sd = Float64.(x[feature(names,"level_error"),:])
    base = matrix(dir, "base", 8, s.n)
    spread = matrix(dir,"spread",8,s.n)
    value = point_array(dir,s.n)
    y = truth(s.n)
    scale = [SF.storm_size(h,level[i]-zero[i],base[h,i]-zero[i],Float64(spread[h,i]),
                           Float64(spread[7,i])) for h in 1:8, i in 1:s.n]
    keep = [level[i] <= -25 || value[8,i] <= -30 || abs(value[8,i]-level[i]) >= 12 ? 1. : .25 for i in 1:s.n]
    eligible = s.train .& vec(all(isfinite,value; dims=1))
    selected = findall(eligible .& (uniforms(3,s.n) .< keep))
    own = findall(eligible .& (s.kind .== 0) .& (s.issue .% 60 .== 0))
    test = findall(s.test)
    !isempty(selected) && !isempty(own) || error("missing interval training rows")
    z = (y[:,selected] .- value[:,selected]) ./ scale[:,selected]
    wt = 1 ./ keep[selected]
    fold = mod.(s.years .÷ 2, RFOLDS)
    println("Interval models from ", length(selected), " training rows")
    return (; s,x,zero,level,error_sd,value,scale,selected,own,test,z,wt,fold)
end

# Every lead shares the large matrix of measurements at issue. Only
# the two point-forecast differences depend on the lead. Keep their
# original Float64 subtraction followed by one conversion to Float32.
struct IntervalFeatures <: AbstractMatrix{Float32}
    common::Matrix{Float32}
    offsets::Matrix{Float32}
    function IntervalFeatures(x::Matrix{Float32},point,baseline,level)
        Base.require_one_based_indexing(point,baseline,level)
        n = size(x,2)
        n==length(point)==length(baseline)==length(level) ||
            throw(DimensionMismatch("inconsistent interval feature columns"))
        extra = Matrix{Float32}(undef,2,n)
        for i in 1:n
            extra[1,i] = point[i]-baseline[i]
            extra[2,i] = point[i]-level[i]
        end
        return new(x,extra)
    end
end
Base.size(x::IntervalFeatures) = (size(x.common,1)+2,size(x.common,2))
Base.IndexStyle(::Type{IntervalFeatures}) = IndexCartesian()

@inline function Base.getindex(x::IntervalFeatures,j::Int,i::Int)
    @boundscheck checkbounds(x,j,i)
    n = size(x.common,1)
    return @inbounds j<=n ? x.common[j,i] : x.offsets[j-n,i]
end

# Fit and reference prediction need contiguous copies of selected
# columns. They may contain repeats or arrive in a different order.
function Base.getindex(x::IntervalFeatures,::Colon,indices::Vector{Int})
    checkbounds(x,:,indices)
    m,n = size(x)
    subset = Matrix{Float32}(undef,m,length(indices))
    for (j,i) in enumerate(indices)
        copyto!(subset,1+(j-1)*m,x.common,1+(i-1)*(m-2),m-2)
        subset[m-1,j] = x.offsets[1,i]
        subset[m,j] = x.offsets[2,i]
    end
    return subset
end

function fit_quantiles(dir, d, rounds=150)
    use, own, test = d.selected, d.own, d.test
    qo = fill(NaN,7,8,length(own))
    qu = fill(NaN,7,8,length(use))
    qt = zeros(7,8,length(test))
    engine = tree_engine()
    trees = Array{model_type(engine)}(undef,RFOLDS,7,8)
    Threads.@threads for h in 1:8
        X = IntervalFeatures(d.x,view(d.value,h,:),d.zero,d.level)
        for f in 0:RFOLDS-1
            train = [j for j in eachindex(use) if d.fold[use[j]] != f && isfinite(d.z[h,j])]
            r = findall(==(f),d.fold[use])
            o = findall(==(f),d.fold[own])
            idx = engine === :julia ? vcat(own[o], use[r]) : vcat(own[o], use[r], test)
            fitting_data(engine,X[:,use[train]], d.z[h,train], d.wt[train], TREE_DATA) do data
                for (k,p) in pairs(PROBS)
                    t, v = boost(data, "$QUANTILE_SETTINGS alpha=$p", rounds, X, idx)
                    trees[f+1,k,h] = t
                    a, b = length(o), length(o)+length(r)
                    qo[k,h,o] = v[1:a]
                    qu[k,h,r] = v[a+1:b]
                    if engine !== :julia
                        qt[k,h,:] .+= v[b+1:end] ./ RFOLDS
                    end
                end
            end
        end
        if engine === :julia
            for k in 1:7
                qt[k,h,:] = held_prediction(trees[:,k,h], X, test)
            end
        end
    end
    open(joinpath(dir,"range.trees"),"w") do io
        write(io,"STORMTR1")
        for h in 1:8, k in 1:7
            write_forest(io,"range_$(h)_$k",trees[:,k,h])
        end
    end
    for q in (qo,qu,qt)
        all(isfinite,q) || error("unpredicted quantile")
        for col in eachslice(q; dims=(2,3))
            sort!(col)
        end
    end
    return (;qo,qu,qt)
end

function widened(q, wide)
    y = similar(q,Float64)
    for i in axes(q,3), h in axes(q,2)
        mid = q[4,h,i]
        for k in 1:7
            v = mid+wide[k]*(q[k,h,i]-mid)
            y[k,h,i] = k == 1 ? v : max(v, y[k-1,h,i]+.001)
        end
    end
    return y
end

function calibration(d,q;io=nothing)
    wide = ones(7)
    for (k,p) in pairs(PROBS)
        k == 4 && continue
        ratios = Tuple{Float64,Float64}[]
        for i in axes(q,3), h in 1:8
            delta = q[k,h,i]-q[4,h,i]
            z = d.z[h,i]
            isfinite(z) && isfinite(delta) && abs(delta) > 1e-6 || continue
            push!(ratios, ((z-q[4,h,i])/delta, d.wt[i]))
        end
        isempty(ratios) && error("no width calibration observations")
        sort!(ratios; by=first)
        target = max(p,1-p) * sum(last,ratios)
        accum = 0.
        for (r,w) in ratios
            accum += w
            if accum >= target
                wide[k] = r
                break
            end
        end
    end
    all(x -> isfinite(x) && x>0,wide) || error("invalid learned width")
    wq = widened(q,wide)
    margin = calibration_score(.999)-calibration_score(.99)
    step = calibration_score(.99)-calibration_score(.95)
    grid = collect(0:30) .* .1
    rates = map(grid) do tail
        scale = margin*(1+tail*margin)
        misses = total = 0.
        for i in axes(q,3), h in 1:8
            z = d.z[h,i]
            isfinite(z) || continue
            lo = wq[1,h,i]-(wq[2,h,i]-wq[1,h,i])/step*scale
            hi = wq[7,h,i]+(wq[7,h,i]-wq[6,h,i])/step*scale
            (z < lo || z > hi) && (misses += d.wt[i])
            total += d.wt[i]
        end
        misses/total
    end
    i = argmin(abs.(rates .- .002))
    if !isnothing(io) && !hold_scores()
        println(io,"Weighted fraction outside the fitted 99.8% interval ",rates[i])
    end
    return wide, grid[i]
end

function in_nt(d, rows, q, wide)
    y = widened(q,wide)
    out = similar(y,Float32)
    for (j,i) in pairs(rows), h in 1:8
        curve = @view y[:,h,j]
        curve .= d.value[h,i] .+ d.scale[h,i] .* curve
        s = d.error_sd[i]
        extra = isnan(s) ? 0. : max(s^2 - SF.LEVEL_ERROR_LEARNED_NT^2, 0.)
        sd = (curve[6]-curve[2])/(2calibration_score(.95))
        factor = sqrt(1+extra/sd^2)
        mid = curve[4]
        out[:,h,j] .= mid .+ factor .* (curve .- mid)
        v = @view out[:,h,j]
        all(isfinite,v) && all(>(0),diff(v)) || error("invalid learned range at issue $i")
    end
    return permutedims(out,(3,2,1))
end

# Range files participate in the training receipt. Keep the NumPy array
# format, but make file order and ZIP timestamps independent of the run.
# ZIP represents local calendar fields. Convert noon on a fixed date to
# local epoch seconds so hosts in different time zones write the same bytes.
function write_interval_archive(path, arrays)
    stamp = time(Base.Libc.TmStruct(0, 0, 12, 1, 0, 100, 0, 0, -1))
    archive = ZipFile.Writer(path)
    try
        for name in sort!(collect(keys(arrays)))
            member = ZipFile.addfile(archive, name * ".npy"; mtime=Float64(stamp))
            try
                NPZ.npzwritearray(member, arrays[name])
            finally
                close(member)
            end
        end
    finally
        close(archive)
    end
end

function save_intervals(dir,d,results)
    wide, tail = calibration(d,results.qu;io=stdout)
    println("Calibration factors ", wide, ", tail ", tail)
    # Retain the original, unspaced curves to replay the live range controller.
    full = findall(i -> d.s.kind[i] == 0 && d.s.issue[i]%60 == 0, d.test)
    r = d.test[full]
    nominal = Array{Float64}(undef,length(r),7,7)
    for (j,i) in pairs(r), h in 1:7, k in 1:7
        mid = results.qt[4,h,full[j]]
        curve = mid+wide[k]*(results.qt[k,h,full[j]]-mid)
        nominal[j,h,k] = d.value[h,i] + d.scale[h,i]*curve
    end
    for (file, rows, q) in (("range", d.test,results.qt), ("range_training",d.own,results.qo))
        data = Dict{String,Any}("rows" => rows .- 1, "q" => in_nt(d,rows,q,wide),
                                "probabilities" => PROBS, "widening" => wide, "tail" => tail)
        if file == "range"
            data["replay_rows"] = r .- 1
            data["nominal_nt"] = nominal
            data["gap_nt"] = permutedims(.001 .* d.scale[1:7,r])
        end
        write_interval_archive(joinpath(dir,file*".npz"),data)
    end
end

function ranges(dir)
    d = range_data(dir)
    save_intervals(dir,d,fit_quantiles(dir,d))
end

function read_ranges(dir, s)
    z = NPZ.npzread(joinpath(dir,"range.npz"))
    idx = findall(s.test)
    z["rows"] == idx .- 1 && z["probabilities"] == PROBS || error("intervals and split disagree")
    q = z["q"]
    size(q) == (length(idx),8,7) && all(isfinite,q) && all(>(0),diff(q;dims=3)) || error("invalid quantiles")
    t = z["tail"]
    isfinite(t) && t >= 0 && length(z["widening"]) == 7 &&
        all(x->isfinite(x) && x>0,z["widening"]) || error("invalid calibration")
    full = filter(i -> s.kind[i] == 0 && s.issue[i]%60 == 0, idx)
    z["replay_rows"] == full .- 1 && size(z["nominal_nt"]) == (length(full),7,7) &&
        size(z["gap_nt"]) == (length(full),7) && all(isfinite,z["nominal_nt"]) &&
        all(x->isfinite(x) && x>0,z["gap_nt"]) || error("invalid replay curves")
    return z
end

const MODEL_FILES = ("model.txt","wind_spread.txt","wind.trees","pressure.trees","corrections.trees","range.trees")
digest(path) = open(io -> bytes2hex(sha256(io)), path, "r")
function package_model(dir, out, identity; curve=training_curve(first(training_record(dir))["inputs"]))
    !isempty(strip(identity)) && !occursin(r"[\n\r=]",identity) || error("invalid model name")
    for name in ("check_rows.i64","check_values.f32")
        islink(joinpath(dir,name)) && error("linked package verification output")
    end
    !ispath(out) && !islink(out) || error("use a fresh model folder")
    s = masks_for(dir)
    z = read_ranges(dir,s)
    rows = z["rows"]
    length(rows) >= 4000 || error("need 4000 distinct test issues")
    chosen = sort!(randperm(Xoshiro(4),length(rows))[1:4000])
    values = held_points(dir,s.n,rows)[:,rows[chosen].+1]
    all(isfinite,values) || error("invalid check forecasts")
    check = Array{Float32}(undef,8,8,4000)
    check[1,:,:] = values
    check[2:8,:,:] = permutedims(z["q"][chosen,:,:],(3,2,1))
    mkpath(dirname(abspath(out)))
    tmp = mktempdir(dirname(abspath(out)); cleanup=false)
    try
        for name in MODEL_FILES[2:end]
            cp(joinpath(dir,name),joinpath(tmp,name))
        end
        open(joinpath(tmp,"model.txt"),"w") do io
            println(io,"identity=",identity)
            println(io,"equation=",textfile(dir,"equation"))
            println(io,"second_opinion=",textfile(dir,"second_opinion.txt"))
            for name in ("probabilities","widening")
                println(io,name,"=",join(z[name],','))
            end
            println(io,"tail=",z["tail"])
            curve==SF.Midpoints && println(io,"hourly_curve=midpoints")
            println(io,SF.wind_key(curve),"=",join(readlines(joinpath(table(),"wind_names.txt")),','))
            println(io,"inputs=",join(readlines(joinpath(dir,"names.txt")),','))
        end
        open(joinpath(tmp,"SHA256SUMS"),"w") do io
            for file in MODEL_FILES
                println(io,digest(joinpath(tmp,file)),"  ",file)
            end
        end
        SF.load_storm_model(tmp)
        # Install both columns together. Repeating a package export may
        # reuse an identical pair, but must never truncate a linked output.
        InputStore.publish(dir,"check_rows.i64"=>Int64.(rows[chosen]),"check_values.f32"=>check)
        mv(tmp,out)
    finally
        isdir(tmp) && rm(tmp; recursive=true)
    end
    return nothing
end
