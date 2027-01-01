function truth(n)
    obs = matrix(table(), "targets", 7, n)
    return vcat(obs, minimum(obs; dims=1))
end

const WIND_LEAVES = (300, 1000, 2000, 2000, 6000, 6000, 6000)
# Do not time two histogram layouts during a reproducible fit.
const TREE_DATA = "num_threads=1 max_bin=63 verbose=-1 deterministic=true force_col_wise=true"
const COMMON = "$TREE_DATA seed=1 bagging_freq=1"

# A one-ulp change in this penalty can reverse the default branch at a
# threshold with no missing samples. Sum the binary weights exactly
# once per pressure run, round after scaling, and keep this out of the
# per-tree loop. The result is independent of reduction and SIMD order.
function pressure_penalty(weights)
    isempty(weights) && error("no eligible pressure weights")
    all(x -> isfinite(x) && x > 0, weights) || error("invalid pressure weight")
    total = sum(Rational{BigInt}, weights)
    value = Float64(10 * total / length(weights))
    isfinite(value) && value > 0 || error("invalid pressure penalty")
    return value
end

# New wind tables retain the measurements used by the service before
# the Float32 feature conversion. They only scale the held ensemble.
# Labels, weights, sample selection and individual folds use their
# historical inputs. Tables without the pair keep the original scale.
function held_scale(names,X,wind,scale)
    folder = table()
    wind_scale_group(folder).exact || return scale
    info = verify_wind_axis(folder;details=true)
    info.exact || error("wind scales changed during training")
    n = length(scale)
    values = reshape(column(folder,last(info.names),Float64,2n),2,n)
    vb = column(folder,"wind_size.f32",Float32,n)
    check_wind_scales(values,names,X,vb)
    return values[wind ? 1 : 2,:]
end

# The parent mean fit and both continuations must select identical
# training rows, including the inverse sampling weights for quiet hours.
function mean_sample(s,level,base)
    keep = [level[i] <= -25 || base[8,i] <= -30 || abs(base[8,i]-level[i]) >= 12 ||
            level[i] >= 15 ? 1.0 : .35 for i in 1:s.n]
    return s.train .& (uniforms(2,s.n) .< keep), 1 ./ keep
end

function regress(dir, stage)
    s = masks_for(dir)
    n = s.n
    wind, pressure = stage == :wind, stage == :pressure
    steps = wind || pressure ? 200 : 300
    parms = "$COMMON objective=regression feature_fraction=0.35 bagging_fraction=0.7"
    if wind || pressure
        names, X = features(table(), "wind_", n)
        scale = wind ? Float64.(column(table(), "wind_size.f32", Float32, n)) :
                       Float64.(X[feature(names, "p_now"),:])
        Y = matrix(table(), wind ? "wind_targets" : "pressure_targets", 7, n)
        valid = isfinite.(scale) .& (scale .> 0)
        wind && (valid .&= s.kind .!= 3)
        keep = wind ? clamp.(scale ./ 4, .15, 1.) : clamp.(sqrt.(ifelse.(valid, scale, 0.)) ./ 5, .06, .6)
        use = s.train .& valid .& wind_mask(s) .& (s.kind .<= (wind ? 2 : 1)) .& (uniforms(1,n) .< keep)
        weights = (wind ? clamp.(scale, .3, 30.) : scale) ./ keep
        l2 = wind ? 10.0 : pressure_penalty(weights[use])
        parms *= " learning_rate=0.05 num_leaves=31 lambda_l2=$l2"
        base = nothing
    elseif stage == :mean
        names, X = features(dir, "", n)
        base = matrix(dir, "base", 8, n)
        Y = truth(n)
        scale = Float64.(column(dir, "level.f32", Float32, n))
        valid = trues(n)
        use, weights = mean_sample(s,scale,base)
        parms *= " learning_rate=0.07 num_leaves=48 lambda_l2=5"
    else
        error("unknown regression stage")
    end
    engine = tree_engine()
    exact = false
    if engine === :julia && (wind || pressure)
        measured = held_scale(names,X,wind,scale)
        exact = measured !== scale
        if exact
            for i in eachindex(scale)
                s.test[i] || continue
                scale[i] = measured[i]
                # Positive subnormal pressures can round all the way
                # to zero in the feature matrix.
                pressure && (valid[i] = scale[i] > 0)
            end
        end
    end
    train = findall(use)
    serve = findall(valid .& (s.train .| s.test))
    println(stage, " fit rows ", length(train), ", predicted rows ", length(serve))
    isempty(train) && error("no eligible rows")
    result = fill(NaN32, size(Y))
    # A ratio cannot be learned at zero pressure. Its prediction is
    # still exactly zero, as in SF.predict_wind! for a finite measurement.
    if pressure
        for i in eachindex(scale)
            if iszero(scale[i]) && (s.train[i] || s.test[i])
                fill!(view(result,:,i),0f0)
            end
        end
    end
    held_rows = engine === :julia ? findall(valid .& s.test) : Int[]
    models = Matrix{model_type(engine)}(undef, FOLDS, size(Y,1))
    # Each target has a separate result row. Sum folds in a fixed order.
    Threads.@threads for h in axes(Y,1)
        leaves = wind ? WIND_LEAVES[h] : pressure ? 300 : 1500
        settings = "$parms min_data_in_leaf=$leaves"
        accum = zeros(n)
        for fold in 0:FOLDS-1
            rows = filter(i -> s.fold[i] != fold && isfinite(Y[h,i]), train)
            idx = filter(i -> s.train[i] ? s.fold[i] == fold : engine !== :julia, serve)
            label = map(rows) do i
                y = Float64(Y[h,i])
                wind ? clamp(y/scale[i], 0., 5.) : pressure ? clamp(y/sqrt(scale[i]), 0., 4.) : y-base[h,i]
            end
            model, v = fitting_data(engine,X[:,rows], label, weights[rows], settings) do data
                boost(data, settings, steps, X, idx)
            end
            models[fold+1,h] = model
            accum[idx] .+= v
        end
        if !isempty(held_rows)
            accum[held_rows] = held_prediction(models[:,h], X, held_rows)
        end
        for i in serve
            p = s.train[i] || engine === :julia ? accum[i] : accum[i] / FOLDS
            result[h,i] = wind ? scale[i]*max(0.,p) : pressure ? scale[i]*max(0.,p)^2 : p+base[h,i]
        end
    end
    prefix = stage == :mean ? "correction" : string(stage)
    open(joinpath(dir, stage == :mean ? "corrections.trees" : "$prefix.trees"), "w") do io
        write(io, "STORMTR1")
        for h in axes(Y, 1)
            write_forest(io, "$(prefix)_$h", models[:,h])
        end
    end
    # Pressure can remain available when the total field is missing.
    # Recompute both held continuations as in the service on precise tables.
    wind && write(joinpath(dir, "served.u8"), UInt8.(exact ? s.test : valid .& s.test))
    write(joinpath(dir, wind ? "driver.f32" : "$stage.f32"), result)
    return nothing
end
