include("julia_boost.jl")

model_type(engine) = engine === :julia ? JuliaBoost.Model : String

# Reuse the same design, folds, sample weights and tree-size controls.
# Treat unrecognized settings as an error. The learners have different
# histogram grids, missing-value rules, sampling and leaf estimators.
function julia_config(text)
    dict = Dict{String,String}()
    for token in split(text)
        parts = split(token,'=';limit=2)
        length(parts)==2 && !isempty(parts[2]) || error("invalid training option $token")
        key,value = parts
        haskey(dict,key) && error("repeated training option $key")
        dict[key] = value
    end
    return dict
end

function fitting_data(f,engine,x,y,w,settings)
    if engine === :lightgbm
        return with_data(f,x,y,w,settings)
    end
    engine === :julia || error("unknown training engine")
    config = julia_config(settings)
    return f(JuliaBoost.data(x,y,w;max_bin=parse(Int,config["max_bin"])))
end

function julia_options(config)
    for (name,required) in (("num_threads","1"), ("deterministic","true"), ("force_col_wise","true"),
                            ("bagging_freq","1"), ("verbose","-1"))
        pop!(config,name) == required || error("unsupported setting for $name")
    end
    pop!(config,"max_bin")
    objective = pop!(config,"objective")
    objective in ("quantile","regression") || error("unsupported objective")
    opts = JuliaBoost.Options(;leaves=parse(Int,pop!(config,"num_leaves")),
        min_leaf=parse(Int,pop!(config,"min_data_in_leaf")),
        eta=parse(Float64,pop!(config,"learning_rate")),
        penalty=parse(Float64,pop!(config,"lambda_l2")),
        rows=parse(Float64,pop!(config,"bagging_fraction")),
        features=parse(Float64,pop!(config,"feature_fraction")),
        quantile=objective=="quantile" ? parse(Float64,pop!(config,"alpha")) : nothing,
        seed=parse(Int,pop!(config,"seed")))
    isempty(config) || error("unknown training settings: $(join(sort!(collect(keys(config))),", "))")
    return JuliaBoost.validate(opts)
end

function boost(d::JuliaBoost.Data,settings,steps,design,indices)
    config = julia_config(settings)
    parse(Int,config["max_bin"]) == d.missing_bin || error("changed histogram size")
    model = JuliaBoost.fit(d,julia_options(config),steps)
    return model,JuliaBoost.prediction(model,design,indices)
end
write_forest(io,name,models::AbstractVector{JuliaBoost.Model}) = JuliaBoost.write_ensemble(io,name,models)

# The portable model averages Float32 leaves. Rounding each leaf before
# summation can change a saved prediction even when all trees are correct.
# Use the deployed representation on held issues, keeping the individual
# out-of-fold fits at their original precision on training rows.
function held_prediction(models::AbstractVector{JuliaBoost.Model}, design, indices)
    Base.require_one_based_indexing(design)
    io = IOBuffer()
    JuliaBoost.write_ensemble(io,"held",models)
    forest = SF.read_ensemble(IOBuffer(take!(io)))
    SF.input_count(forest) <= size(design,1) == first(models).inputs ||
        throw(DimensionMismatch("wrong held design width"))
    return map(indices) do i
        x = SF.checked_tree_inputs(view(design,:,i))
        SF.unchecked_tree_sum(forest,x)
    end
end
