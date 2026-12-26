# Boosted regression trees: the fit, the prediction and the file format.
#
# The package evaluates the trees itself, so a forecast does not depend on the version of EvoTrees that
# is installed. EvoTrees is needed only to fit new trees. The six models of the served mixture were
# written by EvoTrees 0.18.7 and keep their files, because every forecast in the live record names the
# digest of these files. `test/reference/boosted_trees/` holds predictions that EvoTrees 0.18.7 made
# with them.

import BSON
import EvoTrees

"Version of EvoTrees that fits new trees. Fits with another version can differ in the last digits."
const GBM_EVOTREES_VERSION = string(pkgversion(EvoTrees))

"Seed of every fit of boosted trees, chosen before the study."
const GBM_DEFAULT_SEED = 22022026

# A tree in heap order: the children of node i are the nodes 2i and 2i + 1.
struct BoostedTree
    feature::Vector{Int}       # input that decides at a node
    limit::Vector{UInt8}       # a value in a bin up to this one goes to node 2i
    split::Vector{Bool}        # false at a leaf
    value::Vector{Float32}     # contribution of a leaf
end

"""
    BoostedTrees

A fitted sum of regression trees, made by [`gbm_fit`](@ref) or read by [`gbm_load`](@ref). `names`
holds the names of the inputs in the order of the matrix columns, `edges` the limits between the bins
of each input, `bias` the constant term and `trees` the trees.
"""
struct BoostedTrees
    names::Vector{String}
    edges::Vector{Vector{Float64}}
    bias::Float32
    trees::Vector{BoostedTree}

    function BoostedTrees(names, edges, bias, trees)
        length(names) == length(edges) || throw(ArgumentError(
            "boosted trees need the bin limits of every input",
        ))
        # A bin number is stored in one byte.
        all(e -> length(e) <= 254 && issorted(e) && all(isfinite, e), edges) || throw(ArgumentError(
            "the bin limits of boosted trees must be finite, ascending and at most 254 per input",
        ))
        isfinite(bias) || throw(ArgumentError("the constant term of boosted trees must be finite"))
        foreach(tree -> _check_tree(tree, length(names)), trees)
        return new(names, edges, bias, trees)
    end
end

function _check_tree(tree::BoostedTree, inputs::Int)
    nodes = length(tree.split)
    nodes >= 1 && length(tree.feature) == length(tree.limit) == length(tree.value) == nodes ||
        throw(ArgumentError("a boosted tree has an incomplete list of nodes"))
    for node in 1:nodes
        if tree.split[node]
            1 <= tree.feature[node] <= inputs && 2node + 1 <= nodes || throw(ArgumentError(
                "a boosted tree names an input or a node that does not exist",
            ))
        end
    end
    all(isfinite, tree.value) || throw(ArgumentError("a boosted tree has a nonfinite value"))
    return nothing
end

"""
    gbm_predict(model, X) -> Vector{Float64}

Predictions of fitted boosted trees, one for each row of `X`. The columns must have the order of the
training. The contributions are added in `Float32`, as in the fit, and the sum is returned as `Float64`.
"""
function gbm_predict(model::BoostedTrees, X::AbstractMatrix)
    inputs = length(model.names)
    size(X, 2) == inputs || throw(DimensionMismatch(
        "gbm_predict expects $inputs feature columns, received $(size(X, 2))",
    ))
    matrix = Matrix{Float64}(X)
    all(isfinite, matrix) || throw(ArgumentError("gbm_predict feature matrices must be finite"))
    rows = size(matrix, 1)
    bins = Matrix{UInt8}(undef, inputs, rows)          # the bins of one row lie side by side
    for j in 1:inputs, i in 1:rows
        bins[j, i] = searchsortedfirst(model.edges[j], matrix[i, j])
    end
    total = fill(model.bias, rows)
    for tree in model.trees
        # Every node and input was checked when the model was made.
        @inbounds for i in 1:rows
            node = 1
            while tree.split[node]
                node = 2node + (bins[tree.feature[node], i] > tree.limit[node])
            end
            total[i] += tree.value[node]
        end
    end
    all(isfinite, total) || throw(ArgumentError(
        "analog ensemble boosted prediction exceeded the finite Float32 range",
    ))
    return Float64.(total)
end

function _gbm_validate_matrix(X::AbstractMatrix)
    size(X, 1) >= 2 || throw(ArgumentError(
        "a analog ensemble boosted fit requires at least two training rows",
    ))
    size(X, 2) >= 1 || throw(ArgumentError(
        "a analog ensemble boosted fit requires at least one feature column",
    ))
    matrix = Matrix{Float64}(X)
    all(isfinite, matrix) || throw(ArgumentError(
        "analog ensemble boosted feature matrices must be finite",
    ))
    return matrix
end

"""
    gbm_fit(X, y; max_depth, nrounds, eta=0.05, min_weight=64,
                seed=$(GBM_DEFAULT_SEED), nbins=64, lambda=1.0, ...) -> BoostedTrees

Fit boosted regression trees with squared error on the processor. All rows and columns are used in
every round and the seed is fixed, so that repeated fits on the same inputs give the same trees.

`max_depth` counts the levels of nodes with the leaves, so a tree of depth 2 has one split. EvoTrees
counted in this way until version 0.18, and newer versions count the splits.

Targets must be finite and must not vanish or overflow in `Float32`, the number format of the fit.
"""
function gbm_fit(
        X::AbstractMatrix,
        y::AbstractVector;
        max_depth::Integer,
        nrounds::Integer,
        eta::Real=0.05,
        min_weight::Real=64,
        seed::Integer=GBM_DEFAULT_SEED,
        nbins::Integer=64,
        lambda::Real=1.0,
        L2::Real=1.0,
        gamma::Real=0.0,
        rowsample::Real=1.0,
        colsample::Real=1.0,
        feature_names=nothing)
    matrix = _gbm_validate_matrix(X)
    length(y) == size(matrix, 1) || throw(DimensionMismatch(
        "analog ensemble boosted target length must equal the training row count",
    ))
    target = Vector{Float64}(y)
    all(isfinite, target) || throw(ArgumentError(
        "analog ensemble boosted targets must be finite",
    ))
    all(value -> begin
        encoded = Float32(value)
        isfinite(encoded) && (value == 0.0 || encoded != 0.0f0)
    end, target) || throw(ArgumentError(
        "analog ensemble boosted targets exceed the supported Float32 range",
    ))
    2 <= Int(max_depth) <= 12 || throw(ArgumentError(
        "analog ensemble boosted max_depth must be between 2 and 12",
    ))
    1 <= Int(nrounds) <= 2048 || throw(ArgumentError(
        "analog ensemble boosted nrounds must be between 1 and 2048",
    ))
    2 <= Int(nbins) <= 255 || throw(ArgumentError(
        "analog ensemble boosted nbins must be between 2 and 255",
    ))
    Int(seed) >= 0 || throw(ArgumentError("analog ensemble boosted seed must be nonnegative"))
    all(isfinite, (Float64(eta), Float64(min_weight), Float64(lambda),
                   Float64(L2), Float64(gamma))) || throw(ArgumentError(
        "analog ensemble boosted scalar hyperparameters must be finite",
    ))
    Float64(eta) > 0 || throw(ArgumentError("analog ensemble boosted eta must be positive"))
    Float64(min_weight) >= 0 || throw(ArgumentError(
        "analog ensemble boosted min_weight must be nonnegative",
    ))
    Float64(lambda) >= 0 || throw(ArgumentError("analog ensemble boosted lambda must be nonnegative"))
    Float64(L2) >= 0 || throw(ArgumentError("analog ensemble boosted L2 must be nonnegative"))
    0 < Float64(rowsample) <= 1 || throw(ArgumentError(
        "analog ensemble boosted rowsample must lie in (0, 1]",
    ))
    0 < Float64(colsample) <= 1 || throw(ArgumentError(
        "analog ensemble boosted colsample must lie in (0, 1]",
    ))
    names = feature_names === nothing ?
        ["x$(j)" for j in 1:size(matrix, 2)] : collect(String.(feature_names))
    length(names) == size(matrix, 2) || throw(DimensionMismatch(
        "analog ensemble boosted feature names must match the training column count",
    ))
    allunique(names) || throw(ArgumentError(
        "analog ensemble boosted feature names must be unique",
    ))
    config = EvoTrees.EvoTreeRegressor(
        loss=:mse, metric=:rmse, nrounds=Int(nrounds), bagging_size=1,
        early_stopping_rounds=typemax(Int), L2=Float64(L2),
        lambda=Float64(lambda), gamma=Float64(gamma), eta=Float64(eta),
        max_depth=Int(max_depth) - 1, min_weight=Float64(min_weight),
        rowsample=Float64(rowsample), colsample=Float64(colsample),
        nbins=Int(nbins), seed=Int(seed), tree_type=:binary, device=:cpu,
    )
    fitted = EvoTrees.fit(
        config; x_train=matrix, y_train=target, feature_names=names, verbosity=0,
    )
    all(fitted.info[:feattypes]) || error("EvoTrees treated a numeric input as a category")
    trees = [BoostedTree(tree.feat, tree.cond_bin, tree.split, vec(tree.pred))
             for tree in fitted.trees]
    all(tree -> all(isfinite, tree.value), trees) || throw(ArgumentError(
        "analog ensemble boosted fit produced nonfinite Float32 tree predictions",
    ))
    return BoostedTrees(names, [Vector{Float64}(e) for e in fitted.info[:edges]],
                        only(fitted.bias), trees)
end

const _TREE_FILE = "SolarSINDy boosted trees 1"

"""
    gbm_save(model, path) -> path

Write fitted boosted trees to a BSON file.
"""
function gbm_save(model::BoostedTrees, path::AbstractString)
    islink(path) && throw(ArgumentError(
        "refusing to write a analog ensemble boosted model through a symlink: $path",
    ))
    directory = dirname(abspath(path))
    isdir(directory) || mkpath(directory)
    trees = [Dict{Symbol,Any}(:feature => tree.feature, :limit => tree.limit,
                              :split => tree.split, :value => tree.value) for tree in model.trees]
    BSON.bson(path, Dict{Symbol,Any}(:format => _TREE_FILE, :names => model.names,
                                     :edges => model.edges, :bias => [model.bias], :trees => trees))
    return path
end

"""
    gbm_load(path) -> BoostedTrees

Read boosted trees that [`gbm_save`](@ref) or EvoTrees 0.18 has written. Only names and numbers are
taken from the file. It cannot create any other object.
"""
function gbm_load(path::AbstractString)
    islink(path) && throw(ArgumentError(
        "refusing to read a analog ensemble boosted model through a symlink: $path",
    ))
    isfile(path) || throw(ArgumentError(
        "analog ensemble boosted model file not found: $path",
    ))
    document = BSON.parse(path)
    get(document, :format, nothing) == _TREE_FILE && return _stored_trees(document)
    haskey(document, :model) && return _evotrees_trees(document[:model])
    throw(ArgumentError("not a file of boosted trees: $path"))
end

# BSON.jl stores an array of numbers as the name of its type, its size and its bytes.
function _stored_numbers(::Type{T}, entry) where {T}
    T === UInt8 && entry isa Vector{UInt8} && return copy(entry)
    entry isa AbstractDict && get(entry, :tag, nothing) == "array" &&
        last(entry[:type][:name]) == string(T) && entry[:data] isa Vector{UInt8} &&
        length(entry[:data]) == prod(entry[:size]) * sizeof(T) ||
        throw(ArgumentError("a file of boosted trees holds no $T numbers where they are expected"))
    return collect(reinterpret(T, entry[:data]))
end

_stored_list(entry) = entry isa AbstractDict ? entry[:data] : entry
_stored_name(entry) = String(entry isa AbstractDict ? entry[:name] : entry)

_stored_trees(document) = BoostedTrees(
    _stored_name.(_stored_list(document[:names])),
    [_stored_numbers(Float64, edges) for edges in _stored_list(document[:edges])],
    only(_stored_numbers(Float32, document[:bias])),
    [BoostedTree(_stored_numbers(Int, tree[:feature]), _stored_numbers(UInt8, tree[:limit]),
                 _stored_numbers(Bool, tree[:split]), _stored_numbers(Float32, tree[:value]))
     for tree in _stored_list(document[:trees])],
)

# EvoTrees 0.18 stores the loss, the number of outputs, the trees and a table of settings. The first
# tree is a single leaf with the constant term.
function _evotrees_trees(model)
    loss, outputs, trees, info = model[:data]
    last(loss[:name]) == "MSE" && outputs[:data] == [0x01] && all(_stored_numbers(Bool, info[:feattypes])) ||
        throw(ArgumentError("only regression trees with squared error and numeric inputs are read"))
    stored = map(trees) do tree
        feature, limit, _, _, value, split = tree[:data]
        BoostedTree(_stored_numbers(Int, feature), _stored_numbers(UInt8, limit),
                    _stored_numbers(Bool, split), _stored_numbers(Float32, value))
    end
    first(stored).split == [false] || throw(ArgumentError(
        "the first tree of an EvoTrees 0.18 model must be its constant term",
    ))
    return BoostedTrees(_stored_name.(_stored_list(info[:feature_names])),
                        [_stored_numbers(Float64, edges) for edges in _stored_list(info[:edges])],
                        only(first(stored).value), stored[2:end])
end
