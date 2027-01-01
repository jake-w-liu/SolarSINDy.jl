# LightGBM's public C API. Only training needs the shared library.
# Keep feature vectors contiguous, one column per issue, so the library sees
# a row-major matrix. Handles, output storage and thread counts are per fit.
include("library.jl")

# A literal library path in ccall can load the optional reference
# engine while compiling a Julia fit, even when that branch never runs.
const REFERENCE_LIBRARY = Libdl.LazyLibrary(LIBRARY)
const Handle = Ptr{Cvoid}
function check_lgb(code)
    iszero(code) || error("LightGBM: ", unsafe_string(ccall((:LGBM_GetLastError, REFERENCE_LIBRARY), Cstring, ())))
end

function with_data(f, x::Matrix{Float32}, y, weights, settings)
    n = size(x, 2)
    0 < n == length(y) == length(weights) || error("empty or misaligned fit")
    label, w = Float32.(y), Float32.(weights)
    all(isfinite, label) && all(v -> isfinite(v) && v > 0, w) || error("invalid label or weight")
    data = Ref{Handle}(C_NULL)
    check_lgb(ccall((:LGBM_DatasetCreateFromMat, REFERENCE_LIBRARY), Cint,
        (Ptr{Float32}, Cint, Int32, Int32, Cint, Cstring, Handle, Ref{Handle}),
        x, 0, n, size(x,1), 1, settings, C_NULL, data))
    try
        for (key, values) in (("label", label), ("weight", w))
            # An all-one vector selects weighted percentiles in LightGBM,
            # which interpolate differently from the ordinary sample quantile.
            key == "weight" && all(isone, weights) && continue
            check_lgb(ccall((:LGBM_DatasetSetField, REFERENCE_LIBRARY), Cint,
                (Handle, Cstring, Ptr{Float32}, Cint, Cint), data[], key, values, n, 0))
        end
        return f(data[])
    finally
        check_lgb(ccall((:LGBM_DatasetFree, REFERENCE_LIBRARY), Cint, (Handle,), data[]))
    end
end

function model_text(handle)
    buffer = Vector{UInt8}(undef, 1<<20)
    used = Ref{Int64}()
    while true
        check_lgb(ccall((:LGBM_BoosterSaveModelToString, REFERENCE_LIBRARY), Cint,
            (Handle, Cint, Cint, Cint, Int64, Ref{Int64}, Ptr{UInt8}),
            handle, 0, -1, 0, length(buffer), used, buffer))
        used[] > 0 || error("empty booster")
        used[] <= length(buffer) && return String(resize!(buffer, used[]-1))
        resize!(buffer, used[])
    end
end

function predict_matrix(handle, x::Matrix{Float32})
    n = size(x, 2)
    n > 0 || return Float64[]
    values = Vector{Float64}(undef, n)
    count = Ref{Int64}()
    check_lgb(ccall((:LGBM_BoosterPredictForMat, REFERENCE_LIBRARY), Cint,
        (Handle, Ptr{Float32}, Cint, Int32, Int32, Cint, Cint, Cint, Cint, Cstring, Ref{Int64}, Ptr{Float64}),
        handle, x, 0, n, size(x,1), 1, 0, 0, -1, "num_threads=1", count, values))
    count[] == n && all(isfinite, values) || error("invalid prediction")
    return values
end

function boost(data, settings, steps, design, indices)
    booster = Ref{Handle}(C_NULL)
    check_lgb(ccall((:LGBM_BoosterCreate, REFERENCE_LIBRARY), Cint, (Handle, Cstring, Ref{Handle}), data, settings, booster))
    try
        empty_tree = Ref{Cint}()
        for iter in 1:steps
            check_lgb(ccall((:LGBM_BoosterUpdateOneIter, REFERENCE_LIBRARY), Cint, (Handle, Ref{Cint}), booster[], empty_tree))
            iszero(empty_tree[]) || break
        end
        result = Vector{Float64}(undef, length(indices))
        for first in 1:50000:length(result)
            part = first:min(first + 49999, length(result))
            result[part] = predict_matrix(booster[], design[:,indices[part]])
        end
        return model_text(booster[]), result
    finally
        check_lgb(ccall((:LGBM_BoosterFree, REFERENCE_LIBRARY), Cint, (Handle,), booster[]))
    end
end

function threshold32(x)
    t = clamp(x, -Float64(floatmax(Float32)), Float64(floatmax(Float32)))
    y = Float32(t)
    return y <= t ? y : prevfloat(y)
end

"Convert the regression trees directly to the package's portable STORMTR1 representation."
function write_forest(io, name, models)
    leaves, rules, feature_ids = UInt8[], UInt8[], Int16[]
    left, right, thresholds, values = Int8[], Int8[], Float32[], Float32[]
    for text in models
        count = 0
        for line in eachsplit(text, '\n')
            startswith(line, "end of trees") && break
            startswith(line, "Tree=") && (count += 1)
            count > 0 && occursin('=', line) || continue
            k, vs = split(line, '='; limit=2)
            nums(T) = (parse(T, x) for x in eachsplit(vs))
            if k == "num_leaves"
                n = parse(Int, vs)
                1 <= n <= 127 || error("oversize tree")
                push!(leaves, n)
            elseif k == "split_feature"
                append!(feature_ids, (j+1 for j in nums(Int)))
            elseif k == "threshold"
                append!(thresholds, (threshold32(j) for j in nums(Float64)))
            elseif k == "decision_type"
                for code in nums(Int)
                    iseven(code) || error("categorical split unsupported")
                    push!(rules, (code >> 2) & 3 == 0 ? 2 : Int(!iszero(code & 2)))
                end
            elseif k == "left_child"
                append!(left, nums(Int8))
            elseif k == "right_child"
                append!(right, nums(Int8))
            elseif k == "leaf_value"
                append!(values, (Float32(x/length(models)) for x in nums(Float64)))
            end
        end
        count > 0 || error("missing trees")
    end
    length(values) == sum(leaves) && length(values)-length(leaves) == length(rules) ==
        length(feature_ids) == length(thresholds) == length(left) == length(right) || error("malformed tree")
    all(isfinite, values) && all(isfinite, thresholds) || error("nonfinite tree")
    write(io, UInt8(ncodeunits(name)), name, htol(Int32(length(leaves))), htol(0.0), leaves,
          htol.(feature_ids), htol.(thresholds), rules, left, right, htol.(values))
end

# PCG XSL RR 128/64. These starting states fix the sampling streams used
# by the published wind, pressure, correction and quantile experiments.
const STREAMS = (
    (UInt128(207833532711051698738587646355624148094), UInt128(194290289479364712180083596243593368443)),
    (UInt128(139756322654377766727085075210351969228), UInt128(121863417007658695389390353187995180015)),
    (UInt128(323726261719206589602543583274561722519), UInt128(222003063171874261427395693950637096479)))
function uniforms(seed, n)
    state, increment = STREAMS[seed]
    values = Vector{Float64}(undef, n)
    for i in eachindex(values)
        state = state * 0x2360ed051fc65da44385df649fccf645 + increment
        bits = bitrotate((state ⊻ (state >> 64)) % UInt64, -Int(state >> 122))
        values[i] = (bits >> 11) * 0x1.0p-53
    end
    return values
end
