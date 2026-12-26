# Evaluation of a gradient-boosted tree ensemble from its plain-text form.
struct Ensemble
    root::Vector{Int32}                                    # first node of each tree; negative = the tree is the single leaf -root
    feature::Vector{Int32}; threshold::Vector{Float32}; missing_left::Vector{Bool}; missing_zero::Vector{Bool}
    left::Vector{Int32}; right::Vector{Int32}              # positive = node, negative = -leaf
    leaf::Vector{Float32}; base::Float64
end
function read_ensemble(lines::Vector{String}, at::Int)
    head = split(lines[at]); head[1] == "ensemble" || error("model file: line $at should start an ensemble"); count = parse(Int, head[3]); base = parse(Float64, head[4])
    root = Int32[]; feature = Int32[]; threshold = Float32[]; ml = Bool[]; mz = Bool[]; left = Int32[]; right = Int32[]; leaf = Float32[]; at += 1
    for _ in 1:count
        leaves = parse(Int, lines[at]); nodes = length(feature); first_leaf = length(leaf)
        if leaves == 1
            push!(root, -Int32(first_leaf + 1)); append!(leaf, parse.(Float32, split(lines[at+1]))); at += 2; continue
        end
        f, t, d, a, b, v = (split(lines[at+k]) for k in 1:6); at += 7
        all(length(x) == leaves - 1 for x in (f, t, d, a, b)) && length(v) == leaves || error("model file: broken tree before line $at")
        child(c) = (k = parse(Int, c); k >= 0 ? Int32(nodes + k + 1) : -Int32(first_leaf - k))      # LightGBM writes leaf j as -(j+1)
        push!(root, Int32(nodes + 1)); append!(feature, parse.(Int32, f)); append!(threshold, parse.(Float32, t)); code = parse.(Int, d)
        append!(ml, [c & 2 != 0 for c in code]); append!(mz, [(c >> 2) & 3 == 0 for c in code])
        append!(left, child.(a)); append!(right, child.(b)); append!(leaf, parse.(Float32, v))
    end
    return head[2], Ensemble(root, feature, threshold, ml, mz, left, right, leaf, base), at
end
function (m::Ensemble)(x)
    s = 0.0
    @inbounds for r in m.root
        k = r
        while k > 0
            v = x[m.feature[k]]
            go = isnan(v) ? (m.missing_zero[k] ? 0f0 <= m.threshold[k] : m.missing_left[k]) : v <= m.threshold[k]
            k = go ? m.left[k] : m.right[k]
        end
        s += m.leaf[-k]
    end
    return s + m.base
end
