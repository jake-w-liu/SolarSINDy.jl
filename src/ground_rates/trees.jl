# Evaluation of a gradient-boosted tree ensemble from its plain-text form.
struct Ensemble
    root::Vector{Int32}                                    # first node of each tree; negative = the tree is the single leaf -root
    feature::Vector{Int32}; threshold::Vector{Float32}; missing_left::Vector{Bool}; missing_zero::Vector{Bool}
    left::Vector{Int32}; right::Vector{Int32}              # positive = node, negative = -leaf
    leaf::Vector{Float32}; base::Float64
end

# The text format uses zero-based split indices and -(i+1) for leaf i.
# Validate each tree before converting its indices to ensemble offsets.
function check_children(left, right, line)
    n = length(left)
    seen = falses(2n+1)
    stack = Int[0]
    while !isempty(stack)
        k = pop!(stack)
        -n-1<=k<n || error("model file: invalid child in tree at line $line")
        index = k+n+2
        seen[index] && error("model file: repeated child or cycle in tree at line $line")
        seen[index] = true
        if k>=0
            push!(stack, left[k+1], right[k+1])
        end
    end
    all(seen) || error("model file: incomplete tree at line $line")
end

function read_ensemble(lines::Vector{String}, at::Int, inputs::Integer=typemax(Int32))
    1<=at<=length(lines) || error("model file: missing ensemble at line $at")
    head = split(lines[at])
    length(head)==4 && head[1]=="ensemble" || error("model file: expected ensemble at line $at")
    count = parse(Int, head[3])
    base = parse(Float64, head[4])
    0<=count<=(length(lines)-at)÷2 && isfinite(base) ||
        error("model file: invalid or truncated ensemble at line $at")
    root = Int32[]
    feature = Int32[]
    threshold = Float32[]
    ml, mz = Bool[], Bool[]
    left, right = Int32[], Int32[]
    leaf = Float32[]
    at += 1
    for _ in 1:count
        at<=length(lines) || error("model file: missing tree at line $at")
        leaves = parse(Int, lines[at])
        nodes, first_leaf = length(feature), length(leaf)
        1<=leaves<=typemax(Int32)-first_leaf || error("model file: invalid leaf count at line $at")
        finish = at + (leaves==1 ? 1 : 6)
        finish<=length(lines) || error("model file: incomplete tree at line $at")
        values = parse.(Float32, split(lines[finish]))
        length(values)==leaves && all(isfinite,values) ||
            error("model file: invalid leaf values at line $finish")
        if leaves==1
            push!(root, -Int32(first_leaf+1))
        else
            f, t, d, a, b = (split(lines[at+k]) for k in 1:5)
            all(x->length(x)==leaves-1,(f,t,d,a,b)) || error("model file: broken tree at line $at")
            columns = parse.(Int32, f)
            cuts = parse.(Float32, t)
            codes = parse.(Int, d)
            all(k->1<=k<=inputs,columns) || error("model file: invalid input in tree at line $at")
            # A split on presence has an infinite cut. All finite
            # readings go to one side and a missing reading to the other.
            for j in eachindex(cuts)
                value, code = cuts[j], codes[j]
                isfinite(value) || (value==Inf && code==8) || (value==-Inf && code==10) ||
                    error("model file: invalid threshold in tree at line $at")
            end
            # Numeric splits with missing readings either mapped to zero
            # or sent to the specified child. No categorical splits.
            all(c->c in (0,2,8,10),codes) || error("model file: unsupported split in tree at line $at")
            l, r = parse.(Int, a), parse.(Int, b)
            check_children(l,r,at)
            child(k) = k>=0 ? Int32(nodes+k+1) : -Int32(first_leaf-k)
            push!(root, Int32(nodes+1))
            append!(feature,columns)
            append!(threshold,cuts)
            append!(ml, (c & 2 != 0 for c in codes))
            append!(mz, (c & 8 == 0 for c in codes))
            append!(left,child.(l))
            append!(right,child.(r))
        end
        append!(leaf,values)
        at = finish+1
    end
    return head[2], Ensemble(root, feature, threshold, ml, mz, left, right, leaf, base), at
end
function (m::Ensemble)(x)
    s = 0.0
    for r in m.root
        k = r
        remaining = length(m.feature)
        while k > 0
            remaining>0 || error("cycle in ground-rate ensemble")
            remaining -= 1
            v = x[m.feature[k]]
            go = isnan(v) ? (m.missing_zero[k] ? 0f0 <= m.threshold[k] : m.missing_left[k]) : v <= m.threshold[k]
            k = go ? m.left[k] : m.right[k]
        end
        s += m.leaf[-k]
    end
    return s + m.base
end
