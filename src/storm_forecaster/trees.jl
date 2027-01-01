# Boosted regression trees: reading a tree file and evaluating an ensemble.
#
# A tree file begins with the eight characters `STORMTR1`. Then follow its ensembles, all numbers little-endian:
#   length of the name (UInt8) and the name, number of trees T (Int32), base value (Float64), number of leaves of each tree (T UInt8)
#   for the nodes of all trees: input numbers from 1 (Int16), thresholds (Float32), treatment of missing values (UInt8),
#   left and right children (Int8 each); then the leaf values of all trees (Float32)
# A tree with n leaves has n - 1 nodes; one with a single leaf has none. A child c >= 0 is node c of its tree (from 0) and lies
# behind its parent; a negative child is leaf -(c + 1). Missing values go to the right (0), to the left (1), or count as zero (2),
# because the training data had none.

const TREE_FILE_MARK = "STORMTR1"

"One ensemble of regression trees; the sum of its trees and `base` is its value."
struct TreeEnsemble
    name::String
    root::Vector{Int32}          # first node of each tree; negative: the tree is the leaf -root
    input::Vector{Int32}
    threshold::Vector{Float32}
    missing_left::Vector{Bool}
    missing_zero::Vector{Bool}
    left::Vector{Int32}          # positive: node, negative: leaf
    right::Vector{Int32}
    leaf::Vector{Float32}
    base::Float64
end

"All ensembles of a tree file by name."
read_tree_file(path::AbstractString) = open(io -> read_tree_file(io, path), path)

function read_tree_file(io::IO, path::AbstractString; limit=typemax(Int), trees_per_ensemble=nothing, max_leaves=128)
    found = Dict{String,TreeEnsemble}(); refuse(text) = throw(ArgumentError("$(basename(path)): $text"))
    String(read(io, ncodeunits(TREE_FILE_MARK))) == TREE_FILE_MARK || refuse("this is not a tree file")
    while !eof(io)
        length(found)<limit || refuse("unexpected ensemble count")
        e = try
            read_ensemble(io;trees_per_ensemble,max_leaves)
        catch err
            err isa EOFError || err isa ArgumentError || rethrow()
            refuse(err isa EOFError ? "the file ends too early" : err.msg)
        end
        haskey(found, e.name) && refuse("$(e.name) appears twice")
        found[e.name] = e
    end
    return found
end

# Check the declared payload before allocating node and leaf arrays. Each
# internal node occupies 9 bytes on disk, each leaf 4. Other streams may
# not have a known length and will report truncation on read.
function require_tree_bytes(io, count)
    available = io isa IOBuffer ? bytesavailable(io) :
                io isa IOStream ? filesize(io) - position(io) : nothing
    isnothing(available) || available >= count || throw(EOFError())
end

"Reads the ensemble at the present position of `io`."
function read_ensemble(io::IO; trees_per_ensemble=nothing, max_leaves=128)
    numbers(T, n) = ltoh.(read!(io, Vector{T}(undef, n)))
    letters = Int(read(io, UInt8)); name = String(read(io, letters)); trees = ltoh(read(io, Int32)); base = ltoh(read(io, Float64))
    ncodeunits(name) == letters && isvalid(name) && 0 < trees <= 10^6 || throw(ArgumentError("the beginning of an ensemble cannot be read"))
    isnothing(trees_per_ensemble) || trees==trees_per_ensemble ||
        throw(ArgumentError("unexpected tree count in $name"))
    require_tree_bytes(io, trees)
    leaves = numbers(UInt8, trees)
    # A leaf is named by a negative Int8. At most 128 leaves can be addressed.
    all(c -> 1 <= c <= min(max_leaves,128), leaves) || throw(ArgumentError("$name has an invalid leaf count"))
    m = sum(Int, leaves); n = m - trees
    require_tree_bytes(io, 9n + 4m)
    input = Int32.(numbers(Int16, n)); threshold = numbers(Float32, n); missing_rule = numbers(UInt8, n)
    left = Int32.(numbers(Int8, n)); right = Int32.(numbers(Int8, n)); leaf = numbers(Float32, m)
    all(>(0), input) && all(<=(2), missing_rule) || throw(ArgumentError("$name holds unknown inputs or codes"))
    all(isfinite, threshold) && all(isfinite, leaf) && isfinite(base) || throw(ArgumentError("$name holds values that are not finite"))
    root = Vector{Int32}(undef, trees); node = 0; first_leaf = 0
    # Every non-root node and every leaf must have exactly one parent.
    # Existing forward-pointer checks preclude cycles. With 2(c-1)
    # child slots, uniqueness is therefore also a reachability check.
    seen = zeros(Int, 255)
    for (k, count) in enumerate(leaves)
        c = Int(count)
        root[k] = c == 1 ? -(first_leaf + 1) : node + 1
        for i in 1:c-1, side in (left, right)
            x = side[node+i]; (x >= 0 ? i <= x < c - 1 : -x <= c) || throw(ArgumentError("a tree of $name points outside its nodes"))
            slot = x >= 0 ? x : c - 1 - x
            seen[slot] == k && throw(ArgumentError("a tree of $name repeats a child"))
            seen[slot] = k
            side[node+i] = x >= 0 ? node + x + 1 : -(first_leaf - x)
        end
        node += c - 1; first_leaf += c
    end
    return TreeEnsemble(name, root, input, threshold, missing_rule .== 1, missing_rule .== 2, left, right, leaf, base)
end

"Largest input number used by the ensemble."
input_count(m::TreeEnsemble) = isempty(m.input) ? 0 : Int(maximum(m.input))

# Check a shared predictor row once for each set of ensembles. NaN
# selects the recorded missing branch. Infinity is never a measurement.
function checked_tree_inputs(x::AbstractVector{Float32})
    Base.require_one_based_indexing(x)
    any(isinf,x) && throw(ArgumentError("infinite tree predictor"))
    return x
end

(m::TreeEnsemble)(x::AbstractVector{Float32}) = evaluate(m,x)
evaluate(m::TreeEnsemble,x::AbstractVector{Float32}) = evaluate_on_checked_row(m,checked_tree_inputs(x))

function evaluate_on_checked_row(m::TreeEnsemble,x::AbstractVector{Float32})
    needed = input_count(m)
    length(x) >= needed || throw(DimensionMismatch("the ensemble $(m.name) needs $needed inputs"))
    return unchecked_tree_sum(m,x)
end

# The held replay checks the ensemble width once for the whole matrix.
function unchecked_tree_sum(m::TreeEnsemble, x::AbstractVector{Float32})
    total = 0.0
    @inbounds for r in m.root
        k = r
        while k > 0
            v = x[m.input[k]]
            go_left = isnan(v) ? (m.missing_zero[k] ? 0.0f0 <= m.threshold[k] : m.missing_left[k]) : v <= m.threshold[k]
            k = go_left ? m.left[k] : m.right[k]
        end
        total += m.leaf[-k]
    end
    return total + m.base
end
