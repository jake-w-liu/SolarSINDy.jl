# Julia implementation of gradient-boosted scalar regression trees. This
# trainer has its own fit and uses only the serving tree format in common
# with the reference trainer.
module JuliaBoost

using Random: Xoshiro, shuffle!

Base.@kwdef struct Options
    leaves::Int = 31
    min_leaf::Int = 20
    eta::Float64 = .05
    penalty::Float64 = 0.
    rows::Float64 = 1.
    features::Float64 = 1.
    quantile::Union{Nothing,Float64} = nothing
    seed::Int = 1
end

function validate(o::Options)
    2 <= o.leaves <= 127 && 0 < o.min_leaf <= typemax(Int32) ||
        throw(ArgumentError("invalid leaf limits"))
    0 < o.eta <= 1 && isfinite(o.penalty) && o.penalty >= 0 ||
        throw(ArgumentError("invalid step or regularization"))
    0 < o.rows <= 1 && 0 < o.features <= 1 && o.seed >= 0 ||
        throw(ArgumentError("invalid sampling settings"))
    isnothing(o.quantile) || 0 < o.quantile < 1 ||
        throw(ArgumentError("expected a probability strictly between zero and one"))
    return o
end

# One column per feature. The last bin belongs exclusively to NaNs.
# Each finite bin has an inclusive Float32 upper edge. Adjacent floats
# use the identical comparison at training and inference, including tied zeros.
struct Data
    bins::Matrix{UInt8}
    cuts::Vector{Vector{Float32}}
    y::Vector{Float64}
    w::Vector{Float64}
    missing_bin::Int
end

# The scratch arrays belong to a single call to data(). Only finite
# Float32s enter the sort. Invert all bits of negative numbers and
# just the sign bit of nonnegative numbers to get unsigned order.
@inline function float_digit(a::Float32,shift)
    u = reinterpret(UInt32,a)
    mask = signbit(a) ? typemax(UInt32) : 0x80000000
    return Int(((u ⊻ mask) >>> shift) & 0x7ff)+1
end

function order!(x::Vector{Float32},tmp::Vector{Float32},counts::Vector{Int})
    length(counts)==2048 || throw(DimensionMismatch("wrong radix workspace"))
    (x===tmp || Base.mightalias(x,tmp)) && throw(ArgumentError("overlapping sort buffers"))
    if length(x) < 4096
        sort!(x)
        return x
    end
    resize!(tmp,length(x))
    for shift in (0,11,22)
        fill!(counts,0)
        @inbounds for a in x
            counts[float_digit(a,shift)] += 1
        end
        total = 0
        for k in eachindex(counts)
            n = counts[k]
            counts[k] = total
            total += n
        end
        @inbounds for a in x
            j = float_digit(a,shift)
            counts[j] += 1
            tmp[counts[j]] = a
        end
        x,tmp = tmp,x
    end
    return x
end

function edges(x,k)
    # Every training row counts, including a rare flag between two common
    # levels. Striding a series can miss a whole phase of a periodic signal.
    return edges!(Float32[],Int[],Float32[],zeros(Int,2048),x,k)
end

function edges!(v,ends,tmp,counts,x,k)
    k >= 2 || throw(ArgumentError("at least two finite bins are required"))
    empty!(v)
    empty!(ends)
    sizehint!(v,length(x))
    sizehint!(ends,length(x))
    for a in x
        isfinite(a) && push!(v,iszero(a) ? 0f0 : a)
    end
    isempty(v) && return Float32[]
    v = order!(v,tmp,counts)
    most = 0
    previous = 0
    @inbounds for i in 1:length(v)-1
        if v[i] != v[i+1]
            push!(ends,i)
            previous != 0 && (most = max(most,i-previous))
            previous = i
        end
    end
    push!(ends,length(v))
    most = max(most,length(v)-previous)
    u = length(ends)
    u <= k && return v[ends]

    # Keep the minimum as an edge. Share the remaining bins among the
    # other values. Cap the mass of any single tied value at one bin so
    # it cannot consume several quantile cuts.
    groups = k-1
    left = length(v)-ends[1]
    high = cld(left,groups)
    # When every count is at most left/groups, a smaller integer
    # cap cannot remove enough mass. More than groups counts are
    # positive, so sum(min(count,cap)) > groups*cap for cap < left/groups.
    low = most <= left ÷ groups ? high : 1
    while low < high
        mid = (low+high) >>> 1
        mass = 0
        @inbounds @simd for i in 2:u
            mass += min(mid,ends[i]-ends[i-1])
        end
        if mass > mid*groups
            low = mid+1
        else
            high = mid
        end
    end
    cap = low
    total = left
    if most > cap
        total = 0
        @inbounds @simd for i in 2:u
            total += min(cap,ends[i]-ends[i-1])
        end
    end
    cuts = Float32[first(v)]
    mass = 0
    for i in 2:u-1
        mass += min(cap,ends[i]-ends[i-1])
        j = length(cuts)
        if j < groups && (mass*groups >= total*j || u-i==k-j-1)
            push!(cuts,v[ends[i]])
        end
    end
    push!(cuts,last(v))
    length(cuts) == k || error("incomplete cut grid")
    return cuts
end

@inline function label_bin(x,cuts,missing_bin)
    isnan(x) && return missing_bin
    a,b = 1,length(cuts)
    @inbounds while a < b
        m = (a+b) >>> 1
        if x > cuts[m]
            a = m+1
        else
            b = m
        end
    end
    return a
end

# A positive pressure can be subnormal at feature precision. The
# trainer keeps its weight and the weighted sums in Float64.
valid_weight(a) = Float64(nextfloat(0f0)) <= a <= floatmax(Float32)

function data(x::Matrix{Float32}, y::AbstractVector, w::AbstractVector; max_bin=63)
    m,n = size(x)
    0 < m <= typemax(Int16) && 0 < n <= typemax(Int32) && n == length(y) == length(w) ||
        throw(DimensionMismatch("missing or misaligned design, responses and weights"))
    max_bin isa Integer && 3 <= max_bin <= 255 || throw(ArgumentError("invalid histogram size"))
    any(isinf,x) && throw(ArgumentError("infinite feature"))
    response,weight = collect(Float64,y),collect(Float64,w)
    all(a -> isfinite(a) && abs(a) <= floatmax(Float32),response) ||
        throw(ArgumentError("invalid response"))
    all(valid_weight,weight) ||
        throw(ArgumentError("expected finite positive weights at fitting precision"))
    bins = Matrix{UInt8}(undef,n,m)
    cuts = Vector{Vector{Float32}}(undef,m)
    # Input columns are issues. Pack a small group of predictors at a
    # time for the two passes in issue order. Keep temporary storage
    # independent of the total predictor count.
    scratch = Float32[]
    tmp = Float32[]
    counts = zeros(Int,2048)
    ends = Int[]
    tile = Matrix{Float32}(undef,n,min(m,16))
    for j in 1:16:m
        width = min(m-j+1,16)
        @inbounds for i in 1:n, t in 1:width
            tile[i,t] = x[j+t-1,i]
        end
        for t in 1:width
            c = edges!(scratch,ends,tmp,counts,view(tile,:,t),max_bin-1)
            cuts[j+t-1] = c
            @inbounds for i in 1:n
                bins[i,j+t-1] = label_bin(tile[i,t],c,max_bin)
            end
        end
    end
    return Data(bins,cuts,response,weight,max_bin)
end

# Recover a weighted quantile when a positive mass is below the resolution
# of the floating total or a rounded weight sum leaves a near tie. Keep
# exact arithmetic confined to these cases, without global precision changes.
function precise_pinball!(pairs,n,alpha,penalty)
    q = Rational{BigInt}
    block = view(pairs,1:n)
    sort!(block;by=first)
    # Keep the left edge at the specified quantile, e.g. 5/100 for
    # probability .05, even under a common rescaling of the weights.
    p = rationalize(BigInt,alpha;tol=eps(Float64(alpha))/2)
    Float64(p)==alpha || (p=q(alpha))
    target = p*sum(item -> q(last(item)),block)
    scale = q(penalty)
    below = zero(target)
    if iszero(scale)
        for (value,w) in block
            below += q(w)
            below >= target && return value
        end
        error("inconsistent quantile mass")
    end
    for (value,w) in block
        at = scale*q(value)
        below+at >= target && return Float64((target-below)/scale)
        below += q(w)
        below+at >= target && return value
    end
    return Float64((target-below)/scale)
end

# Exact minimizer of sum w*rho_alpha(residual-b) + penalty*b^2/2.
# The left and right derivatives differ only at observed residuals.
# Isolate the jump that spans zero, or the zero in the gap between
# consecutive observations. Resolve a flat minimum at its left edge.
function pinball!(pairs::Vector{Tuple{Float64,Float64}}, n, alpha, penalty)
    1 <= n <= length(pairs) || throw(ArgumentError("empty or truncated leaf"))
    0 < alpha < 1 && 0 <= penalty < Inf || throw(ArgumentError("invalid pinball parameters"))
    weight,lightest = 0.,Inf
    fractional = false
    finite_residuals = true
    @inbounds for j in 1:n
        finite_residuals &= isfinite(pairs[j][1])
        w = pairs[j][2]
        weight += w
        lightest = min(lightest,w)
        fractional |= !isinteger(w)
    end
    finite_residuals || throw(ArgumentError("invalid pinball residuals"))
    lightest > 0 && isfinite(weight) || throw(ArgumentError("invalid pinball weights"))
    unit = eps(weight)
    # Even when every weight is exact, alpha*weight can round to the
    # wrong side of a jump. For small integer totals, distinct rational
    # probabilities with denominators at most weight are more than
    # 1/weight^2 apart. Match the probability before multiplying.
    (lightest <= unit || weight >= inv(sqrt(eps(Float64)))) &&
        return precise_pinball!(pairs,n,alpha,penalty)
    target = alpha * weight
    if !fractional
        nearest = round(target)
        if abs(target-nearest) <= 2unit
            nearest/weight == alpha || return precise_pinball!(pairs,n,alpha,penalty)
            target = nearest
        end
    end
    first,last = 1,n
    offset = 0.
    low,high = -Inf,Inf
    # Integer masses below the limit above add exactly in any order.
    # Allow five passes before sorting to avoid sorting a large remainder
    # on routine median fits. Preserve the fractional summation order.
    budget = fractional ? 2n : 5n
    while first <= last
        # A deterministic fallback bounds work even for hostile ordering.
        budget -= last-first+1
        if budget < 0
            sort!(@view(pairs[first:last]))
            budget = 2*(last-first+1)
        end
        key = pairs[(first+last) >>> 1][1]
        a,b,k = first,last,first
        below,equal = 0.,0.
        @inbounds while k <= b
            value,w = pairs[k]
            if value < key
                below += w
                pairs[k],pairs[a] = pairs[a],pairs[k]
                a += 1
                k += 1
            elseif value > key
                pairs[k],pairs[b] = pairs[b],pairs[k]
                b -= 1
            else
                equal += w
                k += 1
            end
        end
        left = offset + below
        right = left + equal
        # Compare the regularization term separately. Adding a tiny
        # negative term to a cumulative mass at the target would round
        # it away, putting a flat interval's minimum at the wrong end.
        term = penalty*key
        if (fractional && min(abs(left+term-target),abs(right+term-target)) <= 4n*unit) ||
                (iszero(term) && !iszero(penalty) && !iszero(key))
            return precise_pinball!(pairs,n,alpha,penalty)
        end
        if term >= target-left
            high = key
            last = a-1
        elseif term < target-right
            low = key
            offset = right
            first = b+1
        else
            return key
        end
    end
    if iszero(penalty)
        return isfinite(high) ? high : low
    end
    fractional && abs(target-offset) <= 4n*unit &&
        return precise_pinball!(pairs,n,alpha,penalty)
    return clamp((target-offset)/penalty,low,high)
end

# Indices within a tree are zero based for internal nodes. A negative
# number -j names leaf j. Splitting a leaf reuses its slot on the left.
struct Node
    feature::Int16
    threshold::Float32
    default_left::Bool
    left::Int8
    right::Int8
end
struct Tree
    nodes::Vector{Node}
    values::Vector{Float32}
end
struct Model
    inputs::Int
    trees::Vector{Tree}
end

struct Sum{C}
    gradient::Float64
    weight::Float64
    count::Int
    correction::C
end
Sum(g,w,n) = Sum(g,w,n,nothing)
const ZERO = Sum(0.,0.,0)
Base.:+(a::Sum{Nothing},b::Sum{Nothing}) = Sum(a.gradient+b.gradient,a.weight+b.weight,a.count+b.count)
Base.:-(a::Sum{Nothing},b::Sum{Nothing}) = Sum(a.gradient-b.gradient,a.weight-b.weight,a.count-b.count)

# In a sample with widely separated weights, a signed gradient
# can disappear between opposite terms in the same bin. Carry the
# rounding residue through both summation and histogram subtraction.
@inline residue(a,b,s) = abs(a)>=abs(b) ? (a-s)+b : (b-s)+a
@inline function Base.:+(a::Sum{Float64},b::Sum{Float64})
    g = a.gradient+b.gradient
    tail = residue(a.gradient,b.gradient,g)+(a.correction+b.correction)
    value = g+tail
    return Sum(value,a.weight+b.weight,a.count+b.count,residue(g,tail,value))
end
@inline Base.:-(a::Sum{Float64},b::Sum{Float64}) = a+Sum(-b.gradient,-b.weight,-b.count,-b.correction)

struct Split
    gain::Float64
    feature::Int
    bin::Int
    default_left::Bool
    nleft::Int
end
const NONE = Split(0.,0,0,false,0)

struct Work{C}
    rows::Vector{Int}
    tmp::Vector{Int}
    features::Vector{Int}
    residual::Vector{Float64}
    point::Vector{Float64}
    scores::Vector{Sum{C}}
    active::Matrix{UInt8}
    hist::Array{Sum{C},3}
    spans::Vector{UnitRange{Int}}
    splits::Vector{Split}
    parents::Vector{Int}
    pairs::Vector{Tuple{Float64,Float64}}
end
@inline score(::Work{Nothing},g,w,n) = Sum(g,w,n)
@inline score(::Work{Float64},g,w,n) = Sum(g,w,n,0.)
@inline empty_score(w) = score(w,0.,0.,0)

function Work(d::Data,o::Options)
    n,m = size(d.bins)
    low,high = extrema(d.w)
    # Ordinary fits keep the original 24-byte histogram and arithmetic.
    wide = low+o.penalty <= sqrt(eps(Float64))*high
    if o.eta == 1 && iszero(o.penalty)
        unit = eps(maximum(abs,d.y))
        wide |= any(y -> 0 < abs(y) <= unit,d.y)
    end
    z = wide ? Sum(0.,0.,0,0.) : ZERO
    l = o.leaves
    used = clamp(round(Int,o.features*m),1,m)
    return Work(Vector{Int}(undef,n),Vector{Int}(undef,n),collect(1:m),
                zeros(n),zeros(n),fill(z,n),Matrix{UInt8}(undef,used,n),
                fill(z,d.missing_bin,used,l),
                fill(1:0,l),fill(NONE,l),zeros(Int,l),
                Tuple{Float64,Float64}[(d.y[i],d.w[i]) for i in 1:n])
end

function initial(d,o,w)
    if isnothing(o.quantile)
        # With a full unpenalized step the first split gain depends
        # only on the difference of the child means. In the compensated
        # path use these means directly, before any centring can round.
        w isa Work{Float64} && o.eta == 1 && iszero(o.penalty) && return 0.
        weight,total = 0.,0.
        for i in eachindex(d.w)
            total += d.y[i]*d.w[i]
            weight += d.w[i]
        end
        return total/weight
    end
    return pinball!(w.pairs,length(d.y),o.quantile,0.)
end

function sample!(d,o,w,rng)
    # The front holds training rows in their original order. Keep the
    # other rows at the back so only those need to traverse the tree.
    n = 0
    tail = length(w.rows)+1
    @inbounds for i in eachindex(d.y)
        r = d.y[i]-w.point[i]
        w.residual[i] = r
        if o.rows == 1 || rand(rng) < o.rows
            n += 1
            w.rows[n] = i
        else
            tail -= 1
            w.rows[tail] = i
        end
    end
    if n == 0
        # Every row is in the back in reverse order. Swap one into
        # the bag without dropping the displaced row or drawing again.
        n = 1
        index = rand(rng,eachindex(d.y))
        w.rows[end-index+1] = w.rows[1]
        w.rows[1] = index
    end
    @inbounds for k in 1:n
        i = w.rows[k]
        r = w.residual[i]
        a = o.quantile
        g = isnothing(a) ? r : (r == 0. ? 0. : a-(r < 0.))
        w.scores[i] = score(w,g*d.w[i],d.w[i],1)
    end
    shuffle!(rng,w.features)
    w.spans[1] = 1:n
    w.parents[1] = 0
    return nothing
end

# Pack the active predictors once per round. A leaf then reads each
# row's score once and its bin codes consecutively, even when rows of
# different leaves interleave. The sum within each bin stays in row order.
function pack!(d,w)
    m = size(w.active,1)
    n = length(w.spans[1])
    @inbounds for first in 1:96:n
        for t in 1:m
            feature = w.features[t]
            for j in first:min(n,first+95)
                i = w.rows[j]
                w.active[t,i] = d.bins[i,feature]
            end
        end
    end
    return nothing
end

function histogram!(w,leaf)
    hist = w.hist
    fill!(view(hist,:,:,leaf),empty_score(w))
    @inbounds for j in w.spans[leaf]
        i = w.rows[j]
        score = w.scores[i]
        for t in axes(hist,2)
            b = w.active[t,i]
            hist[b,t,leaf] = hist[b,t,leaf]+score
        end
    end
    return nothing
end

@inline quality(x,penalty) = x.gradient^2/(x.weight+penalty)

@inline function improvement(l::Sum{Nothing},r,whole,penalty)
    benefit = quality(l,penalty)+quality(r,penalty)
    gain = benefit-whole
    return gain > 32eps(Float64)*max(whole,benefit) ? gain : 0.
end

# Write the gain as a weighted squared difference minus the extra
# regularization. Subtracting two nearly equal scores can otherwise
# discard a small child even when its fitted value changes by order one.
@inline function improvement(l::Sum{Float64},r,whole,penalty)
    a,b = l.weight+penalty,r.weight+penalty
    x,y = l.gradient/a,r.gradient/b
    abs(x-y) > 32eps(Float64)*max(abs(x),abs(y)) || return 0.
    benefit = (a*b/(a+b))*(x-y)^2
    cost = penalty/(a+b)*whole
    gain = benefit-cost
    return gain > 32eps(Float64)*max(cost,benefit) ? gain : 0.
end

function best_split(d,o,w,leaf)
    n = length(w.spans[leaf])
    n < 2*o.min_leaf && return NONE
    best = NONE
    penalty = o.penalty
    for t in axes(w.hist,2)
        feature = w.features[t]
        m = length(d.cuts[feature])
        absent = w.hist[d.missing_bin,t,leaf]
        present = empty_score(w)
        for j in 1:m
            present += w.hist[j,t,leaf]
        end
        parent = present+absent
        parent.count == n || error("inconsistent histogram count")
        whole = quality(parent,penalty)
        lower = empty_score(w)
        for b in 1:m
            bin = w.hist[b,t,leaf]
            lower += bin
            iszero(bin.count) && continue
            upper = present-lower
            # A heavy prefix can erase all significant digits of a
            # positive suffix. In this case sum the suffix directly.
            if upper.count > 0 && upper.weight <= sqrt(eps(Float64))*present.weight
                upper = empty_score(w)
                for j in b+1:m
                    upper += w.hist[j,t,leaf]
                end
            end
            # If no value is missing, fit sends a future missing observation
            # to the child with more data. Otherwise test both directions.
            for k in 1:(iszero(absent.count) ? 1 : 2)
                route = iszero(absent.count) ? lower.count >= upper.count : k==2
                l = route ? lower+absent : lower
                r = route ? upper : upper+absent
                min(l.count,r.count) < o.min_leaf && continue
                min(l.weight,r.weight) > 0 || error("ill-conditioned histogram weights")
                gain = improvement(l,r,whole,penalty)
                gain > 0 || continue
                if gain > best.gain || (gain == best.gain && feature < best.feature)
                    best = Split(gain,feature,b,route,l.count)
                end
            end
        end
    end
    return best
end

function partition!(d,w,slot,k)
    s = w.splits[slot]
    span = w.spans[slot]
    mid = first(span)+s.nleft
    left,right = first(span),mid
    # Keep the original order inside both children for contiguous reads.
    for j in span
        i = w.rows[j]
        bin = d.bins[i,s.feature]
        if bin <= s.bin || (bin==d.missing_bin && s.default_left)
            w.tmp[left] = i
            left += 1
        else
            w.tmp[right] = i
            right += 1
        end
    end
    left == mid && right == last(span)+1 || error("inconsistent split size")
    copyto!(w.rows,first(span),w.tmp,first(span),length(span))
    w.spans[slot] = first(span):mid-1
    w.spans[k] = mid:last(span)
    return nothing
end

# Accumulate only the smaller child's histogram. Each remaining entry
# belongs to the other child by additivity of counts, scores and weights.
function children!(d,o,w,slot,k)
    if length(w.spans[slot]) <= length(w.spans[k])
        small,big = slot,k
        @views copyto!(w.hist[:,:,big],w.hist[:,:,slot])
    else
        small,big = k,slot
    end
    histogram!(w,small)
    rebuild = false
    @inbounds for t in axes(w.hist,2), b in axes(w.hist,1)
        parent = w.hist[b,t,big]
        s = parent-w.hist[b,t,small]
        rebuild |= s.count > 0 && s.weight <= sqrt(eps(Float64))*parent.weight
        w.hist[b,t,big] = iszero(s.count) ? empty_score(w) : s
    end
    rebuild && histogram!(w,big)
    w.splits[slot] = best_split(d,o,w,slot)
    w.splits[k] = best_split(d,o,w,k)
end

function step(d,o,w,j,absolute=false)
    span = w.spans[j]
    if isnothing(o.quantile)
        total = empty_score(w)
        for k in span
            i = w.rows[k]
            total += absolute ? score(w,d.y[i]*d.w[i],d.w[i],1) : w.scores[i]
        end
        return total.gradient/(total.weight+o.penalty)
    end
    for (i,k) in enumerate(span)
        row = w.rows[k]
        w.pairs[i] = (absolute ? d.y[row] : w.residual[row],d.w[row])
    end
    return pinball!(w.pairs,length(span),o.quantile,o.penalty)
end

function grow!(d,o,w,offset)
    nodes = Node[]
    n = 1
    pack!(d,w)
    histogram!(w,1)
    w.splits[1] = best_split(d,o,w,1)
    while n < o.leaves
        j = 1
        for k in 2:n
            w.splits[k].gain > w.splits[j].gain && (j=k)
        end
        s = w.splits[j]
        s.gain == 0 && break
        # The sign of the saved parent index identifies its child.
        parent = w.parents[j]
        if !iszero(parent)
            id = abs(parent)
            u = nodes[id]
            l,r = parent > 0 ? (n-1,u.right) : (u.left,n-1)
            nodes[id] = Node(u.feature,u.threshold,u.default_left,l,r)
        end
        n += 1
        # A split after the last finite bin separates finite values
        # from NaNs. Larger future measurements still occupy this bin.
        cuts = d.cuts[s.feature]
        threshold = s.bin == length(cuts) ? floatmax(Float32) : cuts[s.bin]
        push!(nodes,Node(s.feature,threshold,s.default_left,-j,-n))
        w.parents[j] = length(nodes)
        w.parents[n] = -length(nodes)
        partition!(d,w,j,n)
        n < o.leaves && children!(d,o,w,j,n)
    end
    # Without shrinkage or a penalty, the first tree fits the labels
    # directly. A large intercept can erase a small label if subtracted
    # from it and then added back. Later trees still fit residuals.
    values = if !iszero(offset) && o.eta == 1 && iszero(o.penalty)
        Float32[step(d,o,w,j,true) for j in 1:n]
    else
        Float32[offset + o.eta*step(d,o,w,j) for j in 1:n]
    end
    all(isfinite,values) || error("leaf overflow")
    return Tree(nodes,values)
end

@inline function predict(tree::Tree,x,i)
    isempty(tree.nodes) && return tree.values[1]
    j = 0
    while j >= 0
        node = tree.nodes[j+1]
        a = x[node.feature,i]
        left = isnan(a) ? node.default_left : a <= node.threshold
        j = Int(left ? node.left : node.right)
    end
    return tree.values[-j]
end

function update!(d,w,tree,first)
    # The final partitions give the training rows' exact leaf indices.
    # Round the update to the stored Float32 leaf before adding it.
    sampled = 0
    for leaf in eachindex(tree.values)
        span = w.spans[leaf]
        sampled += length(span)
        a = tree.values[leaf]
        for j in span
            i = w.rows[j]
            w.point[i] = first ? Float64(a) : w.point[i]+a
        end
    end
    sampled == length(w.point) && return nothing
    nodes = tree.nodes
    # Map the finite sentinel back to the last finite bin, even when
    # the adjacent bin is the reserved missing bin.
    levels = [(label_bin(u.threshold,d.cuts[u.feature],d.missing_bin),u.feature) for u in nodes]
    for j in sampled+1:length(w.rows)
        i = w.rows[j]
        k = isempty(nodes) ? -1 : 0
        while k >= 0
            node = nodes[k+1]
            bin,feature = levels[k+1]
            b = d.bins[i,feature]
            k = Int(b <= bin || (b == d.missing_bin && node.default_left) ? node.left : node.right)
        end
        a = tree.values[-k]
        w.point[i] = first ? Float64(a) : w.point[i]+a
    end
    return nothing
end

function check_data(d::Data)
    n,m = size(d.bins)
    n == length(d.y) == length(d.w) && 0 < n <= typemax(Int32) &&
        m == length(d.cuts) && 0 < m <= typemax(Int16) ||
        throw(DimensionMismatch("invalid training matrix"))
    3 <= d.missing_bin <= 255 || throw(ArgumentError("bad missing bin"))
    all(a -> isfinite(a) && abs(a) <= floatmax(Float32),d.y) &&
        all(valid_weight,d.w) ||
        throw(ArgumentError("invalid response or weights"))
    for j in eachindex(d.cuts)
        cuts = d.cuts[j]
        length(cuts) < d.missing_bin && all(isfinite,cuts) &&
            all(i -> cuts[i] < cuts[i+1],1:length(cuts)-1) ||
            throw(ArgumentError("invalid bin edges"))
        for i in 1:n
            b = d.bins[i,j]
            1 <= b <= length(cuts) || b == d.missing_bin || throw(ArgumentError("invalid training bin"))
        end
    end
    return nothing
end

# Continue at the exact state of the last sampling step. A new branch
# starts with residuals from the shared fit, without a second intercept.
function fit_rounds!(d,o,w,rng,rounds,offset)
    trees = Tree[]
    for j in 1:rounds
        first = j==1 && !isnothing(offset)
        sample!(d,o,w,rng)
        tree = grow!(d,o,w,first ? offset : 0.)
        update!(d,w,tree,first)
        push!(trees,tree)
    end
    return Model(size(d.bins,2),trees)
end

function fit_start(d,options,rounds)
    o = validate(options)
    check_data(d)
    1 <= rounds <= 10^6 || throw(ArgumentError("invalid number of rounds"))
    rng = Xoshiro(o.seed)
    w = Work(d,o)
    offset = initial(d,o,w)
    fill!(w.point,offset)
    # Include the intercept in the first tree to preserve the layout of
    # the held folds. Each fold always supplies exactly 'rounds' trees.
    model = fit_rounds!(d,o,w,rng,rounds,offset)
    return (;model,o,point=w.point,features=w.features,rng)
end

fit(d::Data, options::Options, rounds::Integer) = fit_start(d,options,rounds).model

# Accumulate both strata directly. Subtracting a large outage total
# from the full mass can erase a small but nonempty ordinary stratum.
# Keep a fixed order and carry the rounding residue. A vector reduction
# can change with bounds checking and switch a nearly tied tree split.
function balanced_weights(weights::Vector{Float64},lost::AbstractVector{Bool})
    axes(lost)==axes(weights) || throw(DimensionMismatch("one outage flag per row is required"))
    clean = outage = clean_tail = outage_tail = 0.
    for i in eachindex(weights)
        w = weights[i]
        valid_weight(w) || throw(ArgumentError("invalid training weight"))
        if lost[i]
            next = outage+w
            outage_tail += residue(outage,w,next)
            outage = next
        else
            next = clean+w
            clean_tail += residue(clean,w,next)
            clean = next
        end
    end
    clean>0 && outage>0 || throw(ArgumentError("need both ordinary and interrupted rows"))
    total = clean+outage
    total += residue(clean,outage,total)+(clean_tail+outage_tail)
    a = total/(2*(clean+clean_tail))
    b = total/(2*(outage+outage_tail))
    return weights .* ifelse.(lost,b,a)
end

function fit_branches(d::Data,options::Options,rounds::Integer,extra::Integer,lost::AbstractVector{Bool})
    isnothing(options.quantile) || throw(ArgumentError("branches require a mean regression"))
    1 <= extra <= 10^6 || throw(ArgumentError("invalid continuation length"))
    weights = balanced_weights(d.w,lost)
    balanced = Data(d.bins,d.cuts,d.y,weights,d.missing_bin)
    check_data(balanced)
    start = fit_start(d,options,rounds)
    function extend(data)
        w = Work(data,start.o)
        copyto!(w.point,start.point)
        copyto!(w.features,start.features)
        fit_rounds!(data,start.o,w,copy(start.rng),extra,nothing)
    end
    return (;base=start.model,ordinary=extend(d),balanced=extend(balanced))
end

# A malformed tree can shift the portable node arrays into the next
# tree while leaving the ensemble's total byte count unchanged. Validate
# the original boundaries before flattening or traversing the vectors.
function check_model(m::Model)
    0 < m.inputs <= typemax(Int16) && 0 < length(m.trees) <= 10^6 ||
        throw(ArgumentError("invalid tree model dimensions"))
    seen = zeros(Int,255)
    for (k,t) in enumerate(m.trees)
        n = length(t.values)
        1 <= n <= 128 && length(t.nodes)==n-1 && all(isfinite,t.values) ||
            throw(ArgumentError("invalid leaves of tree $k"))
        for (i,u) in enumerate(t.nodes)
            1 <= u.feature <= m.inputs && isfinite(u.threshold) ||
                throw(ArgumentError("invalid split of tree $k"))
            for child in (Int(u.left),Int(u.right))
                # Internal children are zero-based, after their parent.
                # The 2(n-1) slots must all name distinct descendants.
                (child >= 0 ? i <= child < n-1 : -child <= n) ||
                    throw(ArgumentError("invalid child of tree $k"))
                slot = child >= 0 ? child : n-1-child
                seen[slot] == k && throw(ArgumentError("duplicate child of tree $k"))
                seen[slot] = k
            end
        end
    end
    return nothing
end

function prediction(m::Model,x::AbstractMatrix{Float32},indices)
    Base.require_one_based_indexing(x)
    check_model(m)
    m.inputs == size(x,1) || throw(DimensionMismatch("wrong design width"))
    out = zeros(length(indices))
    for (j,i) in enumerate(indices)
        1 <= i <= size(x,2) || throw(BoundsError(x,i))
        any(isinf,view(x,:,i)) && throw(ArgumentError("infinite predictor"))
        s = 0.
        for tree in m.trees
            s += predict(tree,x,i)
        end
        isfinite(s) || error("nonfinite tree prediction")
        out[j] = s
    end
    return out
end

# Emit one portable ensemble. Each fold contributes equal weight. Tree
# thresholds are already Float32 and need no adjustment on export.
function write_ensemble(io,name,models::AbstractVector{Model})
    0 < ncodeunits(name) <= 255 && isvalid(name) || error("invalid ensemble name")
    n = length(models)
    n > 0 || error("empty ensemble")
    dims = first(models).inputs
    rounds = length(first(models).trees)
    all(m -> m.inputs==dims && length(m.trees)==rounds,models) || error("different fold layouts")
    0 < rounds <= 10^6 ÷ n || error("invalid ensemble length")
    foreach(check_model,models)
    write(io,UInt8(ncodeunits(name)),name,htol(Int32(rounds*n)),htol(0.0))
    trees = [t for m in models for t in m.trees]
    write(io,UInt8[length(t.values) for t in trees])
    write(io,Int16[htol(u.feature) for t in trees for u in t.nodes])
    write(io,Float32[htol(u.threshold) for t in trees for u in t.nodes])
    write(io,UInt8[u.default_left for t in trees for u in t.nodes])
    write(io,Int8[u.left for t in trees for u in t.nodes])
    write(io,Int8[u.right for t in trees for u in t.nodes])
    write(io,Float32[htol(Float32(Float64(y)/n)) for t in trees for y in t.values])
    return nothing
end

end
