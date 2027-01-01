# Replay files can store integer nT or Float32. Convert the operands
# before subtraction as either the difference or its square may overflow.
const ExactInFloat64 = Union{Float16,Float32,Float64,Int8,UInt8,Int16,UInt16,Int32,UInt32}

score_difference(x::ExactInFloat64,y::ExactInFloat64) = Float64(x)-Float64(y)
function score_difference(x::Real,y::Real)
    a,b = Float64(x),Float64(y)
    a==x && b==y && return a-b
    return Float64(Rational{BigInt}(x)-Rational{BigInt}(y))
end

function score_rmse(f,y)
    errors = score_difference.(f,y)
    mse = mean(abs2,errors)
    isfinite(mse) || error("nonfinite comparison")
    if mse<floatmin(Float64) && !all(iszero,errors)
        return norm(errors)/sqrt(length(errors))
    end
    return sqrt(mse)
end

score_squares(f,y) = sum((Rational{BigInt}(x)-Rational{BigInt}(t))^2 for (x,t) in zip(f,y))

# Close results may coincide after division or taking square roots.
# The margin covers rounding in the differences, squares and a sum
# with up to n additions. It selects the arithmetic only. The decision
# at a close call comes from the exact sum for the stored numbers.
function score_order(a,b,y,ra,rb)
    scale = max(ra,rb)
    if scale>=sqrt(floatmin(Float64)) && abs(ra-rb)>8*(length(y)+4)*eps(scale) &&
            all(x->eltype(x)<:ExactInFloat64,(a,b,y))
        return cmp(ra,rb)
    end
    a==b && return 0
    return sign(cmp(score_squares(a,y),score_squares(b,y)))
end

# Compare |sqrt(a)-sqrt(b)| with |sqrt(c)-sqrt(d)| exactly for
# nonnegative rational mean squares. After squaring we need the sign
# of x + 2sqrt(cd) - 2sqrt(ab). Square only nonnegative sides.
function root_gap_order(a,b,c,d)
    x = (a+b)-(c+d)
    x<0 && return -root_gap_order(c,d,a,b)
    r = 4*(a*b-c*d)-x^2
    r<0 && return 1
    return sign(cmp(16*x^2*c*d,r^2))
end

# Julia's type-7 upper percentile has rank 1+(m-1)*39/40. Count
# signs first. Only when the two adjacent values straddle zero do
# their magnitudes matter. Use the very same nonempty week draws.
function exact_upper_negative(a,b,y,w,idx,observed)
    a==b && return false
    weeks = size(w.count,2)
    n = zeros(Int,weeks)
    s = zeros(Rational{BigInt},weeks,2)
    for (i,row) in enumerate(idx)
        j = w.wk[row]
        n[j] += 1
        t = Rational{BigInt}(y[i])
        s[j,1] += (Rational{BigInt}(a[i])-t)^2
        s[j,2] += (Rational{BigInt}(b[i])-t)^2
    end
    k,r = divrem(39*(length(observed)-1),40)
    lower = k+1
    used = findall(>(0),n)
    negatives = 0
    tied = false
    neg = pos = nothing
    for i in observed
        count = 0
        u = v = zero(Rational{BigInt})
        for j in used
            z = Int(w.count[i,j])
            z==0 && continue
            count += z*n[j]
            u += z*s[j,1]
            v += z*s[j,2]
        end
        count>0 || error("empty score draw")
        if u==v
            tied = true
            continue
        end
        pair = (u/count,v/count)
        if u<v
            negatives += 1
            (neg===nothing || root_gap_order(pair...,neg...)<0) && (neg=pair)
        else
            (pos===nothing || root_gap_order(pair...,pos...)<0) && (pos=pair)
        end
    end
    negatives<lower && return false
    (negatives>lower || r==0 || tied) && return true
    # For adjacent -x and +y, the upper endpoint is negative iff
    # (40-r)x > r*y. Apply the weights inside the square roots.
    return root_gap_order(((40-r)^2 .* neg)...,(r^2 .* pos)...)>0
end

function upper_negative(upper,scale,a,b,y,w,idx,observed)
    isfinite(upper) && isfinite(scale) || return false
    margin = 16*(length(idx)+size(w.count,2)+8)*eps(scale)
    if scale>=sqrt(floatmin(Float64)) && abs(upper)>margin
        return upper<0
    end
    return exact_upper_negative(a,b,y,w,idx,observed)
end
