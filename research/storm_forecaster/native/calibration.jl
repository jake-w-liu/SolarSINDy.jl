normal_z(p) = -sqrt(2.) * SpecialFunctions.erfcinv(2p)
normal_cdf(z) = .5 * SpecialFunctions.erfc(-z/sqrt(2.))

# Use the serving grid verbatim, including ties at the outer knots.
# The rank transform of arbitrary samples still uses the full inverse.
const CALIBRATION_SCORES = SF.CALIBRATION_SCORES

function calibration_score(p)
    for (probability,score) in CALIBRATION_SCORES
        p == probability && return score
    end
    return normal_z(p)
end

# Evaluate from the nearer endpoint. A one-ulp shift at a repeated
# prediction changes the class of every tied training example.
function percentile(sorted, p)
    pos = (length(sorted)-1)*p
    j = floor(Int, pos)
    t = pos-j
    a, b = sorted[j+1], sorted[min(j+2, length(sorted))]
    return t < .5 ? a+(b-a)*t : b-(b-a)*(1-t)
end

"Wind distributions conditional on each lead's out-of-fold prediction."
function wind_spread(dir)
    s = masks_for(dir)
    Y = matrix(table(), "wind_targets", 7, s.n)
    P = matrix(dir, "driver", 7, s.n)
    scale = column(table(), "wind_size.f32", Float32, s.n)
    full = s.train .& (s.kind .== 0) .& (s.view .== 0)
    keep = findall(full .& wind_mask(s))
    filter!(i -> isfinite(scale[i]) && scale[i] > .3 &&
                 all(isfinite, @view Y[:,i]) && all(isfinite, @view P[:,i]), keep)
    n = length(keep)
    n > 0 || error("no wind training rows")
    scores = zeros(n,7)
    random = uniforms(1, 7n)
    cursor = 0
    levels = [.01; .03; collect(.075:.05:.925); .97; .99]
    # The published grid uses multiplication by 0.05. Rounding k/20
    # instead can put a value exactly on the other side of a class edge.
    classes = [collect(0:18) .* .05; .93; .96; .98; .99; .997; 1.]
    edges = [0, .02, .05, .1, .15, .2, .3, .4, .5, .6, .7, .8, .9]
    buffer = IOBuffer()
    function put(key, x)
        all(isfinite, x) || error("invalid $key")
        println(buffer, key, " = ", join((@sprintf("%.7g", a) for a in x), ','))
    end
    put("levels", levels)
    put("edges", edges)
    for h in 1:7
        x = Float64.(P[h,keep]) ./ scale[keep]
        y = Float64.(Y[h,keep]) ./ scale[keep]
        bounds = percentile.(Ref(sort(x)), classes)
        bins = [Int[] for _ in 1:length(bounds)-1]
        for i in eachindex(x)
            push!(bins[min(length(bins), searchsortedlast(bounds,x[i]))], i)
        end
        all(!isempty, bins) || error("empty wind class at lead $h")
        put("centres_$h", [mean(@view x[rows]) for rows in bins])
        for (b, rows) in pairs(bins)
            sorted = sort(y[rows])
            put("quantiles_$(h)_$b", percentile.(Ref(sorted), levels))
            for i in rows
                r = searchsorted(sorted, y[i])
                cursor += 1
                p = (first(r)-1+random[cursor]*length(r))/length(rows)
                scores[i,h] = normal_z(clamp(p, 1e-4, 1-1e-4))
            end
        end
    end
    L = cholesky(Symmetric(cor(scores))).L
    g = 1.
    for _ in 1:60
        g = (1+g)^(1/8)
    end
    places = zeros(7,64)
    for i in 1:32
        z = L * [normal_z(mod(.5+i*g^(-k),1.)) for k in 1:7]
        places[:,2i-1] = normal_cdf.(z)
        places[:,2i] = normal_cdf.(-z)
    end
    for h in 1:7
        put("places_$h", places[h,:])
    end
    bz, b, speed = (reshape(column(STORE, "$i.f64", Float64), 12, :) for i in 3:5)
    counts = zeros(Int, length(edges))
    bursts = zeros(12,length(edges))
    for k in unique(s.anchor[full]) .+ 1
        e = speed[:,k] .* max.(-bz[:,k], 0.)
        share = sum(e)/sum(speed[:,k] .* b[:,k])
        isfinite(share) && share > 0 || continue
        j = searchsortedlast(edges, share)
        counts[j] += 1
        bursts[:,j] .+= sort!(e) ./ mean(e)
    end
    for j in eachindex(edges)
        counts[j] >= 50 || error("too few hours for burst class $j")
        put("bursts_$j", bursts[[1,7,4,10,2,8,5,11,3,9,6,12],j] ./ counts[j])
    end
    write(joinpath(dir, "wind_spread.txt"), take!(buffer))
    println("Wind distribution from $n out-of-fold rows")
end

"Minimize the capped quadratic loss on every interval between saturation points."
function slope_fit(samples)
    isempty(samples) && return 0.
    sort!(samples; by=first, alg=MergeSort)
    n = length(samples)
    suffix = Vector{NTuple{3,Float64}}(undef, n+1)
    suffix[end] = (0.,0.,0.)
    for i in n:-1:1
        _, g, r, _ = samples[i]
        a,b,c = suffix[i+1]
        suffix[i] = (a+g*g,b+g*r,c+r*r)
    end
    cap_loss, lo, best, slope = 0., 0., Inf, 0.
    for i in 1:n+1
        hi = i>n ? 5. : min(5.,samples[i][1])
        a,b,c = suffix[i]
        x = clamp(a > 0 ? b/a : 0., lo, hi)
        loss = (cap_loss+c) + x*(a*x-2b)
        if loss < best
            best, slope = loss, x
        end
        hi >= 5 && break
        cap_loss += samples[i][4]
        lo = hi
    end
    return slope
end

function opinion_fits(dir)
    s = masks_for(dir)
    names, X = features(dir,"",s.n)
    depth = Float64.(column(dir,"level.f32",Float32,s.n)) .- X[feature(names,"zero_level"),:]
    Y = truth(s.n)
    own = matrix(dir, "mean", 8, s.n)
    second = matrix(dir, "second", 8, s.n)
    rows = [i for i in findall(s.train) if s.kind[i] == 0 && isfinite(depth[i]) &&
            all(isfinite, @view own[:,i]) && all(isfinite, @view Y[:,i]) && all(isfinite, @view second[:,i])]
    function fit(omit)
        lowest = Dict{Int,Float64}()
        samples = NTuple{4,Float64}[]
        for i in rows
            s.fold[i] == omit && continue
            t = s.issue[i] ÷ 60
            lowest[t] = min(get(lowest,t,Inf), depth[i])
            depth[i] < -100 || continue
            for h in 2:7
                rate = (-100-depth[i])*((h-1)/600)
                delta = Float64(second[h,i])-own[h,i]
                delta == 0 && continue
                residual = Float64(Y[h,i])-own[h,i]
                push!(samples, (.8/rate, rate*delta, residual, (.8delta-residual)^2))
            end
        end
        known = length(lowest) < 40 ? 0. : min(0.,partialsort!(collect(values(lowest)),40))
        slope = known <= -100 ? slope_fit(samples) : 0.
        if omit == -1
            slope, known = round(slope; digits=4), round(known; digits=1)
        end
        return SF.SecondOpinion(slope, -100., .8, known)
    end
    global_fit = fit(-1)
    parts = fit.(0:FOLDS-1)
    return s,depth,own,second,global_fit,parts
end

function opinion(dir)
    s,depth,own,second,global_fit,parts = opinion_fits(dir)
    write(joinpath(dir, "second_opinion.txt"), @sprintf("%.4f,-100,0.8,%.1f", global_fit.slope, global_fit.known))
    out = copy(own)
    for i in 1:s.n
        isfinite(depth[i]) || continue
        model = s.train[i] ? parts[s.fold[i]+1] : global_fit
        for h in 1:7
            w = SF.opinion_weight(model,h,depth[i])
            out[h,i] = own[h,i] + w*(Float64(second[h,i])-own[h,i])
        end
    end
    write(joinpath(dir, "final.f32"), out)
end
