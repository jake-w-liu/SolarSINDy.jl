# Independent replay of the rows produced by check_trial.py. No service files are opened.
include(joinpath(@__DIR__, "..", "..", "..", "src", "storm_forecaster", "StormForecaster.jl"))
include(joinpath(@__DIR__, "..", "storm_trial.jl"))
const SF = StormForecaster
const ST = StormTrial

function check(path)
    past = Dict{Int,Vector{Float64}}()
    scores = SF.normal_quantile.([.01, .05, .25, .50, .75, .95, .99])
    count, prior = 0, -1
    maxpoint = maxupper = maxprob = maxadaptive = maxrange = maxrecovery = 0.0
    open(path) do io
        row = Vector{Float64}(undef, 145)
        while !eof(io)
            read!(io, row)
            minute = Int(row[1])
            @assert prior <= minute && minute + 7*60 <= 219144*60
            prior = minute
            s = ST.Start(row[3], row[4], row[5], Tuple(Int.(row[6:9])))
            initial, last, obrien, burton = row[10:17], row[18], row[19:25], row[26:32]
            q = reshape(row[33:88], 7, 8)
            ds = [SF.ErrorDistribution(scores, q[:, i], row[89]) for i in 1:8]
            bias = ST.correction(past, minute, s, Int(row[108]), Bool(row[109]))
            points = ST.points(s, initial, last, obrien, bias)
            updated, first = ST.adaptive(s, points, q, obrien, row[110:114])
            maxadaptive = max(maxadaptive, maximum(abs.(updated .- row[115:122])))
            maxrange = max(maxrange, maximum(abs.(first .- row[123:129])))
            @assert minimum(updated) == updated[end]
            restored = SF.plasma_recovery!(copy(updated), row[130:136], s.level, s.error, s.ages, row[137])
            maxrecovery = max(maxrecovery, maximum(abs.(restored .- row[138:145])))
            @assert minimum(restored) == restored[end] == updated[end] && all(restored .>= updated)
            upper = q[6, 1] + ST.upper_margin(s, q[4, 1])
            p = ST.chance(ds, burton, -100.)
            maxpoint = max(maxpoint, maximum(abs.(points .- row[97:104])))
            maxupper = max(maxupper, abs(upper - row[105]))
            maxprob = max(maxprob, abs(p - row[106]))
            @assert 0 <= p <= 1 && minimum(points) == points[end]
            @assert Int(row[107]) == count
            if iszero(row[2]) && iszero(minute % 60) && ST.quiet(s)
                hour = minute ÷ 60
                @assert !haskey(past, hour)
                past[hour] = row[90:96] - initial[1:7]
            end
            count += 1
        end
    end
    # The bias calculation sums bounded errors in a different order. The
    # Julia normal quantile approximation has relative error below 1.2e-9.
    @assert count > 0 && maxpoint < 1e-10 && maxupper < 1e-12 && maxprob < 1e-8
    @assert maxadaptive < 1e-10 && maxrange < 1e-12 && maxrecovery < 1e-10
    println((; count, maxpoint, maxupper, maxprob, maxadaptive, maxrange, maxrecovery))
end

check(only(ARGS))
