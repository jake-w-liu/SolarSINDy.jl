# The rows of the tables: times of issue and the data that are lost on purpose. Needs build_table_core.jl.
module TableRows
using Random
using ..StormForecaster
const SF = StormForecaster

"Kinds of lost data. Each row of training gets one kind at random; most rows keep all data. In half of the rows `dst_and_index_late` the wind has stopped as well."
@enum Loss none=0 wind_late=1 plasma_lost=2 wind_lost=3 index_lost=4 dst_late=5 dst_and_index_late=6 no_index=7
function known_with_loss(issue::Int, kind::Loss, r::AbstractRNG)
    k = SF.known_at(issue); late() = round(Int, 6 * exp(rand(r) * log(96.0)))        # 0.5 to 48 hours in bins
    kind == none && return k
    kind == wind_late && (d = late(); return SF.KnownUntil(k.field - d, k.plasma - d, k.index, k.hour))
    kind == plasma_lost && return SF.KnownUntil(k.field, k.plasma - 2late(), k.index, k.hour)
    kind == wind_lost && return SF.KnownUntil(k.field - 288 * 25, k.plasma - 288 * 25, k.index, k.hour)
    kind == index_lost && return SF.KnownUntil(k.field, k.plasma, k.index - 288 * 10, k.hour - rand(r, 0:1))
    kind == no_index && return SF.KnownUntil(k.field, k.plasma, k.index - 288 * 10, k.hour - 24 * 10)
    kind == dst_late && return SF.KnownUntil(k.field, k.plasma, k.index, k.hour - rand(r, 1:6))
    everything = rand(r, Bool); d = round(Int, (everything ? 72.0 : 276.0) ^ rand(r)); before = SF.known_at(issue - 5d)
    # all data stopped 5 minutes to 6 hours ago, after which the service makes no forecast, or only those that tell the storm level, 5 minutes to 23 hours ago
    return everything ? before : SF.KnownUntil(k.field, k.plasma, before.index, before.hour)
end

const FIRST_HOUR = 24 * 30
const LAST_HOUR = 24 * 11655                 # end of November 2026, hours after 1995-01-01
const FIRST_RECEIVED_HOUR = 24 * 2435        # 1 September 2001, start of the real-time archive

"""
Times of issue (minutes after 1995-01-01), kinds of lost data and views. View 0 sees the archive, view 1 the data as they were
received in real time.
"""
function rows()
    issues = Int[]; kinds = Loss[]; views = Int8[]; r = MersenneTwister(20261223)
    add!(i, k, v) = (push!(issues, i); push!(kinds, k); push!(views, v))
    # every full hour, one other five-minute step after it, and a row with lost data after every second or third hour
    for (view, first, other, lost) in ((0, FIRST_HOUR, 1, 2), (1, FIRST_RECEIVED_HOUR, 2, 3))
        for t in first:LAST_HOUR; add!(60 * (t + 1), none, view); end
        for t in first:other:LAST_HOUR; add!(60 * (t + 1) + 5 * rand(r, 1:11), none, view); end
        for t in first:lost:LAST_HOUR; add!(60 * (t + 1) + 5 * rand(r, 0:11), Loss(rand(r, 1:7)), view); end
    end
    return issues, kinds, views
end
end
