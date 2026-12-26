# The solar wind as it was received in real time, on the time axis of the measurement: five-minute means of ACE, DSCOVR and SOLAR1 with
# the checks, the density scale and the merging rules of the live service, each as it stands at the time of the value.
#
#   realtime.jl L1_FOLDER OUT [SPACECRAFT ...]
#
# L1_FOLDER holds a folder of one-minute series for each spacecraft, made by ace_minutes.py and l1_minutes.py, and the latitude of ACE from ace_latitude.py.
#
# The field of ACE is turned back by the angle that follows its orbit, as in the live service; see `ace_turn` in the package.
#
# In two points the record follows the feed of today and not that of the time:
# 1. Until 23 August 2004 the provider gave the field of ACE with a wrong direction about the Sun-Earth line. Against the definitive field of the same
#    spacecraft it was turned by a constant 32.4 +- 0.5 degrees more than in the years after, with the same strength. It is turned back by this
#    angle too. The provider's notices (https://soho.nascom.nasa.gov/sdb/ace/daily/README) name a change of the processing at 00:00 UTC on 24 August 2004. Single weeks in 2012, 2015, 2017 and 2025 with a turn of up to 180 degrees stay as they were.
# 2. The daily files of ACE carry a status. The live feed of October to December 2026 passed on plasma records with the status 0, 1 and 6 and field records
#    with the status 0 and 2 as good and left out all others.
# One known fault stays: from 13:00 UTC on 12 May 2006 the time tags of ACE were about 15 minutes early for one day, as the same notices say.
include(joinpath(@__DIR__, "build_table_core.jl"))

const NAMES = (:bx, :by, :bz, :b, :v, :n, :t)
const FIRST_MINUTE = Dict("ACE" => DateTime(2001, 8, 1), "DSCOVR" => DateTime(2016, 7, 1), "SOLAR1" => DateTime(2016, 7, 1))
const TURN_BACK_DEG, TURNED_BEFORE = 32.4, DateTime(2004, 8, 24)

"Records of one spacecraft in the form of the live service. The arrays stay on disk until they are read."
struct Minutes; first::DateTime; series::Vector{Vector{Float32}}; field_good::BitVector; plasma_good::BitVector; plasma_sent::BitVector; latitude::Vector{Float32}; end      # latitude: hourly, for ACE only
function read_minutes(folder, name)
    get_series(k) = collect(reinterpret(Float32, read(joinpath(folder, name, "$k.f32")))); mark(k) = read(joinpath(folder, name, "$k.u8")); series = map(get_series, collect(NAMES)); has_field = isfinite.(series[3])
    if name == "ACE"
        field, plasma = mark("field_status"), mark("plasma_status")
        return Minutes(FIRST_MINUTE[name], series, in.(field, Ref(SF.ACE_GOOD_STATUS.field)), in.(plasma, Ref(SF.ACE_GOOD_STATUS.plasma)), has_field .| (plasma .< 0x09), get_series("latitude"))
    end
    return Minutes(FIRST_MINUTE[name], series, mark("field_good") .== 0x01, mark("plasma_good") .== 0x01, has_field .| (mark("plasma_sent") .== 0x01), Float32[])
end

const BLOCK_DAYS, DAYS_BEFORE = 60, 5
"Checks one block of days and stores its five-minute means. All variables of a block live here, so that the threads share nothing but the arrays they write."
function checked_block!(out, m::Minutes, name, first_day::Int, offset::Int, bins::Int)
    count = length(m.plasma_sent); start = 1440 * (first_day - DAYS_BEFORE) - offset; (start + 1440 * (BLOCK_DAYS + DAYS_BEFORE) <= 0 || start >= count) && return nothing
    r = SF.SensorRecords(1440 * (BLOCK_DAYS + DAYS_BEFORE))
    for i in max(1, 1 - start):min(length(r.v), count - start)
        for (k, values) in zip(NAMES, m.series); getfield(r, k)[i] = values[start+i]; end
        r.field_good[i] = m.field_good[start+i]; r.plasma_good[i] = m.plasma_good[start+i] && isfinite(m.series[5][start+i]); r.plasma_sent[i] = m.plasma_sent[start+i]
    end
    means = SF.checked_means(r; restore_confirmed=false, temperature_scale=get(SF.TEMPERATURE_SCALE, name, 1.0), speed_scale=get(SF.SPEED_SCALE, name, 1.0))
    for k in NAMES, j in 1:min(288 * BLOCK_DAYS, bins - 288 * first_day); getfield(out, k)[288*first_day+j] = getfield(means, k)[288*DAYS_BEFORE+j]; end
    return nothing
end

"Angles [degrees] by which the received field of ACE is turned in the five-minute bins from `origin` on."
function ace_turns(m::Minutes, origin::DateTime, bins::Int)
    hour = Dates.value(m.first - origin) ÷ 3_600_000; last = Dates.value(TURNED_BEFORE - origin) ÷ 300_000
    return [SF.ace_turn(get(m.latitude, (j - 1) ÷ 12 - hour + 1, NaN)) + (j <= last ? TURN_BACK_DEG : 0.0) for j in 1:bins]
end

"Checked five-minute means of one spacecraft from `origin` on, in blocks of days with some days before them for the memory of the checks."
function checked_series(m::Minutes, name, origin::DateTime, bins::Int)
    out = (; (k => fill(NaN, bins) for k in NAMES)...); offset = Dates.value(m.first - origin) ÷ 60_000
    Threads.@threads for first_day in 0:BLOCK_DAYS:bins÷288-1; checked_block!(out, m, name, first_day, offset, bins); end
    name == "ACE" && SF.turn_back!(out.by, out.bz, ace_turns(m, origin, bins))
    medians = SF.flux_medians(out.v, out.n; usual=get(SF.USUAL_MEDIAN_FLUX, name, NaN))
    return merge(out, (; n=SF.calibrated_density.(out.v, out.n, medians))), medians
end

const WINDOW_DAYS = 27                # days that the live service looks at, with the present one
"Merges the spacecraft day by day, each day with the days before it, as the live service does. Nothing that came after a bin is used for it."
function merged(names, series, medians, bins::Int)
    out = (; (k => fill(NaN, bins) for k in NAMES)..., (k => zeros(UInt8, bins) for k in (:field_from, :plasma_from, :density_from))...)
    Threads.@threads for day in 0:bins÷288-1; merge_day!(out, names, series, medians, day); end
    return out
end
function merge_day!(out, names, series, medians, day::Int)
    window = max(288(day - WINDOW_DAYS + 1), 0)+1:288day+288; part = [map(x -> x[window], s) for s in series]
    here = length(window)-287:length(window); m = SF.merge_spacecraft(names, part; density_misfits=[SF.density_misfit(x[last(window)]) for x in medians], look_ahead=false)
    for k in keys(out); getfield(out, k)[288day+1:288day+288] .= view(getfield(m, k), here); end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    folder, target = ARGS[1:2]; h = stored_history(); bins = SF.bin_count(h); t0 = time(); isdir(joinpath(folder, "ACE")) || error("no series of ACE in $folder")
    names = filter(n -> isdir(joinpath(folder, n)) && (length(ARGS) == 2 || n in ARGS[3:end]), sort!(collect(keys(FIRST_MINUTE)))); parts = [checked_series(read_minutes(folder, n), n, h.origin, bins) for n in names]
    m = merged(names, first.(parts), last.(parts), bins); p = SF.dynamic_pressure.(m.n, m.v); mkpath(target); isfile(joinpath(target, "history.bin")) && error("$target is the store of the archive")
    for (k, x) in enumerate((m.bx, m.by, m.bz, m.b, m.v, m.n, m.t, p)); write(joinpath(target, "$k.f64"), x); end
    write(joinpath(target, "sources.u8"), hcat(m.field_from, m.plasma_from, m.density_from)); write(joinpath(target, "sources.txt"), join(names, '\n'))
    println(join(names, ", "), ": field in ", round(100 * count(isfinite, m.bz) / bins, digits=1), "%, speed in ", round(100 * count(isfinite, m.v) / bins, digits=1), "% of all bins, ", round(time() - t0), " s")
end
