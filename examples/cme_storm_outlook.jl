# Storm outlook for the present moment.
#
#   julia --project=. examples/cme_storm_outlook.jl [--model FILE] [--json FILE] [--cache FOLDER] [--archive FOLDER] [--seconds N]
#
# --json writes the outlook for other programs, --cache keeps the files that change rarely,
# --archive keeps the outlook and the raw answers of this run in a folder named after the time of issue and the model, so that the
# forecast can be checked later against what was really known (the yearly OMNI files are too large for that; their mean is
# part of the outlook), --seconds limits the time for all requests together (default 60; it begins when Julia has compiled the program).
#
# A file that cannot be written is named and does not end the program either.
# A source that fails never ends the program. Without the CME catalogue the outlook is made from the state near the Earth
# alone; the field `catalogue` of the JSON file then reads "unavailable" (see `fetch_catalogue` for the other values).
using Dates, JSON, Printf, SHA
using SolarSINDy.CMEStormOdds, SolarSINDy.LiveInputs

const CATALOGUE_TEXT = (ok="", quiet="CME catalogue: no CME with cone values in the last nine days; the service works.",
    stale="CME CATALOGUE PROBABLY NOT KEPT UP TO DATE: no new CME for days after a busy time. The odds may be too low.",
    partial="CME CATALOGUE READ ONLY IN PART: the odds may be too low.",
    unavailable="CME CATALOGUE NOT AVAILABLE: the odds contain no CME that is under way and are too low if there is one.")

function print_outlook(io::IO, o, state, notes)
    day(t) = Dates.format(t, "yyyy-mm-dd HH:MM"); odds(p) = p >= 0.0995 ? @sprintf("%5.0f %%", 100p) : @sprintf("%5.1f %%", 100p); value(x, form) = isnan(x) ? "missing" : Printf.format(Printf.Format(form), x)
    println(io, "Storm outlook issued ", day(o.issue), " UTC. Size = depth of the SYM-H minimum in nT.")
    isempty(CATALOGUE_TEXT[o.catalogue]) || println(io, CATALOGUE_TEXT[o.catalogue])
    println(io, "Present state: Dst ", value(state.dst, "%.0f nT"), ", wind ", value(state.wind_speed, "%.0f km/s"), ", field ", value(state.field, "%.1f nT"), ", southward ", value(state.southward, "%.1f nT"),
            ", log10 ion flux ", value(state.ions, "%.1f"), ", mean field of the last year ", value(state.yearly_field, "%.2f nT"))
    println(io, "\nWindow (UTC)                              below -50   -100     -200     -300 nT   median and 90 % range of the size")
    line(w) = @printf(io, "%s to %s     %s  %s  %s  %s   %4.0f nT (%.0f to %.0f)\n", day(w.opens), day(w.closes), odds(w.odds.below_50), odds(w.odds.below_100), odds(w.odds.below_200), odds(w.odds.below_300), w.size.q50, w.size.q05, w.size.q95)
    foreach(line, o.days)
    isempty(o.cmes) && o.catalogue != :unavailable && println(io, "\nNo CME on file that points to the Earth.")
    for c in o.cmes
        @printf(io, "\nCME %s: %.0f km/s, Earth %.0f degrees %s the cone, chance to reach the Earth %.0f %%, %s\n", c.id, c.speed, abs(c.margin), c.margin >= 0 ? "inside" : "outside", 100c.chance_to_reach, c.simulated ? "arrival simulated" : "no simulated arrival on file")
        println(io, "   disturbance expected ", day(c.arrival.centre), " (68 %: ", day(c.arrival.low68), " to ", day(c.arrival.high68), "; 90 %: ", day(c.arrival.low90), " to ", day(c.arrival.high90), ")")
        print(io, "   "); line(c.window)
    end
    o.simulations_running || o.catalogue == :unavailable || println(io, "\nNo simulations are on file or the service is down: a missing simulation is not read as a sign that a CME misses the Earth.")
    isempty(notes) || println(io, "\nNotes:"); foreach(p -> println(io, "  - ", p), notes)
end

const OPTIONS = ("--model", "--json", "--cache", "--archive", "--seconds")
function option(args, name, default)
    i = findfirst(==(name), args)
    i === nothing && return default
    i < length(args) && !startswith(args[i+1], "--") || error("$name needs a value")
    return args[i+1]
end

"Reserve a fresh folder for this run, including simultaneous issues and repeated runs."
function archive_folder(root, issue, path)
    root === nothing && return nothing
    name = Dates.format(issue, "yyyymmddTHHMMSS") * "-" * splitext(basename(path))[1]
    folder = joinpath(root, name)
    try
        mkpath(root)
        try
            return mkdir(folder)
        catch err
            err isa InterruptException && rethrow()
            isdir(folder) || rethrow()
            return mktempdir(root; prefix=name * "-", cleanup=false)
        end
    catch err
        err isa InterruptException && rethrow()
        println(stderr, "NOT WRITTEN: $folder ($(LiveInputs.reason(err)))")
        return nothing
    end
end

"The program: reads the sources, prints the outlook and writes the files that the arguments ask for."
function outlook_now(args; issue::DateTime=floor(now(UTC), Second), download=LiveInputs.download_text)
    # Validate the complete command before starting either download or opening a cache.
    seen = Set{String}()
    for i in 1:2:length(args)
        name = args[i]
        name in OPTIONS || error("unknown option $name")
        name in seen && error("repeated option $name")
        push!(seen, name)
        i < length(args) && !isempty(strip(args[i+1])) && !startswith(args[i+1], "--") || error("$name needs a value")
    end
    path = option(args, "--model", joinpath(@__DIR__, "..", "deploy", "cme_storm_odds", "model_live.toml"))
    json = option(args, "--json", nothing)
    json !== nothing && ispath(json) && samefile(path, json) && error("--json would overwrite the model")
    seconds = something(tryparse(Float64, option(args, "--seconds", "60")), NaN)
    isfinite(seconds) && seconds > 0 || error("--seconds needs a finite positive number")
    # A refresh during a download must not change the identity of the model used.
    text = read(path, String)
    model = CMEStormOdds.checked_model(CMEStormOdds.TOML.parse(text), path)
    digest = bytes2hex(sha256(text))
    archive = archive_folder(option(args, "--archive", nothing), issue, path)
    catalogue = @async fetch_catalogue(issue; archive, seconds, download)      # both at the same time, so that a silent server costs its limit once
    s = fetch_state(issue; cache=option(args, "--cache", LiveInputs.CACHE), archive, seconds, download, dst_days=:storm_share in first.(model.other.weights) ? 181 : 32)
    c = fetch(catalogue)
    o = outlook(model, s.state, c.cmes, issue; catalogue=c.status, simulations=c.simulations)
    newest = c.newest === nothing ? s.newest : merge(s.newest, Dict("CME catalogue" => c.newest))
    notes = vcat(o.outside_fit, ["$k is missing, its usual value stands in" for k in o.missing], c.problems, s.problems)
    print_outlook(stdout, o, s.state, notes)
    c.newest === nothing || println("\nNewest analysis in the CME catalogue: ", Dates.format(c.newest, "yyyy-mm-dd HH:MM"), " UTC.")
    record = (; o..., state=(; (k => (x = getfield(s.state, k); isnan(x) ? nothing : x) for k in CMEStormOdds.STATE_NUMBERS)...), newest_values=newest, notes, model=(file=basename(path), note=model.note, sha256=digest))
    for file in filter(!isnothing, (json, archive === nothing ? nothing : joinpath(archive, "outlook.json")))
        try
            LiveInputs.write_text(file, JSON.json(record))
        catch err
            err isa InterruptException && rethrow()
            println(stderr, "NOT WRITTEN: $file ($(LiveInputs.reason(err)))")
        end
    end
end
abspath(PROGRAM_FILE) == @__FILE__() && outlook_now(ARGS)
