@testset "saving an alert preserves an existing directory" begin
    mktempdir() do directory
        path = joinpath(directory, "state")
        marker = joinpath(mkdir(path), "example")
        write(marker, "existing")
        reset_notify!()
        try
            _SEEN_DATA[] = true
            @test_logs (:warn, r"could not persist alert state") _persist_alert_state(path, 3, false)
            @test isfile(marker) && read(marker, String) == "existing"
            @test !_SEEN_DATA_PERSISTED[]
            file = joinpath(directory, "alert.json")
            _persist_alert_state(file, 3, false)
            _persist_alert_state(file, 2, true)
            state = JSON.parse(read(file, String))
            @test state.level == 2 && state.stale && _SEEN_DATA_PERSISTED[]
        finally
            reset_notify!()
        end
    end
end

@testset "An unchanged poll saves a delivered level after storage recovers" begin
    for stale in (false, true)
        mktempdir() do directory
            path = joinpath(directory, "alert.json")
            old = joinpath(directory, "previous.json")
            sent = Any[]
            poll(level, blind) = maybe_notify!((level=level, stale=blind, reasons=String[]);
                url="https://example.invalid", state_path=path,
                post_fn=(u,h,b)->push!(sent, JSON.parse(b)))
            reset_notify!()
            try
                _SEEN_DATA[] = true
                @test !poll(0, false).fired
                mv(path, old)
                mkdir(path)
                delivered = @test_logs (:warn, r"could not persist alert state") poll(3, stale)
                @test delivered.fired && length(sent) == 1
                held = @test_logs poll(3, stale)
                @test !held.fired && length(sent) == 1
                mv(path, joinpath(directory, "unavailable"))
                mv(old, path)
                @test JSON.parse(read(path, String)).level == 0
                @test !poll(3, stale).fired
                saved = JSON.parse(read(path, String))
                @test saved.level == 3 && saved.stale == stale
                reset_notify!()
                @test !poll(3, stale).fired
                @test length(sent) == 1
            finally
                reset_notify!()
            end
        end
    end
end

@testset "alert restoration waits for complete persisted state" begin
    mktempdir() do directory
        path = joinpath(directory, "alert-state.json")
        write(path, JSON.json((level=3, stale=false, seen_data=true)))
        reset_notify!()
        entered = Channel{Nothing}(1)
        release = Channel{Nothing}(1)
        reads = Ref(0)
        delayed_read = function (file, kind)
            reads[] += 1
            put!(entered, nothing)
            take!(release)
            return read(file, kind)
        end
        restoring = @async _load_alert_state!(path; read_fn=delayed_read)
        take!(entered)
        @test !_ALERT_STATE_LOADED[]
        evaluating = @async begin
            _load_alert_state!(path)
            state = compute_alert_state((available=false,), (available=false,), nothing)
            delivered = Any[]
            result = maybe_notify!(state; state_path=path,
                url="https://example.invalid/test-only",
                post_fn=(url, headers, body) -> push!(delivered, JSON.parse(body)))
            return (; state, result, delivered)
        end
        try
            yield()
            @test !istaskdone(evaluating)
            put!(release, nothing)
            wait(restoring)
            output = fetch(evaluating)
            @test reads[] == 1
            @test _ALERT_STATE_LOADED[] && _SEEN_DATA[]
            @test output.state.stale
            @test output.result.fired && output.result.kind == "stale_onset"
            @test only(output.delivered).previous_level == 3
            @test !occursin("all clear", lowercase(only(output.delivered).text))
            @test JSON.parse(read(path, String)).seen_data
            _load_alert_state!(path; read_fn=(args...) -> error("must be idempotent"))
            @test reads[] == 1
        finally
            isready(release) || istaskdone(restoring) || put!(release, nothing)
            wait(restoring)
            reset_notify!()
        end
    end
end

@testset "A transient read error need not discard a saved alert" begin
    mktempdir() do dir
        path = joinpath(dir, "state.json")
        write(path, JSON.json((level=3, stale=false, seen_data=true)))
        reset_notify!()
        try
            calls = Ref(0)
            function read_once(file, kind)
                calls[] += 1
                calls[] == 1 && error("temporary read failure")
                return read(file, kind)
            end
            @test_logs _load_alert_state!(path; read_fn=read_once)
            @test calls[] == 2
            @test _LAST_ALERT_LEVEL[] == 3 && !_LAST_ALERT_STALE[]
        finally
            reset_notify!()
        end
    end
end

@testset "interrupted restoration stays retryable" begin
    mktempdir() do directory
        path = joinpath(directory, "alert-state.json")
        write(path, JSON.json((level=2, stale=false, seen_data=true)))
        reset_notify!()
        try
            @test_throws InterruptException _load_alert_state!(path;
                read_fn=(args...) -> throw(InterruptException()))
            @test !_ALERT_STATE_LOADED[]
            _load_alert_state!(path)
            @test _ALERT_STATE_LOADED[] && _SEEN_DATA[]
            @test _LAST_ALERT_LEVEL[] == 2
        finally
            reset_notify!()
        end
    end
end

@testset "A reading at an alert level keeps its age across restarts and on the page" begin
    mktempdir() do directory
        path = joinpath(directory, "input-state.json")
        delivered = Any[]
        post = (url, headers, body) -> push!(delivered, JSON.parse(body))
        quiet = (available=true, threat=(level=0, watch=false))
        ground(level) = level === nothing ? (available=false,) :
            (available=true, station="FRD", max30_tier=(level=level, label="test"), max30_dbdt=66.)
        poll(at, level) = maybe_notify!(compute_alert_state(quiet, nothing, ground(level)); reference=at, state_path=path, post_fn=post,
                                        url="https://example.invalid/mock")
        page(at) = _with_held_inputs(compose_alert_state(quiet, nothing, ground(nothing), (active=false,)), at)
        reset_notify!()
        try
            t = now(UTC) - Hour(9)
            @test !poll(t - Minute(1), 0).fired
            @test poll(t, 3).kind == "elevated"
            @test !poll(t + Hour(3), 3).fired                          # the same level, a newer reading
            reset_notify!(); _load_alert_state!(path)
            @test _RAISED_INPUTS[:ground] == (3, t + Hour(3))          # the time of the reading, not of the restart
            held = page(t + Hour(4)); before = copy(_RAISED_INPUTS)
            @test held.level == 3 && !held.stale && any(occursin("60 minutes ago", r) for r in held.reasons)
            @test page(t + Hour(5)).level == 3 && _RAISED_INPUTS == before             # reading the page does not renew the hold
            @test !poll(t + Hour(6), nothing).fired                    # exactly three hours
            reset_notify!()
            lost = poll(t + Hour(6) + Millisecond(1), nothing)
            @test lost.stale && lost.level == 0 && lost.kind == "stale_onset" && !occursin("all clear", lowercase(last(delivered).text))
            @test page(t + Hour(7)).stale
            reset_notify!()
            @test !poll(t + Hour(7), nothing).fired
            @test poll(t + Hour(7) + Minute(1), 0).kind == "restored"
            # Older files hold only the time at which they were written. It is no earlier than the last reading.
            write(path, JSON.json((level=3, stale=false, seen_data=true, raised_inputs=(ground=3,), updated_utc=string(t) * "Z")))
            reset_notify!(); _load_alert_state!(path)
            @test page(t + Hour(4)).stale && page(t + Hour(4)).level == 0 && page(t + Hour(3)).level == 3
            # What was told keeps its time as well, so a danger that came back is told again.
            sent = length(delivered); reset_notify!(); rm(path)
            watch(at, class) = maybe_notify!((level=3, reasons=String["test"], named=Dict(:watch => class)); reference=at, state_path=path, post_fn=post, url="https://example.invalid/mock")
            @test watch(t, 4).fired && !watch(t + Hour(1), 4).fired
            reset_notify!(); @test !watch(t + Hour(5), 3).fired
            reset_notify!(); @test !watch(t + Hour(7) - Minute(1), 4).fired            # six hours after it was last named
            reset_notify!(); @test !watch(t + Hour(13), 3).fired && watch(t + Hour(13) + Minute(1), 4).fired
            @test length(delivered) == sent + 2
        finally
            reset_notify!()
        end
    end
end

@testset "A source that stays away cannot block the messages for ever" begin
    sent = Any[]; t0 = DateTime(2026, 12, 1)
    forecast(level) = (available=true, threat=(level=level, label=THREAT_LABELS[level+1], watch=false))
    readings(t; kp=1.0, g="0") = upstream_assessment((available=true, solar_wind=Dict{Symbol,Any}(:available => true, :bz_gsm_nt => 2.0, :mag_time_utc => jdt(t)),
        kp=kp === nothing ? nothing : (value=kp, time_utc=jdt(t)), scales=(G=g, time_utc=jdt(t))); reference=t)
    poll(t, level; ground=nothing, more...) = (n = length(sent); maybe_notify!(compute_alert_state(forecast(level), readings(t; more...), ground); url="https://example.invalid/mock",
        reference=t, post_fn=(u, h, b) -> push!(sent, JSON.parse(b))); length(sent) > n ? last(sent) : nothing)
    reset_notify!()
    try
        # Kp shows a storm and then gives nothing for weeks, while the forecast goes on.
        @test poll(t0, 0) === nothing && poll(t0 + Hour(1), 1; kp=5.0).kind == "elevated"
        lost = poll(t0 + Hour(5), 0; kp=nothing); @test lost.kind == "stale_onset" && occursin("Kp", lost.text)
        @test poll(t0 + Hour(24), 0; kp=nothing) === nothing
        over = poll(t0 + Hour(25) + Minute(5), 0; kp=nothing)
        @test over.kind == "restored" && over.level == 0 && occursin("Kp gave its last reading, at an alert level, more than 24 hours ago", over.text) && !occursin("all clear", lowercase(over.text))
        # Later storms come and go with a message each.
        @test [poll(t0 + Hour(h), level; kp=nothing).kind for (h, level) in ((30, 3), (50, 0), (120, 3), (150, 0), (240, 2))] == ["elevated", "allclear", "elevated", "allclear", "elevated"]
        # A great storm in Kp is told even when the forecast of Dst stays low.
        reset_notify!(); empty!(sent)
        @test poll(t0, 0) === nothing && poll(t0 + Hour(1), 1; g="1").level == 1
        great = poll(t0 + Hour(2), 1; g="5", kp=9.0); @test great.level == 4 && great.kind == "elevated" && occursin("NOAA G5", great.text) && occursin("Kp 9.0", great.text)
        @test poll(t0 + Hour(4), 1; g="2", kp=6.0) === nothing                # held for three hours
        @test poll(t0 + Hour(6), 1; g="2", kp=6.0).level == 1
        # Another ground station stands in: an all-clear says so.
        reset_notify!(); empty!(sent)
        ground(station, level; more...) = (available=true, station=station, max30_dbdt=(2.0, 20.0, 50.0, 70.0, 95.0)[level+1], max30_tier=(level=level, label="test"), more...)
        @test poll(t0, 0; ground=ground("FRD", 3)).level == 3
        @test poll(t0 + Minute(15), 0; ground=ground("BOU", 0; stands_in_for="FRD")) === nothing
        quiet = poll(t0 + Hour(3) + Minute(5), 0; ground=ground("BOU", 0; stands_in_for="FRD"))
        @test quiet.kind == "allclear" && occursin("BOU stands in for the ground station FRD, which has no current data", quiet.text)
        # Without any forecast of Dst nothing is an all-clear.
        reset_notify!(); empty!(sent); none = (available=false, message="No forecast rows in log yet.")
        first!(t, kp) = maybe_notify!(compute_alert_state(none, readings(t; kp), nothing); url="https://example.invalid/mock", reference=t, post_fn=(u, h, b) -> push!(sent, JSON.parse(b)))
        first!(t0, 1.0); @test first!(t0 + Hour(1), 5.0).fired
        @test first!(t0 + Hour(5), 1.0).fired && occursin("no all-clear", last(sent).text) && !occursin("quiet", last(sent).text)
    finally
        reset_notify!()
    end
end

@testset "A log that changes during the reading is read again" begin
    mktempdir() do directory
        path = joinpath(directory, "log.csv"); write(path, "issue_time_utc,served_pred_dst_nt\n\"2026-12-01T00:00:00,1\n")       # an open quote: a row that is being written
        repaired = Timer(_ -> write(path, "issue_time_utc,served_pred_dst_nt\n2026-12-01T00:00:00,1\n"), 0.3)
        _LOG_CACHE[] = nothing
        @test nrow(_alert_log(path; pause=0.5)) == 1
        close(repaired); rm(path); _LOG_CACHE[] = nothing
        @test isempty(_alert_log(path; pause=60))                             # without a file there is nothing to wait for
        _LOG_CACHE[] = nothing; _LOG_PARSE_FAILURE[] = nothing
    end
end

@testset "Overlapping webhook evaluations serialize delivery and leave readers free" begin
    for second_level in (1, 3, 0)
        mktempdir() do directory
            path = joinpath(directory, "state.json")
            reset_notify!()
            entered = Channel{Nothing}(1)
            release = Channel{Nothing}(1)
            posts = Any[]
            function evaluate(level, post)
                maybe_notify!((level=level, reasons=String[], stale=false);
                    url="https://example.invalid/mock", state_path=path, post_fn=post)
            end
            quick = (u, h, body) -> push!(posts, JSON.parse(body))
            delayed = function (u, h, body)
                quick(u, h, body)
                put!(entered, nothing)
                take!(release)
            end
            @test !evaluate(0, quick).fired
            first_delivery = @async evaluate(1, delayed)
            take!(entered)
            next_delivery = @async evaluate(second_level, quick)
            reader = @async begin
                _load_alert_state!(path)
                _with_held_inputs(compose_alert_state((available=true, threat=(level=0, watch=false)),
                                                      nothing, nothing, (active=false,)), now(UTC))
            end
            try
                yield()
                @test timedwait(() -> istaskdone(reader), 5) == :ok
                @test !istaskdone(next_delivery)
                @test length(posts) == 1
            finally
                put!(release, nothing)
            end
            @test fetch(reader).level == 0
            @test fetch(first_delivery).fired
            next = fetch(next_delivery)
            @test next.fired == (second_level != 1)
            @test [p.level for p in posts] == (second_level == 1 ? [1] : [1, second_level])
            @test [p.previous_level for p in posts] == (second_level == 1 ? [0] : [0, 1])
            @test _LAST_ALERT_LEVEL[] == second_level
            @test JSON.parse(read(path, String)).level == second_level
            reset_notify!()
        end
    end
end

@testset "After a damaged state file the present state is told" begin
    mktempdir() do directory
        path = joinpath(directory, "state.json")
        for bad in ("{", JSON.json((level=3, stale=false, seen_data=true, raised_inputs=nothing)), JSON.json((level=3, stale="false", seen_data=true)),
                    JSON.json((level=3, stale=false, seen_data="no")), JSON.json((level=3, raised_inputs=(ground="3",))),
                    JSON.json((level=true, stale=false, seen_data=false)), JSON.json((level=1, told=(watch=0,))), JSON.json((level=1, latest_issue_utc="soon")))
            reset_notify!(); write(path, bad); sent = Any[]
            @test_logs (:warn, r"could not read the saved alert state") _load_alert_state!(path)
            @test _LAST_ALERT_LEVEL[] == 0 && _LAST_ALERT_STALE[] && isempty(_RAISED_INPUTS) && isempty(_TOLD) && !_SEEN_DATA_PERSISTED[]
            poll(state) = maybe_notify!(state; state_path=path, url="https://example.invalid/mock", post_fn=(u, h, b) -> push!(sent, JSON.parse(b)))
            empty_log = compute_alert_state((available=false,), nothing, nothing)
            @test empty_log.stale && !poll(empty_log).fired            # no data: still unknown, and nothing that looks like an all-clear
            # An alert may have been told before the file was damaged. The first current evaluation therefore tells the state, also when it is quiet.
            @test poll(compute_alert_state((available=true, threat=(level=0, watch=false)), nothing, nothing)).kind == "restored"
            @test occursin("quiet", only(sent).text) && JSON.parse(read(path, String)).level == 0
        end
        reset_notify!()
    end
end

@testset "An older hourly record cannot end an alert" begin
    mktempdir() do directory
        path = joinpath(directory, "state.json"); sent = Any[]; t = now(UTC)
        hourly(issue, level; incomplete=false) = compute_alert_state((available=true, forecast_issue_utc=jdt(issue), superseded_cycle_incomplete=incomplete,
            threat=(level=level, label="test", watch=false)), nothing, nothing)
        poll(state; at=t) = maybe_notify!(state; reference=at, state_path=path, url="https://example.invalid/mock", post_fn=(u, h, b) -> push!(sent, JSON.parse(b)))
        reset_notify!()
        try
            @test !poll(hourly(t - Hour(3), 0)).fired
            @test poll(hourly(t - Hour(1), 3)).kind == "elevated"
            reset_notify!()                                            # also after a restart
            gone = poll(hourly(t - Hour(2), 0))
            @test gone.kind == "stale_onset" && gone.stale && occursin("gone back to an earlier issue", last(sent).text) && !occursin("all clear", lowercase(last(sent).text))
            @test !poll(hourly(t - Hour(2), 0)).fired
            @test poll(hourly(t - Hour(1), 3)).kind == "restored"
            @test !poll(hourly(t - Hour(2), 3)).fired                  # an older cycle with the same level changes nothing
            @test poll(hourly(t - Hour(2), 4)).kind == "elevated"      # and it can raise an alert
            waiting = poll(hourly(t - Hour(1), 0; incomplete=true))
            @test waiting.kind == "stale_onset" && occursin("incomplete", last(sent).text)
            @test poll(hourly(t, 0)).kind == "restored"
            # After the clock was set back, a remembered time in the future no longer counts.
            @test poll(hourly(t - Hour(5), 2); at=t - Hour(4)).kind == "elevated" && poll(hourly(t - Hour(4), 0); at=t - Hour(4)).kind == "allclear"
        finally
            reset_notify!()
        end
    end
end
