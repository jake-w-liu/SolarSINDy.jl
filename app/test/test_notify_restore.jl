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
            ctx = @test_logs _load_alert_state!(path; read_fn=read_once)
            @test calls[] == 2
            @test ctx.level[] == 3 && ctx.recovery_after[] === nothing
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

@testset "An input outage keeps its age across restarts and dashboard reads" begin
    mktempdir() do directory
        path = joinpath(directory, "input-state.json")
        delivered = Any[]
        post = (url, headers, body) -> push!(delivered, JSON.parse(body))
        quiet = (available=true, threat=(level=0, watch=false))
        ground(level) = level === nothing ? (available=false,) :
            (available=true, current_tier=(level=level, label="test"), current_dbdt=66.)
        function poll(at, level)
            status = compute_alert_state(quiet, nothing, ground(level))
            return maybe_notify!(status; reference=at, state_path=path, post_fn=post,
                                 url="https://example.invalid/mock")
        end
        preview() = compose_alert_state(quiet, nothing, ground(nothing), (active=false,))
        reset_notify!()
        try
            t = now(UTC) - Hour(5)
            @test !poll(t - Minute(1), 0).fired
            @test poll(t, 3).kind == "elevated"
            @test !poll(t + Hour(3), 3).fired  # same level, newer reading
            reset_notify!()
            _load_alert_state!(path)
            @test _RAISED_INPUTS[:ground] == (3, t + Hour(3))
            held = preview()
            @test held.level == 3 && !held.stale
            @test any(occursin("ground", reason) for reason in held.reasons)
            @test !poll(t + Hour(6), nothing).fired  # inclusive three-hour hold
            reset_notify!()
            expired = poll(t + Hour(6) + Millisecond(1), nothing)
            @test expired.stale && expired.level == 0
            @test get(expired, :kind, "") == "stale_onset"
            @test !occursin("all clear", lowercase(last(delivered).text))
            reset_notify!()
            @test !poll(t + Hour(7), nothing).fired
            @test get(poll(t + Hour(7) + Minute(1), 0), :kind, "") == "restored"

            # The last write is the only possible upper bound on the reading
            # in an older file. A restart cannot make old data current.
            write(path, JSON.json((level=3, stale=false, seen_data=true,
                raised_inputs=(ground=3,), updated_utc=string(t) * "Z")))
            reset_notify!()
            _load_alert_state!(path)
            lost = preview()
            @test lost.level == 0 && lost.stale
            @test any(occursin("ground", reason) for reason in lost.reasons)
            @test poll(t + Hour(5), nothing).stale
        finally
            reset_notify!()
        end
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
                compose_alert_state((available=true, threat=(level=0, watch=false)),
                                    nothing, nothing, (active=false,))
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

@testset "Services with separate state files track their own alerts" begin
    mktempdir() do directory
        a = joinpath(directory, "a.json")
        b = joinpath(directory, "b.json")
        reset_notify!()
        posts = Any[]
        post = (url, headers, body) -> push!(posts, JSON.parse(body))
        function poll(file, level, transport=post)
            maybe_notify!((level=level, reasons=String[]);
                state_path=file, url="https://example.invalid/mock", post_fn=transport)
        end
        @test !poll(a, 3).fired
        @test !poll(b, 0).fired
        @test isempty(posts)
        @test poll(b, 1).previous_level == 0
        @test poll(a, 2).previous_level == 3
        @test JSON.parse(read(a, String)).level == 2
        @test JSON.parse(read(b, String)).level == 1
        reset_notify!()
        @test !poll(a, 2).fired
        @test !poll(b, 1).fired
        @test poll(joinpath(directory, ".", "b.json"), 3).previous_level == 1

        # A yielding disk read for A cannot prevent B from restoring.
        reset_notify!()
        started = Channel{Nothing}(1)
        finish = Channel{Nothing}(1)
        delayed_read = function (file, kind)
            put!(started, nothing)
            take!(finish)
            read(file, kind)
        end
        restoring = @async _load_alert_state!(a; read_fn=delayed_read)
        take!(started)
        reading = @async poll(b, 3)
        try
            @test timedwait(() -> istaskdone(reading), 5) == :ok
        finally
            put!(finish, nothing)
        end
        wait(restoring)
        @test !fetch(reading).fired

        # Two independent writers do not wait for one another's webhook.
        slow = function (url, headers, body)
            put!(started, nothing)
            take!(finish)
            post(url, headers, body)
        end
        sending = @async poll(a, 1, slow)
        take!(started)
        other = @async poll(b, 2)
        try
            @test timedwait(() -> istaskdone(other), 5) == :ok
        finally
            put!(finish, nothing)
        end
        @test fetch(sending).previous_level == 2
        @test fetch(other).previous_level == 3
        reset_notify!()
    end
end

@testset "A malformed restart cannot restore a level without its outage marker" begin
    mktempdir() do directory
        path = joinpath(directory, "state.json")
        for bad in ((level=3, stale=false, seen_data=true, raised_inputs=nothing),
                    (level=3, stale="false", seen_data=true),
                    (level=3, stale=false, seen_data="no"),
                    (level=3, raised_inputs=(ground="3",)),
                    (level=true, stale=false, seen_data=false))
            reset_notify!()
            write(path, JSON.json(bad))
            @test_logs (:warn, r"could not load persisted alert state") _load_alert_state!(path)
            @test _LAST_ALERT_LEVEL[] == -1 && isempty(_RAISED_INPUTS)
            @test !_SEEN_DATA_PERSISTED[]
            state = compute_alert_state((available=false,), nothing, nothing)
            @test state.stale
            sent = Any[]
            first = maybe_notify!(state; state_path=path, url="https://example.invalid/mock",
                                  post_fn=(u, h, b) -> push!(sent, b))
            @test !first.fired && first.stale && isempty(sent)
        end
        reset_notify!()
    end
end

@testset "An older alert evaluation cannot clear a newer warning" begin
    mktempdir() do directory
        reset_notify!()
        state_path = joinpath(directory, "state.json")
        t = DateTime(2015, 4, 8, 17)
        posts = Any[]
        function evaluate(level, at; send=(u, h, b) -> push!(posts, JSON.parse(b)))
            maybe_notify!((level=level, reasons=String[]); reference=at, state_path,
                url="https://example.invalid/mock", post_fn=send)
        end
        @test !evaluate(0, t).fired
        @test evaluate(3, t + Minute(5)).fired
        late = evaluate(0, t + Minute(3))
        @test !late.fired && late.level == 3
        @test length(posts) == 1
        @test JSON.parse(read(state_path, String)).level == 3
        @test get(evaluate(0, t + Minute(6)), :kind, "") == "allclear"
        reset_notify!()
    end
end

@testset "A delayed quiet input cannot clear a faster poll's storm alert" begin
    mktempdir() do directory
        reset_notify!()
        log_path = joinpath(directory, "cycle.csv")
        write(log_path, "issue_time_utc,target_time_utc\n")
        state_path = joinpath(directory, "state.json")
        posts = Any[]
        function evaluate(level, snapshot)
            ground = (available=true, current_tier=(level=level, label="test"), current_dbdt=66.)
            notify_cycle!(log_path; state_path, url="https://example.invalid/mock",
                post_fn=(u, h, b) -> push!(posts, JSON.parse(b)),
                snapshot_fn=snapshot, dbdt_fn=() -> ground)
        end
        @test !evaluate(0, () -> nothing).result.fired
        started = Channel{Nothing}(1)
        finish = Channel{Nothing}(1)
        delayed = @async evaluate(0, () -> begin
            put!(started, nothing)
            take!(finish)
            nothing
        end)
        take!(started)
        current = @async evaluate(3, () -> nothing)
        try
            @test timedwait(() -> istaskdone(current), 5) == :ok
        finally
            put!(finish, nothing)
        end
        @test fetch(current).result.fired
        @test !fetch(delayed).result.fired
        @test [p.kind for p in posts] == ["elevated"]
        @test JSON.parse(read(state_path, String)).level == 3
        @test evaluate(0, () -> nothing).result.kind == "allclear"
        reset_notify!()
    end
end

@testset "A correction to the UTC clock cannot freeze new alerts" begin
    mktempdir() do directory
        reset_notify!()
        state_path = joinpath(directory, "state.json")
        posts = Any[]
        function emit(level; kwargs...)
            maybe_notify!((level=level, reasons=String[]); state_path,
                url="https://example.invalid/mock", post_fn=(u, h, b) -> push!(posts, JSON.parse(b)),
                kwargs...)
        end
        # The previous clock ran two hours ahead. A delayed evaluation from
        # the old timeline is still superseded, but a live poll is current.
        previous = now(UTC) + Hour(2)
        @test !emit(0; reference=previous).fired
        @test !emit(1; reference=previous-Minute(5)).fired
        @test emit(3).fired
        @test !emit(0; reference=previous-Hour(3)).fired
        @test emit(4).fired
        @test [p.level for p in posts] == [3, 4]
        @test JSON.parse(read(state_path, String)).level == 4
        reset_notify!()
    end
end
