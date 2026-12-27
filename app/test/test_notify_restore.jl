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
