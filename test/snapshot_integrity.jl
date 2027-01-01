@testset "In-memory model and prepared forecast integrity" begin
    mktempdir() do root
        dir = mkdir(joinpath(root,"receipts"))
        folder = mkdir(joinpath(root,"state"))
        t = floor(T,Day)
        dst = [(time_tag=SS.stamp(t-Hour(k)),dst=-35-k) for k in 0:6]
        for (product,rows) in ((:mag,wind),(:plasma,wind),(:dst,dst))
            SS.save_receipt(dir,product,t,JSON.json(rows))
        end
        model = load_snapshot_model()
        state = forecast_receipts(RangeReplay(model;quiet_bias=true),dir,t).replay
        checkpoint = save_replay_checkpoint(state,folder)
        req = receipt_request(dir,T)
        snapshot = prepare_snapshot(model,req)
        orig = forecast_snapshot(model,snapshot)
        warm = forecast_receipts(state,dir,T)
        @test !isnothing(orig.forecast)
        @test warm.result.forecast==orig.forecast

        # A changed value can still satisfy every physical input bound.
        h = snapshot.history
        j = something(findlast(isfinite,h.dst))
        dst_level = h.dst[j]
        h.dst[j] = -188.
        @test_throws "snapshot changed" forecast_snapshot(model,snapshot)
        h.dst[j] = dst_level
        original = h.bz[end]
        h.bz[end] = 3.
        @test_throws "snapshot changed" forecast_snapshot(model,snapshot)
        h.bz[end] = original
        @test forecast_snapshot(model,snapshot)==orig

        m = model.model
        tree = first(m.corrections)
        saved = copy(tree.leaf)
        tree.leaf .+= 0.002f0
        @test_throws "model changed" forecast_snapshot(model,snapshot)
        @test_throws "model changed" forecast_receipts(state,dir,T)
        @test_throws "model changed" RangeReplay(model)
        @test_throws "model changed" save_replay_checkpoint(state,folder)
        @test_throws "model changed" restore_replay(model,dir,folder,checkpoint.sha256;quiet_bias=true)
        copyto!(tree.leaf,saved)
        # Reject changes to traversal order as well as leaf values before
        # entering the fast tree evaluator. Check each fitted component.
        for a in (tree.root,first(m.wind).input,first(m.pressure).left,
                  first(m.quantiles).leaf,m.spread.centres,m.probabilities,m.widening)
            old = a[1]
            a[1] = iszero(old) ? one(old) : zero(old)
            @test_throws "model changed" forecast_snapshot(model,snapshot)
            a[1] = old
        end
        par = model.parameters
        key = first(keys(par.scalar))
        val = par.scalar[key]
        par.scalar[key] = iszero(val) ? 1. : 0.
        @test_throws "station parameters changed" prepare_snapshot(model,req)
        @test_throws "station parameters changed" forecast_receipts(state,dir,T)
        @test_throws "station parameters changed" save_replay_checkpoint(state,folder)
        par.scalar[key] = val
        matrix = par.array["A_dst"]
        old = matrix[1]
        matrix[1] = iszero(old) ? 1. : 0.
        @test_throws "station parameters changed" forecast_snapshot(model,snapshot)
        matrix[1] = old
        @test forecast_snapshot(model,snapshot)==orig
        @test forecast_receipts(state,dir,T).replay.sha256==warm.replay.sha256
        @test save_replay_checkpoint(state,folder)==checkpoint
    end
end
