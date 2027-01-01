@testset "Restart the adaptive forecast at a verified issue" begin
    mktempdir() do root
        dir = mkdir(joinpath(root,"receipts"))
        folder = mkdir(joinpath(root,"state"))
        t = floor(T,Day)
        function supply(delta,values)
            body = JSON.json([(time_tag=SS.stamp(t+Hour(k)),dst=y) for (k,y) in values])
            SS.save_receipt(dir,:dst,t+Minute(delta),body)
        end
        first_file = supply(0,[-4=>-4,-3=>-1,-2=>-2,-1=>-2,0=>-1])
        supply(130,[0=>-400,1=>-10])
        supply(485,[k=>(k==0 ? 40 : -7) for k in 0:7])
        supply(1500,[k=>-8 for k in 8:24])
        # The final delayed observation must reach the quiet controller
        # on the same day even when the process has restarted.
        supply(1440*10,[235=>-4,236=>-8,237=>-4,238=>-4,239=>-5])
        SS.save_receipt(dir,:mag,t,JSON.json(wind))
        SS.save_receipt(dir,:plasma,t,JSON.json(wind))
        model = load_snapshot_model(;stations=nothing)
        for quiet_bias in (false,true)
            state = RangeReplay(model;quiet_bias)
            @test_throws ArgumentError save_replay_checkpoint(state,folder)
            uninterrupted = state
            for offset in (0,125,130,180,485,1500,1440*10,1440*57)
                issue = t+Minute(offset)
                direct = forecast_receipts(uninterrupted,dir,issue)
                step = forecast_receipts(state,dir,issue)
                @test direct.result==step.result
                @test step.replay.pending==direct.replay.pending
                checkpoint = save_replay_checkpoint(step.replay,folder)
                bytes = read(joinpath(folder,checkpoint.file))
                @test length(bytes)==checkpoint.bytes<=SS.CHECKPOINT_LIMIT
                @test bytes2hex(SS.sha256(bytes))==checkpoint.sha256
                @test checkpoint==save_replay_checkpoint(direct.replay,folder)
                @test_throws "mode changed" restore_replay(model,dir,folder,checkpoint.sha256;quiet_bias=!quiet_bias)
                state = restore_replay(model,dir,folder,checkpoint.sha256;quiet_bias)
                retry = forecast_receipts(state,dir,issue)
                @test retry.result==direct.result
                @test retry.replay.pending==direct.replay.pending
                @test retry.replay.log_width==direct.replay.log_width
                @test checkpoint==save_replay_checkpoint(state,folder)
                if quiet_bias
                    @test state.quiet!==direct.replay.quiet
                    @test state.quiet.hours==direct.replay.quiet.hours
                    @test state.quiet.totals==direct.replay.quiet.totals
                    @test state.quiet.days==direct.replay.quiet.days
                    @test state.quiet.through==direct.replay.quiet.through
                    @test state.quiet.latest_late==direct.replay.quiet.latest_late
                end
                if offset==0
                    # This alternative interval is valid by itself and leaves
                    # the pending count unchanged. It turns a miss at -400
                    # into a hit when the next page arrives.
                    damaged = retry.replay
                    @test damaged.pending !== state.pending
                    original = only(damaged.pending)
                    @test original.low[1] > -400
                    low = Base.setindex(Base.setindex(original.low,-500.,1),-510.,8)
                    changed = SS.PendingRange(original.issue,low,original.high,
                                              0x00,0x00,Inf,original.raw)
                    @test isnothing(SS.check_pending(changed,t,typemin(DateTime),quiet_bias))
                    damaged.pending[1] = changed
                    @test_throws "history changed" forecast_receipts(damaged,dir,t)
                    @test_throws "history changed" forecast_receipts(damaged,dir,t+Minute(130))
                    @test_throws "history changed" save_replay_checkpoint(damaged,folder)
                    @test only(state.pending)==original
                    @test checkpoint==save_replay_checkpoint(state,folder)
                    healthy = forecast_receipts(state,dir,t+Minute(130)).replay
                    @test healthy.learned[1]==1 && healthy.log_width[1]>0
                    if quiet_bias
                        @test damaged.quiet !== state.quiet
                        raw = Base.setindex(original.raw,original.raw[1]+1,1)
                        damaged.pending[1] = SS.PendingRange(original.issue,original.low,
                                                             original.high,0x00,0x00,Inf,raw)
                        @test_throws "history changed" forecast_receipts(damaged,dir,t+Minute(130))
                        @test_throws "history changed" save_replay_checkpoint(damaged,folder)
                    end
                end
                if offset==130 && quiet_bias
                    changed = retry.replay
                    j = mod1(Dates.value(Date(t)),S.QUIET_DAYS)
                    changed.quiet.totals[1,j] /= 2
                    @test changed.quiet.totals[1,j] != state.quiet.totals[1,j]
                    @test_throws "history changed" forecast_receipts(changed,dir,t+Hour(3))
                    @test_throws "history changed" save_replay_checkpoint(changed,folder)
                    @test checkpoint==save_replay_checkpoint(state,folder)
                end
                if offset==130
                    @test state.learned==(1,0,0,0,0,0,0,0)
                    @test only(state.pending).lowest == -400
                elseif offset==1440*57
                    @test isempty(state.pending)
                    @test retry.result.status=="withheld"
                end
                @test_throws ArgumentError forecast_receipts(state,dir,issue-Minute(5))
                uninterrupted = direct.replay
            end
        end
        # Pin the original model, archive and stored bytes independently.
        state = forecast_receipts(RangeReplay(model),dir,t).replay
        saved = save_replay_checkpoint(state,folder)
        full = joinpath(folder,saved.file)
        bytes = read(full)
        @test String(bytes[1:8])=="STORMCP1"
        @test_throws "mode changed" restore_replay(config,dir,folder,saved.sha256)
        @test_throws ArgumentError restore_replay(model,dir,folder,"../"*saved.sha256)
        @test_throws ArgumentError restore_replay(model,dir,folder,"0"^64)
        @test_throws ArgumentError restore_replay(model,dir,folder,saved.sha256*"\n")
        write(full,bytes[1:end-1])
        @test_throws "checkpoint checksum" restore_replay(model,dir,folder,saved.sha256)
        @test_throws "already exists" save_replay_checkpoint(state,folder)
        @test read(full)==bytes[1:end-1]
        write(full,bytes)
        # Even a correctly named but malformed checkpoint cannot supply a controller.
        function invalid(data)
            key = bytes2hex(SS.sha256(data))
            write(joinpath(folder,SS.checkpoint_file(key)),data)
            restore_replay(model,dir,folder,key)
        end
        for n in (0,1,8,15,31,158,300,length(bytes)-1)
            @test_throws ArgumentError invalid(bytes[1:n])
        end
        @test_throws ArgumentError invalid([bytes;0x00])
        @test_throws ArgumentError invalid(zeros(UInt8,SS.CHECKPOINT_LIMIT+1))
        # 8-byte mark and issue, four hashes, eight widths, two count vectors.
        @test length(bytes)==16+4*32+24*8+4+8+2+8+16*8
        for (pos,data) in ((1,UInt8[0x00]), (9,fill(0xff,8)), (145,fill(0xff,8)),
                           (209,fill(0xff,8)), (337,fill(0x7f,4)),
                           (349,UInt8[0x80]), (350,UInt8[0x01]), (359,fill(0xff,8)))
            damaged = copy(bytes)
            damaged[pos:pos+length(data)-1].=data
            @test_throws ArgumentError invalid(damaged)
        end
        page_path = joinpath(dir,first_file.file)
        body = read(page_path)
        write(page_path,"[]")
        @test_throws "receipt checksum" restore_replay(model,dir,folder,saved.sha256)
        write(page_path,body)
        @test restore_replay(model,dir,folder,saved.sha256).sha256==state.sha256
        supply(-5,[-4=>-42,-3=>-24])
        @test_throws "expected archive" restore_replay(model,dir,folder,saved.sha256)
    end
end

@testset "Command line restart writes a durable state before a result" begin
    mktempdir() do root
        dir = mkdir(joinpath(root,"receipts"))
        folder = mkdir(joinpath(root,"states"))
        issue = floor(T,Day)
        source = [(time_tag=SS.stamp(issue-Hour(k)),dst=-15-k) for k in 1:5]
        SS.save_receipt(dir,:dst,issue,JSON.json(source))
        run = StormReceiptsCLI.execute
        args = ["replay",dir,"--adaptive","--quiet-bias","--checkpoints",folder]
        t0,t1 = SS.stamp(issue),SS.stamp(issue+Minute(5))
        out = IOBuffer()
        @test run(args;input=IOBuffer(t0*"\n"*t1),output=out)==0
        lines = readlines(IOBuffer(take!(out)))
        start = JSON.parse(first(lines))
        @test isfile(joinpath(folder,start.checkpoint.file))
        @test length(readdir(folder))==2
        restart = [args;"--resume";start.checkpoint.sha256]
        @test run(restart;input=IOBuffer(t0*"\n"*t1),output=out)==0
        @test readlines(IOBuffer(take!(out)))==lines
        @test length(readdir(folder))==2
        @test run(restart;input=IOBuffer(t1),output=out)==0
        @test chomp(String(take!(out)))==last(lines)
        for bad in (args[1:5], [args[1:4];"--resume";start.checkpoint.sha256],
                    [args;"--resume"],[args;"--resume";"bad"],[args;"--resume";"0"^64],
                    [args[1:5];joinpath(folder,"missing")], [args;"--checkpoints";folder])
            @test_throws ArgumentError run(bad;input=IOBuffer(t1),output=out)
            @test isempty(take!(out))
        end
    end
end

@testset "Checkpoint counts and the oldest pending hour" begin
    t = floor(T,Day)+Hour(23)+Minute(55)
    origin = floor(t,Day)-Day(SS.HISTORY_DAYS)
    prior = typemin(DateTime)
    widths = ntuple(_->0.,8)
    low = ntuple(_->-30.,8)
    high = ntuple(_->10.,8)
    zeros8 = ntuple(_->0,8)
    one7 = ntuple(_->1,7)
    fresh = ntuple(k->k==1 ? 1 : 0,8)
    row(u,seen,expired,lo=low) = SS.PendingRange(u,lo,high,UInt8(seen),UInt8(expired),
                                                   iszero(seen) ? Inf : -20.,nothing)
    oldest = row(origin-Hour(6),0,63)
    @test isnothing(SS.check_pending(oldest,t,prior,false))
    # A missing hour older than the active window must have expired.
    @test_throws ArgumentError SS.check_pending(row(origin-Hour(6),0,0),t,prior,false)
    # A pointwise interval for the minimum cannot start above an hourly bound.
    wrong = ntuple(k->k==8 ? -20. : -30.,8)
    @test_throws ArgumentError SS.check_pending(row(origin,0,0,wrong),t,prior,false)
    seen = row(origin,1,0)
    @test isnothing(SS.check_controller(t,widths,fresh,zeros8,[seen],nothing))
    # Swapping 'observed' for 'expired' preserves the total but changes the score.
    @test_throws ArgumentError SS.check_controller(t,widths,zeros8,fresh,[seen],nothing)
    @test_throws ArgumentError SS.check_controller(t,widths,(one7...,0),(0,0,0,0,0,0,0,1),SS.PendingRange[],nothing)
    @test_throws ArgumentError SS.check_controller(t,widths,(0,1,1,1,1,1,1,1),fresh,SS.PendingRange[],nothing)
end

@testset "Round trip the longest possible unresolved forecast queue" begin
    mktempdir() do folder
        issued = floor(T,Day)+Hour(23)+Minute(55)
        origin = floor(issued,Day)-Day(SS.HISTORY_DAYS)
        initial = RangeReplay(config;quiet_bias=true)
        left = forecast_receipts(initial,folder,issued).replay
        pending = SS.PendingRange[]
        lost = zeros(Int,S.TARGET_COUNT)
        for issue in origin-Hour(6):Hour(1):issued
            k = max(0,SS.minutes(origin,issue)÷60)
            for h in 1:k
                lost[h] += 1
            end
            raw = ntuple(x->-10.0-x/10,S.FORECAST_HOURS)
            low = ntuple(_->-30.,S.TARGET_COUNT)
            high = ntuple(_->10.,S.TARGET_COUNT)
            push!(pending,SS.PendingRange(issue,low,high,0x00,UInt8((1<<k)-1),Inf,raw))
        end
        @test length(pending)==SS.PENDING_LIMIT
        @test lost==[6,5,4,3,2,1,0,0]
        queue = RangeReplay(config,left.cache,initial.log_width,initial.learned,
                            Tuple(lost),pending,initial.quiet,left.previous_sha256,left.sha256)
        ck = save_replay_checkpoint(queue,folder)
        @test ck.bytes<=SS.CHECKPOINT_LIMIT
        record = SS.read_controller(IOBuffer(read(joinpath(folder,ck.file))),RangeReplay(config;quiet_bias=true))
        @test record.pending==pending && record.expired==Tuple(lost)
        # The queue is structurally valid but cannot belong to the
        # withheld issue that provided its cache. Refuse the digest.
        @test_throws "repeated forecast differs" restore_replay(config,folder,folder,ck.sha256;quiet_bias=true)
        queue.quiet.totals[1,1] = NaN
        @test_throws ArgumentError save_replay_checkpoint(queue,folder)
    end
end
