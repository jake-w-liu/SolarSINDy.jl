# Independent bounds and timing checks from the training curves and held-out synthetic outcomes.
using Test
function verify_intervals(home)
    dir = joinpath(home,"runs","synthetic")
    @assert basename(home)=="fixture" && R.root()==home && !R.allow_post2019()
    for (path,sub) in ((R.table(),"table"),(R.STORE,"archive"),(R.REALTIME_STORE,"realtime"),(R.SHOWN_STORE,"shown"))
        @assert realpath(path)==realpath(joinpath(home,sub))
    end
    @assert R.specification(dir)==Dict("train"=>[720,43608],"test"=>[43824,49300])
    # Only the synthetic directory, with the exact split above, can reach this replay.
    d = withenv("HOLD_SCORES"=>"0") do
        R.replay(dir,2000,2000,0,:default)
    end
    @test d.issue[d.full] == 60 .* (43825:49294)
    largest = 0.
    for h in 1:7
        lo,hi,w = R.interval_replay(d,h;step=0.)
        @test all(isone,w)
        for (v,k) in ((lo,2),(hi,6))
            err = maximum(abs.(v .- clamp.(d.q[k,h,d.full],-2000,100)))
            largest = max(largest,err)
            @test err<=.001
        end
        lo,hi,w = R.interval_replay(d,h)
        @test all(isone,w[1:h])
        @test all(-2000 .<= lo .<= hi .<= 100)
        @test all(exp(-.5) .<= w .<= exp(.9))
        expected = zeros(length(w))
        for j in 1:length(w)-h
            observed = d.y[h,d.full[j]]
            expected[j+h] = clamp(expected[j+h-1]+(lo[j]<=observed<=hi[j] ? -.001 : .009),-.5,.9)
        end
        @test maximum(abs.(exp.(expected).-w))<1e-11
    end
    println(length(d.full)," full issues at seven horizons, largest fixed interval difference ",largest," nT")
end
