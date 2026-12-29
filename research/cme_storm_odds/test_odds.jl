using Test, Dates, LinearAlgebra, Random
include("odds.jl")
const R = OddsResearch
const C = R.C
function observation(depth=30.; lead=0., clouds=R.Cloud[], t=0., id="")
    state = R.WindState((15.,.03,5.5,5.,420.,0.,-.6))
    R.Window(t,t+lead,t+lead+36,depth,0.,NaN,C.decaying_storm(15.,0.,lead,36.),state,clouds,"launch",id,t)
end

@testset "CME inputs at the filing boundary" begin
    t = DateTime(2015,3,11,18,3)
    tt = C.hours(t)
    @test R.cutoff(tt)==t
    @test R.cutoff(prevfloat(tt))<t
    @test R.cutoff(nextfloat(tt))==t
    c = C.ConeFit(t,800.,0.,0.,45.,t)
    e = C.CME("test",t-Hour(4),[c])
    cat = (order=[e],times=[tt-4])
    @test isempty(R.underway(cat,prevfloat(tt)))
    @test length(R.underway(cat,tt))==1
    @test isempty(R.underway(cat,tt+141))
    @test R.completion("2013-07-01T12:00Z")==DateTime(2013,7,1,17)
    @test R.completion("2013-02-01T12:00Z")==DateTime(2013,2,1,18)
    @test R.completion("2014-05-01T12:00Z")==DateTime(2014,5,1,13)
    s = R.Series(0,1,[1.,2.,3.,4.])
    @test R.between(s,1.,3.)==[2.,3.]
    @test R.recent(s,2.1,3)==[1.,2.]
    @test R.recent(s,prevfloat(2.1),3)==[1.]
    @test R.turned(R.hours("2026-08-10")+2)
    @test !R.turned(R.hours("2026-08-11")+5)
    @test isapprox(R.drag(400.),(R.AU-21.5R.RS)/400/3600)
    @test R.drag(200.) > R.drag(400.) > R.drag(1000.)
    @test R.uniform!(R.randomstream())≈.08564916714362436
    @test R.uniform!(R.dailystream())≈.12857020276919962
    @test R.arrival(20.,NaN)==20.
    @test R.arrival(20.,10.)≈.65*14.3+.35*20
end

@testset "Likelihood, censoring, shapes, gradient and deployment" begin
    obs = [R.design(observation(y;lead=t,clouds=c)) for y in (0.,19.,20.,21.,80.,230.) for t in (0.,6.) for c in
           (R.Cloud[],[R.strong(0.)],[R.strong(0.),R.strong(12.)])]
    p = R.initial()
    g = zeros(22)
    p0 = zeros(22)
    p0[[1,10]] .= log(20.)
    # Both independent causes give 1/2 at their median in a 36-hour window.
    @test only(R.odds(p0,obs[1],(20.,)))≈.75
    @test R.derivative!(g,p0,obs[1:1],R.active("2"))≈log(4.)
    @test R.derivative!(g,p0,[R.design(observation(20.))],R.active("2"))≈log(4.)
    @test all(R.odds(p,obs[2]) .>= R.odds(p,obs[1]))
    @test all(issorted(R.odds(p,d);rev=true) for d in obs)
    rng = Xoshiro(219)
    for version in ("2","2.1")
        free = R.active(version)
        q = copy(p)
        q[free] .+= randn(rng,length(free))*.12
        R.derivative!(g,q,obs,free)
        for j in free
            h = zeros(22)
            h[j] = 1e-5
            value(x) = R.derivative!(similar(x),x,obs,free)
            @test isapprox((value(q+h)-value(q-h))/2e-5,g[j];rtol=2e-6,atol=1e-6)
        end
        @test all(iszero,g[setdiff(1:22,free)])
    end
    @test_throws ErrorException R.fit(obs;maxiter=0)
    @test_throws ErrorException R.fit(R.Observation[])
    @test_throws ErrorException R.training((;),R.CHOICES-1)
    @test_throws ErrorException R.fit([R.design(observation(NaN))])
    for version in ("1","2","2.1")
        model = C.load_model(R.frozen(version))
        state = C.EarthState(dst=-15.,yearly_field=5.5,field=5.,wind_speed=420.,southward=0.,ions=-.6,storm_share=.03)
        t = DateTime(2020,3,20)
        w = observation()
        row = R.Window(0.,0.,36.,w.depth,cos(4pi*(dayofyear(t+Hour(18))-81)/365.25),NaN,w.in_progress,
                       w.state,w.clouds,"","",NaN)
        live = C.forecast(model,state,C.CME[],t,t,t+Hour(36))
        expected = map(x->C.storm_odds(live,x),R.DEPTHS)
        found = R.odds(R.parameters(R.frozen(version),version),R.design(row;version))
        @test maximum(abs.(found.-expected))<1e-12
    end
end

@testset "Controls and paired comparisons" begin
    # Any value of a constant training predictor must make the same prediction.
    x = fill(exp(-18/24),9058,1)
    a,b = R.standardized(x,reshape([0.,.5,1.],:,1))
    @test size(a)==(9058,1) && b==ones(3,1)
    _,old = R.standardized(x,reshape([0.,.5,1.],:,1);historical=true)
    @test abs(old[1,2])>1e8
    @test_throws ErrorException R.standardized(x,fill(NaN,1,1))
    @test_throws ErrorException R.standardized(zeros(0,2),ones(1,2))
    @test R.logistic_fit(ones(10,1),repeat([0.,1.],5))≈[0.]
    @test R.shares([observation(50.),observation(100.),observation(999.;t=99.)],"launch",80.) ==
          (1.,.5,.5,0.,0.,0.,0.)
    b1 = R.block_score([0.,60.,700.],[1.,1.,1.],[2.,2.,2.],[4.,4.,4.])
    @test b1.skill==75. && b1.gain==25.
    @test b1.skill_interval==[75.,75.]
    @test_throws ErrorException R.block_score([0.],[0.],[0.],[0.])
    @test_throws ErrorException R.block_score([0.],[0.],[Inf],[1.])
    @test_throws ErrorException R.cli(["score","2025-01-10","out"])
    @test_throws ErrorException R.cli(["refit","2025-01-01"])
end

@testset "Damaged sources, truncation and safe publication" begin
    mktempdir() do d
        f = R.Source(joinpath(d,"input.json"),"test",:cmes,Date(2010),false)
        valid = """[{"activityID":"x","versionId":1,"linkedEvents":[],"startTime":"2020-01-01"}]"""
        function response(value,status=200)
            (_,io)->(write(io,value);status)
        end
        R.retrieve(f;request=response(valid))
        for rejected in (response(""),response("[]"),response("[{}]"),response("["),response("error",404))
            @test_throws Exception R.retrieve(f;request=rejected)
            @test read(f.path,String)==valid && readdir(d)==["input.json"]
        end
        write(f.path,"2010-01-01T00:01:00.000Z,0\n")
        @test_throws ErrorException R.symh(f.path,Date(2010))
        rm(f.path)
        @test !isfile(f.path)
        write(f.path,"2010 01 01 0000 0 0 0 0 450\n")
        @test_throws ErrorException R.ace(f.path,:swepam,Date(2010),true)
        @test_throws ErrorException R.ace(f.path,:swepam,Date(2010),false)
        write(f.path,R.NO_FILE*"\n")
        @test all(isnan,R.ace(f.path,:mag,Date(2010),true).bt)
        rm(f.path)
        @test !isfile(f.path)
        write(f.path,"damaged\n")
        @test_throws ErrorException R.omni(f.path,2010,true)
        rm(f.path)
        @test !isfile(f.path)
        write(f.path,valid)
        @test_throws ErrorException R.publish(_->error("interrupted"),joinpath(d,"out"))
        @test readdir(d)==["input.json"]
        @test_throws ErrorException R.publish(_->nothing,d)
        @test R.seen_until(R.SERVED)>=Date(2026,12)
        broken = joinpath(d,"bad.toml")
        write(broken,replace(read(R.frozen("2.1"),String),"softness = 8.5"=>"softness = 8.4"))
        @test_throws ErrorException R.parameters(broken)
    end
end

@testset "Recorded states, withdrawals and late filings" begin
    mktempdir() do d
        path = joinpath(d,"outlooks_2026-06.csv")
        state = joinpath(d,"outlook_states_2026-06.csv")
        cat = joinpath(d,"catalogue_2026-06.jsonl")
        t = R.hours("2026-06-01")
        id = "2026-06-01T00:00:00-CME-001"
        for h in (0,6,14,38)
            for name in ("day 1","day 2","day 3",id)
                a = name==id ? t+36 : t+h+24(parse(Int,last(name,1))-1)
                if name==id && h>a-t
                    continue
                end
                R.logline(path,R.LOG_FIELDS,(R.stamp(t+h),name,R.stamp(a),R.stamp(a+24),
                                          .55,.2,.05,.01,"","","","ok","","","",""))
            end
        end
        R.logline(state,R.STATE_FIELDS,(R.stamp(t),"model",-40,5,500,4,-.3,6,""))
        offers,states = R.outlooks(d)
        @test length(offers)==4
        @test states[t].dst==40. && states[t].electric==2. && isnan(states[t].storm_share)
        selected = R.select_windows(offers,t,t+160)
        @test length(selected)==9
        @test [f.source.t-t for f in selected if f.kind==:realtime]==[0,14,14]
        @test isempty(R.select_windows(offers,t+48,t+160))
        @test count(f->f.kind==:realtime,R.select_windows(offers,t,t+60))==0
        x = Dict("associatedCMEID"=>id,"link"=>"a/1/b","versionId"=>1,
                 "submissionTime"=>R.stamp(t+1),"time21_5"=>R.stamp(t+3),"latitude"=>0.,
                 "longitude"=>0.,"halfAngle"=>45.,"speed"=>750.,"isMostAccurate"=>true)
        open(cat,"w") do io
            println(io,R.JSON.json((asked=R.stamp(t),list="analyses",id="x",entry=x)))
            println(io,R.JSON.json((asked=R.stamp(t),list="simulations",empty=true)))
            println(io,R.JSON.json((asked=R.stamp(t+10),list="analyses",id="x")))
        end
        m = (hourly=(dst=R.Series(t-9000,1,fill(-12.,9500)),field=R.Series(t-11000,1,fill(6.,11500))),
             ace=(bz=R.Series(t-15,1,zeros(240)),bt=R.Series(t-15,1,fill(5.,240)),
                  speed=R.Series(t-15,1,fill(400.,240)),ions=R.Series(t-15,1,ones(240))),
             symh=R.Series(t,60,fill(-43.,60*200)))
        w,down = R.replay_inputs(selected,states,R.changes(d),m)
        @test length(w[1].clouds)==1 && w[1].clouds[1].own
        @test isempty(w[2].clouds)
        @test w[1].state.storm_share==0. && w[1].state.dst==40.
        @test w[2].state.dst==12.
        @test all(x->x.depth==43.,w)
        @test !any(down)
        R.logline(path,R.LOG_FIELDS,(R.stamp(t),"day 1",R.stamp(t),R.stamp(t+24),
                                      .4,.2,.05,.01,"","","","ok","","","",""))
        @test_throws ErrorException R.outlooks(d)
        write(path,"unexpected,header\n")
        @test_throws ErrorException R.outlooks(d)
    end
end

@testset "Refit independently sampled storm depths" begin
    # Invert each cause's CDF, then take the largest independent draw.
    # The fitted likelihood instead differentiates the product of the CDFs.
    rng = Xoshiro(761)
    normal() = randn(rng)
    quantile() = (u=rand(rng); log(u/(1-u)))
    p = R.initial()
    p[[3,4,5,6,7,8,11,15,16,17,18]] .= (.1,-.3,.2,.01,.2,.25,.7,.4,.2,.4,.2)
    d = R.Observation[]
    for i in 1:3600
        x = ntuple(_->.5normal(),7)
        progress = normal()
        y = exp(p[1]+dot(x,p[2:8])) * max(0.,1+.6quantile()/exp(p[9]))^(1/.6)
        z = exp(p[10]+p[11]*progress+quantile()/exp(p[12]))
        depth = max(y,z)
        drivers = R.Driver[]
        for _ in 1:rand(rng,0:3)
            c = R.Driver(2normal(),rand(rng),ntuple(_->.5normal(),7))
            push!(drivers,c)
            if rand(rng)<c.inside/(1+exp(-p[13]-c.reach))
                depth = max(depth,exp(p[14]+dot(c.x,p[15:21])+quantile()/exp(p[22])))
            end
        end
        push!(d,R.Observation(log(max(depth,20.)),depth>20,1.,1.,x,progress,drivers))
    end
    sol = R.fit(d)
    free = R.active("2.1")
    @test maximum(abs.((p-sol.p)[free]./sol.se[free]))<6
    @test sol.distance<.001
    @test sol.p[[2,19,20,21]]==[1.,1.,0.,0.]
    @test sol.value<R.derivative!(zeros(22),p,d,free)
    @test all(x->0<=x<=1,R.odds(sol.p,first(d)))
end
