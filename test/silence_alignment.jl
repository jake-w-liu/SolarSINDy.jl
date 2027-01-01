@testset "Receipt limits for simultaneous interruptions" begin
    u = 12*1440
    n = u÷5-1
    k = SF.known_at(u)
    delay(g=180; limits=k, ages=(g+5,g+5,g+5,g), level=-60., driver=1., travel=60.) =
        SF.silence_minutes(u+g,limits,ages,level,driver,travel)
    @test delay()==180 && delay(360)==360 && delay(61)==61
    @test delay(59)==delay(60)==delay(361)==0
    @test delay(60;ages=(65,65,65,120))==60
    @test delay(travel=180.)==180
    @test delay(travel=180.01)==delay(travel=0.)==delay(travel=NaN)==0
    @test delay(driver=.5)==delay(driver=NaN)==delay(driver=Inf)==0
    @test delay(driver=nextfloat(.5f0))==180
    @test delay(level=-100.)==delay(level=NaN)==delay(level=Inf)==0
    @test delay(level=nextfloat(-100f0))==180
    @test delay(ages=(190,185,185,180))==0
    @test delay(ages=(185,185,195,180))==0
    @test delay(ages=(185,185,190,180))==180
    @test delay(ages=(185,185,185,60))==0
    @test delay(ages=(185,185,180,180))==0
    for invalid in (SF.KnownUntil(n+1,n,n,k.hour),SF.KnownUntil(n,n+1,n,k.hour),
                    SF.KnownUntil(n,n,n+1,k.hour),SF.KnownUntil(n,n,n,k.hour+1),
                    SF.KnownUntil(n,n,0,k.hour),SF.KnownUntil(0,0,0,k.hour),
                    SF.KnownUntil(typemax(Int),typemax(Int),n,k.hour))
        @test delay(limits=invalid)==0
    end
end

@testset "Shared hours and passive decay of the last discrepancy" begin
    previous = (level=-60.,hourly=fill(-64.,7),equation=fill(-62.,7))
    function adjusted(g; values=fill(-60.,8), eq=fill(-60.,7), prior=previous,
                      level=-60., driver=1.)
        moved = SF.align_silence!(values,eq,prior,g,level,driver)
        return moved,values
    end
    for g in (60,65,90,137,180,235,300,355,360)
        moved,p = adjusted(g)
        @test moved
        @test p[1:7]≈[-60 - 1.5*exp(-max(0.,h+g/60-7)/7.7) for h in 1:7]
        @test p[end] == minimum(p[1:7]) == -61.5
    end
    # A two-and-a-quarter hour shift. The earlier forecast for the
    # first target uses three quarters of its third hour and one quarter
    # of its fourth. The final shared target is at current hour 4.75.
    v = [-60. - h for h in 1:7]
    prior = (level=-64.,hourly=v,equation=v)
    moved,p = adjusted(135;prior)
    @test moved && p[1]≈ -60. - 3.25/2
    @test p[5]≈ -60. - 3.5*exp(-.25/7.7)
    @test p[7]≈ -60. - 3.5*exp(-2.25/7.7)
    @test p[end]==p[5]
    @test !first(adjusted(90;prior=merge(previous,(;level=-100.))))
    # A falling storm. A positive discrepancy at the last overlap
    # cannot propagate beyond it if the physical estimate disagrees.
    conflict = (level=-45.,hourly=fill(-52.,7),equation=fill(-62.,7))
    supported = merge(conflict,(;equation=fill(-58.,7)))
    _,x = adjusted(180;prior=conflict,driver=5.)
    @test x[1:4]==fill(-58.5,4)
    @test x[5:8]==fill(-60.,4)
    _,z = adjusted(180;prior=supported,driver=5.)
    @test z[4]==-57.5
    @test z[5:8] == fill(-60.,4)
    # When losses already balance injection an upward revision can
    # propagate beyond the overlap, with the same decay as before.
    _,recovering = adjusted(180;prior=supported,driver=1.)
    @test recovering[4]==-57.5
    @test recovering[5]≈ -60. + 2.5exp(-1/7.7)
    @test recovering[7]≈ -60. + 2.5exp(-3/7.7)
    # A new onset. Derive the critical driving independently by solving
    # D(1) = D(0) exp(-1/7.7) + Q 7.7 (1-exp(-1/7.7)) for Q.
    prior = (level=-18.,hourly=fill(-34.,7),equation=fill(-36.,7))
    for lev in (-31.,-42.,-49.5)
        δ = exp(-1/7.7)
        critical = .5 + (50+lev*δ)/(7.7*5.4*(1-δ))
        rising(drv; p=prior) = adjusted(355;prior=p,level=lev,driver=drv,
                                      values=fill(-45.,8),eq=fill(-45.,7))
        @test !first(rising(critical+.001))
        _,a = rising(critical-.001)
        @test a[1]==-40. && a[7]≈ -45. + 5exp(-355/462)
        # A recovery from lower levels and negative changes remain
        # eligible even at high driving.
        @test first(rising(critical+.001;p=merge(prior,(;level=-60.))))
        _,down = rising(critical+.001;p=merge(prior,(;hourly=fill(-47.,7),equation=fill(-47.,7))))
        @test down[1]==down[8]==-46.
        @test down[7]≈ -45. - exp(-355/462)
    end
    _,atlimit = adjusted(180;prior=supported,level=-50.,driver=5.)
    @test atlimit[4]==-57.5 && atlimit[5]==-60.
    for (lev,drv) in ((-60.,1.),(-45.,5.),(-40.,5.))
        _,a = adjusted(180;prior=conflict,level=lev,driver=drv)
        @test a[7]≈ -60. + 1.5exp(-3/7.7)
    end
    @test !first(adjusted(180;prior=conflict,level=-100.))
    @test_throws ArgumentError adjusted(180;driver=NaN)
    @test_throws ArgumentError adjusted(180;level=NaN)
    large = (level=-60.,hourly=fill(-600.,7),equation=fill(-600.,7))
    @test last(adjusted(60;prior=large))==fill(-70.,8)
    for boundary in (-30.,-50.,-100.,-150.,-200.,-250.,-300.), step in (-1.,1.)
        old = step<0 ? boundary+1. : boundary
        target = fill(old+8step,7)
        prior = (level=-40.,hourly=target,equation=target)
        changed,z = adjusted(180;prior,values=fill(old,8),eq=fill(old,7))
        @test !changed && z==fill(old,8)
    end
    for g in (0,59,361)
        @test_throws ArgumentError adjusted(g)
    end
    @test_throws DimensionMismatch adjusted(60;eq=zeros(6))
    @test_throws DimensionMismatch adjusted(60;values=zeros(7))
    @test_throws DimensionMismatch adjusted(60;prior=merge(previous,(;hourly=zeros(6))))
    bad = fill(-60.,8)
    @test_throws ArgumentError adjusted(60;values=bad,eq=[zeros(6);NaN])
    @test bad==fill(-60.,8)
end

@testset "No observations after the last contact enter either forecast" begin
    m = mktempdir(dir -> (small_model(dir); SF.load_storm_model(dir)))
    h = constant_history(x -> fill!(x.bz,-4.))
    u = 18*1440
    t = u+135
    k = SF.known_at(u)
    ws = SF.Workspace()
    run = SF.WindRun(m.equation,h)
    args = (;known=k,wind_run=run,workspace=ws)
    contact = SF.forecast(m,h,u;args...)
    base = SF.forecast_if_current(m,h,t;args...)
    aligned = SF.forecast_if_current(m,h,t;args...,silence_alignment=true)
    ref = [base.hourly;base.lowest]
    @test SF.align_silence!(ref,base.equation,contact,t-u,base.level,1.6)
    @test [aligned.hourly;aligned.lowest]==ref
    @test aligned.identity==base.identity*"+silence-alignment"
    @test content(aligned.distributions)==content(base.distributions)
    for key in (:time,:ages,:level,:equation,:odds,:low,:median,:high,:driver,:driving)
        @test isequal(getfield(base,key),getfield(aligned,key))
    end
    @test SF.forecast(m,h,t;args...,silence_alignment=true,widths=fill(1.5,8)).hourly==aligned.hourly
    @test same(base,SF.forecast(m,h,t;args...))
    @test SF.forecast_if_current(m,h,u+361;args...,silence_alignment=true)===nothing
    @test_throws ArgumentError SF.forecast(SF.equation_only_model(),h,t;known=k,silence_alignment=true)
    before = constant_history(;origin=DateTime(2013))
    @test_throws ArgumentError SF.forecast(m,before,t;known=k,silence_alignment=true)
    for known in (SF.known_at(t),SF.known_at(t;wind_delay=140),
                  SF.known_at(t;index_delay=140,dst_delay_hours=2))
        raw = SF.forecast(m,h,t;known)
        checked = SF.forecast(m,h,t;known,silence_alignment=true)
        @test [raw.hourly;raw.lowest]==[checked.hourly;checked.lowest]
    end
    for a in (h.bx,h.by,h.bz,h.b,h.v,h.n,h.t,h.p)
        a[k.field+1:end] .= NaN
    end
    h.index[k.index+1:end] .= -525.
    h.dst[k.hour+2:end] .= 75.
    fresh = SF.forecast(m,h,t;known=k,silence_alignment=true)
    @test same(aligned,fresh)
    # Changing any wind measurement invalidates the cache even when
    # the edited sample is beyond the cutoff. Reusing the workspace
    # alone is safe after rebuilding the wind run.
    @test_throws "wind measurements changed in place" SF.forecast(m,h,t;args...,silence_alignment=true)
    rebuilt = SF.WindRun(m.equation,h)
    @test same(fresh,SF.forecast(m,h,t;known=k,wind_run=rebuilt,workspace=ws,silence_alignment=true))
end
