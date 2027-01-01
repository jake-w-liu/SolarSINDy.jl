@testset "Index residual interpolation after a delayed hourly start" begin
    ages = (5,5,7200,65)
    ref = fill(-80.,7)
    old = [-80.,-80.,-80.,-77.,-74.,-83.,-80.,-83.]
    function adjusted(e,d;ages=ages,level=-77.,p=old,eq=ref)
        y = copy(p)
        changed = SF.index_trend_point!(y,eq,level,ages,e,d)
        return changed,y
    end
    # Chords between leads 4 and 7 give offsets 2 and 1. The longer
    # chord from 3 to 7 gives zero for both. Blend 2:1 and 3:1.
    goal = copy(old)
    goal[5] = -80+11/3
    goal[6] = -80-33/16
    for (err,change) in ((-1.,1.),(1.,-1.),(0.,1.),(NaN,1.),(1.,NaN))
        moved,y = adjusted(err,change)
        @test moved && y≈goal
    end
    for (e,d) in ((-8.,-24.),(-1.,-60.),(2.,60.),(1.,24.)), age in (65,90,124)
        applied,y = adjusted(e,d;ages=(10,5,7200,age))
        @test applied && y[[1:4;7;8]]==old[[1:4;7;8]]
        for h in 5:6
            w = h==5 ? 1/4 : 1/8
            @test y[h]≈goal[h]+w*clamp(d/3,-10,10)*exp(-(h-.5+age/60)/7.7)
        end
    end
    for age in ((5,5,7199,65),(5,5,7200,64),(5,5,7200,125),
                (65,5,7200,65),(5,65,7200,65))
        @test adjusted(1,1;ages=age)==(false,old)
    end
    @test adjusted(1,1;level=nextfloat(-50f0))==(false,old)
    @test first(adjusted(0,0;level=-50f0))
    # Any affine residual is a fixed point when the trend is off.
    for m in (-1.,0.,2.)
        p = ref .+ m .* (1:7)
        start = [p;minimum(p)]
        @test adjusted(0,0;p=start)==(false,start)
    end
    # One changed lead cannot affect the other, even if its threshold
    # check rejects the change. Verify the extended warning set too.
    for limit in (-300.,-250.,-200.,-150.,-100.,-50.,-30.), sign in (-1,1)
        for k in 5:6
            p = copy(old)
            p[k] = limit+sign
            p[8] = min(p[8],p[k])
            q = copy(ref)
            q[k] = limit-20sign
            changed,y = adjusted(0,0;p,eq=q)
            @test changed && y[k]==p[k]
            @test y[11-k]≈goal[11-k]
        end
    end
    constant = fill(-80.,8)
    applied,deep = adjusted(-2,-6;p=constant)
    @test applied && deep[8]==deep[5]<deep[6]<-80
    @test_throws ArgumentError adjusted(Inf,2.)
    @test_throws ArgumentError adjusted(1.,-Inf)
    @test_throws ArgumentError adjusted(1.,1.;eq=fill(NaN,7))
    @test_throws DimensionMismatch adjusted(1.,1.;eq=fill(-80.,6))
    @test_throws DimensionMismatch adjusted(1.,1.;p=old[1:7])
    names = last(SF.input_name_lists())
    @test SF.INDEX_TREND_COLUMNS()==SF.index_trend_columns(names)
    @test map(i->names[i],SF.INDEX_TREND_COLUMNS())==("equation_error_1","dst_change_3")
end

@testset "Index trend uses only observations allowed at issue" begin
    mktempdir() do dir
        t = 14405
        k = SF.known_at(t;index_delay=14405,dst_delay_hours=1)
        h = constant_history(;origin=DateTime(2014)-Day(10)) do a
            a.dst .= -78.
            a.dst[k.hour+1] = -89.
            a.bz .= 0.
        end
        update = small_model(dir)
        adjustments = (0.,0.,0.,3.,6.,-3.,0.,-20.)
        tree_file(joinpath(dir,"corrections.trees"),
                  (ensemble_bytes("correction_$j",0,adjustments[j]) for j in 1:8)...)
        update()
        model = SF.load_storm_model(dir)
        opt = (;known=k,index_gap=true)
        @test_throws ArgumentError SF.forecast(model,h,t-6;opt...,index_trend=true)
        @test_throws ArgumentError SF.forecast(model,h,t;known=k,index_trend=true)
        @test_throws ArgumentError SF.forecast(SF.equation_only_model(),h,t;opt...,index_trend=true)
        base = SF.forecast(model,h,t;opt...)
        @test base.ages==(5,5,7200,65) && base.level<=-50
        @test same(base,SF.forecast(model,h,t;opt...,index_trend=false))
        x = SF.Workspace()
        out = SF.forecast_if_current(model,h,t;opt...,index_trend=true,workspace=x)
        @test out!==nothing && out.identity==base.identity*"+index-trend"
        @test any(base.hourly[5:6].!=out.hourly[5:6])
        @test base.hourly[[1:4;7]]==out.hourly[[1:4;7]]
        @test out.lowest==min(base.lowest,minimum(out.hourly))
        @test content(out.distributions)==content(base.distributions)
        for field in (:driver,:level,:equation,:ages,:odds,:low,:median,:high)
            @test isequal(getproperty(base,field),getproperty(out,field))
        end
        # The three-hour input includes the carried level at the issue.
        err,change = map(i->x.inputs.values[i],SF.INDEX_TREND_COLUMNS())
        @test err<0
        @test change==Float32(out.level+78.)
        estimate = [base.hourly;base.lowest]
        @test SF.index_trend_point!(estimate,base.equation,base.level,base.ages,err,change)
        @test estimate==[out.hourly;out.lowest]
        @test same(out,SF.forecast(model,h,t;opt...,index_trend=true))
        for a in (h.bx,h.by,h.bz,h.b,h.v,h.n,h.t,h.p)
            a[k.field+1:end] .= NaN
        end
        h.index .= NaN
        h.dst[k.hour+2:end] .= 10.
        @test same(out,SF.forecast(model,h,t;opt...,index_trend=true))
    end
end
