# Offline synthetic checks. No model file, live data or later outcomes.
module StationHarmonicTests
using Test, Dates, Statistics, LinearAlgebra, SHA, TOML
include(joinpath(@__DIR__,"..","station_only.jl"))
const R = StationOnly
const S = R.StationSeries
const C = R.StationReceipt

function synthetic(raw)
    n = size(raw,1)÷5
    full,part = zeros(Float32,7,n),zeros(Float32,7,n)
    for k in 1:7
        S.station_bins!(@view(full[k,:]),@view(part[k,:]),@view(raw[:,k]))
    end
    return S.Bins(full,part,S.quiet_curve(full))
end

# Slow oracle using only unaggregated minutes available at issue.
function direct(raw,bin,issue)
    z = fill(NaN,7)
    for s in 1:7
        through = issue-(s<=4 ? 2 : 12)
        function reading(i)
            q = [Float64(raw[j,s]) for j in 5i-4:min(5i,through) if 0<raw[j,s]<100000]
            return length(q)>=3 ? median(q) : NaN
        end
        past = Float64[]
        for day in 1:25
            start = (bin-1)÷12 - 24day
            start>=0 || continue
            values = filter(isfinite,reading.(12start+1:12start+12))
            length(values)>=9 && push!(past,mean(values))
        end
        length(past)>=12 || continue
        quiet = Float32(sort!(past)[ceil(Int,.75length(past))])
        latitude = (21.6,27.9,5.6,39.7,27.4,33.6,8.1)[s]
        x = (reading(bin)-quiet)/cospi(latitude/180)
        abs(x)<=2000 && (z[s]=x)
    end
    obs = filter(isfinite,z)
    length(obs)>=3 || return nothing
    m = median(obs)
    bound = 4median(abs.(obs.-m))
    offsets = [1.; [isfinite(x) ? max(-bound,min(x-m,bound)) : 0. for x in z]]
    t = (mod(bin-1,288)+.5)/12
    basis = [1.,cospi(t/12),sinpi(t/12),cospi(t/6),sinpi(t/6)]
    return m,kron(offsets,basis)
end

@testset "Physical station cutoffs and causal quiet level" begin
    @test S.STATIONS==C.STATIONS && S.LAGS==(2,2,2,2,12,12,12)
    raw = Float32[30_000+100s+mod(19i+7s,113)+fld(i-1,1440) for i in 1:27*1440,s in 1:7]
    raw[1:10,1] .= (NaN,0.,1.,2.,Inf,11.,12.,13.,0.,10.)
    data = synthetic(raw)
    @test isnan(data.full[1,1]) && isnan(data.part[1,1])
    @test data.full[1,2]==11.5 && data.part[1,2]==12.
    @test all(isnan,@view data.quiet[:,1:12*24])
    @test all(isfinite,@view data.quiet[:,12*24+1])
    issue = 26*1440+125
    changed = copy(raw)
    for s in 1:7
        changed[issue-(s<=4 ? 2 : 12)+1:end,s] .+= 250
    end
    other = synthetic(changed)
    a,b = S.Scratch(),S.Scratch()
    for age in (0,5,10,15,30,65,100)
        bin = (issue-age)÷5
        center = S.features!(a,data,bin,age)
        direct_center,x = direct(raw,bin,issue)
        @test center≈direct_center atol=.005
        @test maximum(abs,x-a.features)<.015
        @test center==S.features!(b,other,bin,age)
        @test a.features==b.features
    end
    bin = issue÷5
    @test S.features!(a,data,bin,5)!=S.features!(b,other,bin,5)
    data.part[1:2,bin] .= NaN
    @test isnan(S.features!(a,data,bin,0))
    @test isfinite(S.features!(a,data,bin,5))
    value = S.features!(a,data,bin,15)
    data.full[:,bin] .-= 50 .* S.SCALE
    @test S.features!(b,data,bin,15)≈value-50 atol=.005
    @test maximum(abs,b.features-a.features)<.015
end

@testset "Embargo and frozen station fit against independent QR" begin
    @test S.LABELS==17376 && S.FIRST+S.LABELS==C.STOP
    n = S.LABELS
    x = [c==1 ? 1. : sin(.18i*c) for c in 1:S.DIM,i in 1:n]
    x[7,:] .= 0
    center = [10sin(.2i) for i in 1:n]
    labels = center .+ 2 .- x[3,:] .+ [sin(.7i) for i in 1:n]
    design = (;x,center)
    fits = S.plans(design,labels,734)
    day = 37
    stop = 24day-168
    @test isnothing(fits[day]) && fits[day+1].n==720
    @test fits[732]===fits[733]===fits[734]
    @test last(fits).n==n
    X,y = permutedims(x[:,1:stop]),labels[1:stop]-center[1:stop]
    penalty = Diagonal([.1max(norm(c),1.) for c in eachcol(X)])
    expected = [X; Matrix(penalty)] \ [y;zeros(40)]
    @test fits[day+1].coef≈expected atol=1e-10
    @test fits[day+1].sd≈norm(y-X*expected)/sqrt(720-40) atol=1e-10
    changed = copy(labels)
    changed[stop+1:end] .+= 10
    next = S.plans(design,changed,day+2)
    @test next[day+1].coef==fits[day+1].coef && next[day+1].sd==fits[day+1].sd
    @test next[day+2].coef!=fits[day+2].coef
    labels[1] = NaN
    @test isnothing(last(S.plans(design,labels,day+1)))
    @test_throws ErrorException S.plans(design,labels[1:end-1],day)
end

@testset "Full hour, cutoff, and missing data" begin
    grid = Float32[100age+b for age in 1:4,b in 1:36]
    fit = S.Fit(zeros(40),3.,1000)
    result = fill(NaN32,26)
    S.estimate!(result,grid,[fit],60S.FIRST+65)
    @test result[1:12]==[grid[min(14-i,4),i] for i in 1:12]
    @test result[13]==grid[1,13] && all(isnan,result[14:24])
    @test result[25]≈mean(result[1:12]) && result[26]==3.
    grid[:,1:3] .= NaN
    S.estimate!(result,grid,[fit],60S.FIRST+60)
    @test result[25]≈mean(result[4:12])
    grid[:,4] .= NaN
    S.estimate!(result,grid,[fit],60S.FIRST+60)
    @test all(isnan,result)
    @test_throws ErrorException S.estimate!(result,grid,[fit],60S.FIRST+62)
    hourly = fill(NaN32,14,8)
    hourly[13,[4,6,7,8]] .= [-5.,-9.,-7.,-6.]
    e = R.Estimates(hourly,zeros(Float32,26,0),3,zeros(Int64,2,0),zeros(Float32,14,0),[0])
    s = R.ShownDst(collect(1.:10.),collect(11.:20.))
    orig = deepcopy(s)
    history = R.station_history((;first_hour=-2),e,s)
    @test history.early[1:5]==s.early[1:5] && history.late[1:5]==s.late[1:5]
    @test isequal(history.early[6:end],history.late[6:end])
    @test isequal(history.early[6:end],[-5.,NaN,-9.,-7.,-6.])
    @test s.early==orig.early && s.late==orig.late
end

@testset "Read the calibration prefix only" begin
    mktempdir() do dir
        write(joinpath(dir,"history.bin"),string(S.FIRST-2))
        path = joinpath(dir,"10.f64")
        y = fill(-20.,S.LABELS)
        write(path,[-10.;-11.;y;42.])
        @test S.training_labels(dir)==y
        write(path,[-10.;-11.;y;-95.])
        @test S.training_labels(dir)==y
        write(path,y)
        @test_throws ErrorException S.training_labels(dir)
        write(joinpath(dir,"minutes.txt"),join(reverse(S.STATIONS)," "))
        @test_throws ErrorException S.read_bins(dir)
        write(joinpath(dir,"minutes.txt"),join(S.STATIONS," "))
        write(joinpath(dir,"minutes.f32"),Float32[1])
        @test_throws ErrorException S.read_bins(dir)
        for name in C.SHOWN
            write(joinpath(dir,name),[-3.,-4.,-10.])
            x = R.prior_display(dir,name,2)
            @test x[1:2]==[-3.,-4.] && all(isnan,@view x[3:end])
        end
        @test_throws ErrorException R.build(dir,dir,dir,dir)
    end
end

@testset "A station receipt binds both stores, target and run" begin
    mktempdir() do tmp
        real,display,table = (mkdir(joinpath(tmp,k)) for k in ("realtime","shown","table"))
        archive = mkdir(joinpath(tmp,"archive"))
write(joinpath(archive,"history.bin"),"-1")
dst = zeros(C.HOURS+1)
save_dst() = write(joinpath(archive,"10.f64"),dst)
save_dst()
open(io -> truncate(io,8*12C.HOURS),joinpath(archive,"9.f64"),"w")
path = joinpath(real,C.RECORD)
        files = Dict{String,String}()
        output = Dict{String,String}()
        for (dir,names) in ((real,C.starts(true)),(display,C.shown(true))), name in names
            f = joinpath(dir,name)
            write(f,"synthetic "*name)
            files[f] = output[name] = C.digest(f)
        end
        receipt = Dict("version"=>1,"mode"=>"station_harmonic",
                       "training_stop_exclusive"=>C.STOP,"embargo_hours"=>168,
                       "target"=>"archive_from_first_station_hour",
                       "first_hour"=>S.FIRST+1176,"training_hours"=>16_000,
                       "delays_minutes"=>collect(S.LAGS),"coefficients"=>zeros(40),
                       "training_sd_nt"=>5.,"output_sha256"=>output,
                       "training_dst_sha256"=>R.digest_array(zeros(S.LABELS)),
                       "station_sha256"=>Dict(k=>repeat("b",64) for k in S.STATIONS))
        save(meta) = open(io->TOML.print(io,meta;sorted=true),path,"w")
        withenv("STORM_STATION_MODE"=>"harmonic") do
            @test_throws ErrorException C.check(real,display)
            save(merge(receipt,Dict("embargo_hours"=>0)))
            @test_throws ErrorException C.check(real,display)
            for (key,bad) in (("version",true),("version",1.0),("first_hour",S.FIRST+1176.5),
                              ("training_hours",1024.5),("training_sd_nt",false),
                              ("coefficients",fill(true,40)),
                              ("delays_minutes",collect(Float64,S.LAGS)))
                save(merge(receipt,Dict(key=>bad)))
                @test_throws ErrorException C.check(real,display)
            end
            secular = merge(receipt,Dict("version"=>2,"mode"=>"station_secular"))
            save(receipt)
            withenv("STORM_STATION_MODE"=>"secular") do
                @test_throws ErrorException C.check(real,display)
                save(secular)
                @test C.check(real,display).hash==C.digest(path)
                save(merge(secular,Dict("version"=>1)))
                @test_throws ErrorException C.check(real,display)
            end
            save(secular)
            @test_throws ErrorException C.check(real,display)
            save(receipt)
            files[path]=C.digest(path)
            record = C.check(real,display)
            @test record.hash==files[path]
            @test_throws ErrorException C.check(real,real)
            for name in (C.starts()...,C.shown()...)
                f = joinpath(name in C.starts() ? real : display,name)
                old = read(f)
                write(f,"changed")
                @test_throws ErrorException C.check(real,display)
                write(f,old)
            end
            for folder in (real,display)
                key = mkdir(joinpath(folder,R.InputStore.MARKER))
                @test_throws ErrorException C.check(real,display)
                rm(key)
            end
            mixed = joinpath(display,first(C.SHOWN))
            write(mixed,"wrong mode")
            @test_throws ErrorException C.check(real,display)
            rm(mixed)
            y = zeros(Float32,7,4)
            marker = C.target_marker(real,display,table,y,archive)
            @test_throws ErrorException C.check_table(record,table,archive)
            R.InputStore.publish(table,"targets.f32"=>y,marker...)
            @test isnothing(C.check_table(record,table,archive))
            for p in readdir(table;join=true)
                files[p]=C.digest(p)
            end
            policy = Dict("STORM_STATION_MODE"=>"harmonic")
            verify(p,f) = C.verify(Dict("files"=>f,"policy"=>p),real,display,table,archive)
            @test isnothing(verify(policy,files))
            withenv("STORM_STATION_MODE"=>"secular") do
                save(secular)
                second = copy(files)
                second[path] = C.digest(path)
                new_policy = Dict("STORM_STATION_MODE"=>"secular")
                @test_throws "wrong station mode" verify(policy,second)
                @test_throws "rebuild the targets" verify(new_policy,second)
                updated = C.target_marker(real,display,table,y,archive)
                target_record = joinpath(table,C.TARGET)
                prior = read(target_record)
                write(target_record,last(only(updated)))
                second[target_record]=C.digest(target_record)
                @test isnothing(verify(new_policy,second))
                @test_throws ErrorException verify(new_policy,files)
                write(target_record,prior)
                save(receipt)
            end
            @test isnothing(verify(policy,files))
            @test_throws ErrorException verify(Dict(),files)
            @test_throws ErrorException verify(policy,merge(files,Dict("other/"*C.RECORD=>files[path])))
            for source in keys(files)
                bad = copy(files)
                bad[source] = "wrong hash"
                @test_throws ErrorException verify(policy,bad)
            end
            target = joinpath(table,"targets.f32")
            write(target,ones(Float32,7,4))
            @test_throws ErrorException verify(policy,files)
            write(target,y)
            dst[2+C.FIRST] = 1
save_dst()
@test_throws "calibration" verify(policy,files)
dst[2+C.FIRST] = 0
dst[end] = 1
save_dst()
@test_throws "rebuild the targets" verify(policy,files)
withenv("STORM_STATION_MODE"=>"dstnow") do
                @test_throws ErrorException verify(policy,files)
                @test_throws ErrorException verify(Dict(),files)
                @test_throws ErrorException C.check(real,display)
                rm(path)
                @test_throws ErrorException C.check(real,display)
                @test_throws ErrorException C.check_table(nothing,table,archive)
            end
        end
        withenv("STORM_STATION_MODE"=>"typo") do
            @test_throws ErrorException C.harmonic()
        end
        withenv("STORM_STATION_MODE"=>nothing) do
            @test !C.harmonic() && C.starts()==C.STARTS && C.shown()==C.SHOWN
            @test isnothing(C.check(tmp,tmp))
@test_throws ErrorException C.verify(Dict("files"=>files),tmp,tmp,tmp,tmp)
@test isnothing(C.verify(Dict("files"=>Dict()),tmp,tmp,tmp,tmp))
        end
    end
end

# On a ramp all days tie in activity. The earliest seven dates in each
# rotation have median equal to their mean. Their fitted trend is exact.
function linear_sites(slope,days=86)
    full = Float32[30000+100s+slope*cld(b,288) for s in 1:7, b in 1:288days]
    return S.Bins(full,copy(full),S.quiet_curve(full))
end

@testset "Causal quiet-day trend and application at UTC midnight" begin
    for slope in (.125,-.125)
        data = linear_sites(slope)
        daily = S.station_days(data.full)
        # This ramp steps at midnight. Only within-day hour pairs count.
        @test all(iszero,daily.activity)
        changing = Float32[30000+100s+slope*cld(b,12) for s in 1:7, b in 1:576]
        measured = S.station_days(changing)
        @test all(x->isapprox(x,abs(slope)*median(1 ./ collect(S.SCALE))),measured.activity)
        @test measured.level[1,1]==30100+12.5slope
        # A single local jump cannot determine the network activity.
        # The outlier is on the same side of the original median as
        # this station's projected slope, so the middle rank is unchanged.
        changing[1,1:12] .+= 100sign(slope)
        @test S.station_days(changing).activity[1]≈measured.activity[1]
        # Nine good bins suffice. Eight must exclude this site's day.
        changing[1,1:3] .= NaN32
        @test isfinite(S.station_days(changing).level[1,1])
        changing[1,4] = NaN32
        @test isnan(S.station_days(changing).level[1,1])
        @test isnan(S.quiet_trend(daily,1,82))
        @test S.quiet_trend(daily,1,83)==30100+83slope
        shifts = S.secular_offsets(data)
        @test length(shifts)==86 && all(iszero,shifts[1:82])
        # Yesterday's upper quartile is the 19th smallest of 25 days,
        # so comes from day d-8 on a rise and d-20 on a decline.
        want = -.5slope*(slope>0 ? 8 : 20)*median(1 ./ collect(S.SCALE))
        @test all(x->isapprox(x,want),shifts[83:end])
        d = S.design(data,83*24;offsets=shifts)
        prior = S.design(data,83*24)
        @test d.x==prior.x
        @test isequal(d.center[1:82*24],prior.center[1:82*24])
        @test d.center[end-23:end]≈prior.center[end-23:end].+want
        fits = fill(S.Fit(zeros(S.DIM),1.,1000),86)
        grid = S.index_grid(data,fits;offsets=shifts)
        old = S.index_grid(data,fits)
        @test isequal(grid[:,1:82*288],old[:,1:82*288])
        first = 82*288+1
        @test grid[:,first:first+3]≈old[:,first:first+3].+want atol=1e-5
        @test_throws ArgumentError S.index_grid(data,fits;offsets=shifts[1:end-1])
        @test_throws ArgumentError S.design(data,72;offsets=[0.,NaN,0.])
        @test_throws ArgumentError S.design(data,72;offsets=[0.,6.1,0.])

        # A forecast at the opening of day 83 cannot use even one bin
        # from day 82. Poison yesterday and every subsequent observation.
        poisoned = copy(data.full)
        poisoned[:,81*288+1:end] .= NaN32
        changed = S.Bins(poisoned,poisoned,S.quiet_curve(poisoned))
        @test S.secular_offsets(changed)[1:83]==shifts[1:83]
    end

    data = linear_sites(.125)
    observed = copy(data.full)
    observed[5:end,:] .= NaN32
    few = S.Bins(observed,observed,S.quiet_curve(observed))
    @test !iszero(S.secular_offsets(few)[83])
    observed[4,:] .= NaN32
    sparse = S.Bins(observed,observed,S.quiet_curve(observed))
    @test all(iszero,S.secular_offsets(sparse))
    @test_throws DimensionMismatch S.station_days(observed[:,1:end-1])
    # Clip a supported shift and ignore implausible station jumps.
    for (step,expect) in ((20.,6.),(-20.,-6.),(70.,0.))
        curve = data.quiet.+Float32(step)
        @test S.secular_offsets(S.Bins(data.full,data.part,curve))[83]==expect
    end
    @test_throws ErrorException R.main(["--secular","s","a","d"])
    @test_throws ErrorException R.main(["--invalid","s","a","d","o"])
end

# A legacy writer must never use the harmonic target files as if they
# were historical displayed levels. No parameter or data files needed.
module LegacyStationWriter
const ARGS = ["hours",normpath(joinpath(@__DIR__,"..","..","..","src","dst_now"))]
include(joinpath(@__DIR__,"..","start_values.jl"))
end

@testset "Reject cross-mode DstNow writes before reading inputs" begin
    mktempdir() do dir
        out = mkdir(joinpath(dir,"output"))
        withenv("STORM_STATION_MODE"=>"harmonic") do
            for stage in ("hours","rows")
                @test_throws "station_only.jl" LegacyStationWriter.main(stage,dir,dir,out)
            end
            @test isempty(readdir(out))
        end
        withenv("STORM_STATION_MODE"=>"dstnow") do
            write(joinpath(out,"start_values_harmonic.f32"),"fixture")
            @test_throws "wrong station start files" LegacyStationWriter.main("hours",dir,dir,out)
            @test readdir(out)==["start_values_harmonic.f32"]
        end
    end
end

end
