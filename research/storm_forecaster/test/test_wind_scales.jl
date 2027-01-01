# Standalone, entirely synthetic. No existing archive or run is needed.
module WindScaleTests
using Dates, Test, Libdl, Mmap, SHA, Statistics
import JSON
digest(path) = bytes2hex(open(sha256,path))

const home = mktempdir()
const fixture = ("STORM_HOME"=>home,"STORM_ARCHIVE_STORE"=>joinpath(home,"archive"),
    "STORM_REALTIME_STORE"=>joinpath(home,"realtime"),"STORM_SHOWN_STORE"=>joinpath(home,"shown"),
    "STORM_TABLE"=>joinpath(home,"table"),"STORM_ARCHIVE_AXIS"=>"virtual_l1",
    "STORM_TREE_ENGINE"=>"julia","STORM_STATION_MODE"=>"dstnow")
withenv(fixture...) do
    for name in ("build_table","native/selection","native/trees","native/fitting","native/regression","native/chain","native/verification")
        include(joinpath(@__DIR__,"..","$name.jl"))
    end
end

function design()
    anchors = [1000+y*8766+t for y in 0:4 for t in 0:60]
    held = length(anchors)+1:length(anchors)+7
    append!(anchors,46000:46006)
    issue = (anchors .+ 1)*60
    n = length(anchors)
    p = 1. + Float64(eps(1f0))/2
    values = ones(2,n)
    values[1,held] .= (p,NaN,2.,3.,4.,2500.,.002)
    values[2,held] .= (p,p,0.,NaN,2.0^-150,5000.,1e-32)
    targets = fill(3.99931f0,7,n)
    wind = ("wind_bin.i64"=>issue .÷ 5 .- 1,"wind_names.txt"=>"vb_now\np_now",
            "wind_inputs.f32"=>Float32.(values),"wind_size.f32"=>Float32.(values[1,:]),
            "wind_targets.f32"=>targets,"pressure_targets.f32"=>targets,"wind_last_hour.txt"=>"219143")
    rows = ("issues.i64"=>issue,"arrived.i64"=>issue,"known_hours.i64"=>anchors,
            "views.i8"=>zeros(Int8,n),"kinds.i8"=>zeros(Int8,n))
    return (;wind,rows,values,held,n)
end

function fit(folder,rows,n)
    InputStore.publish(folder,rows...)
    return withenv("STORM_TABLE"=>folder) do
        dir = mktempdir(home)
        write(joinpath(dir,"split.json"),JSON.json(Dict("train"=>[832,40000],"test"=>[46000,46100])))
        record = chain_inputs(dir;hours=2)
        @test isnothing(verify_wind_record(record,folder,STORE))
        s = split_rows(dir)
        regress(dir,:wind)
        regress(dir,:pressure)
        driver = matrix(dir,"driver",7,n)
        pressure = matrix(dir,"pressure",7,n)
        return (;dir,s,driver,pressure,record,served=read(joinpath(dir,"served.u8")))
    end
end

withenv(fixture...) do
    (STORE,REALTIME_STORE,SHOWN_STORE,table(),root())==
        (joinpath(home,"archive"),joinpath(home,"realtime"),joinpath(home,"shown"),
         joinpath(home,"table"),home) || error("unexpected fixture location")
    foreach(mkpath,(STORE,REALTIME_STORE,SHOWN_STORE))
    hmini = StormHistory(DateTime(1995),(fill(1.,24) for _ in 1:9)...,0,[-3.,-4.])
    publish_archive(STORE,hmini)
    @testset "Exact scale receipts and archive provenance are checked together" begin
        (;wind,values) = design()
        f = joinpath(home,"measured")
        measured = joinpath(home,"timed")
        withenv("STORM_ARCHIVE_AXIS"=>"measured") do
            publish_archive(measured,hmini,zeros(Int32,9,24))
            id = wind_archive_id(measured)
            function fail_last(a,b)
                basename(b)==WIND_AXIS_MARKER && error("before archive marker")
                hardlink(a,b)
            end
            @test_throws "before archive marker" publish_wind_table(f,id,wind...;
                store=measured,scales=values,install=fail_last)
            @test isempty(readdir(f))
            publish_wind_table(f,id,wind...;store=measured,scales=values)
            hashes = Dict(p=>digest(p) for dir in (f,measured) for p in readdir(dir;join=true))
            policy = Dict("STORM_ARCHIVE_AXIS"=>"measured","wind_scales"=>"float64-v1")
            r = Dict("files"=>hashes,"policy"=>policy)
            @test isnothing(verify_wind_record(r,f,measured))
            for name in (WIND_AXIS_MARKER,first(WIND_SCALE_FILES),last(WIND_SCALE_FILES))
                file = joinpath(f,name)
                bytes = read(file)
                write(file,bytes[1:end-1])
                @test_throws ErrorException verify_wind_record(r,f,measured)
                write(file,bytes)
            end
            @test isnothing(verify_wind_record(r,f,measured))
            foreach(name -> rm(joinpath(f,name)),WIND_SCALE_FILES)
            @test_throws "changed wind table" verify_wind_axis(f,measured)
        end
    end
    @testset "One atomic, versioned group per wind table" begin
        (;wind,values) = design()
        exact = joinpath(home,"new")
        function broken(a,b)
            @test_throws "busy" verify_wind_axis(exact)
            basename(b)==first(WIND_SCALE_FILES) && error("interrupted")
            hardlink(a,b)
        end
        @test_throws "interrupted" publish_wind_table(exact,nothing,wind...;scales=values,install=broken)
        @test isempty(readdir(exact))
        bad = copy(values)
        bad[1,10] = 2.
        @test_throws "disagree" publish_wind_table(exact,nothing,wind...;scales=bad)
        bad[2,10] = 5001.
        @test_throws "unsupported" publish_wind_table(exact,nothing,wind...;scales=bad)
        @test_throws "misaligned" publish_wind_table(exact,nothing,wind...;scales=values[:,2:end])
        @test isnothing(publish_wind_table(exact,nothing,wind...;scales=values))
        @test isnothing(publish_wind_table(exact,nothing,wind...;scales=values))
        @test_throws "legacy" publish_wind_table(exact,nothing,wind...)
        hashes = Dict(p=>digest(p) for p in readdir(exact;join=true))
        record = Dict("files"=>hashes,"policy"=>Dict("wind_scales"=>"float64-v1"))
        @test verify_wind_axis(exact,STORE;hashes,details=true).exact
        @test isnothing(verify_wind_record(record,exact,STORE))
        @test_throws "mode" verify_wind_record(Dict("files"=>hashes),exact,STORE)
        for name in (WIND_SCALE_FILES...,WIND_AXIS_FILES...)
            file = joinpath(exact,name)
            bytes = read(file)
            rm(file)
            @test_throws ErrorException verify_target_destination(exact)
            write(file,bytes .⊻ 0x01)
            @test_throws ErrorException verify_wind_record(record,exact,STORE)
            write(file,bytes)
            if name in WIND_SCALE_FILES
                changed = deepcopy(record)
                delete!(changed["files"],file)
                @test_throws "missing or ambiguous wind scale input $name" verify_wind_record(changed,exact,STORE)
                changed["files"][file] = "damaged"
                @test_throws "wind scales" verify_wind_record(changed,exact,STORE)
            end
        end
        # Even a second valid file with the same rounded inputs belongs
        # to a different table. Its receipt cannot replace the first.
        alternative = joinpath(home,"altered")
        changed = copy(values)
        changed[1,1] = nextfloat(1.)
        publish_wind_table(alternative,nothing,wind...;scales=changed)
        @test isnothing(verify_wind_axis(alternative))
        @test_throws "wind scales" verify_wind_record(record,alternative,STORE)
        foreach(f -> rm(joinpath(exact,f)),WIND_SCALE_FILES)
        @test_throws "mode" verify_wind_record(record,exact,STORE)
    end
    @testset "The held ensemble uses measured multipliers without changing any fit" begin
        (;wind,rows,values,held,n) = design()
        a,b = joinpath(home,"coarse"),joinpath(home,"precise")
        publish_wind_table(a,nothing,wind...)
        publish_wind_table(b,nothing,wind...;scales=values)
        @test !verify_wind_axis(a;details=true).exact
        @test verify_wind_axis(b;details=true).exact
        old = fit(a,rows,n)
        new = fit(b,rows,n)
        @test !haskey(old.record["policy"],"wind_scales")
        @test new.record["policy"]["wind_scales"]=="float64-v1"
        @test_throws "mode" verify_wind_record(old.record,b,STORE)
        @test_throws "mode" verify_wind_record(new.record,a,STORE)
        @test old.s.train==new.s.train && findall(new.s.test)==held
        @test old.served[held[2]]==0 && all(isone,new.served[held])
        @test all(iszero,new.served[old.s.train])
        for (j,name) in enumerate(("wind","pressure"))
            file = "$name.trees"
            @test read(joinpath(old.dir,file))==read(joinpath(new.dir,file))
            models = SF.read_ensembles(joinpath(new.dir,file),name,7)
            x,y = j==1 ? (old.driver,new.driver) : (old.pressure,new.pressure)
            @test isequal(x[:,old.s.train],y[:,old.s.train])
            @test x[1,first(held)] != y[1,first(held)]
            for i in held
                features = Float32.(values[:,i])
                direct = Float32[values[j,i]*max(0.,model(features))^j for model in models]
                @test isequal(direct,y[:,i])
            end
        end
        # The fitted trees here are constant. Supply a full synthetic
        # history to the serving path and compare the same ratios with
        # the normal package-check tolerance, including missing inputs.
        model = SF.equation_only_model()
        append!(model.wind,SF.read_ensembles(joinpath(new.dir,"wind.trees"),"wind",7))
        append!(model.pressure,SF.read_ensembles(joinpath(new.dir,"pressure.trees"),"pressure",7))
        ws = SF.Workspace()
        for i in held[1:5]
            v,p = values[:,i]
            h = StormHistory(DateTime(1995),
                (fill(x,12*1020) for x in (1.,0.,-1.,v,1000.,5.,1e5,p,-10.))...,0,fill(-10.,1020))
            run = SF.WindRun(model.equation,h)
            state = SF.prepare!(ws,h,model.equation,run,60000,SF.known_at(60000))
            @test isequal(state.size,v) && isequal(SF.measured_pressure(ws.window),p)
            SF.predict_wind!(ws,model,state)
            @test wind_difference(ws.hours,new.driver[:,i],v) <= 1e-6
            @test wind_difference(ws.pressures,new.pressure[:,i],p) <= 1e-6
        end
        @test all(iszero,new.pressure[:,held[3]])
        @test all(isnan,new.pressure[:,held[4]])
        @test all(iszero,old.pressure[:,held[5]]) && all(>(0),new.pressure[:,held[5]])
    end
    @testset "Wind and seven-hour labels on actual issue and field clocks" begin
        q = SF.DEFAULT_EQUATION
        n = 1020
        v,b,p = 401.,5.125,1. + Float64(eps(1f0))/2
        dst = [-30. + mod(i,10) for i in 1:n]
        h = StormHistory(DateTime(1995),(fill(x,12n) for x in (1.,0.,1.,b,v,5.,1e5,p,-20.))...,0,dst)
        run = SF.WindRun(q,h)
        names = first(SF.input_name_lists())
        X = fill(NaN32,length(names),1)
        vb = zeros(Float32,1)
        scales = zeros(2,1)
        W = zeros(Float32,7,1)
        P = similar(W)
        Y = similar(W)
        issue = 60*1000
        known = SF.known_at(issue;wind_delay=30)
        driver = later_driver(h,h)
        root_p = later_root_pressure(h,h)
        ws = SF.Workspace()
        function emit()
            wind_row!(X,vb,W,P,1,ws,h,q,run,issue,known,driver,root_p,scales)
        end
        j = emit()
        @test j==fld(issue-30,5)
        @test scales[:,1]==[v*b*1e-3,p]
        @test check_wind_scales(scales,names,X,vb)===nothing
        @test all(iszero,W) && all(==(Float32(sqrt(p))),P)
        for k in 1:7
            bins = j .+ (12(k-1)+1:12k)
            driver[bins] .= k
            root_p[bins] .= 2k
        end
        driver[j] = driver[j+85] = 77.
        root_p[j] = root_p[j+85] = 77.
        @test emit()==j
        @test vec(W)==1:7 && vec(P)==2:2:14
        for offset in 0:5:55
            t = issue+offset
            target_row!(Y,1,h,t)
            for k in 1:7
                expected = ((60-offset)*dst[1000+k]+offset*dst[1001+k])/60
                @test Y[k,1]==Float32(expected)
            end
            @test last_target_hour(t)==1006+!iszero(offset)
            # Neither the following clock hour nor its index can enter
            # the label even when the seventh rolling hour is partial.
            first_unused = last_target_hour(t)+1
            saved = copy(h.dst)
            saved_index = copy(h.index)
            h.dst[first_unused+1:end] .= -1000
            h.index[12first_unused+1:end] .= -1000
            before = copy(Y)
            target_row!(Y,1,h,t)
            @test before==Y
            h.dst .= saved
            h.index .= saved_index
        end
    end
end
end
