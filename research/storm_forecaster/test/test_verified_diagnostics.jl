# Run as a standalone test under the native project. The nested module
# isolates its short synthetic row schedule from other package checks.
module VerifiedDiagnosticTests
using Test, Dates
const home = mktempdir()
const settings = ("STORM_HOME"=>home, "STORM_TABLE"=>joinpath(home,"table"),
    "STORM_ARCHIVE_STORE"=>joinpath(home,"archive"), "STORM_REALTIME_STORE"=>joinpath(home,"realtime"),
    "STORM_SHOWN_STORE"=>joinpath(home,"shown"), "STORM_ARCHIVE_AXIS"=>"virtual_l1")
withenv(settings...) do
    all(p -> ENV[p.first]==p.second,settings) || error("fixture environment")
    include(joinpath(@__DIR__,"..","storm.jl"))
    include(joinpath(@__DIR__,"..","wrong_level.jl"))
    include(joinpath(@__DIR__,"..","stored_storm.jl"))
end
const R = StormResearch
const SF = R.SF

# One training row, 4,000 distinct held rows and a two-row storm.
# The remaining archive issues precede the 90-day warm-up.
@eval StormResearch.TableRows function rows()
    issue = [60*721+5;60*1201 .+ 5 .* (0:3996);60*2301;60*2302;60*2343]
    kind = fill(none,length(issue))
    kind[end-1] = plasma_lost
    view = zeros(Int8,length(issue))
    view[1] = view[end] = 1
    return issue,kind,view
end

function example(dir,folder)
    tab = R.table()
    (R.root(),R.STORE,R.REALTIME_STORE,R.SHOWN_STORE,tab)==
        (home,joinpath(home,"archive"),joinpath(home,"realtime"),joinpath(home,"shown"),joinpath(home,"table")) ||
        error("unexpected fixture root")
    foreach(mkpath,(dir,tab,R.STORE,R.REALTIME_STORE,R.SHOWN_STORE))
    write(joinpath(dir,"split.json"),"""{"train":[720,721],"test":[1200,2350]}""")
    hours = 2400
    dst = fill(-60.,hours)
    dst[2304] = -100.
    write(joinpath(R.STORE,"10.f64"),dst)
    write(joinpath(R.STORE,"9.f64"),repeat(dst;inner=12))
    write(joinpath(R.STORE,"history.bin"),"0")
    for path in (R.STORE,R.REALTIME_STORE), (i,x) in pairs((1.,0.,-4.,5.,400.,5.,100000.,2.))
        write(joinpath(path,"$i.f64"),fill(x,12hours))
    end
    for name in ("shown_early.f64","shown_late.f64")
        write(joinpath(R.SHOWN_STORE,name),dst)
    end
    rows = R.table_rows()
    n = length(rows)
    hourly = fill(NaN32,14,R.TableRows.LAST_HOUR+1)
    hourly[13:14,hours+2] .= (-15,1)
    write(joinpath(R.REALTIME_STORE,"start_values.f32"),hourly)
    write(joinpath(R.REALTIME_STORE,"start_rows.i64"),R.row_moments(rows))
    write(joinpath(R.REALTIME_STORE,"start_rows.f32"),fill(NaN32,26))
    write(joinpath(R.REALTIME_STORE,"start_late.f32"),Float32[])
    for (name,values) in (("issues.i64",[r.issue for r in rows]),("kinds.i8",Int8[Int(r.kind) for r in rows]),
                         ("views.i8",[r.view for r in rows]),("arrived.i64",[r.moment for r in rows]),
                         ("known_hours.i64",[r.known.hour for r in rows]),("targets.f32",fill(-60f0,7,n)))
        write(joinpath(tab,name),values)
    end
    s = R.split_rows(dir)
    wind,names = SF.input_name_lists()
    write(joinpath(tab,"wind_names.txt"),join(wind,'\n'))
    write(joinpath(dir,"names.txt"),join(names,'\n'))
    write(joinpath(dir,"equation"),join((getfield(SF.DEFAULT_EQUATION,i) for i in 1:11),','))
    write(joinpath(dir,"second_opinion.txt"),"0,-40,0.8,-2000")
    write(joinpath(dir,"level.f32"),fill(-60f0,n))
    write(joinpath(dir,"final.f32"),fill(-56f0,8,n))
    subset = findall(s.test)
    full = filter(i -> s.kind[i]==0 && s.issue[i]%60==0,subset)
    q = [Float32(k-60) for i in subset,h in 1:8,k in 1:7]
    z = Dict{String,Any}("rows"=>subset.-1,"probabilities"=>R.PROBS,"q"=>q,"tail"=>.2,
        "widening"=>ones(7),"replay_rows"=>full.-1,"nominal_nt"=>Float64.(q[full.-1,1:7,:]),
        "gap_nt"=>ones(length(full),7))
    R.NPZ.npzwrite(joinpath(dir,"range.npz"),z)
    # Constant one-leaf trees suffice to test package provenance.
    for (file,prefix,targets,levels) in (("wind","wind",7,1),("pressure","pressure",7,1),
                                       ("corrections","correction",8,1),("range","range",8,7))
        open(joinpath(dir,"$file.trees"),"w") do io
            write(io,"STORMTR1")
            for k in 1:levels,i in 1:targets
                name = levels==1 ? "$(prefix)_$i" : "$(prefix)_$(i)_$k"
                value = levels==1 ? .5 : k-4
                leaf = R.JuliaBoost.Tree(R.JuliaBoost.Node[],Float32[value])
                R.JuliaBoost.write_ensemble(io,name,[R.JuliaBoost.Model(1,[leaf])])
            end
        end
    end
    open(joinpath(dir,"wind_spread.txt"),"w") do io
        println(io,"levels=0.1,0.5,0.9\nedges=0,0.5")
        for h in 1:7
            println(io,"centres_$h=0.1,0.2,0.8")
            for (c,x) in pairs((.1,.2,.8))
                println(io,"quantiles_$(h)_$c=0,$x,$(2x)")
            end
            println(io,"places_$h=",join(fill(.5,64),','))
        end
        for b in 1:2
            println(io,"bursts_$b=",join(ones(12),','))
        end
    end
    paths = [joinpath(dir,"split.json")]
    foreach(d->append!(paths,readdir(d;join=true)),(R.STORE,R.REALTIME_STORE,R.SHOWN_STORE,tab))
    inputs = Dict(p=>R.digest(p) for p in paths)
    steps = map(R.STAGES) do (name,files)
        for file in split(files)
            path = joinpath(dir,file)
            isfile(path) || write(path,"unused")
        end
        Dict("stage"=>name,"outputs"=>R.stage_files(dir,files))
    end
    record = Dict("inputs"=>Dict("files"=>inputs),"steps"=>steps)
    write(joinpath(dir,".julia-completed.json"),R.JSON.json(record))
    R.package_model(dir,folder,"synthetic")
    return rows
end

withenv(settings...) do
    dir = joinpath(home,"runs","trial")
    model = joinpath(home,"model")
    out = joinpath(home,"output")
    rows = example(dir,model)
    @testset "Repackaging preserves the existing model and its verification pair" begin
        next = joinpath(home,"another_model")
        export_again() = R.package_model(dir,next,"synthetic")
        digests(folder) = [R.digest(joinpath(folder,file)) for file in (R.MODEL_FILES...,"SHA256SUMS")]
        original_model = digests(model)
        points = joinpath(dir,"final.f32")
        baseline = R.digest(points)
        pair = joinpath.(dir,("check_rows.i64","check_values.f32"))
        original = read.(pair)
        for (i,file) in pairs(pair)
            rm(file)
            @test_throws "incomplete inputs" export_again()
            @test !ispath(file) && !ispath(next) && read(pair[3-i])==original[3-i]
            # A normal hard link passes a symlink check. Opening the path
            # for writing would truncate the model or its point forecasts.
            source = i==1 ? joinpath(model,"corrections.trees") : points
            hardlink(source,file)
            @test_throws "different or linked inputs" export_again()
            @test samefile(source,file) && !ispath(next) && read(pair[3-i])==original[3-i]
            @test digests(model)==original_model && R.digest(points)==baseline
            rm(file)
            write(file,original[i])
        end
        @test isnothing(export_again())
        @test digests(next)==original_model==digests(model)
        @test_throws "fresh model folder" export_again()
        @test digests(next)==original_model==digests(model)
        @test read.(pair)==original && R.digest(points)==baseline
    end
    @testset "Reconstructed clocks and run identities" begin
        @test R.diagnostic_run(dir)==R.diagnostic_run("trial")==dir
        @test_throws ErrorException R.diagnostic_run("absent")
        cd(home) do
            alt = mkdir("trial")
            write(joinpath(alt,"split.json"),"{}")
            @test_throws "ambiguous" R.diagnostic_run("trial")
            @test R.diagnostic_run("./trial")==abspath(alt)
        end
        @test isnothing(R.verify_issue_rows(rows))
        for (name,T) in (("issues.i64",Int64),("views.i8",Int8),("kinds.i8",Int8),
                        ("arrived.i64",Int64),("known_hours.i64",Int64))
            file = joinpath(R.table(),name)
            old = read(file)
            changed = copy(reinterpret(T,old))
            changed[2]+=1
            write(file,changed)
            @test_throws "reconstructed issue" R.verify_issue_rows(rows)
            write(file,old)
        end
    end
    @testset "A different valid model and altered check data are refused before output" begin
        offsets(path) = WrongLevel.main("trial",path,"1995","1995","0")
        extract(path) = StoredStorm.main(dir,path,out)
        other = joinpath(home,"other")
        cp(model,other)
        file = joinpath(other,"model.txt")
        write(file,replace(read(file,String),"tail=0.2"=>"tail=0.4"))
        write(joinpath(other,"SHA256SUMS"),join((R.digest(joinpath(other,k))*"  "*k for k in R.MODEL_FILES),'\n'))
        @test SF.load_storm_model(other).tail==.4
        @test_throws "packaged tail" offsets(other)
        @test_throws "packaged tail" extract(other)
        @test !ispath(out)
        check = joinpath(dir,"check_values.f32")
        old = read(check)
        write(check,old .⊻ 0x01)
        @test_throws "verification data" offsets(model)
        @test_throws "verification data" extract(model)
        @test !ispath(out)
        write(check,old)
        target = joinpath(R.table(),"targets.f32")
        old = read(target)
        write(target,old .⊻ 0x01)
        @test_throws "training input targets.f32" offsets(model)
        @test_throws "training input targets.f32" extract(model)
        @test !ispath(out)
        write(target,old)
        withenv("HOLD_SCORES"=>"1") do
            @test_throws "disables assessment" offsets(model)
            @test_throws "disables assessment" extract(model)
        end
        @test !ispath(out)
        e = R.read_estimates()
        h = R.table_history(rows)
        received = R.received_history(h,e)
        own,shifted = WrongLevel.moved(received,e,10.)
        @test own.late.bz===received.late.bz && own.early.v===received.late.v
        @test own.late.index==received.late.index.+10 && own.late.dst==received.late.dst.+10
        @test shifted.hourly[13,2402]==-5 && e.hourly[13,2402]==-15
        @test isnothing(offsets(model))
        @test isnothing(extract(model))
        # The legacy completion format uses a stage-to-hash map.
        native = joinpath(dir,".julia-completed.json")
        record = R.JSON.parsefile(native;dicttype=Dict{String,Any})
        record["steps"] = Dict(step["stage"]=>step["outputs"] for step in record["steps"])
        write(joinpath(dir,".completed.json"),R.JSON.json(record))
        rm(native)
        @test isnothing(extract(model))
        @test sort(readdir(out))==["storm.bin","storm.txt"]
        text = readlines(joinpath(out,"storm.txt"))
        @test length(text)==5 && startswith(text[3],"synthetic ")
        @test all(line->contains(line,"-56"),text[4:5])
        open(joinpath(out,"storm.bin")) do io
            steps,hours = ltoh(read(io,Int32)),ltoh(read(io,Int32))
            @test steps==12hours && sizeof(Float32)*(9steps+hours)+8==filesize(io)
        end
        # A stale pair cannot be partly replaced on a failed write.
        write(joinpath(out,"storm.txt"),"previous")
        write(joinpath(out,"storm.bin"),"previous")
        @test_throws "different or linked" extract(model)
        @test all(k->read(joinpath(out,k),String)=="previous",("storm.txt","storm.bin"))
    end
end
end
