const RESEARCH = dirname(@__DIR__)
const STAGES = (
    "split" => "left_out.u8 left_out_targets.u8",
    "equation" => "equation",
    "wind" => "driver.f32 served.u8 wind.trees",
    "pressure" => "pressure.f32 pressure.trees",
    "spread" => "wind_spread.txt",
    "main" => "inputs.f32 base.f32 spread.f32 level.f32 second.f32 names.txt main_last_hour.txt",
    "mean" => "mean.f32 corrections.trees",
    "share" => "final.f32 second_opinion.txt",
    "range" => "range.npz range_training.npz range.trees",
    "references" => "references.f32 persistence.f32")

function subprocess(name,args...)
    file = joinpath(RESEARCH,name)
    j = Base.julia_cmd()
    run(`$j --startup-file=no --project=$(@__DIR__) --threads=$(Threads.nthreads()) $file $args`)
end

function train_stage(stage,dir,bounds)
    stage == "split" && return split_rows(dir)
    stage == "equation" && return subprocess("fit_equation.jl",dir,string.(bounds)...)
    stage in ("wind","pressure","mean") && return regress(dir,Symbol(stage))
    stage == "spread" && return wind_spread(dir)
    stage == "main" && return subprocess("build_table.jl","main",dir)
    stage == "share" && return opinion(dir)
    stage == "range" && return ranges(dir)
    stage == "references" && return subprocess("references.jl",dir,joinpath(dir,"driver.f32"))
    error("unknown training stage $stage")
end

function chain_inputs(dir)
    lib = check_engine()
    files = [joinpath(dir,"split.json"),lib]
    for folder in (RESEARCH, @__DIR__(), joinpath(RESEARCH,"..","..","src","storm_forecaster"))
        append!(files,filter(p -> endswith(p,".jl") || endswith(p,".csv") || endswith(p,".toml"),
                             readdir(folder;join=true)))
    end
    for folder in (table(), STORE, REALTIME_STORE, SHOWN_STORE)
        append!(files,filter(isfile,readdir(folder;join=true)))
    end
    hashes = Dict(abspath(p) => digest(p) for p in files)
    policy = Dict(k => get(ENV,k,"0") for k in ("HOLD_SCORES","STORM_ALLOW_POST2019"))
    return Dict("files"=>hashes, "policy"=>policy, "julia"=>string(VERSION))
end

function stage_files(dir, files)
    paths = [joinpath(dir,name) for name in split(files)]
    all(p -> isfile(p) && !islink(p) && filesize(p)>0, paths) || error("missing or linked stage output")
    return Dict(basename(p)=>digest(p) for p in paths)
end

function checked_run(name)
    !isempty(name) && name ∉ (".","..") && !occursin(r"[/\\:]",name) || error("provide one run name")
    dir = joinpath(root(),"runs",name)
    isdir(dir) && !islink(dir) && isfile(joinpath(dir,"split.json")) || error("expected a dedicated run with split.json")
    return dir
end

# A replay can move to another machine and does not require the trainer,
# source checkout or shared library. Check the local files it consumes,
# never open paths supplied by a training record.
function verify_archive_inputs(inputs,store,activity; hourly_only=false)
    label = hourly_only ? "full-hour" : "ground"
    sources = if hourly_only
        ["history.bin","10.f64"]
    elseif activity
        ["history.bin"; ["$i.f64" for i in 1:10]]
    else
        ["history.bin","9.f64","10.f64"]
    end
    return verify_source_group(inputs,store,"history.bin",sources,label)
end

function verify_source_group(inputs,store,marker,sources,label)
    # Archive and real-time wind use identical basenames. Match the parent
    # of the unique marker, even when replaying on another OS.
    keys_here = [split(k,('/','\\')) for k in keys(inputs) if endswith(k,marker)]
    filter!(p -> last(p)==marker,keys_here)
    length(keys_here)==1 || error("missing or ambiguous $label input $marker")
    parent = only(keys_here)[1:end-1]
    for name in sources
        matches = [v for (k,v) in inputs if split(k,('/','\\'))==[parent;name]]
        path = joinpath(store,name)
        length(matches)==1 && isfile(path) && only(matches)==digest(path) ||
            error("missing, ambiguous or changed $label input $name")
    end
    return nothing
end

function training_record(dir)
    lock = joinpath(dir,".chain.lock")
    (ispath(lock) || islink(lock)) && error("training lock present in $dir")
    records = [joinpath(dir,f) for f in (".julia-completed.json",".completed.json")]
    # run_chain.py uses .completed.tmp before committing .completed.json.
    pending = [records .* ".tmp"; joinpath(dir,".completed.tmp")]
    any(p -> ispath(p) || islink(p),pending) && error("incomplete training record")
    active = filter(p -> ispath(p) || islink(p),records)
    length(active)==1 && isfile(only(active)) && !islink(only(active)) ||
        error("expected exactly one training record in $dir")
    record = only(active)
    saved = JSON.parsefile(record;dicttype=Dict{String,Any})
    return saved,record==first(records)
end

# The hourly Dst determines both the warning sample and the zero-level
# shift of every historical forecast. It must belong to the same run.
function verify_control_inputs(dir,view,store,shown)
    view in (0,1) || error("invalid control view")
    saved,_ = training_record(dir)
    inputs = saved["inputs"]["files"]
    verify_archive_inputs(inputs,store,false; hourly_only=true)
    if view==1
        for name in ("shown_early.f64","shown_late.f64")
            matches = [v for (k,v) in inputs if last(split(k,('/','\\')))==name]
            path = joinpath(shown,name)
            length(matches)==1 && isfile(path) && only(matches)==digest(path) ||
                error("missing, ambiguous or changed full-hour input $name")
        end
    end
    return nothing
end

function verify_replay_files(dir, through="references"; ground=false, activity=false)
    specification(dir)  # Respect the date boundary before reading forecasts.
    saved,native = training_record(dir)
    inputs = saved["inputs"]["files"]
    for name in ("split.json","issues.i64","kinds.i8","views.i8","arrived.i64","known_hours.i64","targets.f32")
        matches = [v for (k,v) in inputs if last(split(k,('/','\\')))==name]
        path = joinpath(name=="split.json" ? dir : table(),name)
        length(matches)==1 && isfile(path) && only(matches)==digest(path) ||
            error("missing, ambiguous or changed training input $name")
    end
    if ground || activity
        # The second-hour experiment also replays wind with a plasma gap.
        verify_archive_inputs(inputs,STORE,activity)
    end
    steps = saved["steps"]
    if native
        steps isa AbstractVector && length(steps)<=length(STAGES) || error("invalid native stage count")
    end
    for (i,(stage,files)) in pairs(STAGES)
        if native
            length(steps)>=i || error("incomplete training at $stage")
            steps[i]["stage"]==stage || error("wrong training stage order at $stage")
            expected = steps[i]["outputs"]
        else
            # Historical runs recorded each output map under the stage name.
            steps isa AbstractDict && haskey(steps,stage) || error("incomplete training at $stage")
            expected = steps[stage]
        end
        actual = stage_files(dir,files)
        for (file,hash) in actual
            get(expected,file,nothing)==hash || error("unverified $stage outputs: $file")
        end
        length(actual)==length(expected) || error("unexpected $stage outputs in training record")
        stage==through && return nothing
    end
    error("unknown training stage $through")
end

function chain(name,bounds; stagefn=train_stage, stop=get(ENV,"STOP_AFTER",""), package=nothing)
    stop in ("","spread","mean") || error("STOP_AFTER must be empty, spread or mean")
    dir = checked_run(name)
    lock = joinpath(dir,".chain.lock")
    mkdir(lock)
    try
        preflight(dir,bounds)
        state = joinpath(dir,".julia-completed.json")
        tmp = state*".tmp"
        legacy = joinpath(dir,".completed.json")
        any(p->ispath(p) || islink(p),(legacy,legacy*".tmp",joinpath(dir,".completed.tmp"))) &&
            error("conflicting or incomplete historical training record")
        (ispath(tmp) || islink(tmp) || islink(state)) && error("linked or incomplete training state")
        before = chain_inputs(dir)
        done = Any[]
        if isfile(state)
            saved = JSON.parsefile(state; dicttype=Dict{String,Any})
            saved["inputs"] == before || error("training inputs, library or policy changed")
            append!(done,saved["steps"])
        end
        length(done) <= length(STAGES) || error("invalid stage count")
        for (i,(stage,files)) in pairs(STAGES)
            if i <= length(done)
                done[i]["stage"] == stage && done[i]["outputs"] == stage_files(dir,files) ||
                    error("unverified $stage outputs or changed stage order")
            elseif any(split(files)) do file
                p = joinpath(dir,file)
                ispath(p) || islink(p)
            end
                error("uncommitted output of $stage, use a fresh run")
            end
        end
        if !isnothing(package)
            length(done)==length(STAGES) || error("cannot package an incomplete run")
            package_model(dir,package...)
            return
        end
        for (i,(stage,files)) in pairs(STAGES)
            if i > length(done)
                println("Training ",stage)
                flush(stdout)
                stagefn(stage,dir,bounds)
                # Check the inputs and prior outputs before committing.
                # A failed stage must leave only its verified prefix.
                for (j,previous) in pairs(done)
                    stage_files(dir,last(STAGES[j])) == previous["outputs"] ||
                        error("changed stage output during training, discard the run")
                end
                outputs = stage_files(dir,files)
                chain_inputs(dir) == before || error("inputs changed during training, discard the run")
                push!(done,Dict("stage"=>stage, "outputs"=>outputs))
                open(tmp,"w") do io
                    JSON.print(io,Dict("inputs"=>before,"steps"=>done))
                    flush(io)
                end
                Base.Filesystem.rename(tmp,state)
            end
            stage == stop && break
        end
        println("Verified through ",last(done)["stage"])
    finally
        rm(lock)
    end
end
