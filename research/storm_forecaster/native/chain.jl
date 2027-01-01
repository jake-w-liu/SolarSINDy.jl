if !isdefined(@__MODULE__,:StationReceipt)
    include(joinpath(@__DIR__,"..","station_receipt.jl"))
end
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

function chain_inputs(dir;hours=FIRST_TEST_HOUR)
    verify_archive_axis(STORE;hours)
    engine = tree_engine()
    files = [joinpath(dir,"split.json")]
    engine === :lightgbm && push!(files,check_engine())
    for folder in (RESEARCH, @__DIR__(), joinpath(RESEARCH,"..","..","src","storm_forecaster"))
        append!(files,filter(p -> endswith(p,".jl") || endswith(p,".csv") || endswith(p,".toml"),
                             readdir(folder;join=true)))
    end
    for folder in (table(), STORE, REALTIME_STORE, SHOWN_STORE)
        InputStore.ready(folder)
        append!(files,filter(isfile,readdir(folder;join=true)))
    end
    hashes = Dict(abspath(p) => digest(p) for p in files)
    scales = verify_wind_axis(table(),STORE;hashes,details=true)
    policy = Dict(k => get(ENV,k,"0") for k in ("HOLD_SCORES","STORM_ALLOW_POST2019"))
    scales.exact && (policy["wind_scales"] = "float64-v1")
    policy["STORM_ARCHIVE_AXIS"] = string(archive_choice())
    policy["STORM_TREE_ENGINE"] = string(engine)
    policy["hourly_curve"] = "midpoints"
    StationReceipt.harmonic() && (policy["STORM_STATION_MODE"] = StationReceipt.mode())
    training = Dict("files"=>hashes, "policy"=>policy, "julia"=>string(VERSION))
    StationReceipt.verify(training,REALTIME_STORE,SHOWN_STORE,table(),STORE)
    return training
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
    InputStore.ready(store)
    # Archive and real-time wind use identical basenames. Match the parent
    # of the unique marker, even when replaying on another OS.
    keys_here = [split(k,('/','\\')) for k in keys(inputs) if endswith(k,marker)]
    filter!(p -> last(p)==marker,keys_here)
    length(keys_here)==1 || error("missing or ambiguous $label input $marker")
    parent = only(keys_here)[1:end-1]
    if marker == "history.bin"
        verify_archive_axis(store)
        tracked(name) = any(k -> split(k,('/','\\')) == [parent;name],keys(inputs))
        tracked(ARCHIVE_REFERENCE) == paired_archive(store) ||
            error("$label reference differs from the training archive")
        tracked(ARCHIVE_TIMING) == isfile(joinpath(store,ARCHIVE_TIMING)) ||
            error("$label timing provenance differs from the training archive")
        if tracked(ARCHIVE_MARKER)
            sources = [sources;ARCHIVE_MARKER]
            tracked(ARCHIVE_TIMING) && push!(sources,ARCHIVE_TIMING)
            tracked(ARCHIVE_REFERENCE) && push!(sources,ARCHIVE_REFERENCE)
        elseif tracked(ARCHIVE_TIMING) || tracked(ARCHIVE_REFERENCE)
            error("missing $label archive axis marker")
        end
    end
    for name in sources
        matches = [v for (k,v) in inputs if split(k,('/','\\'))==[parent;name]]
        path = joinpath(store,name)
        length(matches)==1 && isfile(path) && only(matches)==digest(path) ||
            error("missing, ambiguous or changed $label input $name")
    end
    return nothing
end

function training_curve(inputs)
    policy = get(inputs,"policy",Dict())
    haskey(policy,"hourly_curve") || return SF.OriginalCurve
    policy["hourly_curve"]=="midpoints" || error("unknown training interpolation")
    return SF.Midpoints
end

function training_record(dir)
    InputStore.ready(dir)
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
    saved = JSON.parsefile(record;dicttype=Dict{String,Any},duplicate_keys=:error)
    return saved,record==first(records)
end

# The hourly Dst determines both the warning sample and the zero-level
# shift of every historical forecast. It must belong to the same run.
function verify_control_inputs(dir,view,store,shown)
    view in (0,1) || error("invalid control view")
    saved,_ = training_record(dir)
    inputs = saved["inputs"]["files"]
    StationReceipt.verify(saved["inputs"],REALTIME_STORE,shown,table(),store)
    verify_archive_inputs(inputs,store,false; hourly_only=true)
    if view==1
        InputStore.ready(shown)
        for name in StationReceipt.shown()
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
    InputStore.ready(table())
    saved,native = training_record(dir)
    training_curve(saved["inputs"])
    inputs = saved["inputs"]["files"]
    for name in ("split.json","issues.i64","kinds.i8","views.i8","arrived.i64","known_hours.i64","targets.f32")
        matches = [v for (k,v) in inputs if last(split(k,('/','\\')))==name]
        path = joinpath(name=="split.json" ? dir : table(),name)
        length(matches)==1 && isfile(path) && only(matches)==digest(path) ||
            error("missing, ambiguous or changed training input $name")
    end
    StationReceipt.verify(saved["inputs"],REALTIME_STORE,SHOWN_STORE,table(),STORE)
    verify_wind_record(saved["inputs"],table(),STORE;ground,activity)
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

# A long fit can leave time for another tool to write a later output
# after the initial checks. Do not overwrite it or advance the checkpoint.
function require_empty_stages(dir,from)
    for i in from:length(STAGES)
        stage, files = STAGES[i]
        for file in split(files)
            InputStore.exists(joinpath(dir,file)) &&
                error("uncommitted output of $stage, use a fresh run")
        end
    end
    return nothing
end

# Recheck pending markers at the end of a fit, before advancing its
# record. A long stage can outlive the initial preflight by hours.
function checkpoint_paths(dir)
    InputStore.ready(dir)
    state = joinpath(dir,".julia-completed.json")
    tmp = state*".tmp"
    legacy = joinpath(dir,".completed.json")
    any(InputStore.exists,(legacy,legacy*".tmp",joinpath(dir,".completed.tmp"))) &&
        error("conflicting or incomplete historical training record")
    (InputStore.exists(tmp) || islink(state) || (ispath(state) && !isfile(state))) &&
        error("linked or incomplete training state")
    return state,tmp
end

function commit_checkpoint(dir,inputs,done)
    mktempdir(dir) do folder
        part = joinpath(folder,"record")
        InputStore.stage(part,JSON.json(Dict("inputs"=>inputs,"steps"=>done)),write)
        state,tmp = checkpoint_paths(dir)
        # Exclusive publication must never open a pre-existing path for
        # writing. A link to an earlier stage would destroy a verified file.
        hardlink(part,tmp)
        Base.Filesystem.rename(tmp,state)
    end
    return nothing
end

function chain(name,bounds; stagefn=train_stage, stop=get(ENV,"STOP_AFTER",""), package=nothing)
    stop in ("","spread","mean") || error("STOP_AFTER must be empty, spread or mean")
    dir = checked_run(name)
    lock = joinpath(dir,".chain.lock")
    mkdir(lock)
    try
        InputStore.ready(dir)
        InputStore.ready(table())
        meta = preflight(dir,bounds)
        hours = required_archive_hours(meta.final,meta.spec;store=STORE)
        state,_ = checkpoint_paths(dir)
        before = chain_inputs(dir;hours)
        done = Any[]
        if isfile(state)
            saved = JSON.parsefile(state;dicttype=Dict{String,Any},duplicate_keys=:error)
            saved["inputs"] == before || error("training inputs, library or policy changed")
            append!(done,saved["steps"])
        end
        length(done) <= length(STAGES) || error("invalid stage count")
        for i in eachindex(done)
            stage,files = STAGES[i]
            done[i]["stage"] == stage && done[i]["outputs"] == stage_files(dir,files) ||
                error("unverified $stage outputs or changed stage order")
        end
        require_empty_stages(dir,length(done)+1)
        if !isnothing(package)
            length(done)==length(STAGES) || error("cannot package an incomplete run")
            package_model(dir,package...;curve=training_curve(before))
            return
        end
        for (i,(stage,files)) in pairs(STAGES)
            if i > length(done)
                println("Training ",stage)
                flush(stdout)
                require_empty_stages(dir,i)
                stagefn(stage,dir,bounds)
                # Check the inputs and prior outputs before committing.
                # A failed stage must leave only its verified prefix.
                for (j,previous) in pairs(done)
                    stage_files(dir,last(STAGES[j])) == previous["outputs"] ||
                        error("changed stage output during training, discard the run")
                end
                outputs = stage_files(dir,files)
                chain_inputs(dir;hours) == before || error("inputs changed during training, discard the run")
                require_empty_stages(dir,i+1)
                push!(done,Dict("stage"=>stage, "outputs"=>outputs))
                commit_checkpoint(dir,before,done)
            end
            stage == stop && break
        end
        println("Verified through ",last(done)["stage"])
    finally
        rm(lock)
    end
end

# A saved measured or paired run still needs both markers on replay, including
# modes that do not otherwise read wind columns or the archive.
function verify_wind_record(training,folder,store; ground=false, activity=false)
    inputs = training["files"]
    axis = archive_choice()
    recorded = get(get(training,"policy",Dict()),"STORM_ARCHIVE_AXIS","virtual_l1")
    recorded == string(axis) || error("wrong archive axis for the training record")
    paired = paired_archive(store)
    marked = axis === :measured || paired
    for (name,required) in ((WIND_AXIS_MARKER,marked),(ARCHIVE_TIMING,axis === :measured),(ARCHIVE_REFERENCE,paired))
        n = count(k -> last(split(k,('/','\\'))) == name,keys(inputs))
        n == Int(required) || error("missing or ambiguous training provenance for $name")
    end
    scales = verify_wind_axis(folder,store;details=true)
    mode = get(get(training,"policy",Dict()),"wind_scales","legacy")
    mode == (scales.exact ? "float64-v1" : "legacy") || error("wind scale mode differs from training")
    for name in scales.names
        n = count(k -> last(split(k,('/','\\'))) == name,keys(inputs))
        n == Int(scales.exact) || error("missing or ambiguous wind scale input $name")
    end
    if scales.exact
        verify_source_group(inputs,folder,first(scales.names),scales.names,"wind scales")
    end
    if marked
        verify_source_group(inputs,folder,WIND_AXIS_MARKER,[WIND_AXIS_MARKER],"wind table")
    end
    if ground || activity || marked
        verify_archive_inputs(inputs,store,activity;hourly_only=!ground && !activity)
    end
    return nothing
end
