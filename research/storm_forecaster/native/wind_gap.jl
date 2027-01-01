# Repeat each original point fit before growing two continuations.
# Neither the selection of the rows nor the features use a held target.
function wind_gap_parent(dir,record)
    numbers(key) = parse.(Float64,split(textfile(dir,key),','))
    hash_of(file) = digest(joinpath(dir,file))
    return SF.wind_gap_parent(hash_of,training_curve(record["inputs"]),
                              numbers("equation"),numbers("second_opinion.txt"))
end

function gap_base_bytes(dir)
    bytes = read(joinpath(dir,"corrections.trees"))
    io = IOBuffer(bytes)
    String(read(io,8))==SF.TREE_FILE_MARK || error("not a correction forest")
    parts = Dict{String,Vector{UInt8}}()
    for _ in 1:SF.TARGET_COUNT
        first = position(io)+1
        model = SF.read_ensemble(io)
        haskey(parts,model.name) && error("duplicate correction")
        parts[model.name] = bytes[first:position(io)]
    end
    eof(io) && all(h->haskey(parts,"correction_$h"),1:SF.TARGET_COUNT) ||
        error("incomplete point forest")
    return parts
end

const GAP_LOG_LOCK = ReentrantLock()

function fit_gap_hour(h,s,training,weight,X,base,y,original,expected)
    options = JuliaBoost.Options(leaves=48,min_leaf=1500,eta=.07,penalty=5.,
                                rows=.7,features=.35,seed=1)
    FOLDS==SF.WIND_GAP_FOLDS || error("unexpected fold count")
    models = Matrix{JuliaBoost.Model}(undef,FOLDS,3)
    for f in 0:FOLDS-1
        rows = filter(i->s.fold[i]!=f && isfinite(y[h,i]),training)
        ix = findall(i->s.train[i] && s.fold[i]==f,eachindex(s.train))
        isempty(ix) && error("empty validation fold for hour $h")
        labels = [Float64(y[h,i])-base[h,i] for i in rows]
        data = JuliaBoost.data(X[:,rows],labels,weight[rows])
        lost = [!iszero(s.kind[i]) for i in rows]
        fits = JuliaBoost.fit_branches(data,options,300,SF.WIND_GAP_EXTRA,lost)
        p = JuliaBoost.prediction(fits.base,X,ix)
        all(j->Float32(base[h,ix[j]]+p[j])==original[h,ix[j]],eachindex(ix)) ||
            error("wind gap refit disagrees with the original hour $h, fold $f")
        models[f+1,1] = fits.base
        models[f+1,2] = fits.ordinary
        models[f+1,3] = fits.balanced
        lock(GAP_LOG_LOCK) do
            println("Wind gap hour $h, fold $f reproduced $(length(ix)) predictions")
            flush(stdout)
        end
    end
    buf = IOBuffer()
    JuliaBoost.write_ensemble(buf,"correction_$h",models[:,1])
    take!(buf)==expected || error("wind gap refit changed the original forest at hour $h")
    for j in 1:2
        JuliaBoost.write_ensemble(buf,"residual_$(h)_$(j)",models[:,j+1])
    end
    return take!(buf)
end

function gap_training_record(dir)
    allow_post2019() && error("wind gap development requires a sealed later assessment")
    verify_replay_files(dir)
    return gap_split(dir,masks_for(dir))
end

function gap_split(dir,s)
    record,native = training_record(dir)
    native && get(record["inputs"]["policy"],"STORM_TREE_ENGINE","")=="julia" ||
        error("wind gap continuation requires the Julia trainer")
    held(s.spec) && error("wind gap fit requires a chronological training split")
    available = EPOCH + Hour(maximum(s.final[s.train])+1+EMBARGO)
    available <= EPOCH + Minute(minimum(s.issue[s.test])) ||
        error("wind gap training overlaps its evaluation")
    return (;record,s,available,parent=wind_gap_parent(dir,record))
end

# A checked temporary file and the requested file share a directory.
# Create the final name in one operation. A racing writer cannot replace
# another fit, even between an existence check and publication.
function publish_wind_gap(tmp,path)
    hardlink(tmp,path)
    return path
end

function fit_wind_gap(dir,path)
    !ispath(path) && !islink(path) || error("use a new wind gap model path")
    isdir(dirname(abspath(path))) || error("wind gap output folder does not exist")
    (;record,s,available,parent) = gap_training_record(dir)
    names,X = features(dir,"",s.n)
    base = matrix(dir,"base",8,s.n)
    y = matrix(table(),"targets",7,s.n)
    original = matrix(dir,"mean",8,s.n)
    levels = Float64.(column(dir,"level.f32",Float32,s.n))
    use,weight = mean_sample(s,levels,base)
    training = findall(use)
    forests = gap_base_bytes(dir)
    parts = Vector{Vector{UInt8}}(undef,length(SF.WIND_GAP_LEADS))
    Threads.@threads for k in eachindex(parts)
        h = SF.WIND_GAP_LEADS[k]
        parts[k] = fit_gap_hour(h,s,training,weight,X,base,y,original,forests["correction_$h"])
    end
    # Guard the full training interval. A replaced parent or input must
    # invalidate this fit, even if another process also wrote a new record.
    final = gap_training_record(dir)
    isequal(final.record,record) && final.parent==parent && final.available==available ||
        error("wind gap training inputs changed during the fit")
    io = IOBuffer()
    write(io,SF.TREE_FILE_MARK)
    foreach(p->write(io,p),parts)
    data = SF.wind_gap_bytes(available,parent,take!(io))
    return mktemp(dirname(abspath(path))) do tmp,output
        write(output,data)
        close(output)
        model = SF.read_wind_gap(tmp,parent,length(names))
        model.available==available || error("invalid wind gap model date")
        publish_wind_gap(tmp,path)
        model
    end
end

function replay_wind_gap!(point,initial,dir,path,s,names,x,r,issue,level,error_sd,ages)
    info = gap_split(dir,s)
    model = SF.read_wind_gap(path,info.parent,length(names))
    model.available==info.available || error("wind gap start time differs from training split")
    EPOCH+Minute(minimum(issue))>=model.available || error("wind gap start is after replay begins")
    second = SF.SecondOpinion(parse.(Float64,split(textfile(dir,"second_opinion.txt"),','))...)
    zero = feature(names,"zero_level")
    for j in eachindex(r)
        depth = level[j]-x[zero,r[j]]
        SF.wind_gap_point!(@view(point[:,j]),@view(initial[:,j]),model,error_sd[j],ages[j],
                           @view(x[:,r[j]]),second,depth)
    end
    return model.checksum
end
