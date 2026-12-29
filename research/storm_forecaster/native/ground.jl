# First-hour errors of the held-out training folds provide the response.
# Use ordinary archive starts so an artificial outage cannot contribute
# the same weather a second time.
function ground_ridge(x,residual,issues)
    n,k = size(x)
    k==26 && n==length(residual)==length(issues) && n>=k ||
        error("expected at least 26 paired ground examples")
    all(isfinite,x) && all(isfinite,residual) && all(t->t isa Integer && t>=0,issues) ||
        error("invalid ground training data")
    weeks = length(unique(t->t÷(7*24*60),issues))
    weeks>=2 || error("ground training needs at least two weeks")
    scales = max.(vec(sqrt.(mean(abs2,x;dims=1))),.1)
    z = x ./ scales'
    return ((z'*z + (n/sqrt(weeks))*I) \ (z'*residual)) ./ scales
end

function fit_ground(dir; activity=false)
    allow_post2019() && error("ground development requires a sealed later assessment")
    verify_replay_files(dir,"share";ground=true,activity)
    s = masks_for(dir)
    held(s.spec) && error("ground fit requires a chronological training split")
    names,x = features(dir,"",s.n)
    field,index,dst,sd = map(k->feature(names,k),("field_age","index_age","dst_age","level_error"))
    level = column(dir,"level.f32",Float32,s.n)
    point = matrix(dir,"final",8,s.n)
    y = matrix(table(),"targets",7,s.n)
    h = stored_history()
    rows = Int[]
    samples = NTuple{26,Float64}[]
    for i in findall(s.train)
        s.view[i]==0 && s.kind[i]==0 && iszero(x[sd,i]) && isfinite(level[i]) && level[i]<=-50 &&
            0<=x[field,i]<=2 && 0<=x[index,i]<=2 && 0<=x[dst,i]<12 &&
            all(isfinite,@view(y[:,i])) && isfinite(point[1,i]) || continue
        t = s.issue[i]
        push!(samples,SF.ground_features(h,t,fld(t,5)-Int(x[index,i]),fld(t,60)-1))
        push!(rows,i)
    end
    isempty(rows) && error("no complete ground training rows")
    # Training predictions depend on the other folds, including quiet
    # hours after the last storm. Embargo the entire parent fit.
    available = EPOCH + Hour(maximum(s.final[s.train])+1+EMBARGO)
    available <= EPOCH + Minute(minimum(s.issue[s.test])) || error("ground training overlaps evaluation")
    residual = Float64.(y[1,rows]) .- point[1,rows]
    beta = ground_ridge(permutedims(stack(samples)),residual,s.issue[rows])
    second = activity ? activity_training(dir,h,s,rows,level,point,y) : nothing
    return SF.GroundModel(available,length(rows),beta,second)
end

function write_ground(model,path)
    !ispath(path) && !islink(path) || error("use a new ground model path")
    mktemp(dirname(abspath(path))) do tmp,io
        write(io,SF.ground_record(model.available,model.rows,model.coefficients,model.activity),model.checksum,"\n")
        close(io)
        SF.load_ground_model(tmp).checksum==model.checksum || error("invalid new ground model")
        mv(tmp,path)
    end
    return path
end
