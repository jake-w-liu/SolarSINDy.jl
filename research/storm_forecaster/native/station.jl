# A wind-independent correction for the next hour of Dst. Ridge regression
# predicts the change from the current station level, in nT.
function station_ridge(x,change,issues)
    n,k = size(x)
    k==15 && n==length(change)==length(issues) && n>=k ||
        error("expected at least 15 paired station examples")
    all(isfinite,x) && all(isfinite,change) && all(t->t isa Integer && t>=0,issues) ||
        error("invalid station training data")
    weeks = length(unique(t->t÷(7*24*60),issues))
    weeks>=2 || error("station training needs at least two weeks")
    scales = max.(vec(sqrt.(mean(abs2,x;dims=1))),.001)
    z = x ./ scales'
    penalty = n/sqrt(weeks)
    return ((z'*z + penalty*I) \ (z'*change)) ./ scales
end

function fit_station(dir; carry::Bool=false)
    allow_post2019() && error("station development requires a sealed later assessment")
    verify_replay_files(dir,"main")
    s = masks_for(dir)
    held(s.spec) && error("station fit requires a chronological training split")
    names,inputs = features(dir,"",s.n)
    cols = SF.station_columns(names)
    age = feature(names,"index_age")
    level = column(dir,"level.f32",Float32,s.n)
    y = matrix(table(),"targets",7,s.n)
    # Neither the wind nor a prediction fitted to this outcome enters the regression.
    rows = Int[]
    samples = NTuple{15,Float64}[]
    for i in findall(s.train)
        s.view[i]==1 && s.kind[i]==0 && 0<=inputs[age,i]<=2 && isfinite(y[1,i]) || continue
        z = SF.station_features(level[i],EPOCH+Minute(s.issue[i]),@view(inputs[:,i]),cols)
        all(isfinite,z) && SF.supported_station_error(z[10]) || continue
        push!(rows,i)
        push!(samples,z)
    end
    isempty(rows) && error("no complete training rows with station estimates")
    # Use the last contributing clock hour of the full seven-hour target.
    # Keep the same gap to the first forecast as in the parent fit.
    available = EPOCH + Hour(maximum(s.final[rows])+1+EMBARGO)
    available <= EPOCH + Minute(minimum(s.issue[s.test])) || error("station training overlaps evaluation")
    change = Float64.(y[1,rows]) .- level[rows]
    slopes = station_ridge(permutedims(stack(samples)),change,s.issue[rows])
    return SF.StationModel(available,length(rows),slopes;carry)
end

function write_station(model,path)
    !ispath(path) && !islink(path) || error("use a new station model path")
    mktemp(dirname(abspath(path))) do tmp,io
        write(io,SF.station_record(model.available,model.rows,model.coefficients,model.carry),model.checksum,"\n")
        close(io)
        SF.load_station_model(tmp).checksum==model.checksum || error("invalid new station model")
        mv(tmp,path)
    end
    return path
end
