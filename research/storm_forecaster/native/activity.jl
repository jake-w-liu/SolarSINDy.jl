# For a proposed change, leave out whole weeks to measure how strongly it
# depends on any one storm. Only seven coefficients and the upper triangle
# of the covariance factor are needed at prediction time.
function fit_activity(x,residual,issues)
    n,k = size(x)
    k==7 && n==length(residual)==length(issues) && n>=26 ||
        error("expected at least 26 paired activity rows")
    all(isfinite,x) && all(isfinite,residual) && all(t->t isa Integer && t>=0,issues) ||
        error("invalid activity training data")
    week = issues .÷ 10080
    blocks = unique(week)
    g = length(blocks)
    g>k || error("too few weeks to estimate ground uncertainty")
    strength = (x[:,1]+x[:,2]+x[:,4]+x[:,5])/4
    weights = 1 ./ (1 .+ strength.^2)
    function regression(ii,ngroups)
        z = x[ii,:]
        scales = max.(vec(sqrt.(mean(abs2,z;dims=1))),.01)
        z ./= scales'
        w = weights[ii]
        a = z'*(w.*z) + sum(w)/sqrt(ngroups)*I
        return (cholesky(Symmetric(a)) \ (z'*(w.*residual[ii]))) ./ scales
    end
    beta = regression(1:n,g)
    estimates = stack([regression(findall(!=(t),week),g-1) for t in blocks])
    estimates .-= mean(estimates;dims=2)
    covariance = Symmetric((estimates*estimates')*((g-1)/g))
    upper = cholesky(covariance).U
    return SF.GroundActivity(beta,[upper[i,j] for j in 1:k for i in 1:j])
end

# Trees for the held-out fold occupy one contiguous part of each forest.
# Leaves of the deployed ensemble already include the factor 1/FOLDS.
function held_forest(a,fold,rounds)
    0<=fold<FOLDS && rounds>0 && length(a.root)==FOLDS*rounds && iszero(a.base) ||
        error("unexpected fold layout in $(a.name)")
    roots = a.root[fold*rounds+1:(fold+1)*rounds]
    return SF.TreeEnsemble(a.name,roots,a.input,a.threshold,a.missing_left,a.missing_zero,
                           a.left,a.right,FOLDS .* a.leaf,a.base)
end

function activity_models(dir)
    _,_,_,_,_,opinions = opinion_fits(dir)
    eq = SF.StormEquation(parse.(Float64,split(read(joinpath(dir,"equation"),String),','))...)
    spread = SF.read_wind_spread(joinpath(dir,"wind_spread.txt"))
    wind = SF.read_ensembles(joinpath(dir,"wind.trees"),"wind",7)
    pressure = SF.read_ensembles(joinpath(dir,"pressure.trees"),"pressure",7)
    corrections = SF.read_ensembles(joinpath(dir,"corrections.trees"),"correction",8)
    # Only the points are needed. Range trees use a different partition.
    none = SF.equation_only_model(eq)
    curve = training_curve(first(training_record(dir))["inputs"])
    return [SF.StormModel("held fold $f",eq,held_forest.(wind,f,200),held_forest.(pressure,f,200),
                spread,held_forest.(corrections,f,300),opinions[f+1],
                none.quantiles,none.probabilities,none.widening,none.tail,curve) for f in 0:FOLDS-1]
end

# A training row used a single omitted fold. Its wind was saved in
# Float32 before the physical integration. The deployed forest rounds
# a different quantity, the scaled leaf of each individual tree. A
# one-ulp change to a main predictor can then cross a split. Verify both
# wind products independently before using the exact training inputs.
function activity_wind!(ws,driver,pressure,vb,p,row)
    wind_difference(ws.hours,driver,vb) < 1e-6 &&
        wind_difference(ws.pressures,pressure,p) < 1e-6 ||
        error("wind fold mismatch at row $row")
    copyto!(ws.hours,driver)
    copyto!(ws.pressures,pressure)
    return nothing
end

function activity_training(dir,h,s,rows,level,point,y)
    models = activity_models(dir)
    driver = matrix(dir,"driver",7,s.n)
    pressure = matrix(dir,"pressure",7,s.n)
    widths = ones(SF.TARGET_COUNT)
    wind = SF.WindRun(first(models).equation,h)
    x = zeros(length(rows),7)
    residual = zeros(length(rows))
    each_row(length(rows)) do ws,_,j
        i = rows[j]
        model = models[1+s.fold[i]]
        t = s.issue[i]
        state = SF.prepare!(ws,h,model.equation,wind,t,SF.known_at(t))
        SF.predict_wind!(ws,model,state)
        activity_wind!(ws,view(driver,:,i),view(pressure,:,i),state.size,SF.measured_pressure(ws.window),i)
        normal = SF.complete_forecast(model,h,wind,state,widths,ws)
        Float32(normal.level)==level[i] &&
            all(k->abs(normal.hourly[k]-point[k,i])<=.001,1:SF.FORECAST_HOURS) ||
            error("ground fold mismatch at row $i")
        # Remove two days of speed and density. Use the same relaxation
        # and cutoffs as a live forecast with a prolonged plasma delay.
        k = SF.known_at(t;plasma_delay=5+48*60)
        f = SF.forecast(model,h,t;known=k,wind_run=wind,workspace=ws,plasma_relaxation=true)
        Float32(f.level)==level[i] && f.ages[2]>1800 && f.ages[3]<=10 ||
            error("unexpected activity history at row $i")
        index = fld(t-f.ages[3],5)
        x[j,:] .= SF.ground_activity(SF.IndexReadings(h.index),index,Float64(level[i]),f.hourly[2])
        residual[j] = y[2,i]-f.hourly[2]
    end
    return fit_activity(x,residual,s.issue[rows])
end
