# A low-dimensional magnetic profile. The latest measured Bz sets the
# endpoint for all four field columns. The velocity and its 27-day
# recurrence come from the ordinary speed forecast, before any correction.
const OUTAGE_FEATURES=21
const OUTAGE_SPEED_FEATURES=OUTAGE_FEATURES+38
function outage_profile(h,k,result)
    j=k.field
    j>=72 || return nothing
    x0,y0,z0=h.bx[j],h.by[j],h.bz[j]
    abs(x0)<=500 && abs(y0)<=500 && abs(z0)<=500 && .01<=h.b[j]<=500 &&
        sqrt(x0*x0+y0*y0+z0*z0)>=.01 || return nothing
    n=m=l=p=0
    a=b=c=u=0.
    xx=yy=zz=ax=0.
    sx=sy=sz=0.
    plus=minus=0.
    old=0.;nb=0;sb=0.
    for step=0:71
        i=j-step
        x=h.bx[i];y=h.by[i];z=h.bz[i];B=h.b[i]
        if abs(x)<=500 && abs(y)<=500 && abs(z)<=500 && .01<=B<=500
            r=sqrt(x*x+y*y+z*z)
            if r>=.01
                n+=1;c+=B;u+=B*B
                xx+=x/r;yy+=y/r;zz+=z/r;ax+=abs(x)/r
                if step<12
                    p+=z<0
                    sx+=x/r;sy+=y/r;sz+=z/r
                    if step<6
                        m+=1;a+=B
                    else
                        l+=1;b+=B
                    end
                end
                nb+=1;sb+=B
            end
        end
        # Keep both directions of the largest change between adjacent
        # 15 min means during the last three hours. A field reversal
        # need not change the magnitude, so use direction separately.
        if step%3==2
            now=nb>=2 ? sb/nb : 0.
            if step<36 && old>0 && now>0
                change=log(old/now)
                plus=max(plus,change);minus=max(minus,-change)
            end
            old=now;nb=0;sb=0.
        end
    end
    n>=54 && m>=4 && l>=4 || return nothing
    long=log(c/(n*6))
    today=log(a/(m*6))
    jump=today-log(b/(l*6))
    fraction=p/(m+l);mixed=4fraction*(1-fraction)
    local_turn=1-sqrt(sx*sx+sy*sy+sz*sz)/(m+l)
    long_turn=1-sqrt(xx*xx+yy*yy+zz*zz)/n
    logv=log(result.baseline/420)
    recurrence=(sum(result.hourly)/7-result.baseline)/420
    expired=isnothing(result.plasma_age)
    age=expired ? 1. : result.plasma_age/7200
    (1.,logv,today,long,.5log(n*u/(c*c)),jump,plus,minus,
     ax/n,local_turn,long_turn,fraction,mixed,today*plus,today*minus,
     logv*today,local_turn*jump,mixed*today,recurrence,age,Float64(expired))
end

# The magnitude term is Var(|B|)/mean(|B|)^2. For a unit vector b,
# E(|b - E(b)|^2) = 1 - |E(b)|^2. They distinguish compression from a
# turn of the field. The ratio stays defined even for a constant vector.
function outage_speed_profile(x::NTuple{OUTAGE_FEATURES,Float64})
    amplitude=max(0.,expm1(2x[5]))
    direction=clamp(x[11]*(2-x[11]),0.,1.)
    # Regularize by the squared relative change of 1 nT at the quiet field.
    share=direction/(direction+amplitude+1/SPEED_FIELD_QUIET_NT^2)
    turn=sqrt(direction)
    cv=sqrt(amplitude)
    _,speed,local_b,mean_b,_,jump,rise,fall,radial,local_turn,long_turn=x
    rotation,age,expired=x[19],x[20],x[21]
    # Allow magnetic variation to carry different information as plasma
    # ages and as the held speed and the recent field change.
    return (x...,share,turn,cv,share*speed,share*local_b,share*mean_b,
            share*radial,share*local_turn,share*age,share*expired,
            rise*speed,fall*speed,rise*age,fall*age,jump*speed,jump*local_b,
            turn*radial,cv*radial,turn*local_b,cv*local_b,turn*age,cv*age,
            turn*speed,cv*speed,speed*age,speed*expired,rotation*age,rotation*expired,
            local_b*age,local_b*expired,speed^2,local_b^2,mean_b^2,radial^2,
            local_turn^2,long_turn^2,radial*speed,radial*mean_b)
end

function outage_wind_record(available, speed_rows, pressure_rows, speed_rmse, speed, pressure,
                            trend=ntuple(_->0.,OUTAGE_SPEED_FEATURES))
    lines = ["OutageWind3", string(available), string(speed_rows), string(pressure_rows),
             string(speed_rmse), join(speed,','), join(trend,',')]
    for row in pressure
        push!(lines, join(row,','))
    end
    return join(lines,'\n') * "\n"
end

"An immutable fit for L1 speed and dynamic pressure during a long plasma outage. The first eligible issue is in UTC."
struct OutageWindModel
    available::DateTime
    speed_rows::Int
    pressure_rows::Int
    speed_rmse::Float64
    speed::NTuple{OUTAGE_SPEED_FEATURES,Float64}
    trend::NTuple{OUTAGE_SPEED_FEATURES,Float64}
    pressure::NTuple{FORECAST_HOURS,NTuple{OUTAGE_FEATURES,Float64}}
    checksum::String
    function OutageWindModel(available::DateTime, speed_rows::Integer, pressure_rows::Integer, speed_rmse::Real, speed, pressure;
                             trend=ntuple(_->0.,OUTAGE_SPEED_FEATURES))
        OUTAGE_SPEED_FEATURES <= speed_rows <= typemax(Int) &&
            OUTAGE_FEATURES <= pressure_rows <= typemax(Int) ||
            throw(ArgumentError("insufficient outage wind rows"))
        length(speed)==length(trend)==OUTAGE_SPEED_FEATURES && length(pressure)==FORECAST_HOURS &&
            all(r->length(r)==OUTAGE_FEATURES,pressure) ||
            throw(DimensionMismatch("unexpected number of outage wind coefficients"))
        sigma=Float64(speed_rmse)
        0<sigma<=5000 || throw(ArgumentError("invalid speed error scale"))
        v = Tuple(Float64.(speed))
        slope = Tuple(Float64.(trend))
        p = ntuple(k->Tuple(Float64.(pressure[k])),FORECAST_HOURS)
        all(isfinite,v) && all(isfinite,slope) && all(r->all(isfinite,r),p) ||
            throw(ArgumentError("nonfinite outage wind coefficient"))
        text = outage_wind_record(available,speed_rows,pressure_rows,sigma,v,p,slope)
        new(available,speed_rows,pressure_rows,sigma,v,slope,p,bytes2hex(sha256(text)))
    end
end

"Read a versioned and checksummed outage wind fit. No model is loaded implicitly."
function load_outage_wind_model(path::AbstractString)
    isfile(path) && 0<filesize(path)<=16384 || throw(ArgumentError("invalid outage wind file"))
    content=read(path,String)
    lines=readlines(IOBuffer(content))
    length(lines)==FORECAST_HOURS+8 && lines[1]=="OutageWind3" ||
        throw(ArgumentError("unexpected outage wind format"))
    row(i)=parse.(Float64,split(lines[i],','))
    m=OutageWindModel(DateTime(lines[2]),parse(Int,lines[3]),parse(Int,lines[4]),
                      parse(Float64,lines[5]),row(6),ntuple(k->row(7+k),FORECAST_HOURS);trend=row(7))
    text=outage_wind_record(m.available,m.speed_rows,m.pressure_rows,m.speed_rmse,m.speed,m.pressure,m.trend)
    m.checksum==lines[end] && content==text*m.checksum*"\n" ||
        throw(ArgumentError("outage wind checksum mismatch"))
    return m
end

@inline function outage_contrast(x::NTuple{N,Float64}, beta::NTuple{N,Float64}) where N
    value=0.0
    @inbounds for k in 1:N
        value+=x[k]*beta[k]
    end
    return value
end

# Taper the correction over one training RMSE before the fast-wind
# threshold and between the quiet and strong field reference values.
# The taper and its derivative vanish at either upper boundary.
@inline function outage_taper(x)
    u=clamp(x,0.,1.)
    return u*u*(3-2u)
end

function corrected_speed(previous,held,field,change,scale)
    held<FAST_WIND_KM_S && field<15 || return previous
    # Reject unsupported extrapolation. Returning the ordinary value just
    # outside the domain requires the weight to approach zero inside it.
    proposed=previous+change
    margin=min(proposed-first(SPEED_GUESS_RANGE),last(SPEED_GUESS_RANGE)-proposed)
    margin>0 || return previous
    by_support=outage_taper(margin/scale)
    by_speed=outage_taper((FAST_WIND_KM_S-held)/scale)
    by_field=outage_taper((15-field)/(15-SPEED_FIELD_QUIET_NT))
    d=by_speed*by_field*change
    # Limit any increase smoothly inside the remaining fast-wind margin.
    d>0 && (d/=hypot(1.,d/(FAST_WIND_KM_S-previous)))
    value=previous+by_support*d
    return SPEED_GUESS_RANGE[1]<=value<FAST_WIND_KM_S ? value : previous
end

function apply_outage_wind(h,k,field,ordinary,result,model::OutageWindModel,include_pressure)
    result.issue>=model.available || throw(ArgumentError("outage wind model unavailable at this issue"))
    x=outage_profile(h,k,ordinary)
    if isnothing(x)
        return merge(result,(;pressure_npa=nothing,pressure_source=include_pressure ? :insufficient_history : :disabled,model_checksum=model.checksum))
    end
    extended=outage_speed_profile(x)
    centre=outage_contrast(extended,model.speed)
    slope=outage_contrast(extended,model.trend)
    function speed(j)
        change=centre+(j-4)*slope
        previous=result.hourly[j]
        candidate=corrected_speed(previous,result.baseline,field,change,model.speed_rmse)
        return candidate!=previous ? (candidate,:magnetic) : (previous,result.source[j])
    end
    values=ntuple(speed,FORECAST_HOURS)
    pressure=nothing
    source=:disabled
    if include_pressure
        raw=ntuple(j->outage_contrast(x,model.pressure[j]),FORECAST_HOURS)
        if all(z->0<z<=PRESSURE_MAXIMUM_NPA,raw)
            pressure=map(z->QUIET_PRESSURE_NPA+0.5*(z-QUIET_PRESSURE_NPA),raw)
            source=:magnetic
        else
            source=:out_of_range
        end
    end
    return merge(result,(;hourly=map(first,values),source=map(last,values),
                           pressure_npa=pressure,pressure_source=source,
                           model_checksum=model.checksum))
end
