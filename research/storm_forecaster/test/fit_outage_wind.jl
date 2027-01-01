# Train the optional L1 fit. No Dst responses or Dst fit are needed.
# Only a user-selected output directory receives the new model file.
module OutageWindFit
using Statistics
include(joinpath(@__DIR__,"..","build_table_core.jl"))
const FIRST_ISSUE = 31*1440
const EPOCH = DateTime(1995)
const AVAILABLE = DateTime(2014)
const DELAYS = (48*60,96*60,168*60)
const GUARD = 176*60
const HORIZON = 7*60
const FORECAST_FILE = "outage_wind.txt"
minutes(t::DateTime) = Dates.value(t-EPOCH)÷60000

# Read a bounded prefix for each year, retaining 28 days to cover
# the rotation window. Neither ground indices nor storm labels enter.
function segment(folder, first_day, end_day; temperature=false)
    lo = max(0,minutes(first_day)÷5-28*288)
    hi = minutes(end_day)÷5
    0 <= lo < hi <= 12FIRST_TEST_HOUR || error("wind inputs outside development")
    function column(k)
        open(joinpath(folder,"$k.f64")) do io
            seek(io,8lo)
            read!(io,Vector{Float64}(undef,hi-lo))
        end
    end
    blank()=fill(NaN,hi-lo)
    return SF.StormHistory(EPOCH+Minute(5lo),column(1),column(2),column(3),column(4),
        column(5),blank(),temperature ? column(7) : blank(),column(8),blank(),0,Float64[])
end

function mean_hour(x,j)
    n=0
    total=0.0
    for t in j-11:j
        if isfinite(x[t])
            total+=x[t]
            n+=1
        end
    end
    return n>=9 ? total/n : NaN
end

# Four UTC starts per day, each with three imposed plasma delays.
# The last target precedes the first possible use by over 176 hours.
function samples(folder; until=AVAILABLE)
    DateTime(1998)<=until<=AVAILABLE || error("unavailable outage wind fit date")
    verify_archive_axis(folder,:virtual_l1;hours=FIRST_TEST_HOUR)
    n=length(DELAYS)*cld(minutes(until)-FIRST_ISSUE,360)
    X=zeros(SF.OUTAGE_SPEED_FEATURES,n)
    wind=fill(NaN,2,n)
    squared_error=fill(NaN,n)
    pressure=fill(NaN,7,n)
    times=zeros(Int,n)
    i=0
    window=SF.WindWindow()
    for y in 1995:year(until)-1
        lower=DateTime(y)
        upper=min(until,DateTime(y+1))
        h=segment(folder,lower,min(upper+Hour(7),until))
        for s in max(FIRST_ISSUE,minutes(lower)):360:minutes(upper)-1
            s+HORIZON+GUARD<minutes(until) || continue
            t=s-minutes(h.origin)
            for delay in DELAYS
                known=SF.known_at(t;plasma_delay=delay)
                forecast=SF.forecast_outage_speed(h,t;known,window)
                isnothing(forecast) && continue
                k=SF.newest_known(h,known,t)
                x=SF.outage_profile(h,k,forecast)
                isnothing(x) && continue
                i+=1
                X[:,i].=SF.outage_speed_profile(x)
                times[i]=s
                # Project seven hourly speed residuals onto 1 and j-4.
                # The two vectors are orthogonal, with squared lengths
                # 7 and 28. Ridge regression is linear in each response.
                # Each pressure target is an hourly arithmetic mean in nPa.
                if forecast.baseline<600 && SF.hour_mean(h.b,k.field)<15
                    value=0.0; slope=0.0; loss=0.0
                    for j in 1:7
                        r=mean_hour(h.v,t÷5+12j)-forecast.hourly[j]
                        value+=r
                        slope+=(j-4)*r
                        loss+=r*r
                    end
                    wind[1,i]=value/7
                    wind[2,i]=slope/28
                    squared_error[i]=loss/7
                end
                for j in 1:7
                    pressure[j,i]=mean_hour(h.p,t÷5+12j)
                end
            end
        end
    end
    i>0 || error("no eligible outage predictors")
    return (;X=X[:,1:i],wind=wind[:,1:i],pressure=pressure[:,1:i],times=times[1:i],squared_error=squared_error[1:i])
end

function regression(X,Y,ids)
    n=length(ids)
    n>=100 || error("insufficient paired wind observations")
    x=X[:,ids]
    y=Y[:,ids]
    all(isfinite,x) && all(isfinite,y) && all(isone,view(x,1,:)) ||
        throw(ArgumentError("invalid regression data"))
    # Fit an unpenalised intercept. A constant feature carries no
    # information beyond it and must have zero slope. Scale the centred
    # columns before forming the normal equations to avoid cancellation.
    coefficients=zeros(size(x,1),size(y,1))
    active=[j for j in 2:size(x,1) if any(!=(x[j,1]),view(x,j,:))]
    intercept=vec(mean(y,dims=2))
    if !isempty(active)
        z=x[active,:]
        centre=vec(mean(z,dims=2))
        z .-= centre
        scale=[norm(row) for row in eachrow(z)]
        z ./= scale
        # Seven days at four UTC starts and three outage lengths.
        penalty=sqrt(84/n)
        slopes=cholesky(Symmetric(z*z' + penalty*I))\(z*(y .- intercept)')
        slopes ./= scale
        coefficients[active,:].=slopes
        intercept .-= transpose(slopes)*centre
    end
    coefficients[1,:].=intercept
    return coefficients
end

function fit(d; available=AVAILABLE)
    DateTime(1998)<=available<=AVAILABLE || error("unavailable outage wind fit date")
    ids=findall(t->t+HORIZON+GUARD<minutes(available),d.times)
    nv=filter(i->all(isfinite,view(d.wind,:,i)),ids)
    np=filter(i->all(isfinite,view(d.pressure,:,i)),ids)
    speed=regression(d.X,d.wind,nv)
    press=regression(view(d.X,1:SF.OUTAGE_FEATURES,:),d.pressure,np)
    return SF.OutageWindModel(available,length(nv),length(np),sqrt(mean(d.squared_error[nv])),
                              speed[:,1],Tuple(eachcol(press));trend=speed[:,2])
end

function run(args=ARGS)
    length(args)==1 || error("expected one output directory")
    archive_choice()===:virtual_l1 || error("fit the reference model on the virtual L1 archive")
    BLAS.set_num_threads(1)
    m=fit(samples(STORE))
    text=SF.outage_wind_record(m.available,m.speed_rows,m.pressure_rows,m.speed_rmse,m.speed,m.pressure,m.trend)
    InputStore.publish(only(args),FORECAST_FILE=>collect(codeunits(text*m.checksum*"\n")))
    saved=SF.load_outage_wind_model(joinpath(only(args),FORECAST_FILE))
    saved.checksum==m.checksum || error("outage wind fit changed during publication")
    println((;m.available,m.speed_rows,m.pressure_rows,m.checksum))
end
end
abspath(PROGRAM_FILE)==@__FILE__() && OutageWindFit.run()
