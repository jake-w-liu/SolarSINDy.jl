# The fit uses the logarithm of depth in nT. Columns 2 and 19 are fixed at 1
# in both current forms. Version 2 also estimates columns 20 and 21.
const OTHER = (:yearly_field,:season,:state,:field,:wind_speed,:recurrence,:electric_field)
const SIZE = (:margin,:ions,:fresh,:fresh_speed,:yearly_field,:soon,:soon_field)
const WEIGHTS = (;random=1/12,catalogue=1/6,realtime=1/6)
const PENALTY = [0.;fill(3.,7);0.;0.;3.;0.;0.;0.;ones(7);0.]
function active(version)
    version in ("2","2.1") || error("fit requires version 2 or 2.1")
    setdiff(1:22, version=="2" ? [2,19] : [2,19,20,21])
end
function initial()
    p = zeros(22)
    p[[1,2,9,10,12,13,14,19,22]] .= (log(28.),1.,.6,log(26.),1.6,-.2,log(30.),1.,1.1)
    p
end

struct Driver
    reach::Float64
    inside::Float64
    x::NTuple{7,Float64}
end
struct Observation
    u::Float64
    seen::Bool
    weight::Float64
    duration::Float64
    other::NTuple{7,Float64}
    progress::Float64
    drivers::Vector{Driver}
end
function design(w::Window,weight=1.; version="2.1",down=false,live=false)
    t,a,b,s = w.t,w.opens,w.closes,w.state
    all(isfinite,(t,a,b,w.season,weight)) && t<=a<b && weight>0 || error("bad window")
    memory = exp(-(a-t)/24)
    annual = log(known(s.yearly_field,5.5)/5.5)
    field = known(s.field,5.)
    legacy = version=="1"
    bent = (legacy && !live) || field<=20 ? field : 20+30*(1-exp(-(field-20)/30))
    first = legacy ? log((known(s.storm_share,.03)+.005)/.03) : annual
    v = (first,w.season,memory,(bent-5)/5*memory,(known(s.speed,420.)-420)/100*memory,
         known(w.recurrence)/20,log1p(max(known(s.electric),0)/.5)*memory)
    progress = log(max(known(w.in_progress,15.),10)/25)
    drivers = Driver[]
    for c in w.clouds
        margin = clamp(c.margin,-40,40)/20
        speed = log(c.speed/600)
        fresh = exp(-max(c.age,0)/24)
        if !c.run && (c.age<24 || down)
            reach = -.17+1.88margin-.97max(margin,0)+1.14log(max(c.speed,50)/600)
        else
            reach = -2.28+1.17margin-.27max(margin,0)+2.18c.hit+.82(c.run && !c.hit)+.34(c.glancing && c.hit)+.92speed
        end
        y = arrival(c.arrival_speed,c.arrival_run)
        inside = max(logistic((b-y-6)/8.5)-logistic((a-y-10)/8.5),0.)
        x = (clamp(margin,-1.,1.),clamp(known(s.ions,-.6)+.6,-.7,4.),fresh,speed*fresh,
             annual,memory,log(max(field,1.)/6)*memory)
        all(isfinite,(reach,inside,x...)) || error("invalid CME features")
        push!(drivers,Driver(reach,inside,x))
    end
    all(isfinite,(v...,progress)) || error("invalid state inputs")
    Observation(log(max(w.depth,20.)),w.depth>20,weight,(b-a)/36,v,progress,drivers)
end
function training(data,stop; version="2.1")
    stop>=CHOICES || error("the chosen model used data through 2022")
    d = Observation[]
    for k in keys(WEIGHTS)
        n = length(d)
        for w in data[k]
            w.closes<stop && isfinite(w.depth) && push!(d,design(w,WEIGHTS[k];version))
        end
        length(d)>n || error("no $k training windows")
    end
    d
end
linear(p,k,v) = p[k]+sum(i->p[k+i]*v[i],1:7)
function odds(p,d::Observation,depths=DEPTHS)
    mo = linear(p,1,d.other)
    mp = p[10]+p[11]*d.progress
    ko,kp,kc = exp(p[9]),exp(p[12]),exp(p[22])
    map(depths) do depth
        u = log(depth)
        eo = expm1(clamp(.6*(u-mo),-30.,30.))/.6
        q = d.duration*log(logistic(ko*eo)) + log(logistic(kp*(u-mp)))
        for c in d.drivers
            portion = c.inside*logistic(c.reach+p[13])
            q += log1p(-portion*(1-logistic(kc*(u-linear(p,14,c.x)))))
        end
        -expm1(q)
    end
end
function derivative!(g,p,obs,free)
    # F is the product of the quiet probabilities of all potential causes.
    # Below 20 nT the likelihood is F(20). Else it is F times dlog(F)/du.
    g .= PENALTY .* p
    loss = dot(g,p)/2
    ko,kp,kc = exp(p[9]),exp(p[12]),exp(p[22])
    all(isfinite,(ko,kp,kc)) || return Inf
    for d in obs
        u,x,wt = d.u,d.duration,d.weight
        so = exp(clamp(.6*(u-linear(p,1,d.other)),-30.,30.))
        eo,ep = (so-1)/.6,u-(p[10]+p[11]*d.progress)
        o,r = logistic(ko*eo),logistic(kp*ep)
        l = x*log(o)+log(r)
        h = x*ko*(1-o)*so+kp*(1-r)
        for c in d.drivers
            f = logistic(kc*(u-linear(p,14,c.x)))
            w = c.inside*logistic(c.reach+p[13])
            factor = 1-w*(1-f)
            factor>0 || return Inf
            l += log(factor)
            h += w*kc*f*(1-f)/factor
        end
        d.seen && h<=0 && return Inf
        loss -= wt*(l+(d.seen ? log(h) : 0.))
        invh = d.seen ? inv(h) : 0.
        qo = wt*x*(1-o)*ko*so*(-1+invh*(ko*o*so-.6))
        g[1] -= qo
        for j in 1:7
            g[1+j] -= d.other[j]*qo
        end
        g[9] -= wt*x*ko*(1-o)*(eo+invh*so*(1-ko*eo*o))
        qp = wt*(1-r)*kp*(-1+invh*kp*r)
        g[10] -= qp
        g[11] -= qp*d.progress
        g[12] -= wt*kp*(1-r)*(ep+invh*(1-kp*ep*r))
        for c in d.drivers
            ec = u-linear(p,14,c.x)
            f,reach = logistic(kc*ec),logistic(c.reach+p[13])
            w = c.inside*reach
            q = f*(1-f)
            factor = 1-w*(1-f)
            dw = -(1-f)/factor + invh*kc*q/factor^2
            df = w/factor + invh*w*kc*((1-2f)/factor-q*w/factor^2)
            g[13] -= wt*dw*w*(1-reach)
            grad = wt*kc*q*df
            g[14] += grad
            for j in 1:7
                g[14+j] += grad*c.x[j]
            end
            g[22] -= wt*kc*q*(ec*df+invh*w/factor)
        end
    end
    for j in eachindex(g)
        j in free || (g[j] = 0)
    end
    loss
end
function curvature(p,d,free)
    h = zeros(length(free),length(free))
    a,b = similar(p),similar(p)
    for (k,j) in pairs(free)
        q = copy(p)
        q[j] += 1e-4
        derivative!(a,q,d,free)
        q[j] = p[j]-1e-4
        derivative!(b,q,d,free)
        h[:,k] = (a[free]-b[free])/2e-4
    end
    Symmetric((h+h')/2)
end

# BFGS with backtracking on the free coefficients. Curvature and an independent
# Newton displacement check guard against stopping on a nearly flat direction.
function fit(d; start=initial(),version="2.1",maxiter=600)
    free = active(version)
    !isempty(d) && all(r->isfinite(r.u),d) || error("empty or nonfinite training responses")
    p = copy(start)
    length(p)==22 && all(isfinite,p) && p[2]==p[19]==1. || error("invalid fit parameters")
    version=="2.1" && !all(iszero,p[20:21]) && error("wrong fit version")
    g = similar(p)
    value = derivative!(g,p,d,free)
    isfinite(value) || error("nonfinite starting likelihood")
    B = Matrix{Float64}(I,length(p),length(p))
    converged = false
    for _ in 1:maxiter
        if norm(g,Inf) < 1e-4
            converged = true
            break
        end
        step = -(B*g)
        slope = dot(step,g)
        slope < 0 || error("no descent direction")
        step_scale = min(1.,2/norm(step,Inf))
        accepted = false
        trial = similar(g)
        while step_scale >= 1e-14
            q = p+step_scale*step
            val = derivative!(trial,q,d,free)
            if isfinite(val) && all(isfinite,trial) && val <= value+1e-4*step_scale*slope
                delta,y = q-p,trial-g
                denom = dot(delta,y)
                if denom>1e-15
                    A = I-delta*y'/denom
                    B = A*B*A' + delta*delta'/denom
                end
                value,p = val,q
                g .= trial
                accepted = true
                break
            end
            step_scale /= 2
        end
        if !accepted
            converged = norm(g,Inf)<1e-3
            break
        end
    end
    converged || error("likelihood optimization did not converge, gradient $(norm(g,Inf))")
    H = cholesky(curvature(p,d,free))
    se = zeros(length(p))
    se[free] = sqrt.(diag(inv(H)))
    distance = maximum(abs.((H \ g[free])./se[free]))
    isfinite(distance) && distance<=.1 || error("fit is $distance standard errors from stationarity")
    (;p,se,distance,value)
end
