# Inputs of the 30-minute ground-rate forecast. The same functions serve the training extraction and the live system.
#
# Times are whole minutes. The forecast issued at minute I concerns the largest one-minute rate centred on I+1 ... I+30.
# Ground field: minute tag = centre of the averaging window; known through g = I - ground_delay.
# Solar wind: minute tag = start of the averaging window AT THE SPACECRAFT; known through w = I - wind_delay.
# Missing values are NaN. Every function is causal: it reads only indices up to g or w.

const STATIONS = ("BOU","BRW","BSL","CMO","DED","FRD","FRN","GUA","HON","NEW","SHU","SIT","SJG","TUC")
const GEO = Dict("BOU"=>(40.137,-105.237),"BRW"=>(71.322,-156.622),"BSL"=>(30.35,-89.635),"CMO"=>(64.874,-147.86),
    "DED"=>(70.355,-148.793),"FRD"=>(38.205,-77.373),"FRN"=>(37.091,-119.718),"GUA"=>(13.588,144.867),"HON"=>(21.316,-158.0),
    "NEW"=>(48.265,-117.122),"SHU"=>(55.348,-160.462),"SIT"=>(57.058,-135.325),"SJG"=>(18.113,-66.151),"TUC"=>(32.174,-110.733))
const GROUPS = (auroral=("BRW","DED","CMO","SIT"), middle=("SHU","NEW","BOU","FRD","FRN","TUC","BSL"), low=("GUA","HON","SJG"))
const POLE = (80.65, -72.68)                               # centred-dipole pole, IGRF-13 for 2020

"Dipole latitude and longitude [deg] of a geographic position."
function dipole_coordinates(lat, lon)
    a, b, p, q = deg2rad(lat), deg2rad(lon), deg2rad(POLE[1]), deg2rad(POLE[2])
    s = sin(a)*sin(p) + cos(a)*cos(p)*cos(b - q)
    y = cos(a)*sin(b - q); x = sin(p)*cos(a)*cos(b - q) - cos(p)*sin(a)
    return rad2deg(asin(clamp(s, -1, 1))), rad2deg(atan(y, x))
end

"Subsolar latitude and longitude [deg] for a UTC day of year and minute of day (accuracy 0.3 deg)."
function subsolar(doy, minute_of_day)
    g = 2pi/365.25*(doy - 1 + (minute_of_day - 720)/1440)
    dec = 0.006918 - 0.399912cos(g) + 0.070257sin(g) - 0.006758cos(2g) + 0.000907sin(2g) - 0.002697cos(3g) + 0.00148sin(3g)
    eot = 229.18*(0.000075 + 0.001868cos(g) - 0.032077sin(g) - 0.014615cos(2g) - 0.040849sin(2g))
    lon = -(minute_of_day + eot - 720)/4
    return rad2deg(dec), mod(lon + 180, 360) - 180
end
"Dipole local time [h] and dipole tilt [deg]; positive tilt = northern pole towards the Sun."
function magnetic_time(lat, lon, doy, minute_of_day)
    slat, slon = subsolar(doy, minute_of_day)
    _, mlon = dipole_coordinates(lat, lon); mlats, mlons = dipole_coordinates(slat, slon)
    return mod(12 + (mlon - mlons)/15, 24), mlats
end

# ---- solar wind ---------------------------------------------------------------------------------------------------
const RE_KM = 6371.2
const NOSE_RE = 14.0                                       # distance of the bow-shock nose used for the travel time
const SPEED_CARRY, DENSITY_CARRY = 180, 30                 # minutes a plasma value may be carried forward
const FIELD_CARRY = 4                                      # the same for the magnetic field (single missing minutes)
const PRESSURE_REFERENCE = 720                             # minutes of the running mean that scales the pressure
const DEFAULT_SPEED, DEFAULT_X = 420.0, 235.0
# The strongest shocks arrive inside radiation storms, and these blind the real-time plasma instrument: ACE then reports 280 to
# 295 km/s with a far too high temperature for hours, or nothing at all. Of the twelve strongest sudden impulses after quiet at middle
# and low latitudes in 2001-2024 five came without a usable speed, among them the two strongest. The magnetometer still sees such a
# shock: in fifteen cases with a field step of 8 nT or more the ground answered 10 to 59 (median 24) minutes after the step.
const SLOW, HOT, MEMORY = 300f0, 3f0, 60                   # a reading below SLOW km/s that is more than HOT times hotter than usual is false; after
const SLOW_BLINDED = 315f0                                 # three of them within MEMORY minutes every reading below SLOW_BLINDED is false
const BLIND_STEP = 8f0                                     # field step [nT] that counts as a shock while the speed behind it is unknown
const BLIND_SPEED, BLIND_CARRY = 850.0, 1440               # speed [km/s] assumed behind such a step until READINGS readings have come, at most for
const READINGS = 3                                         # BLIND_CARRY minutes; from then on the median of these readings holds for the minutes in between

"Speed and density without the false readings of a blinded instrument. Usual proton temperature [K] at low speed: 1000(0.031v - 5.1)^2."
function trusted_plasma(v, n, temperature)
    v = Float32.(v); n = Float32.(n); hot = falses(length(v)); recent = 0
    for i in eachindex(v)
        slow = isfinite(v[i]) && v[i] < SLOW
        hot[i] = slow && temperature[i] > HOT*1000*(0.031*v[i] - 5.1)^2                  # false for an unknown temperature
        recent += hot[i]; i > MEMORY && (recent -= hot[i-MEMORY])
        (hot[i] || (v[i] < SLOW_BLINDED && recent >= 3)) && (v[i] = NaN32; n[i] = NaN32)
    end
    return v, n
end

"Quantities derived minute by minute from the L1 record: travel time, coupling, pressure. Causal."
struct Wind
    bx::Vector{Float32}; by::Vector{Float32}; bz::Vector{Float32}; bt::Vector{Float32}
    v::Vector{Float32}; n::Vector{Float32}; tau::Vector{Float32}; phi::Vector{Float32}; p::Vector{Float32}; r::Vector{Float32}
    sb::Vector{Float32}; sv::Vector{Float32}; sp::Vector{Float32}; sn::Vector{Float32}; sq::Vector{Float32}      # steps between running medians; sq: of the square root of the pressure [nPa^0.5]
    age_v::Vector{Float32}; age_b::Vector{Float32}
    hidden::Vector{Bool}; since::Vector{Int}; tau2::Vector{Float32}; phi2::Vector{Float32}; v2::Vector{Float32}; dv2::Vector{Float32}    # minutes behind a front whose speed came later: index from which it is known, travel time, coupling, speed and its step with it
end
travel_time(W::Wind, m, w) = W.since[m] <= w ? W.tau2[m] : W.tau[m]       # as known at index w
coupling(W::Wind, m, w) = W.since[m] <= w ? W.phi2[m] : W.phi[m]
function bridge(a)
    b = Float32.(a); last = typemin(Int)
    for i in eachindex(b); isfinite(b[i]) ? (last = i) : (last > 0 && i - last <= FIELD_CARRY && (b[i] = a[last])); end
    return b
end
function Wind(bx, by, bz, bt, v, n, x, temperature)
    bx, by, bz, bt = bridge(bx), bridge(by), bridge(bz), bridge(bt); v, n = trusted_plasma(v, n, temperature); m = length(bz)
    sb = steps(bt); front = 0; seen = 0; fresh = falses(m)                               # last large field step, plasma readings since then, minutes with a recent reading
    waiting = Int[]; hidden = fill(false, m); since = fill(typemax(Int), m); tau2 = fill(NaN32, m); phi2 = fill(NaN32, m); v2 = fill(NaN32, m); dv2 = fill(NaN32, m); mean5 = fill(NaN, m)
    delay(speed, x) = max(x - NOSE_RE, 0.0)*RE_KM/(60*speed)
    newell(speed, y, z) = 1f-4*speed^(4f0/3)*hypot(y, z)^(2f0/3)*abs(sin(atan(y, z)/2))^(8f0/3)
    vf = fill(NaN32, m); nf = fill(NaN32, m); tau = fill(NaN32, m); phi = fill(NaN32, m); p = fill(NaN32, m)
    age_v = fill(NaN32, m); age_b = fill(NaN32, m); lastv = lastn = lastb = typemin(Int); lastx = DEFAULT_X; place = fill(DEFAULT_X, m)
    for i in 1:m
        isfinite(v[i]) && (lastv = i); isfinite(n[i]) && (lastn = i); isfinite(bz[i]) && (lastb = i); isfinite(x[i]) && (lastx = Float64(x[i]))
        lastv > 0 && i - lastv <= 1440 && (age_v[i] = i - lastv); lastb > 0 && i - lastb <= 1440 && (age_b[i] = i - lastb)
        seen += isfinite(v[i])
        if sb[i] >= BLIND_STEP && (front == 0 || i - front > 30)
            front = max(i - 1, 1); seen = sum(isfinite, view(v, front:i)); empty!(waiting)      # the front came two minutes ago; a reading of that minute may still show the wind before it
        end
        blind = front > 0 && seen < READINGS && i - front <= BLIND_CARRY
        if blind
            push!(waiting, i); hidden[i] = true
        elseif !isempty(waiting)
            if seen >= READINGS                            # the speed behind the front has become known at this minute
                speed = Float64(window_median(v, front, i, Float32[])); before = mean5[max(front - AFTER÷2, 1)]
                for k in waiting
                    since[k] = i; tau2[k] = delay(speed, place[k]); v2[k] = speed; dv2[k] = speed - before; isfinite(bz[k]) && isfinite(by[k]) && (phi2[k] = newell(Float32(speed), by[k], bz[k]))
                end
            end
            empty!(waiting)
        end
        fresh[i] = !blind && lastv > 0 && i - lastv < AFTER
        if blind                                           # neither the speed before the front nor the default speed fits
            speed = BLIND_SPEED
        elseif lastv > 0 && i - lastv <= SPEED_CARRY
            s = 0.0; c = 0
            for j in max(1, lastv - 4):lastv; isfinite(v[j]) && (s += v[j]; c += 1); end
            vf[i] = v[lastv]; speed = mean5[i] = s/c
        else
            speed = DEFAULT_SPEED
        end
        place[i] = lastx; tau[i] = delay(speed, lastx)
        lastn > 0 && i - lastn <= DENSITY_CARRY && (nf[i] = n[lastn])
        isfinite(vf[i]) && isfinite(nf[i]) && (p[i] = 1.6726f-6*max(nf[i], 0.05f0)*vf[i]^2)
        if isfinite(bz[i]) && isfinite(by[i])
            phi[i] = newell(isfinite(vf[i]) ? vf[i] : Float32(speed), by[i], bz[i])
        end
    end
    # Real-time densities are biased by up to a factor of two, and the bias changes over the years. Pressure therefore
    # enters only as the logarithm of its ratio to the mean logarithm of the preceding twelve hours.
    r = fill(NaN32, m); total = 0.0; count = 0; lp = log.(p)
    for i in 1:m
        count >= 60 && isfinite(lp[i]) && (r[i] = lp[i] - total/count)
        isfinite(lp[i]) && (total += lp[i]; count += 1)
        k = i - PRESSURE_REFERENCE; k >= 1 && isfinite(lp[k]) && (total -= lp[k]; count -= 1)
    end
    ln = log.(max.(nf, 0.05f0))
    recent(a) = (a[.!fresh] .= NaN32; a)                   # a value carried forward shows no step: without a reading in the last five minutes the step is unknown
    return Wind(bx, by, bz, bt, vf, nf, tau, phi, p, running_median(r), sb, recent(steps(vf)), recent(steps(lp)), recent(steps(ln)), recent(steps(sqrt.(p))), age_v, age_b,
        hidden, since, tau2, phi2, v2, dv2)
end

# Real-time values are noisy from minute to minute. Shocks are therefore sought as steps between medians: the last
# AFTER minutes against the BEFORE minutes that precede them.
const AFTER, BEFORE = 5, 10
function window_median(a, i, j, buffer)
    empty!(buffer); for k in max(1, i):j; isfinite(a[k]) && push!(buffer, a[k]); end
    n = length(buffer); n == 0 && return NaN32
    sort!(buffer); return isodd(n) ? buffer[(n+1) >> 1] : (buffer[n >> 1] + buffer[(n >> 1) + 1])/2
end
running_median(a) = (b = Float32[]; [window_median(a, i-AFTER+1, i, b) for i in eachindex(a)])
function steps(a)
    b = Float32[]; post = running_median(a)
    return [i > AFTER ? post[i] - window_median(a, i-AFTER-BEFORE+1, i-AFTER, b) : NaN32 for i in eachindex(a)]
end

const ARRIVAL_EDGES = (-360, -180, -90, -45, -20, -5, 5, 15, 25, 45, 75)       # minutes relative to the issue
const NW = length(ARRIVAL_EDGES) - 1
const TARGET_ARRIVAL = (-5, 28)                                               # arrivals that can act inside the target window
const LONG_LAG = 840
wind_names() = [["n_a$k" for k in 5:NW]; ["phi_a$k" for k in 1:NW]; ["bz_a$k" for k in 1:NW]; ["bmax_a$k" for k in 4:NW];
    ["rmax_a$k" for k in 4:NW]; ["known_t","phimax_t","phimean_t","bzmin_t","bzsd_t","bmax_t","rmax_t","jb_t","jv_t","jp_t","jn_t","tjump_t"];
    ["l_bz5","l_by5","l_bt5","l_v5","l_r5","l_phi5","l_bz30","l_phi30","l_bzsd30","l_phi60","l_bz60","l_bmax30","l_rmax30","l_jb30","l_jv30","l_jp30","l_lead","age_v","age_b"];
    ["phi_12h","v_12h"]; ["s_b","s_t","s_v","s_p","s_q","s_bz","s_vnew","s_age","p_b","p_t"]]
const SHOCK_ARRIVAL = (-8, 40)                                                # arrivals searched for the largest field step
const EARLIER_ARRIVAL = (-360, -8)
const SAME = 0.002f0                                       # steps [nT] closer than this are equal: the first one counts, not the rounding

nz(x) = isfinite(x) ? Float32(x) : NaN32

"Wind inputs for issue index `I`, with the L1 record known through index I - delay."
function wind_features!(out, W::Wind, I::Int, delay::Int)
    w = I - delay; fill!(out, NaN32)
    cnt = zeros(Int, NW); sphi = zeros(NW); cphi = zeros(Int, NW); sbz = zeros(NW); cbz = zeros(Int, NW)
    bm = fill(-Inf32, NW); pm = fill(-Inf32, NW)
    tk = 0; tphimax = -Inf32; tphi = 0.0; tcp = 0; tbzmin = Inf32; tb = 0.0; tb2 = 0.0; tcb = 0; tbm = -Inf32; tpm = -Inf32
    jb = jv = jp = jn = -Inf32; tj = NaN32; ph12 = 0.0; c12 = 0; v12 = 0.0; cv12 = 0
    for m in max(1, w - LONG_LAG):w
        a = Float32(m - I) + travel_time(W, m, w); phi = coupling(W, m, w)      # difference first: large indices would lose precision
        if a > -720
            isfinite(phi) && a <= 0 && (ph12 += phi; c12 += 1); isfinite(W.v[m]) && a <= 0 && (v12 += W.v[m]; cv12 += 1)
        end
        (a <= ARRIVAL_EDGES[1] || a > ARRIVAL_EDGES[end]) && continue
        k = 1; while a > ARRIVAL_EDGES[k+1]; k += 1; end
        hasb = isfinite(W.bz[m]); hasb && (cnt[k] += 1; sbz[k] += W.bz[m]; cbz[k] += 1)
        isfinite(phi) && (sphi[k] += phi; cphi[k] += 1)
        isfinite(W.bt[m]) && (bm[k] = max(bm[k], W.bt[m])); isfinite(W.r[m]) && (pm[k] = max(pm[k], W.r[m]))
        if TARGET_ARRIVAL[1] < a <= TARGET_ARRIVAL[2]
            hasb && (tk += 1; tbzmin = min(tbzmin, W.bz[m]); tb += W.bz[m]; tb2 += Float64(W.bz[m])^2; tcb += 1)
            isfinite(phi) && (tphimax = max(tphimax, phi); tphi += phi; tcp += 1)
            isfinite(W.bt[m]) && (tbm = max(tbm, W.bt[m])); isfinite(W.r[m]) && (tpm = max(tpm, W.r[m]))
            q = W.sb[m]; isfinite(q) && q > jb + SAME && (jb = q; tj = Float32(a))
            q = W.sv[m]; isfinite(q) && (jv = max(jv, q)); q = W.sp[m]; isfinite(q) && (jp = max(jp, q))
            q = W.sn[m]; isfinite(q) && (jn = max(jn, q))
        end
    end
    o = 0; put(x) = (o += 1; out[o] = nz(x))
    for k in 5:NW; put(cnt[k]); end
    for k in 1:NW; put(cphi[k] > 0 ? sphi[k]/cphi[k] : NaN); end
    for k in 1:NW; put(cbz[k] > 0 ? sbz[k]/cbz[k] : NaN); end
    for k in 4:NW; put(bm[k]); end
    for k in 4:NW; put(pm[k]); end
    put(tk); put(tphimax); put(tcp > 0 ? tphi/tcp : NaN); put(tbzmin); put(tcb > 2 ? sqrt(max(tb2/tcb - (tb/tcb)^2, 0)) : NaN)
    put(tbm); put(tpm); put(jb); put(jv); put(jp); put(jn); put(tj)
    phi_known = [m >= 1 ? coupling(W, m, w) : NaN32 for m in w-59:w]; phimean(n) = (z = filter(isfinite, view(phi_known, 61-n:60)); isempty(z) ? NaN : sum(Float64, z)/length(z))
    lagmean(a, n) = (s = 0.0; c = 0; for j in max(1, w-n+1):w; isfinite(a[j]) && (s += a[j]; c += 1); end; c > 0 ? s/c : NaN)
    lagmax(f, n) = (r = -Inf; for j in max(1, w-n+1):w; q = f(j); isfinite(q) && (r = max(r, q)); end; r)
    put(lagmean(W.bz, 5)); put(lagmean(W.by, 5)); put(lagmean(W.bt, 5)); put(lagmean(W.v, 5)); put(lagmean(W.r, 5)); put(phimean(5))
    bz30 = lagmean(W.bz, 30); put(bz30); put(phimean(30))
    s = 0.0; c = 0; for j in max(1, w-29):w; isfinite(W.bz[j]) && (s += (W.bz[j] - bz30)^2; c += 1); end; put(c > 2 ? sqrt(s/c) : NaN)
    put(phimean(60)); put(lagmean(W.bz, 60)); put(lagmax(j -> W.bt[j], 30)); put(lagmax(j -> W.r[j], 30))
    put(lagmax(j -> W.sb[j], 30)); put(lagmax(j -> W.sv[j], 30)); put(lagmax(j -> W.sp[j], 30))
    put(w >= 1 ? W.tau[w] - delay : NaN); put(w >= 1 ? W.age_v[w] : NaN); put(w >= 1 ? W.age_b[w] : NaN)
    put(c12 > 0 ? ph12/c12 : NaN); put(cv12 > 0 ? v12/cv12 : NaN)
    # Shock block. The largest field step that arrives around the target window, with the steps of speed and pressure at the
    # same moment: noisy densities elsewhere do not enter. Then the largest step that has arrived during the last six hours.
    best = 0; earlier = 0
    for m in max(1, w - LONG_LAG):w
        isfinite(W.sb[m]) || continue
        a = Float32(m - I) + travel_time(W, m, w)
        if SHOCK_ARRIVAL[1] < a <= SHOCK_ARRIVAL[2]; (best == 0 || W.sb[m] > W.sb[best] + SAME) && (best = m)
        elseif EARLIER_ARRIVAL[1] < a <= EARLIER_ARRIVAL[2]; (earlier == 0 || W.sb[m] > W.sb[earlier] + SAME) && (earlier = m); end
    end
    if best == 0
        for _ in 1:8; put(NaN); end
    else
        # The step of speed or pressure that belongs to the field step: the largest one of the next minutes, but only of medians with a reading from
        # behind the front. Values from before the front alone would say that nothing had changed.
        buffer = Float32[]; half = (window_median(W.bt, best-AFTER-BEFORE+1, best-AFTER, buffer) + window_median(W.bt, best-AFTER+1, best, buffer))/2
        front = best - AFTER÷2                              # the field passed half of its step at this minute
        while front > max(1, best - 9) && !(W.bt[front-1] <= half + SAME/2); front -= 1; end
        function behind(a, known)
            hidden = W.hidden[best]; hidden && W.since[best] > w && return NaN32
            r = hidden ? known : NaN32
            for j in max(1, best-3):min(w, best+6); isfinite(a[j]) && j - W.age_v[j] > front && !(r >= a[j]) && (r = a[j]); end
            return r
        end
        put(W.sb[best]); put(Float32(best - I) + travel_time(W, best, w)); put(behind(W.sv, W.dv2[best])); put(behind(W.sp, NaN32)); put(behind(W.sq, NaN32))
        z = 0.0; k = 0; for j in best:min(w, best+9); isfinite(W.bz[j]) && (z += W.bz[j]; k += 1); end
        put(k > 0 ? z/k : NaN); put(W.since[best] <= w ? W.v2[best] : W.v[best]); put(I - best)
    end
    put(earlier == 0 ? NaN : W.sb[earlier]); put(earlier == 0 ? NaN : Float32(earlier - I) + travel_time(W, earlier, w))
    o == length(out) || error("wind inputs: $o written, $(length(out)) expected")
    return out
end

# ---- ground -------------------------------------------------------------------------------------------------------
const MAX_WINDOWS = (3, 5, 10, 15, 30, 60, 120, 180, 360, 720, 1440)
const MEAN_WINDOWS = (10, 30, 60, 180, 720, 1440)
const CHANGES = (5, 10, 30, 60)
ground_names() = [["max$n" for n in MAX_WINDOWS]; ["mean$n" for n in MEAN_WINDOWS]; ["now","sd30","since"]; ["dx","dy","dh"];
    ["x$n" for n in CHANGES]; ["y$n" for n in CHANGES]; ["xr60","yr60","xr180","yr180"]]
l1(x) = isfinite(x) ? Float32(log1p(x)) : NaN32

"Own-station inputs from the rate series `d` and the field `x`, `y`, known through index `g`."
function ground_features!(out, d, x, y, g::Int, buffer)
    fill!(out, NaN32); o = 0; put(v) = (o += 1; out[o] = nz(v))
    mx = -Inf; s = 0.0; c = 0; q = 0; r = 0; means = zeros(6); nextmax = 1; nextmean = 1
    maxs = fill(NaN, 11); best = -Inf; since = NaN
    for lag in 0:1439
        k = g - lag
        if k >= 1 && isfinite(d[k])
            v = Float64(d[k]); mx = max(mx, v); s += v; c += 1
            lag < 60 && v > best && (best = v; since = lag)
        end
        if nextmax <= 11 && lag + 1 == MAX_WINDOWS[nextmax]; maxs[nextmax] = c > 0 ? mx : NaN; nextmax += 1; end
        if nextmean <= 6 && lag + 1 == MEAN_WINDOWS[nextmean]; means[nextmean] = c > 0 ? s/c : NaN; nextmean += 1; end
    end
    for v in maxs; put(l1(v)); end; for v in means; put(l1(v)); end
    put(g >= 1 ? l1(d[g]) : NaN)
    m30 = means[2]; s2 = 0.0; c2 = 0
    for k in max(1, g-29):g; isfinite(d[k]) && (s2 += (d[k] - m30)^2; c2 += 1); end
    put(c2 > 1 ? l1(sqrt(s2/(c2-1))) : NaN); put(since)
    # Field relative to the median of the last 24 h, taken every ten minutes.
    base = map((x, y)) do a
        empty!(buffer); for k in g:-10:g-1430; k >= 1 && isfinite(a[k]) && push!(buffer, a[k]); end
        length(buffer) < 24 ? NaN : (sort!(buffer); buffer[(length(buffer)+1) >> 1])
    end
    dx = g >= 1 ? x[g] - base[1] : NaN; dy = g >= 1 ? y[g] - base[2] : NaN
    put(dx); put(dy); put(hypot(dx, dy))
    for a in (x, y), n in CHANGES; put(g > n ? a[g] - a[g-n] : NaN); end
    for n in (60, 180), a in (x, y)
        lo = Inf; hi = -Inf; for k in max(1, g-n+1):g; isfinite(a[k]) && (lo = min(lo, a[k]); hi = max(hi, a[k])); end
        put(hi >= lo ? log1p(hi - lo) : NaN)
    end
    o == length(out) || error("ground inputs: $o written, $(length(out)) expected")
    return out
end

# ---- faults of the ground data ------------------------------------------------------------------------------------
# A step of the instrument or of the data processing is a large change at one station while that station was quiet and no comparable
# station moved. Limits: smallest change [nT within a minute], ratio to the station's own largest rate of the ten minutes before, ratio
# to the largest rate of the comparable stations in the same two minutes. One-minute values are filtered averages, so a step often
# fills two minutes, and a failing instrument jumps again and again. The first jump would then pass for activity of the station and
# hide the others. The station's own last minutes are therefore not looked at within AFTER_JUMP minutes after a jump, nor for a change
# that is `alone` times larger than at every comparable station; the latter condition also judges a change across a gap in the record.
# In 2001-2024 no real change at middle and low latitudes was more than 39 times larger than at the other stations.
const AFTER_JUMP = 30
const JUMP_AURORAL = (least=300f0, own=50f0, others=50f0, alone=Inf32)
const JUMP_ELSEWHERE = (least=6f0, own=20f0, others=10f0, alone=80f0)
"""
Minutes from `first` to `last` with an isolated jump of station `name`; `field[s] = (x, y)` [nT] and `rate[s]` [nT/min] of the stations on one
grid. A jump across a gap belongs to the first minute after it. Reads nothing after the minute itself.
"""
function isolated_jumps(field, rate, name, first::Int, last::Int)
    auroral = name in GROUPS.auroral; rule = auroral ? JUMP_AURORAL : JUMP_ELSEWHERE; r = rate[name]; found = Int[]
    peers = [s for s in keys(rate) if s != name && (auroral || !(s in GROUPS.auroral))]
    present(k) = isfinite(field[name][1][k]) && isfinite(field[name][2][k]); change(s, i, k) = Float32(hypot(field[s][1][k] - field[s][1][i], field[s][2][k] - field[s][2][i]))
    j = something(findlast(present, 1:max(first, 12)-1), 0)                               # last minute with data
    for k in max(first, 12):last
        present(k) || continue
        i = j; j = k; i == 0 && continue; gap = i < k - 1; c = gap ? change(name, i, k) : r[k]; c >= rule.least || continue
        before = -Inf32; for q in k-10:k-1; isfinite(r[q]) && (before = max(before, r[q])); end
        clear = (!gap && isfinite(before) && before < c/rule.own) || (!isempty(found) && k - found[end] <= AFTER_JUMP)
        known = 0; most = 0f0
        for s in peers
            a, b = gap ? (NaN32, change(s, i, k)) : (rate[s][k-1], rate[s][k]); (isfinite(a) || isfinite(b)) || continue
            known += 1; isfinite(a) && (most = max(most, a)); isfinite(b) && (most = max(most, b))
        end
        known >= 3 && most < c/(clear ? rule.others : rule.alone) && push!(found, k)
    end
    return found
end
"Take isolated jumps out of the record: the rate of that minute becomes missing, and the field before it is moved to the new level. Returns the minutes."
function remove_jumps!(x, y, d, jumps)
    for k in jumps
        i = findprev(q -> isfinite(x[q]) && isfinite(y[q]), eachindex(x), k - 1); a, b = x[k] - x[i], y[k] - y[i]
        x[1:i] .+= a; y[1:i] .+= b; d[k] = NaN32
    end
    return jumps
end

network_names() = [["$(g)_$(q)" for g in ("aur","mid","low") for q in ("max5","max10","max30","max60","med10")];
    ["ring","ring5","ring10","ring30","ring60","pulse5"]; ["jet_lo","jet_hi","jet_d10","jet_d30","jet_u10","jet_age"]]
const RING = ("GUA","HON","SJG"); const PULSE = ("GUA","HON","SJG","TUC","BSL","FRN")

"Inputs from the other stations. `G` holds the own-station inputs of all stations, one column each."
function network_features!(out, G, index, s::Int, buffer)
    o = 0; put(v) = (o += 1; out[o] = nz(v)); cm = (2, 3, 5, 6)                # rows of max5, max10, max30, max60
    for members in GROUPS
        for row in cm
            r = -Inf32; for name in members; j = get(index, name, 0); (j == 0 || j == s) && continue; v = G[row, j]; isfinite(v) && (r = max(r, v)); end
            put(r)
        end
        empty!(buffer); for name in members; j = get(index, name, 0); (j == 0 || j == s) && continue; v = G[3, j]; isfinite(v) && push!(buffer, v); end
        put(isempty(buffer) ? NaN : (sort!(buffer); (buffer[(length(buffer)+1) >> 1] + buffer[(length(buffer)+2) >> 1])/2))
    end
    # Mean northward disturbance at low latitude and its changes (rows dx, x5, x10, x30, x60).
    for row in (21, 24, 25, 26, 27)
        t = 0.0; c = 0; for name in RING; j = get(index, name, 0); j == 0 && continue; v = G[row, j]; isfinite(v) && (t += v; c += 1); end
        put(c > 0 ? t/c : NaN)
    end
    # Median five-minute northward change at low and middle latitude: a sudden commencement moves all of them together.
    empty!(buffer); for name in PULSE; j = get(index, name, 0); j == 0 && continue; v = G[24, j]; isfinite(v) && push!(buffer, v); end
    put(isempty(buffer) ? NaN : (sort!(buffer); (buffer[(length(buffer)+1) >> 1] + buffer[(length(buffer)+2) >> 1])/2))
    # Auroral electrojets: lowest and highest northward disturbance of the auroral stations (the own one included), their
    # largest fall and rise, and the shortest time since a station had its largest rate of the last hour.
    for (row, f) in ((21, min), (21, max), (25, min), (26, min), (25, max), (20, min))
        r = NaN32; for name in GROUPS.auroral; j = get(index, name, 0); j == 0 && continue; v = G[row, j]; isfinite(v) && (r = isfinite(r) ? f(r, v) : v); end
        put(r)
    end
    o == length(out) || error("network inputs: $o written, $(length(out)) expected")
    return out
end
site_names() = ["mlat","mlt","tilt","doy_s","doy_c","mlon"]
function site_features!(out, name, doy, minute_of_day)
    lat, lon = GEO[name]; mlat, mlon = dipole_coordinates(lat, lon)
    mlt, tilt = magnetic_time(lat, lon, doy, minute_of_day + 15)
    out[1] = mlat; out[2] = mlt; out[3] = tilt; out[4] = sin(2pi*doy/365.25); out[5] = cos(2pi*doy/365.25); out[6] = mlon
    return out
end
feature_names() = [ground_names(); network_names(); site_names(); wind_names()]
