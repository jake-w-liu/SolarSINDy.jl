"""
Offline station-only sensitivity. Raw minutes begin at 00 UTC on 1 January 2012.
No displayed monthly offsets, Dst4 values, or deployed parameter file enter this model.
"""
module StationSeries
using Dates, LinearAlgebra, Statistics, SHA
include(joinpath(@__DIR__,"..","..","src","dst_now","DstNow.jl"))

const STATIONS = ("HON","SJG","GUA","TUC","KAK","GUI","HYB")
const LATITUDES = (21.6,27.9,5.6,39.7,27.4,33.6,8.1)
const SCALE = cosd.(LATITUDES)
const LAGS = (2,2,2,2,12,12,12)
const FIRST = 24Dates.value(Date(2012)-Date(1995))
const NHOURS = 24Dates.value(Date(2020)-Date(2012))
const TRAIN_END = 24Dates.value(Date(2014)-Date(2012))
const EMBARGO = 168
const LABELS = TRAIN_END - EMBARGO
const DIM = 5(length(STATIONS)+1)
const MIN_FIT = 720

# A file has one station per column and one minute per row. Only the seven
# physical stations are read. There is no Dst4 input even if column 8 is set.
struct Bins
    full::Matrix{Float32}
    part::Matrix{Float32}
    quiet::Matrix{Float32}
end

include("station_baseline.jl")

function station_bins!(full,part,raw)
    length(raw)==5length(full)==5length(part) || throw(DimensionMismatch())
    a = Vector{Float64}(undef,5)
    for b in eachindex(full)
        n = 0
        for m in 1:5
            x = raw[5(b-1)+m]
            isfinite(x) && 0 < x < 100_000 && (a[n+=1]=x)
            m==3 && (part[b] = n==3 ? partialsort!(@view(a[1:3]),2) : NaN32)
        end
        full[b] = n>=3 ? median!(@view(a[1:n])) : NaN32
    end
end

# Upper quartile of the same UTC hour on the preceding 25 days. Completing
# at least 9 bins per hour and 12 such days prevents a sparse baseline.
function quiet_curve(full)
    n,bins = size(full)
    n==length(STATIONS) && bins%12==0 || throw(DimensionMismatch())
    hours = bins÷12
    curve = fill(NaN32,n,hours)
    values = fill(NaN,hours)
    work = zeros(25)
    for s in 1:n
        for h in 1:hours
            m = 0
            total = 0.
            for i in 12h-11:12h
                x = full[s,i]
                if isfinite(x)
                    total += x
                    m += 1
                end
            end
            values[h] = m>=9 ? total/m : NaN
            count = 0
            for k in h-24:-24:max(1,h-25*24)
                isfinite(values[k]) && (work[count+=1]=values[k])
            end
            count>=12 && (curve[s,h] = partialsort!(@view(work[1:count]),cld(3count,4)))
        end
    end
    return curve
end

function read_bins(folder; digests=nothing)
    Tuple(split(strip(read(joinpath(folder,"minutes.txt"),String)))) == STATIONS ||
        error("expected the seven stations in minutes.txt order")
    path = joinpath(folder,"minutes.f32")
    filesize(path)==8*60NHOURS*sizeof(Float32) ||
        error("expected 2012–2019 raw station minutes from stations-dev")
    full = fill(NaN32,length(STATIONS),12NHOURS)
    part = similar(full)
    raw = Vector{Float32}(undef,60NHOURS)
    open(path) do io
        for s in eachindex(STATIONS)
            read!(io,raw)
            isnothing(digests) || (digests[STATIONS[s]]=bytes2hex(sha256(reinterpret(UInt8,raw))))
            station_bins!(@view(full[s,:]),@view(part[s,:]),raw)
        end
    end
    return Bins(full,part,quiet_curve(full))
end

function training_labels(folder)
    first = parse(Int,strip(read(joinpath(folder,"history.bin"),String)))
    -1_000_000 <= first <= FIRST || error("archive does not cover the station fit")
    path = joinpath(folder,"10.f64")
    start = (FIRST-first)*sizeof(Float64)
    filesize(path)%8==0 && filesize(path)>=start+LABELS*sizeof(Float64) || error("incomplete Dst training data")
    open(path) do io
        seek(io,start)
        return read!(io,Vector{Float64}(undef,LABELS))
    end
end

struct Scratch
    z::Vector{Float64}
    buf::Vector{Float64}
    mad::Vector{Float64}
    features::Vector{Float64}
end
Scratch() = Scratch(zeros(7),zeros(7),zeros(7),zeros(DIM))

# b is one based. Bin b ends at minute 5b, so at age 0 a station with
# two minutes of delay has supplied just the first three observations.
function features!(w,data,b,age)
    h = cld(b,12)
    n = 0
    for s in eachindex(STATIONS)
        visible = 5+age-LAGS[s]
        v = visible>=5 ? data.full[s,b] : visible>=3 ? data.part[s,b] : NaN32
        z = (Float64(v)-data.quiet[s,h])/SCALE[s]
        if isfinite(z) && abs(z)<=2000
            w.z[s]=z
            n+=1
        else
            w.z[s]=NaN
        end
    end
    n>=3 || return NaN
    center = DstNow.nanmedian(w.z,w.buf)
    for s in eachindex(STATIONS)
        w.mad[s]=abs(w.z[s]-center)
    end
    spread = 4 * DstNow.nanmedian(w.mad,w.buf)
    c = DstNow.harmonics((mod(b-1,288)+.5)/12)
    for k in 1:5
        w.features[k] = c[k]
    end
    # Missing stations contribute zero deviation. A shared displacement
    # leaves all regressors fixed and passes through the median with gain one.
    for s in eachindex(STATIONS)
        diff = isfinite(w.z[s]) ? clamp(w.z[s]-center,-spread,spread) : 0.
        for k in 1:5
            w.features[5s+k] = c[k]*diff
        end
    end
    return center
end

# The design for a completed hour uses the receipt cutoff at that hour's end.
function design(data,n; offsets=nothing)
    check_offsets(offsets,cld(n,24))
    x = fill(NaN,DIM,n)
    center = fill(NaN,n)
    w = Scratch()
    for h in 1:n
        total,count=0.,0
        a = @view x[:,h]
        fill!(a,0.)
        for b in 12h-11:12h
            v = features!(w,data,b,5(12h-b))
            isfinite(v) || continue
            a .+= w.features
            total += v
            count += 1
        end
        if count>=9
            center[h]=total/count
            isnothing(offsets) || (center[h]+=offsets[cld(h,24)])
            a ./= count
        end
    end
    return (;x,center)
end

struct Fit
    coef::Vector{Float64}
    sd::Float64
    n::Int
end

function solve(A,b,yy,n)
    # One percent shrinkage in each column's natural units. A floor
    # keeps an unobserved station's zero column identifiable.
    M = A + 0.01 * Diagonal(max.(diag(A),1.))
    β = cholesky(Symmetric(M)) \ b
    sse = yy-2dot(β,b)+dot(β,A*β)
    sd = sqrt(max(0.,sse)/(n-length(β)))
    isfinite(sd) && all(isfinite,β) || error("invalid station fit")
    return Fit(β,sd,n)
end

# Freeze before 2014. During training only earlier days with an additional
# seven-day embargo contribute to that day's estimate.
function plans(d,y,days;columns=DIM)
    size(d.x)==(DIM,length(y)) && length(d.center)==length(y)==LABELS ||
        error("expected station labels through the pre-2014 cutoff")
    A,b=zeros(columns,columns),zeros(columns)
    yy,n,next=0.,0,1
    fits = Union{Fit,Nothing}[]
    current=nothing
    for day in 0:days-1
        stop = min(24day-EMBARGO,LABELS)
        if next<=stop
            for i in next:stop
                residual = y[i]-d.center[i]
                isfinite(residual) && -2000<=y[i]<=100 || continue
                a = @view d.x[1:columns,i]
                BLAS.ger!(1.,a,a,A)
                b .+= residual .* a
                yy += residual^2
                n += 1
            end
            n>=MIN_FIT && (current=solve(A,b,yy,n))
            next=stop+1
        end
        push!(fits,current)
    end
    return fits
end

# Age 15 represents all older bins. A model change at midnight applies
# to bins beginning that day, never retroactively to the previous day.
function index_grid(data,fits; offsets=nothing)
    n=size(data.full,2)
    check_offsets(offsets,cld(n,288))
    grid = fill(NaN32,4,n)
    w=Scratch()
    for b in 1:n
        model=fits[cld(b,288)]
        isnothing(model) && continue
        for i in 1:4
            v=features!(w,data,b,5(i-1))
            isfinite(v) || continue
            isnothing(offsets) || (v+=offsets[cld(b,288)])
            grid[i,b]=v+dot(w.features,model.coef)
        end
    end
    return grid
end

function estimate!(out,grid,fits,moment)
    # The first 12 outputs describe the last full hour. In a 26-vector
    # the next 12 are the running hour, strictly up to this issue.
    length(out) in (14,26) && moment%5==0 || error("invalid station issue")
    fill!(out,NaN32)
    tick = moment÷5-12FIRST
    12<=tick<size(grid,2) || return
    endbin=12fld(tick,12)
    model=fits[cld(endbin,288)]
    isnothing(model) && return
    count,total=0,0.
    for j in 1:length(out)-2
        b=endbin-12+j
        b<=tick || break
        x=grid[1+min(tick-b,3),b]
        out[j]=x
        if j<=12 && isfinite(x)
            count+=1
            total+=x
        end
    end
    if count>=9
        out[end-1]=total/count
        out[end]=model.sd
    else
        fill!(out,NaN32)
    end
    return nothing
end
end
