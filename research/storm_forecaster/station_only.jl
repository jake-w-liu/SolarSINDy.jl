"""
Create a separate, development-only station sensitivity. Use a fresh folder.
The input archive supplies the training Dst through the 2013 embargo only.
The two display files supply the pre-station fallback prefix only.
"""
module StationOnly
using SHA, TOML
include("build_table_core.jl")
include("table_rows.jl")
include("received_view.jl")
include("station_series.jl")
const S = StationSeries
digest_array(x) = bytes2hex(sha256(reinterpret(UInt8,vec(x))))

function starts(grid,plans,rows)
    # Keep the row and hour indices of start_values.jl. Empty columns
    # preserve identities without evaluating any issue after 2019.
    E = fill(NaN32,14,24*11680)
    for h in S.FIRST:FIRST_TEST_HOUR-2
        S.estimate!(@view(E[:,h+1]),grid,plans,60(h+1))
    end
    moments = row_moments(rows)
    before = late_columns(moments)
    R = fill(NaN32,26,size(moments,2))
    L = fill(NaN32,14,before[end])
    for r in rows
        r.estimate>0 && r.issue<60FIRST_TEST_HOUR || continue
        r.kind in (TableRows.index_lost,TableRows.no_index) && continue
        S.estimate!(@view(R[:,r.estimate]),grid,plans,r.moment)
        # Without a quick-look feed the station observation for each
        # completed hour is identical under every page delay.
        for (k,h) in enumerate(hours_without_page(r.moment,r.late))
            L[:,before[r.estimate]+k] .= @view E[:,h+1]
        end
    end
    return (;hourly=E, rows=R, late=L, moments)
end

function prior_display(folder,name,first)
    x = fill(NaN,FIRST_TEST_HOUR)
    open(joinpath(folder,name)) do io
        read!(io,@view x[1:first])
    end
    any(isinf,x) && error("invalid pre-station display")
    return x
end

function observations(stations,archive; secular::Bool=false)
    digests = Dict{String,String}()
    data = S.read_bins(stations;digests)
    y = S.training_labels(archive)
    offsets = secular ? S.secular_offsets(data) : nothing
    design = S.design(data,S.LABELS;offsets)
    fits = S.plans(design,y,S.NHOURS÷24)
    isnothing(last(fits)) && error("not enough training labels or station coverage")
    return (;grid=S.index_grid(data,fits;offsets),fits,digests,labels=digest_array(y))
end

function build(stations,archive,display,out; secular::Bool=false)
    allow_post2019() && error("station sensitivity requires sealed later data")
    all(isdir,(stations,archive,display)) || error("expected station, archive and display folders")
    foreach(InputStore.ready,(stations,archive,display))
    InputStore.exists(out) && error("use a new station output folder")
    sizes = [filesize(joinpath(display,name)) for name in StationReceipt.SHOWN]
    sizes[1]==sizes[2] && sizes[1]%8==0 || error("unequal or partial display inputs")
    obs = observations(stations,archive;secular)
    rows = [r for r in table_rows() if r.estimate>0]
    e = starts(obs.grid,obs.fits,rows)
    first_index = findfirst(isfinite,@view e.hourly[13,:])
    !isnothing(first_index) && S.FIRST<first_index<=S.FIRST+S.LABELS ||
        error("no coverage before 2014")
    first = first_index-1
    # NaN is the existing archive-target convention. From the first
    # station estimate on, predictors use station history instead.
    entries = ("start_values.f32"=>e.hourly,"start_rows.f32"=>e.rows,
               "start_rows.i64"=>e.moments,"start_late.f32"=>e.late,
               "shown_early.f64"=>prior_display(display,"shown_early.f64",first),
               "shown_late.f64"=>prior_display(display,"shown_late.f64",first))
    entries = map(p -> StationReceipt.suffix(p.first)=>p.second,entries)
    fit = last(obs.fits)
    receipt = Dict("target"=>"archive_from_first_station_hour",
                   "mode"=>"station_harmonic","version"=>1,"first_hour"=>first,
                   "training_stop_exclusive"=>S.FIRST+S.LABELS,"embargo_hours"=>S.EMBARGO,
                   "training_hours"=>fit.n,"training_sd_nt"=>fit.sd,"coefficients"=>fit.coef,
                   "delays_minutes"=>collect(S.LAGS),"station_sha256"=>obs.digests,
                   "training_dst_sha256"=>obs.labels,
                   "output_sha256"=>Dict(k=>digest_array(v) for (k,v) in entries))
    if secular
        receipt["mode"] = "station_secular"
        receipt["version"] = 2
    end
    io = IOBuffer()
    TOML.print(io,receipt;sorted=true)
    record = String(take!(io))
    # An exclusive root prevents two builders mixing their output.
    # Install the receipt last. A stopped writer leaves no usable pair.
    mkpath(dirname(abspath(out)))
    mkdir(out)
    InputStore.publish(joinpath(out,"shown"),entries[5:6]...;fresh=true)
    InputStore.publish(joinpath(out,"realtime"),entries[1:4]...,StationReceipt.RECORD=>record;fresh=true)
    println((;first,training_hours=fit.n,record_sha256=bytes2hex(sha256(record))))
    return nothing
end

function main(args)
    secular = !isempty(args) && first(args)=="--secular"
    paths = secular ? args[2:end] : args
    length(paths)==4 && !any(startswith("--"),paths) ||
        error("use station_only.jl [--secular] STATIONS_DEV ARCHIVE OLD_DISPLAY NEW_FOLDER")
    return build(paths...;secular)
end
end

abspath(PROGRAM_FILE)==@__FILE__() && StationOnly.main(ARGS)
