# File identities for the optional upstream sensitivity. Use distinct
# names so a lost receipt never turns a station experiment into DstNow.
module StationReceipt
using Dates, SHA, TOML
import ..InputStore

const RECORD = "station_harmonic.toml"
const TARGET = "targets_harmonic.sha256"
const STARTS = ("start_values.f32","start_rows.f32","start_rows.i64","start_late.f32")
const SHOWN = ("shown_early.f64","shown_late.f64")
suffix(k) = replace(k,"."=>"_harmonic.")
const FIRST = 24Dates.value(Date(2012)-Date(1995))
const HOURS = 24Dates.value(Date(2020)-Date(1995))
const STOP = 24Dates.value(Date(2014)-Date(1995))-168
const STATIONS = ("HON","SJG","GUA","TUC","KAK","GUI","HYB")

function harmonic()
    name = get(ENV,"STORM_STATION_MODE","dstnow")
    name in ("dstnow","harmonic") || error("expected STORM_STATION_MODE=dstnow or harmonic")
    name=="harmonic" && get(ENV,"STORM_ALLOW_POST2019","0")=="1" &&
        error("station sensitivity requires sealed later data")
    return name=="harmonic"
end

starts(active=harmonic()) = active ? suffix.(STARTS) : STARTS
shown(active=harmonic()) = active ? suffix.(SHOWN) : SHOWN
digest(path) = bytes2hex(open(sha256,path))
validhash(x) = x isa String && occursin(r"\A[0-9a-f]{64}\z",x)
regular(path) = isfile(path) && !islink(path)
exists(folder,name) = InputStore.exists(joinpath(folder,name))

function check(real,display)
    active = harmonic()
    any(k -> exists(real,k), starts(!active)) && error("wrong station start files in $real")
    any(k -> exists(display,k), shown(!active)) && error("wrong station display files in $display")
    if !active
        exists(real,RECORD) && error("the station sensitivity requires STORM_STATION_MODE=harmonic")
        return nothing
    end
    foreach(InputStore.ready,(real,display))
    isdir(real) && isdir(display) && !samefile(real,display) ||
        error("expected separate station and display stores")
    path = joinpath(real,RECORD)
    regular(path) && filesize(path)<=16_384 || error("missing or invalid station receipt")
    raw = read(path,String)
    r = TOML.parse(raw)
    r["version"]==1 && r["mode"]=="station_harmonic" &&
        r["training_stop_exclusive"]==STOP && r["embargo_hours"]==168 &&
        r["target"]=="archive_from_first_station_hour" &&
        r["delays_minutes"]==[2,2,2,2,12,12,12] &&
        FIRST<r["first_hour"]<STOP &&
        720<=r["training_hours"]<=STOP-FIRST &&
        isfinite(r["training_sd_nt"]) && r["training_sd_nt"]>=0 &&
        length(r["coefficients"])==40 && all(isfinite,r["coefficients"]) &&
        validhash(r["training_dst_sha256"]) && all(k -> validhash(r["station_sha256"][k]),STATIONS) ||
        error("invalid station calibration or receipt clock")
    hashes = r["output_sha256"]
    length(hashes)==6 || error("wrong number of station files")
    for (folder,group) in ((real,starts(true)),(display,shown(true))), name in group
        file = joinpath(folder,name)
        regular(file) && digest(file)==get(hashes,name,nothing) ||
            error("missing or changed station sensitivity file $name")
    end
    return (;first=r["first_hour"],hash=bytes2hex(sha256(raw)),hashes,labels=r["training_dst_sha256"])
end

# A table built on the displayed target cannot be used to fit the station
# sensitivity. Bind its target bytes and the pair of inputs to a receipt.
function target_hash(record,hash,archive)
    # Only the 1995–2019 part of each source column supplies labels.
    # Archive padding before 1995 can differ between two valid archives.
    InputStore.ready(archive)
    origin = joinpath(archive,"history.bin")
    regular(origin) && filesize(origin)<=32 || error("missing archive start")
    first = parse(Int,strip(read(origin,String)))
    -1_000_000 <= first <= 0 || error("invalid archive span")
    function prefix(name,offset,n)
        path = joinpath(archive,name)
        regular(path) && filesize(path)%8==0 && filesize(path)>=8(offset+n) ||
            error("invalid station target source $path")
        open(path) do io
            seek(io,8offset)
            read!(io,Vector{UInt8}(undef,8n))
        end
    end
    dst = prefix("10.f64",-first,HOURS)
    bytes2hex(sha256(@view dst[8FIRST+1:8STOP]))==record.labels ||
        error("archive Dst differs from the station calibration")
    index = prefix("9.f64",0,12HOURS)
    return join((record.hash,hash,bytes2hex(sha256(dst)),bytes2hex(sha256(index)))," ") * "\n"
end

function target_marker(real,display,table,y,archive)
    record = check(real,display)
    if isnothing(record)
        exists(table,TARGET) && error("station targets in the standard table")
        return ()
    end
    return (TARGET=>target_hash(record,bytes2hex(sha256(reinterpret(UInt8,vec(y)))),archive),)
end

function check_table(record,table,archive)
    file = joinpath(table,TARGET)
    if isnothing(record)
        exists(table,TARGET) && error("station targets in the standard table")
        return nothing
    end
    InputStore.ready(table)
    target = joinpath(table,"targets.f32")
    regular(file) && filesize(file)<=512 && regular(target) &&
        read(file,String)==target_hash(record,digest(target),archive) ||
        error("rebuild the targets for the selected station experiment")
    return nothing
end

function verify(training,real,display,table,archive)
    active = harmonic()
    recorded = get(get(training,"policy",Dict()),"STORM_STATION_MODE","dstnow")
    recorded==(active ? "harmonic" : "dstnow") || error("wrong station mode for this run")
    inputs = training["files"]
    matches(name) = [v for (k,v) in inputs if last(split(k,('/','\\')))==name]
    record = check(real,display)
    check_table(record,table,archive)
    if !active
        all(k -> isempty(matches(k)),(RECORD,TARGET,starts(true)...,shown(true)...)) ||
            error("station inputs in a standard run")
        return nothing
    end
    for (file,hash) in (RECORD=>record.hash,TARGET=>digest(joinpath(table,TARGET)),
                        "targets.f32"=>digest(joinpath(table,"targets.f32")),pairs(record.hashes)...)
        matches(file)==[hash] || error("missing, ambiguous, or changed station input $file")
    end
    return nothing
end
end
