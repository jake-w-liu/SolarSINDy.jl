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

function mode()
    name = get(ENV,"STORM_STATION_MODE","dstnow")
    name in ("dstnow","harmonic","secular") || error("expected STORM_STATION_MODE=dstnow, harmonic or secular")
    name!="dstnow" && get(ENV,"STORM_ALLOW_POST2019","0")=="1" &&
        error("station sensitivity requires sealed later data")
    return name
end

harmonic() = mode()!="dstnow"

starts(active=harmonic()) = active ? suffix.(STARTS) : STARTS
shown(active=harmonic()) = active ? suffix.(SHOWN) : SHOWN
digest(path) = bytes2hex(open(sha256,path))
validhash(x) = x isa String && occursin(r"\A[0-9a-f]{64}\z",x)
regular(path) = isfile(path) && !islink(path)
exists(folder,name) = InputStore.exists(joinpath(folder,name))

# In Julia true equals 1, and integer-valued floats compare equal to
# integer counts. Neither is a valid clock, sample count or schema version.
valid_number(x) = x isa Real && !(x isa Bool) && isfinite(x)
valid_integer(x) = x isa Integer && !(x isa Bool)

function calibration(r,selected)
    version,kind = selected=="secular" ? (2,"station_secular") : (1,"station_harmonic")
    integer_keys = ("version","first_hour","training_stop_exclusive","embargo_hours","training_hours")
    all(k->valid_integer(get(r,k,nothing)),integer_keys) || return false
    delays = get(r,"delays_minutes",nothing)
    weights = get(r,"coefficients",nothing)
    stations = get(r,"station_sha256",nothing)
    sd = get(r,"training_sd_nt",nothing)
    return r["version"]==version && get(r,"mode",nothing)==kind &&
        r["training_stop_exclusive"]==STOP && r["embargo_hours"]==168 &&
        get(r,"target",nothing)=="archive_from_first_station_hour" &&
        delays isa Vector && all(valid_integer,delays) && delays==[2,2,2,2,12,12,12] &&
        FIRST<r["first_hour"]<STOP &&
        720<=r["training_hours"]<=STOP-FIRST &&
        valid_number(sd) && sd>=0 &&
        weights isa Vector && length(weights)==40 && all(valid_number,weights) &&
        validhash(get(r,"training_dst_sha256",nothing)) &&
        stations isa AbstractDict && length(stations)==length(STATIONS) &&
        all(k->validhash(get(stations,k,nothing)),STATIONS)
end

function check(real,display)
    selected = mode()
    active = selected!="dstnow"
    any(k -> exists(real,k), starts(!active)) && error("wrong station start files in $real")
    any(k -> exists(display,k), shown(!active)) && error("wrong station display files in $display")
    if !active
        exists(real,RECORD) && error("the station sensitivity requires STORM_STATION_MODE=harmonic or secular")
        return nothing
    end
    foreach(InputStore.ready,(real,display))
    isdir(real) && isdir(display) && !samefile(real,display) ||
        error("expected separate station and display stores")
    path = joinpath(real,RECORD)
    regular(path) && filesize(path)<=16_384 || error("missing or invalid station receipt")
    raw = read(path,String)
    r = TOML.parse(raw)
    calibration(r,selected) || error("invalid station calibration, mode or receipt clock")
    hashes = get(r,"output_sha256",nothing)
    hashes isa AbstractDict && length(hashes)==6 || error("wrong number of station files")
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
    recorded==mode() || error("wrong station mode for this run")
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
