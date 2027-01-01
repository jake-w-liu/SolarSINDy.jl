# An optional continuation of the fitted point trees, used when both
# wind streams have gone away but the station estimate is still fresh.
# Each hour has the ordinary and outage-balanced continuations of the
# same five folds. There is no separate first hour or minimum model.
struct WindGapModel
    available::DateTime
    parent::String
    trees::Matrix{TreeEnsemble}
    checksum::String
end

const WIND_GAP_TAG = "WINDGAP1"
const WIND_GAP_FILES = ("wind.trees","pressure.trees","wind_spread.txt",
                        "corrections.trees","range.trees")
const WIND_GAP_LEADS = 2:FORECAST_HOURS
const WIND_GAP_FOLDS = 5
const WIND_GAP_EXTRA = 150
# 12 ensembles of 750 trees, at most 48 leaves and 47 split nodes
# each. Include the header, forest tags, names and final SHA-256.
const WIND_GAP_LIMIT = 6 * 1024^2

function wind_gap_parent(hash_of,curve,equation,second)
    hashes = map(hash_of,WIND_GAP_FILES)
    numbers(row) = join(Float64.(row),',')
    record = join((hashes...,string(curve),numbers(equation),numbers(second)),"\n")
    return bytes2hex(sha256(record))
end

function wind_gap_bytes(available,parent,payload)
    io = IOBuffer()
    write(io,WIND_GAP_TAG,Dates.format(available,dateformat"yyyy-mm-ddTHH:MM:SS"),parent,payload)
    body = take!(io)
    return append!(body,sha256(body))
end

function parse_wind_gap(data,parent,features)
    123 < length(data) <= WIND_GAP_LIMIT || throw(ArgumentError("invalid wind gap file size"))
    body = data[1:end-32]
    hash = sha256(body)
    hash == data[end-31:end] || throw(ArgumentError("wind gap checksum mismatch"))
    io = IOBuffer(body)
    String(read(io,8))==WIND_GAP_TAG || throw(ArgumentError("unknown wind gap file"))
    stamp = String(read(io,19))
    available = isvalid(stamp) ? tryparse(DateTime,stamp,dateformat"yyyy-mm-ddTHH:MM:SS") : nothing
    isnothing(available) && throw(ArgumentError("invalid wind gap start time"))
    1995 <= year(available) <= 9999 && floor(available,Hour)==available &&
        Dates.format(available,dateformat"yyyy-mm-ddTHH:MM:SS")==stamp ||
        throw(ArgumentError("invalid wind gap start time"))
    String(read(io,64))==parent || throw(ArgumentError("wind gap file belongs to a different fit"))
    parts = read_tree_file(io,"wind gap";limit=2 * length(WIND_GAP_LEADS),
                           trees_per_ensemble=WIND_GAP_FOLDS*WIND_GAP_EXTRA,max_leaves=48)
    length(parts)==2 * length(WIND_GAP_LEADS) || throw(ArgumentError("unexpected wind gap ensemble count"))
    ensemble(key) = get(()->throw(ArgumentError("missing wind gap ensemble $key")),parts,key)
    trees = [ensemble("residual_$(h)_$(j)") for h in WIND_GAP_LEADS, j in 1:2]
    for m in trees
        iszero(m.base) && input_count(m)<=features ||
            throw(ArgumentError("unexpected wind gap ensemble layout"))
    end
    return WindGapModel(available,parent,trees,bytes2hex(hash))
end

function read_wind_gap(path,parent,features)
    path isa AbstractString && isfile(path) || throw(ArgumentError("expected a wind gap file"))
    data = open(path,"r") do io
        n = filesize(io)
        0 <= n <= WIND_GAP_LIMIT || throw(ArgumentError("invalid wind gap file size"))
        body = read(io,n)
        length(body)==n && eof(io) || throw(ArgumentError("wind gap file changed while reading"))
        body
    end
    return parse_wind_gap(data,parent,features)
end

# The field disappears after two days. The five-day marker may also
# denote a last plasma sample exactly at its age limit. Apply the same
# minute limits to the live clock and the stored training features.
function wind_gap_start(sd,ages)
    field,plasma,index,dst = ages
    missing = STEP_MINUTES * AGE_LIMIT_BINS
    return field==missing && plasma>=missing && 0<=index<=10 && 0<=dst<125 &&
           supported_station_error(Float32(sd))
end

# Keep both the operational storm levels and the intermediate warning
# boundaries unchanged for optional wind corrections.
changes_warning_class(a,b) = changes_storm_class(a,b) ||
    any(t->(a<=t)!=(b<=t),(-30.,-150.,-250.))

# A regression with the original sampling weights and one with equal
# total weights on good and disrupted feeds must agree on the direction.
# Take only the smaller change and preserve the second equation's share.
function wind_gap_point!(point,initial,gap,sd,ages,x,second,depth)
    wind_gap_start(sd,ages) || return false
    checked_tree_inputs(x)
    changed = false
    for (i,h) in enumerate(WIND_GAP_LEADS)
        # A specialized adjustment, e.g. a station estimate carried
        # to hour two, takes precedence over this residual correction.
        old = point[h]
        old==initial[h] || continue
        a = evaluate_on_checked_row(gap.trees[i,1],x)
        b = evaluate_on_checked_row(gap.trees[i,2],x)
        sign(a)==sign(b) || continue
        delta = copysign(min(abs(a),abs(b)),b)
        v = old+(1-opinion_weight(second,h,depth))*delta
        isfinite(v) || throw(ArgumentError("nonfinite wind gap prediction"))
        next = clamp(v,LOWEST_DST_NT,HIGHEST_DST_NT)
        next==old && continue
        changes_warning_class(old,next) && continue
        point[h] = next
        point[end] = min(point[end],next)
        changed = true
    end
    return changed
end
