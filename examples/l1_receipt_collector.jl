#!/usr/bin/env julia

# Immutable receipt-time capture for the future static stack-M2 L1 data contract.
# This collector archives raw SWPC responses and a per-source hash chain. It
# does not issue forecasts and is not started by package or service code.

using Dates
using FileWatching: Pidfile
using HTTP
using JSON3
using SHA

const L1_RECEIPT_SCHEMA_VERSION = "l1_receipt_v4"
const L1_ISSUE_CUTOFF_SCHEMA_VERSION = "l1_issue_cutoff_v1"
# Protocol amendment (v3): SWPC stopped ingesting DSCOVR (news 2026-06-30) and
# SOLAR-1 (`SOLAR1`, formerly SWFO-L1) is the primary real-time source with the
# same RTSW schema. v3 admits the allow-listed sources and a bounded causal
# ephemeris hold. operational records are still recomputed under their own operational rules.
const L1_METADATA_CONTRACT_VERSION = "noaa_rtsw_metadata_v3"
const L1_LEGACY_METADATA_CONTRACT_VERSION = "noaa_rtsw_metadata_operational"
const L1_METADATA_CONTRACT_VERSIONS = (
    L1_LEGACY_METADATA_CONTRACT_VERSION, L1_METADATA_CONTRACT_VERSION,
)
const L1_ADMISSIBLE_SOURCES = ("DSCOVR", "SOLAR1")
const L1_LEGACY_ADMISSIBLE_SOURCES = ("DSCOVR",)
const L1_QUALITY_BINDING_STATUS = "bound_noaa_rtsw_overall_quality"
const L1_LEGACY_QUALITY_BINDING_STATUS = "bound_noaa_dscovr_overall_quality"
const L1_EPHEMERIS_MAX_HOLD = Minute(90)
const L1_NOAA_METADATA_AUTHORITY_URL =
    "https://www.weather.gov/media/notification/pdf_2026/" *
    "scn26-21_Data_Format_Changes_Impacting_SWPC_Products.pdf"
const L1_NOAA_QUALITY_AUTHORITY_URL =
    "https://www.swpc.noaa.gov/products/real-time-solar-wind"
const L1_NOAA_MAG_QUALITY_SCHEMA_URL =
    "https://data.noaa.gov/waf/NOAA/NESDIS/NGDC/STP/Space_Weather/" *
    "iso/xml/dscovr_m1m.xml"
const L1_NOAA_WIND_QUALITY_SCHEMA_URL =
    "https://data.noaa.gov/waf/NOAA/NESDIS/NGDC/STP/Space_Weather/" *
    "iso/xml/dscovr_f1m.xml"
const L1_NASA_QUALITY_AUTHORITY_URL =
    "https://cdaweb.gsfc.nasa.gov/misc/NotesD.html"
const L1_NOAA_EPHEMERIS_URL =
    "https://services.swpc.noaa.gov/json/rtsw/rtsw_ephemerides_1h.json"
const L1_NOAA_EPHEMERIS_SCHEMA_URL =
    "https://data.noaa.gov/waf/NOAA/NESDIS/NGDC/STP/Space_Weather/" *
    "iso/xml/dscovr_pop.xml"
const L1_NOAA_EPHEMERIS_ARCHIVE_CONTRACT_URL =
    "https://www.ncei.noaa.gov/archive/atrac/export/" *
    "2015-06-15T18-40-09.pdf?id=24749"
const L1_NASA_EPHEMERIS_AUTHORITY_URL = "https://sscweb.gsfc.nasa.gov/"
const L1_SOURCE_FIELD_SEMANTICS =
    "source identifies the satellite from which the data originated"
const L1_ACTIVE_FIELD_SEMANTICS =
    "active indicates whether SWPC forecasters considered the satellite active at the time"
const L1_QUALITY_SEMANTICS =
    "NOAA RTSW overall_quality for active DSCOVR or SOLAR1 rows: " *
    "0 normal, 1 suspect, 2 error"
const L1_LEGACY_QUALITY_SEMANTICS =
    "NOAA DSCOVR overall_quality: 0 normal, 1 suspect, 2 error"
const L1_ARCHIVE_QUALITY_SEMANTICS =
    "NASA CDAWeb DSCOVR quality flags have dataset-specific definitions"
const L1_EPHEMERIS_INTERPOLATION_RULE =
    "same-source active GSE exact match or bracketed linear interpolation; " *
    "maximum one-hour bracket; without a later row, causal hold of the newest " *
    "earlier row aged at most 90 minutes; no extrapolation"
const L1_LEGACY_EPHEMERIS_INTERPOLATION_RULE =
    "same-source active GSE exact match or bracketed linear interpolation; " *
    "maximum one-hour bracket; no extrapolation"
const L1_EPHEMERIS_POSITION_FRAME = "GSE"
const L1_EPHEMERIS_POSITION_UNITS = "km"
const L1_EPHEMERIS_MISSING_VALUE = -99999.0
const L1_RECEIPT_SOURCES = (
    (
        name="swpc_rtsw_mag_1m",
        url="https://services.swpc.noaa.gov/json/rtsw/rtsw_mag_1m.json",
    ),
    (
        name="swpc_rtsw_wind_1m",
        url="https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json",
    ),
)
const L1_RECEIPT_DEFAULT_INTERVAL_SEC = 60.0
const L1_RECEIPT_ZERO_SHA256 = repeat("0", 64)

_l1_sha256(bytes) = bytes2hex(sha256(bytes))
_l1_utc(time::DateTime) = Dates.format(time, dateformat"yyyy-mm-ddTHH:MM:SS.sss") * "Z"

function _l1_parse_utc(value)
    text = String(value)
    endswith(text, "Z") || throw(ArgumentError(
        "static stack L1 UTC timestamp must end in Z",
    ))
    parsed = DateTime(text[1:(end - 1)])
    _l1_utc(parsed) == text || throw(ArgumentError(
        "static stack L1 UTC timestamp is not canonical",
    ))
    return parsed
end

function _l1_parse_source_utc(value)
    text = String(value)
    # Live SWPC RTSW JSON `time_tag` values are UTC but carry no zone suffix
    # (e.g. "2026-10-12T09:24:00"). Only source timestamps accept that form;
    # the package's own timestamps stay strict through `_l1_parse_utc`.
    stem = endswith(text, "Z") ? text[1:(end - 1)] : text
    parsed = DateTime(stem)
    canonical = _l1_utc(parsed)[1:(end - 1)]
    (stem == canonical ||
     (endswith(canonical, ".000") && stem == canonical[1:(end - 4)])) ||
        throw(ArgumentError("static stack L1 source timestamp is not canonical"))
    return parsed
end

function _l1_validate_root(root::AbstractString; create::Bool)
    path = abspath(String(root))
    islink(path) && throw(ArgumentError(
        "static stack L1 receipt root must not be a symbolic link: $path",
    ))
    if ispath(path)
        isdir(path) || throw(ArgumentError(
            "static stack L1 receipt root exists but is not a directory: $path",
        ))
    elseif create
        mkpath(path)
    else
        throw(ArgumentError("static stack L1 receipt root does not exist: $path"))
    end
    return realpath(path)
end

function _l1_validate_source(source)
    name = String(source.name)
    url = String(source.url)
    occursin(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", name) || throw(ArgumentError(
        "static stack L1 source name is not safe for archive paths: $name",
    ))
    startswith(url, "https://") || throw(ArgumentError(
        "static stack L1 source URL must use HTTPS: $url",
    ))
    return (name=name, url=url)
end

function _l1_normalized_source_url(url::AbstractString)
    uri = try
        HTTP.URI(String(url))
    catch error
        error isa InterruptException && rethrow()
        throw(ArgumentError("static stack L1 source URL is malformed: $url"))
    end
    lowercase(String(uri.scheme)) == "https" && !isempty(String(uri.host)) ||
        throw(ArgumentError("static stack L1 source URL is malformed: $url"))
    port = isempty(String(uri.port)) || String(uri.port) == "443" ? "" :
           ":" * String(uri.port)
    path = isempty(String(uri.path)) ? "/" : String(uri.path)
    query = isempty(String(uri.query)) ? "" : "?" * String(uri.query)
    userinfo = isempty(String(uri.userinfo)) ? "" : String(uri.userinfo) * "@"
    return "https://" * userinfo * lowercase(String(uri.host)) * port * path * query
end

function _l1_reject_reused_source_urls(sources)
    identities = _l1_normalized_source_url.(getproperty.(sources, :url))
    length(unique(identities)) == length(identities) || throw(ArgumentError(
        "static stack L1 source URLs must be unique after normalization",
    ))
    return sources
end

function _l1_resolve_relative(root::AbstractString,
                                  relative::AbstractString,
                                  field::AbstractString)
    value = String(relative)
    isempty(value) && throw(ArgumentError("static stack L1 $field must not be empty"))
    isabspath(value) && throw(ArgumentError("static stack L1 $field must be relative"))
    normalized = normpath(value)
    normalized == "." && throw(ArgumentError("static stack L1 $field is not a file path"))
    value == normalized || throw(ArgumentError(
        "static stack L1 $field is not canonical",
    ))
    components = splitpath(normalized)
    any(==(".."), components) && throw(ArgumentError(
        "static stack L1 $field escapes its storage root",
    ))
    path = normpath(joinpath(root, normalized))
    relpath(path, root) == normalized || throw(ArgumentError(
        "static stack L1 $field is not canonical",
    ))
    current = root
    for component in components
        current = joinpath(current, component)
        islink(current) && throw(ArgumentError(
            "static stack L1 $field contains a symbolic-link component: $current",
        ))
    end
    return path
end

function _l1_mkpath_relative(root::AbstractString,
                                 relative::AbstractString,
                                 field::AbstractString)
    normalized = normpath(String(relative))
    normalized == "." && return root
    isabspath(normalized) && throw(ArgumentError("static stack L1 $field must be relative"))
    components = splitpath(normalized)
    any(==(".."), components) && throw(ArgumentError(
        "static stack L1 $field escapes its storage root",
    ))
    current = root
    for component in components
        current = joinpath(current, component)
        islink(current) && throw(ArgumentError(
            "static stack L1 $field contains a symbolic-link component: $current",
        ))
        if ispath(current)
            isdir(current) || throw(ArgumentError(
                "static stack L1 $field component is not a directory: $current",
            ))
        else
            mkdir(current)
            _l1_sync_parent(current)
        end
    end
    return current
end

function _l1_require_regular_target(path::AbstractString)
    islink(path) && throw(ArgumentError(
        "static stack L1 receipt target must not be a symbolic link: $path",
    ))
    ispath(path) && !isfile(path) && throw(ArgumentError(
        "static stack L1 receipt target exists but is not a regular file: $path",
    ))
    return path
end

function _l1_durable_flush(io::IO)
    flush(io)
    rc = Sys.iswindows() ?
         ccall(:_commit, Cint, (Cint,), fd(io)) :
         ccall(:fsync, Cint, (Cint,), fd(io))
    systemerror("durable static stack L1 receipt flush", rc != 0)
    return nothing
end

function _l1_sync_parent(path::AbstractString)
    Sys.iswindows() && return nothing
    parent = dirname(path)
    isempty(parent) && (parent = ".")
    open(parent, "r") do io
        rc = ccall(:fsync, Cint, (Cint,), fd(io))
        systemerror("durable static stack L1 receipt directory flush", rc != 0)
    end
    return nothing
end

function _l1_atomic_file(writer::Function,
                             root::AbstractString,
                             relative::AbstractString;
                             replace::Bool=false)
    normalized = normpath(String(relative))
    target = _l1_resolve_relative(root, normalized, "output path")
    parent_relative = dirname(normalized)
    parent = _l1_mkpath_relative(root, parent_relative, "output directory")
    target == joinpath(parent, basename(normalized)) || throw(ArgumentError(
        "static stack L1 output path is inconsistent with its parent",
    ))
    _l1_require_regular_target(target)
    !replace && ispath(target) && throw(ArgumentError(
        "static stack L1 immutable target already exists: $target",
    ))
    # Stage in the archive root: a process killed here leaves the staged file behind, and the audited
    # folders may hold evidence only.
    temporary, io = mktemp(root; cleanup=false)
    try
        writer(io)
        _l1_durable_flush(io)
        close(io)
        _l1_resolve_relative(root, normalized, "output path") == target ||
            throw(ArgumentError("static stack L1 output path changed during installation"))
        _l1_require_regular_target(target)
        !replace && ispath(target) && throw(ArgumentError(
            "static stack L1 immutable target appeared during installation: $target",
        ))
        Base.Filesystem.rename(temporary, target)
        _l1_sync_parent(target)
    catch
        isopen(io) && close(io)
        isfile(temporary) && rm(temporary; force=true)
        rethrow()
    end
    return target
end

_l1_atomic_bytes(root::AbstractString, relative::AbstractString,
                     bytes::AbstractVector{UInt8}) =
    _l1_atomic_file(root, relative) do io
        write(io, bytes)
    end

_l1_atomic_text(root::AbstractString, relative::AbstractString,
                    value::AbstractString; replace::Bool=false) =
    _l1_atomic_file(root, relative; replace=replace) do io
        write(io, value)
    end

function _l1_header(response, requested::AbstractString)
    lowercase_requested = lowercase(String(requested))
    for pair in getproperty(response, :headers)
        key, value = pair isa Pair ? (first(pair), last(pair)) : (pair[1], pair[2])
        lowercase(String(key)) == lowercase_requested && return String(value)
    end
    return ""
end

function _l1_response_body(response)
    body = getproperty(response, :body)
    body isa AbstractVector{UInt8} && return Vector{UInt8}(body)
    return Vector{UInt8}(codeunits(String(body)))
end

function _l1_body_diagnostics(body::Vector{UInt8})
    try
        # `String(::Vector{UInt8})` may take ownership of and empty its input.
        # Diagnostics must never mutate the raw response whose size is recorded.
        parsed = JSON3.read(String(copy(body)))
        parsed isa AbstractVector || return (
            json_valid=true, array_valid=false, row_count=0,
            minimum_time_tag="", maximum_time_tag="",
        )
        times = String[]
        for row in parsed
            raw = try
                get(row, :time_tag, get(row, "time_tag", nothing))
            catch error
                error isa InterruptException && rethrow()
                nothing
            end
            raw === nothing || push!(times, String(raw))
        end
        sort!(times)
        return (
            json_valid=true,
            array_valid=true,
            row_count=length(parsed),
            minimum_time_tag=isempty(times) ? "" : first(times),
            maximum_time_tag=isempty(times) ? "" : last(times),
        )
    catch error
        error isa InterruptException && rethrow()
        return (
            json_valid=false, array_valid=false, row_count=0,
            minimum_time_tag="", maximum_time_tag="",
        )
    end
end

function _l1_object_field(row, key::Symbol)
    (row isa AbstractDict || row isa JSON3.Object) || return nothing
    haskey(row, key) && return row[key]
    text = String(key)
    haskey(row, text) && return row[text]
    return nothing
end

function _l1_ephemeris_capture_unavailable(status::AbstractString)
    return (
        capture_outcome=String(status),
        transport_error_type="",
        transport_error_message="",
        request_started_utc="",
        receipt_completed_utc="",
        monotonic_started_ns=0,
        monotonic_completed_ns=0,
        http_status=0,
        http_date="",
        http_etag="",
        http_last_modified="",
        body=UInt8[],
        body_bytes=0,
        body_sha256=L1_RECEIPT_ZERO_SHA256,
        raw_relative_path="",
    )
end

function _l1_capture_ephemeris(http_get::Function,
                                   utc_clock::Function,
                                   monotonic_clock::Function)
    started_utc = utc_clock()
    started_ns = Int(monotonic_clock())
    transport_error = nothing
    response = try
        http_get(
            L1_NOAA_EPHEMERIS_URL;
            connect_timeout=15,
            read_idle_timeout=30,
            retries=0,
            status_exception=false,
        )
    catch error_value
        error_value isa InterruptException && rethrow()
        transport_error = error_value
        nothing
    end
    completed_ns = Int(monotonic_clock())
    completed_utc = utc_clock()
    completed_utc >= started_utc || throw(ArgumentError(
        "static stack L1 ephemeris receipt completion precedes request start",
    ))
    completed_ns >= started_ns || throw(ArgumentError(
        "static stack L1 ephemeris monotonic completion precedes request start",
    ))
    if transport_error !== nothing
        return merge(_l1_ephemeris_capture_unavailable("transport_error"), (
            transport_error_type=string(typeof(transport_error)),
            transport_error_message=sprint(showerror, transport_error),
            request_started_utc=_l1_utc(started_utc),
            receipt_completed_utc=_l1_utc(completed_utc),
            monotonic_started_ns=started_ns,
            monotonic_completed_ns=completed_ns,
        ))
    end

    status = Int(getproperty(response, :status))
    100 <= status <= 599 || throw(ArgumentError(
        "static stack L1 ephemeris HTTP status must lie between 100 and 599",
    ))
    body = _l1_response_body(response)
    return (
        capture_outcome="http_response",
        transport_error_type="",
        transport_error_message="",
        request_started_utc=_l1_utc(started_utc),
        receipt_completed_utc=_l1_utc(completed_utc),
        monotonic_started_ns=started_ns,
        monotonic_completed_ns=completed_ns,
        http_status=status,
        http_date=_l1_header(response, "date"),
        http_etag=_l1_header(response, "etag"),
        http_last_modified=_l1_header(response, "last-modified"),
        body=body,
        body_bytes=length(body),
        body_sha256=_l1_sha256(body),
        raw_relative_path="",
    )
end

function _l1_store_ephemeris!(root::AbstractString, capture)
    capture.capture_outcome == "http_response" || return capture
    relative, checksum = _l1_store_raw!(root, capture.body)
    checksum == capture.body_sha256 || error(
        "static stack L1 ephemeris source-object checksum changed before storage",
    )
    return merge(capture, (raw_relative_path=relative,))
end

function _l1_valid_source_token(value)
    value isa AbstractString || return nothing
    token = String(value)
    return !isempty(token) && strip(token) == token ? token : nothing
end

function _l1_finite_number(value)
    value isa Real && !(value isa Bool) || return nothing
    number = try
        Float64(value)
    catch error
        error isa InterruptException && rethrow()
        return nothing
    end
    return isfinite(number) && number != L1_EPHEMERIS_MISSING_VALUE ?
           number : nothing
end

function _l1_measurement_target(parsed)
    candidates = NamedTuple[]
    for row in parsed
        raw_time = _l1_object_field(row, :time_tag)
        raw_time isa AbstractString || continue
        timestamp = try
            _l1_parse_source_utc(raw_time)
        catch error
            error isa InterruptException && rethrow()
            continue
        end
        push!(candidates, (
            timestamp=timestamp,
            source=_l1_valid_source_token(_l1_object_field(row, :source)),
            active=_l1_object_field(row, :active),
            row=row,
        ))
    end
    isempty(candidates) && return (status="missing_measurement_time", target=nothing)
    # Live RTSW feeds interleave inactive spacecraft rows (ACE, IMAP) with the
    # NOAA-active stream. Select the target and run the tie check within the
    # active stream only; with no active row, the newest row is diagnosed.
    active_candidates = filter(candidate -> candidate.active === true, candidates)
    stream = isempty(active_candidates) ? candidates : active_candidates
    latest_time = maximum(candidate.timestamp for candidate in stream)
    latest = filter(candidate -> candidate.timestamp == latest_time, stream)
    length(latest) == 1 || return (
        status="ambiguous_latest_measurement_time", target=nothing,
    )
    target = only(latest)
    target.source === nothing && return (
        status="latest_measurement_source_unbound", target=nothing,
    )
    target.active isa Bool || return (
        status="latest_measurement_active_unbound", target=nothing,
    )
    target.active || return (
        status="latest_measurement_source_not_active", target=nothing,
    )
    return (status="bound", target=target)
end

function _l1_bounded_measurement(row, key::Symbol,
                                     lower::Float64, upper::Float64)
    value = _l1_finite_number(_l1_object_field(row, key))
    value === nothing && return nothing
    return lower <= value <= upper ? value : nothing
end

function _l1_check_contract(contract::AbstractString)
    String(contract) in L1_METADATA_CONTRACT_VERSIONS || error(
        "static stack L1 metadata contract version is unsupported: $contract",
    )
    return String(contract)
end

_l1_is_legacy_contract(contract::AbstractString) =
    _l1_check_contract(contract) == L1_LEGACY_METADATA_CONTRACT_VERSION

function _l1_admissible_sources(contract::AbstractString)
    return _l1_is_legacy_contract(contract) ?
           L1_LEGACY_ADMISSIBLE_SOURCES : L1_ADMISSIBLE_SOURCES
end

function _l1_quality_binding_status(contract::AbstractString)
    return _l1_is_legacy_contract(contract) ?
           L1_LEGACY_QUALITY_BINDING_STATUS : L1_QUALITY_BINDING_STATUS
end

# Reader-side check: the source-neutral status (any allow-listed source) or the
# legacy operational DSCOVR status (DSCOVR rows only).
function _l1_bound_quality_status(status::AbstractString,
                                      source::AbstractString)
    String(source) in L1_ADMISSIBLE_SOURCES || return false
    String(status) == L1_QUALITY_BINDING_STATUS && return true
    return String(status) == L1_LEGACY_QUALITY_BINDING_STATUS &&
           String(source) == "DSCOVR"
end

function _l1_quality_binding(source_url::AbstractString,
                                 measurement_target;
                                 contract::AbstractString=
                                     L1_METADATA_CONTRACT_VERSION)
    _l1_check_contract(contract)
    default = (
        authority_url=L1_NOAA_QUALITY_AUTHORITY_URL,
        source_product="",
        row_timestamp_utc="",
        row_source="",
        value=-1,
        binding_status="missing_documented_per_row_quality",
        required_fields_status="unverified",
        decision="reject_missing_authoritative_per_row_quality",
        accepted=false,
    )
    measurement_target === nothing && return default
    target = merge(default, (
        row_timestamp_utc=_l1_utc(measurement_target.timestamp),
        row_source=String(measurement_target.source),
    ))

    url = String(source_url)
    if url == L1_RECEIPT_SOURCES[1].url
        authority_url = L1_NOAA_MAG_QUALITY_SCHEMA_URL
        product = "dscovr_m1m"
        fields_valid = all(key -> _l1_bounded_measurement(
            measurement_target.row, key, -1.0e3, 1.0e3,
        ) !== nothing, (:bx_gsm, :by_gsm, :bz_gsm))
        fields_status = fields_valid ? "bound_required_bx_by_bz_gsm" :
                        "missing_or_invalid_required_bx_by_bz_gsm"
    elseif url == L1_RECEIPT_SOURCES[2].url
        authority_url = L1_NOAA_WIND_QUALITY_SCHEMA_URL
        product = "dscovr_f1m"
        speed_valid = _l1_bounded_measurement(
            measurement_target.row, :proton_speed, 50.0, 5.0e3,
        ) !== nothing
        density_valid = _l1_bounded_measurement(
            measurement_target.row, :proton_density, 0.0, 1.0e3,
        ) !== nothing
        vx_gse_valid = _l1_bounded_measurement(
            measurement_target.row, :proton_vx_gse, -5.0e3, 5.0e3,
        ) !== nothing
        fields_valid = speed_valid && density_valid && vx_gse_valid
        fields_status = fields_valid ? "bound_required_speed_density_vx_gse" :
                        "missing_or_invalid_required_speed_density_vx_gse"
    else
        return merge(target, (
            binding_status="untrusted_endpoint_quality_semantics",
            decision="reject_untrusted_endpoint_quality_semantics",
        ))
    end
    source_binding = merge(target, (
        authority_url=authority_url,
        source_product=product,
        required_fields_status=fields_status,
    ))
    # Admission requires an allow-listed source (the target row is already the
    # newest SWPC-active row). operational records keep their DSCOVR-only status text.
    measurement_target.source in _l1_admissible_sources(contract) ||
        return merge(source_binding, (
            binding_status=_l1_is_legacy_contract(contract) ?
                           "unverified_non_dscovr_quality_semantics" :
                           "unverified_non_admitted_source_quality_semantics",
            decision="reject_unverified_source_quality_semantics",
        ))

    value = _l1_object_field(measurement_target.row, :overall_quality)
    number = _l1_finite_number(value)
    if number === nothing || !(0.0 <= number <= 2.0) || !isinteger(number)
        missing = value === nothing
        return merge(source_binding, (
            binding_status=value === nothing ?
                           "missing_noaa_overall_quality" :
                           "invalid_noaa_overall_quality",
            decision=missing ? "reject_missing_noaa_overall_quality" :
                               "reject_invalid_noaa_overall_quality",
        ))
    end
    quality = Int(number)

    decision = if quality == 1
        "reject_suspect_overall_quality"
    elseif quality == 2
        "reject_error_overall_quality"
    elseif !fields_valid
        "reject_missing_or_invalid_required_forecast_fields"
    else
        "accept_normal_overall_quality"
    end
    return merge(source_binding, (
        value=quality,
        binding_status=_l1_quality_binding_status(contract),
        decision=decision,
        accepted=quality == 0 && fields_valid,
    ))
end

function _l1_ephemeris_position(capture, measurement_target,
                                    measurement_request_started::DateTime,
                                    measurement_receipt_completed::DateTime,
                                    measurement_monotonic_started_ns::Int;
                                    contract::AbstractString=
                                        L1_METADATA_CONTRACT_VERSION)
    legacy = _l1_is_legacy_contract(contract)
    capture.capture_outcome == "http_response" || return (
        status="ephemeris_$(capture.capture_outcome)", record=nothing,
        available_before_issue=false,
    )
    capture.http_status == 200 || return (
        status="ephemeris_http_status_not_200", record=nothing,
        available_before_issue=false,
    )
    ephemeris_receipt = _l1_parse_utc(capture.receipt_completed_utc)
    available = ephemeris_receipt <= measurement_request_started &&
                capture.monotonic_completed_ns <= measurement_monotonic_started_ns
    available || return (
        status="ephemeris_not_available_before_issue", record=nothing,
        available_before_issue=false,
    )
    measurement_target.timestamp <= measurement_receipt_completed || return (
        status="measurement_time_after_issue", record=nothing,
        available_before_issue=true,
    )

    parsed = try
        JSON3.read(String(copy(capture.body)))
    catch error
        error isa InterruptException && rethrow()
        nothing
    end
    parsed isa AbstractVector || return (
        status="ephemeris_source_object_not_json_array", record=nothing,
        available_before_issue=true,
    )
    rows = NamedTuple[]
    for row in parsed
        _l1_valid_source_token(_l1_object_field(row, :source)) ==
            measurement_target.source || continue
        _l1_object_field(row, :active) === true || continue
        raw_time = _l1_object_field(row, :time_tag)
        raw_time isa AbstractString || continue
        timestamp = try
            _l1_parse_source_utc(raw_time)
        catch error
            error isa InterruptException && rethrow()
            continue
        end
        x = _l1_finite_number(_l1_object_field(row, :x_gse))
        y = _l1_finite_number(_l1_object_field(row, :y_gse))
        z = _l1_finite_number(_l1_object_field(row, :z_gse))
        any(isnothing, (x, y, z)) && continue
        push!(rows, (timestamp=timestamp, x=x, y=y, z=z))
    end
    isempty(rows) && return (
        status="missing_same_source_active_gse_ephemeris", record=nothing,
        available_before_issue=true,
    )
    sort!(rows; by=row -> row.timestamp)
    # Duplicate same-source times matter only for the rows actually used
    # (the exact match or the bracketing pair), not the whole history.
    duplicate_time(time) = count(row -> row.timestamp == time, rows) != 1
    duplicate = (
        status="duplicate_same_source_ephemeris_time", record=nothing,
        available_before_issue=true,
    )

    target_time = measurement_target.timestamp
    exact = findfirst(row -> row.timestamp == target_time, rows)
    if exact !== nothing
        duplicate_time(target_time) && return duplicate
        lower = upper = rows[exact]
        fraction = 0.0
        method = "exact"
    else
        lower_index = findlast(row -> row.timestamp < target_time, rows)
        upper_index = findfirst(row -> row.timestamp > target_time, rows)
        extrapolation = (
            status="ephemeris_extrapolation_required", record=nothing,
            available_before_issue=true,
        )
        lower_index === nothing && return extrapolation
        upper_index === nothing && legacy && return extrapolation
    end
    if exact === nothing && upper_index === nothing
        # v3 bounded causal hold: no later same-source row exists, so hold the
        # newest earlier row when it is at most 90 minutes older than the
        # measurement; older positions fail closed.
        held = rows[lower_index]
        duplicate_time(held.timestamp) && return duplicate
        target_time - held.timestamp <= L1_EPHEMERIS_MAX_HOLD || return (
            status="ephemeris_stale", record=nothing,
            available_before_issue=true,
        )
        lower = upper = held
        fraction = 0.0
        method = "hold"
    elseif exact === nothing
        lower = rows[lower_index]
        upper = rows[upper_index]
        (duplicate_time(lower.timestamp) || duplicate_time(upper.timestamp)) &&
            return duplicate
        span_ms = Dates.value(upper.timestamp - lower.timestamp)
        0 < span_ms <= Dates.value(Millisecond(Hour(1))) || return (
            status="ephemeris_bracket_exceeds_one_hour", record=nothing,
            available_before_issue=true,
        )
        fraction = Dates.value(target_time - lower.timestamp) / span_ms
        0.0 < fraction < 1.0 || error(
            "static stack L1 internal ephemeris interpolation fraction is invalid",
        )
        method = "linear"
    end
    interpolate(a, b) = a + fraction * (b - a)
    record = (
        source=measurement_target.source,
        position_time_utc=_l1_utc(target_time),
        position_frame=L1_EPHEMERIS_POSITION_FRAME,
        position_units=L1_EPHEMERIS_POSITION_UNITS,
        method=method,
        lower_time_utc=_l1_utc(lower.timestamp),
        upper_time_utc=_l1_utc(upper.timestamp),
        interpolation_fraction=fraction,
        x_gse=interpolate(lower.x, upper.x),
        y_gse=interpolate(lower.y, upper.y),
        z_gse=interpolate(lower.z, upper.z),
    )
    if !legacy
        # v3 records carry the hold age (zero for exact or linear positions).
        record = merge(record, (
            hold_age_seconds=method == "hold" ?
                Dates.value(target_time - lower.timestamp) / 1000.0 : 0.0,
        ))
    end
    return (
        status="bound_issue_causal_swpc_ephemeris",
        record=record,
        available_before_issue=true,
    )
end

function _l1_metadata_payload(metadata)
    return (
        metadata_contract_version=String(metadata.metadata_contract_version),
        identity_authority_url=String(metadata.identity_authority_url),
        source_field_semantics=String(metadata.source_field_semantics),
        source_tokens=String.(metadata.source_tokens),
        source_rows=Int(metadata.source_rows),
        identity_status=String(metadata.identity_status),
        active_field_semantics=String(metadata.active_field_semantics),
        active_source_tokens=String.(metadata.active_source_tokens),
        active_boolean_rows=Int(metadata.active_boolean_rows),
        active_status=String(metadata.active_status),
        quality_authority_url=String(metadata.quality_authority_url),
        quality_operational_context_url=String(
            metadata.quality_operational_context_url,
        ),
        quality_semantics=String(metadata.quality_semantics),
        quality_source_product=String(metadata.quality_source_product),
        quality_row_timestamp_utc=String(metadata.quality_row_timestamp_utc),
        quality_row_source=String(metadata.quality_row_source),
        quality_value=Int(metadata.quality_value),
        quality_required_fields_status=String(
            metadata.quality_required_fields_status,
        ),
        archive_quality_authority_url=String(metadata.archive_quality_authority_url),
        archive_quality_semantics=String(metadata.archive_quality_semantics),
        quality_binding_status=String(metadata.quality_binding_status),
        quality_decision=String(metadata.quality_decision),
        archive_quality_transfer_status=String(metadata.archive_quality_transfer_status),
        ephemeris_authority_url=String(metadata.ephemeris_authority_url),
        ephemeris_schema_authority_url=String(
            metadata.ephemeris_schema_authority_url,
        ),
        ephemeris_archive_contract_url=String(
            metadata.ephemeris_archive_contract_url,
        ),
        ephemeris_independent_authority_url=String(
            metadata.ephemeris_independent_authority_url,
        ),
        ephemeris_interpolation_rule=String(metadata.ephemeris_interpolation_rule),
        ephemeris_position_frame=String(metadata.ephemeris_position_frame),
        ephemeris_position_units=String(metadata.ephemeris_position_units),
        ephemeris_position_timestamp_utc=String(
            metadata.ephemeris_position_timestamp_utc,
        ),
        ephemeris_capture_outcome=String(metadata.ephemeris_capture_outcome),
        ephemeris_transport_error_type=String(
            metadata.ephemeris_transport_error_type,
        ),
        ephemeris_transport_error_message=String(
            metadata.ephemeris_transport_error_message,
        ),
        ephemeris_request_started_utc=String(
            metadata.ephemeris_request_started_utc,
        ),
        ephemeris_receipt_completed_utc=String(
            metadata.ephemeris_receipt_completed_utc,
        ),
        ephemeris_monotonic_started_ns=Int(
            metadata.ephemeris_monotonic_started_ns,
        ),
        ephemeris_monotonic_completed_ns=Int(
            metadata.ephemeris_monotonic_completed_ns,
        ),
        ephemeris_http_status=Int(metadata.ephemeris_http_status),
        ephemeris_http_date=String(metadata.ephemeris_http_date),
        ephemeris_http_etag=String(metadata.ephemeris_http_etag),
        ephemeris_http_last_modified=String(
            metadata.ephemeris_http_last_modified,
        ),
        ephemeris_source_object_bytes=Int(metadata.ephemeris_source_object_bytes),
        ephemeris_source_object_sha256=String(
            metadata.ephemeris_source_object_sha256,
        ),
        ephemeris_source_object_raw_relative_path=String(
            metadata.ephemeris_source_object_raw_relative_path,
        ),
        ephemeris_source_available_before_issue=Bool(
            metadata.ephemeris_source_available_before_issue,
        ),
        ephemeris_binding_status=String(metadata.ephemeris_binding_status),
        ephemeris_record_sha256=String(metadata.ephemeris_record_sha256),
        ephemeris_record_json=String(metadata.ephemeris_record_json),
        rows_admissible=Bool(metadata.rows_admissible),
        admissibility_blockers=String.(metadata.admissibility_blockers),
    )
end

function _l1_metadata_record(source_tokens, source_rows::Integer,
                                 identity_status::AbstractString,
                                 active_source_tokens,
                                 active_boolean_rows::Integer,
                                 active_status::AbstractString;
                                 quality_binding=nothing,
                                 ephemeris_capture=nothing,
                                 ephemeris_binding=nothing,
                                 contract::AbstractString=
                                     L1_METADATA_CONTRACT_VERSION)
    legacy = _l1_is_legacy_contract(contract)
    quality = quality_binding === nothing ?
              _l1_quality_binding("", nothing; contract=contract) :
              quality_binding
    capture = ephemeris_capture === nothing ?
              _l1_ephemeris_capture_unavailable("not_requested") :
              ephemeris_capture
    binding = ephemeris_binding === nothing ? (
        status="missing_bound_ephemeris_record",
        record=nothing,
        available_before_issue=false,
    ) : ephemeris_binding
    record_json = binding.record === nothing ? "" : JSON3.write(binding.record)
    record_sha256 = isempty(record_json) ? L1_RECEIPT_ZERO_SHA256 :
                    _l1_sha256(codeunits(record_json))
    blockers = String[]
    identity_status == "bound_noaa_source_field" ||
        push!(blockers, "spacecraft_identity_not_fully_bound")
    active_status == "bound_noaa_active_field" ||
        push!(blockers, "active_designation_not_fully_bound")
    quality.accepted || push!(blockers, "missing_or_non_normal_row_quality")
    binding.status == "bound_issue_causal_swpc_ephemeris" ||
        push!(blockers, "missing_bound_ephemeris_record")
    admissible = identity_status == "bound_noaa_source_field" &&
                 active_status == "bound_noaa_active_field" &&
                 quality.accepted &&
                 binding.status == "bound_issue_causal_swpc_ephemeris"
    return (
        metadata_contract_version=String(contract),
        identity_authority_url=L1_NOAA_METADATA_AUTHORITY_URL,
        source_field_semantics=L1_SOURCE_FIELD_SEMANTICS,
        source_tokens=sort!(unique!(String.(collect(source_tokens)))),
        source_rows=Int(source_rows),
        identity_status=String(identity_status),
        active_field_semantics=L1_ACTIVE_FIELD_SEMANTICS,
        active_source_tokens=sort!(unique!(String.(collect(active_source_tokens)))),
        active_boolean_rows=Int(active_boolean_rows),
        active_status=String(active_status),
        quality_authority_url=String(quality.authority_url),
        quality_operational_context_url=L1_NOAA_QUALITY_AUTHORITY_URL,
        quality_semantics=legacy ? L1_LEGACY_QUALITY_SEMANTICS :
                          L1_QUALITY_SEMANTICS,
        quality_source_product=String(quality.source_product),
        quality_row_timestamp_utc=String(quality.row_timestamp_utc),
        quality_row_source=String(quality.row_source),
        quality_value=Int(quality.value),
        quality_required_fields_status=String(quality.required_fields_status),
        archive_quality_authority_url=L1_NASA_QUALITY_AUTHORITY_URL,
        archive_quality_semantics=L1_ARCHIVE_QUALITY_SEMANTICS,
        quality_binding_status=String(quality.binding_status),
        quality_decision=String(quality.decision),
        archive_quality_transfer_status="not_bound_to_swpc_rows",
        ephemeris_authority_url=L1_NOAA_EPHEMERIS_URL,
        ephemeris_schema_authority_url=L1_NOAA_EPHEMERIS_SCHEMA_URL,
        ephemeris_archive_contract_url=L1_NOAA_EPHEMERIS_ARCHIVE_CONTRACT_URL,
        ephemeris_independent_authority_url=L1_NASA_EPHEMERIS_AUTHORITY_URL,
        ephemeris_interpolation_rule=legacy ?
            L1_LEGACY_EPHEMERIS_INTERPOLATION_RULE :
            L1_EPHEMERIS_INTERPOLATION_RULE,
        ephemeris_position_frame=L1_EPHEMERIS_POSITION_FRAME,
        ephemeris_position_units=L1_EPHEMERIS_POSITION_UNITS,
        ephemeris_position_timestamp_utc=binding.record === nothing ? "" :
                                         binding.record.position_time_utc,
        ephemeris_capture_outcome=String(capture.capture_outcome),
        ephemeris_transport_error_type=String(capture.transport_error_type),
        ephemeris_transport_error_message=String(capture.transport_error_message),
        ephemeris_request_started_utc=String(capture.request_started_utc),
        ephemeris_receipt_completed_utc=String(capture.receipt_completed_utc),
        ephemeris_monotonic_started_ns=Int(capture.monotonic_started_ns),
        ephemeris_monotonic_completed_ns=Int(capture.monotonic_completed_ns),
        ephemeris_http_status=Int(capture.http_status),
        ephemeris_http_date=String(capture.http_date),
        ephemeris_http_etag=String(capture.http_etag),
        ephemeris_http_last_modified=String(capture.http_last_modified),
        ephemeris_source_object_bytes=Int(capture.body_bytes),
        ephemeris_source_object_sha256=String(capture.body_sha256),
        ephemeris_source_object_raw_relative_path=String(capture.raw_relative_path),
        ephemeris_source_available_before_issue=Bool(
            binding.available_before_issue,
        ),
        ephemeris_binding_status=String(binding.status),
        ephemeris_record_sha256=record_sha256,
        ephemeris_record_json=record_json,
        rows_admissible=admissible,
        admissibility_blockers=blockers,
    )
end

function _l1_authoritative_rtsw_url(url::AbstractString)
    value = String(url)
    return value == L1_NOAA_EPHEMERIS_URL ||
           any(source -> value == source.url, L1_RECEIPT_SOURCES)
end

function _l1_metadata_diagnostics(body::Vector{UInt8},
                                      source_url::AbstractString;
                                      ephemeris_capture=nothing,
                                      request_started=nothing,
                                      receipt_completed=nothing,
                                      monotonic_started_ns::Integer=0,
                                      contract::AbstractString=
                                          L1_METADATA_CONTRACT_VERSION)
    _l1_check_contract(contract)
    parsed = try
        JSON3.read(String(copy(body)))
    catch error
        error isa InterruptException && rethrow()
        nothing
    end
    parsed isa AbstractVector || return _l1_metadata_record(
        String[], 0, "missing_noaa_source_field",
        String[], 0, "missing_noaa_active_field";
        ephemeris_capture=ephemeris_capture,
        contract=contract,
    )

    source_tokens = String[]
    active_source_tokens = String[]
    source_rows = 0
    active_boolean_rows = 0
    for row in parsed
        raw_source = _l1_object_field(row, :source)
        source = if raw_source isa AbstractString
            token = String(raw_source)
            !isempty(token) && strip(token) == token ? token : nothing
        else
            nothing
        end
        if source !== nothing
            source_rows += 1
            push!(source_tokens, source)
        end

        active = _l1_object_field(row, :active)
        if active isa Bool
            active_boolean_rows += 1
            active && source !== nothing && push!(active_source_tokens, source)
        end
    end
    row_count = length(parsed)
    identity_status = if row_count > 0 && source_rows == row_count
        "bound_noaa_source_field"
    elseif source_rows > 0
        "partial_noaa_source_field"
    else
        "missing_noaa_source_field"
    end
    active_status = if row_count > 0 && active_boolean_rows == row_count
        "bound_noaa_active_field"
    elseif active_boolean_rows > 0
        "partial_noaa_active_field"
    else
        "missing_noaa_active_field"
    end
    target = _l1_measurement_target(parsed)
    quality_binding = _l1_quality_binding(
        source_url, target.target; contract=contract,
    )
    ephemeris_binding = nothing
    if ephemeris_capture !== nothing
        request_started isa DateTime && receipt_completed isa DateTime || error(
            "static stack L1 ephemeris binding requires measurement receipt clocks",
        )
        ephemeris_binding = if target.target === nothing
            (
                status=target.status,
                record=nothing,
                available_before_issue=false,
            )
        else
            _l1_ephemeris_position(
                ephemeris_capture, target.target,
                request_started, receipt_completed,
                Int(monotonic_started_ns);
                contract=contract,
            )
        end
    end
    metadata = _l1_metadata_record(
        source_tokens, source_rows, identity_status,
        active_source_tokens, active_boolean_rows, active_status;
        quality_binding=quality_binding,
        ephemeris_capture=ephemeris_capture,
        ephemeris_binding=ephemeris_binding,
        contract=contract,
    )
    _l1_authoritative_rtsw_url(source_url) && return metadata
    return _l1_metadata_record(
        metadata.source_tokens, metadata.source_rows,
        "untrusted_non_noaa_rtsw_endpoint",
        metadata.active_source_tokens, metadata.active_boolean_rows,
        "untrusted_non_noaa_rtsw_endpoint";
        quality_binding=_l1_quality_binding(
            "", target.target; contract=contract,
        ),
        ephemeris_capture=ephemeris_capture,
        ephemeris_binding=ephemeris_binding,
        contract=contract,
    )
end

function _l1_no_response_metadata(ephemeris_capture=nothing;
                                      contract::AbstractString=
                                          L1_METADATA_CONTRACT_VERSION)
    ephemeris_binding = ephemeris_capture === nothing ? nothing : (
        status="unavailable_no_measurement_response",
        record=nothing,
        available_before_issue=false,
    )
    return _l1_metadata_record(
        String[], 0, "unavailable_no_http_response",
        String[], 0, "unavailable_no_http_response";
        ephemeris_capture=ephemeris_capture,
        ephemeris_binding=ephemeris_binding,
        contract=contract,
    )
end

function _l1_record_payload(record)
    return (
        schema_version=String(record.schema_version),
        source_name=String(record.source_name),
        source_url=String(record.source_url),
        request_started_utc=String(record.request_started_utc),
        receipt_completed_utc=String(record.receipt_completed_utc),
        monotonic_started_ns=Int(record.monotonic_started_ns),
        monotonic_completed_ns=Int(record.monotonic_completed_ns),
        capture_outcome=String(record.capture_outcome),
        transport_error_type=String(record.transport_error_type),
        transport_error_message=String(record.transport_error_message),
        http_status=Int(record.http_status),
        http_date=String(record.http_date),
        http_etag=String(record.http_etag),
        http_last_modified=String(record.http_last_modified),
        body_bytes=Int(record.body_bytes),
        body_sha256=String(record.body_sha256),
        raw_relative_path=String(record.raw_relative_path),
        json_valid=Bool(record.json_valid),
        array_valid=Bool(record.array_valid),
        row_count=Int(record.row_count),
        minimum_time_tag=String(record.minimum_time_tag),
        maximum_time_tag=String(record.maximum_time_tag),
        metadata_provenance=_l1_metadata_payload(record.metadata_provenance),
        sequence=Int(record.sequence),
        previous_record_relative_path=String(record.previous_record_relative_path),
        previous_record_sha256=String(record.previous_record_sha256),
    )
end

function _l1_record_sha256(record)
    payload = JSON3.write(_l1_record_payload(record))
    return _l1_sha256(codeunits(payload))
end

_l1_latest_relative(source_name::AbstractString) =
    joinpath("latest", String(source_name) * ".json")

function _l1_latest_path(root::AbstractString, source_name::AbstractString)
    return _l1_resolve_relative(
        root, _l1_latest_relative(source_name), "latest pointer path",
    )
end

function _l1_read_latest(root::AbstractString, source_name::AbstractString)
    path = _l1_latest_path(root, source_name)
    isfile(path) || return (
        sequence=0,
        record_relative_path="",
        record_sha256=L1_RECEIPT_ZERO_SHA256,
    )
    islink(path) && throw(ArgumentError(
        "static stack L1 latest pointer must not be a symbolic link: $path",
    ))
    value = JSON3.read(read(path, String))
    String(value.schema_version) == L1_RECEIPT_SCHEMA_VERSION ||
        throw(ArgumentError("static stack L1 latest pointer has the wrong schema"))
    String(value.source_name) == String(source_name) || throw(ArgumentError(
        "static stack L1 latest pointer changed source identity",
    ))
    sequence = Int(value.sequence)
    sequence >= 1 || throw(ArgumentError(
        "static stack L1 latest pointer has an invalid sequence",
    ))
    relative = String(value.record_relative_path)
    _l1_resolve_relative(root, relative, "latest record path")
    checksum = String(value.record_sha256)
    occursin(r"^[0-9a-f]{64}$", checksum) || throw(ArgumentError(
        "static stack L1 latest pointer has a malformed checksum",
    ))
    return (
        sequence=sequence,
        record_relative_path=relative,
        record_sha256=checksum,
    )
end

function _l1_reject_existing_source_url_reuse(root::AbstractString,
                                                   sources)
    names_by_url = Dict{String,String}(
        _l1_normalized_source_url(source.url) => String(source.name)
        for source in sources
    )
    latest_directory = _l1_resolve_relative(
        root, "latest", "latest directory",
    )
    ispath(latest_directory) || return nothing
    isdir(latest_directory) && !islink(latest_directory) || error(
        "static stack L1 latest path is not a regular directory",
    )
    for entry in readdir(latest_directory)
        endswith(entry, ".json") || error(
            "static stack L1 latest directory contains an unexpected entry",
        )
        source_name = entry[1:(end - 5)]
        occursin(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", source_name) || error(
            "static stack L1 latest pointer has an unsafe source name",
        )
        latest = _l1_read_latest(root, source_name)
        record_path = _l1_resolve_relative(
            root, latest.record_relative_path, "latest record path",
        )
        isfile(record_path) && !islink(record_path) || error(
            "static stack L1 latest record is missing or not regular",
        )
        record = JSON3.read(read(record_path, String))
        String(record.source_name) == source_name || error(
            "static stack L1 latest record changed source identity",
        )
        _l1_record_sha256(record) == String(record.record_sha256) ==
            latest.record_sha256 || error(
            "static stack L1 latest record checksum mismatch",
        )
        identity = _l1_normalized_source_url(String(record.source_url))
        prior_name = get(names_by_url, identity, source_name)
        prior_name == source_name || throw(ArgumentError(
            "static stack L1 source URL is already bound to $prior_name",
        ))
        names_by_url[identity] = source_name
    end
    return nothing
end

function _l1_store_raw!(root::AbstractString, body::Vector{UInt8})
    checksum = _l1_sha256(body)
    relative = joinpath("raw", checksum[1:2], checksum * ".raw")
    path = _l1_resolve_relative(root, relative, "raw object path")
    if isfile(path)
        islink(path) && throw(ArgumentError(
            "static stack L1 raw object must not be a symbolic link: $path",
        ))
        _l1_sha256(read(path)) == checksum || error(
            "static stack L1 content-addressed raw object is corrupt: $path",
        )
    else
        _l1_atomic_bytes(root, relative, body)
        _l1_sha256(read(path)) == checksum || error(
            "static stack L1 raw object failed post-write verification: $path",
        )
    end
    return relative, checksum
end

function _l1_record_relative(source_name::AbstractString,
                                 sequence::Integer)
    sequence >= 1 || throw(ArgumentError(
        "static stack L1 record sequence must be positive",
    ))
    token = lpad(string(sequence), 20, '0')
    return joinpath("records", String(source_name), token * ".json")
end

function _l1_validate_predecessor(root::AbstractString, source,
                                      receipt_completed::DateTime)
    prior = _l1_read_latest(root, source.name)
    if prior.sequence == 0
        relative_directory = joinpath("records", String(source.name))
        directory = _l1_resolve_relative(
            root, relative_directory, "source record directory",
        )
        if ispath(directory)
            isdir(directory) || error(
                "static stack L1 source record path is not a directory: $directory",
            )
            isempty(readdir(directory)) || error(
                "static stack L1 source has orphan records without a latest pointer",
            )
        end
        return prior
    end

    verified = _l1_verify_source(
        root, source; require_nonempty=true, head_only=true,
    )
    verified.latest_record_sha256 == prior.record_sha256 || error(
        "static stack L1 predecessor changed during validation",
    )
    receipt_completed >= verified.latest_receipt_completed_utc ||
        throw(ArgumentError(
            "static stack L1 receipt UTC regressed behind its predecessor",
        ))
    next_relative = _l1_record_relative(source.name, prior.sequence + 1)
    next_path = _l1_resolve_relative(
        root, next_relative, "next record path",
    )
    ispath(next_path) && error(
        "static stack L1 next sequence path already exists outside the current chain",
    )
    return prior
end

function _l1_commit_record!(root::AbstractString, source,
                                request_started::DateTime,
                                receipt_completed::DateTime,
                                monotonic_started_ns::Int,
                                monotonic_completed_ns::Int,
                                evidence)
    receipt_completed >= request_started || throw(ArgumentError(
        "static stack L1 receipt completion precedes request start",
    ))
    monotonic_completed_ns >= monotonic_started_ns || throw(ArgumentError(
        "static stack L1 monotonic completion precedes request start",
    ))
    prior = _l1_validate_predecessor(root, source, receipt_completed)
    base_record = (
        schema_version=L1_RECEIPT_SCHEMA_VERSION,
        source_name=String(source.name),
        source_url=String(source.url),
        request_started_utc=_l1_utc(request_started),
        receipt_completed_utc=_l1_utc(receipt_completed),
        monotonic_started_ns=monotonic_started_ns,
        monotonic_completed_ns=monotonic_completed_ns,
        capture_outcome=String(evidence.capture_outcome),
        transport_error_type=String(evidence.transport_error_type),
        transport_error_message=String(evidence.transport_error_message),
        http_status=Int(evidence.http_status),
        http_date=String(evidence.http_date),
        http_etag=String(evidence.http_etag),
        http_last_modified=String(evidence.http_last_modified),
        body_bytes=Int(evidence.body_bytes),
        body_sha256=String(evidence.body_sha256),
        raw_relative_path=String(evidence.raw_relative_path),
        json_valid=Bool(evidence.json_valid),
        array_valid=Bool(evidence.array_valid),
        row_count=Int(evidence.row_count),
        minimum_time_tag=String(evidence.minimum_time_tag),
        maximum_time_tag=String(evidence.maximum_time_tag),
        metadata_provenance=_l1_metadata_payload(evidence.metadata_provenance),
        sequence=prior.sequence + 1,
        previous_record_relative_path=prior.record_relative_path,
        previous_record_sha256=prior.record_sha256,
    )
    record_sha256 = _l1_record_sha256(base_record)
    relative = _l1_record_relative(source.name, base_record.sequence)
    path = _l1_resolve_relative(root, relative, "record path")
    record = merge(base_record, (record_sha256=record_sha256,))
    ispath(path) && error("static stack L1 receipt record identity collision: $path")
    _l1_atomic_text(root, relative, JSON3.write(record))
    _l1_write_latest!(root, source, record.sequence, relative, record_sha256)
    return merge(record, (record_relative_path=relative,))
end

function _l1_write_latest!(root::AbstractString, source, sequence::Integer,
                               relative::AbstractString,
                               record_sha256::AbstractString)
    return _l1_atomic_text(
        root,
        _l1_latest_relative(source.name),
        JSON3.write((
            schema_version=L1_RECEIPT_SCHEMA_VERSION,
            source_name=String(source.name),
            sequence=Int(sequence),
            record_relative_path=String(relative),
            record_sha256=String(record_sha256),
        )),
        replace=true,
    )
end

"""
Finish a capture that stopped after its record was written and before the latest pointer moved. The
pointer moves only to a complete record that directly follows the chain head and names it as its
predecessor. Every other leftover stays in place and fails the checks that follow.
"""
function _l1_finish_interrupted_record!(root::AbstractString, source)
    head = _l1_read_latest(root, source.name)
    relative = _l1_record_relative(source.name, head.sequence + 1)
    path = _l1_resolve_relative(root, relative, "next record path")
    isfile(path) && !islink(path) || return nothing
    try
        checksum = String(JSON3.read(read(path, String)).record_sha256)
        walk = _l1_walk_source(
            root, source,
            (sequence=head.sequence + 1, record_relative_path=relative,
             record_sha256=checksum);
            head_only=false, stop_sequence=head.sequence,
        )
        walk.shas == [checksum] &&
            walk.current.record_relative_path == head.record_relative_path &&
            walk.current.record_sha256 == head.record_sha256 || return nothing
        head.sequence == 0 || only(walk.receipts) >= _l1_verify_source(
            root, source; require_nonempty=true, head_only=true,
        ).latest_receipt_completed_utc || return nothing
        _l1_write_latest!(root, source, head.sequence + 1, relative, checksum)
        @warn "Finished an interrupted L1 capture" source=source.name sequence=head.sequence + 1
    catch error
        error isa InterruptException && rethrow()
    end
    return nothing
end

"""
Move raw bodies that no record refers to into `interrupted/`. They remain when a capture stops after
storing a response and before writing its record. `verified` holds the complete audit of every
configured source; an archive with other sources is left unchanged.
"""
function _l1_set_aside_unrecorded_raw!(root::AbstractString, verified)
    records = _l1_resolve_relative(root, "records", "records directory")
    isdir(records) || return nothing
    issubset(readdir(records), [entry.source_name for entry in verified]) ||
        return nothing
    referenced = reduce(
        union!, (entry.raw_relative_paths for entry in verified);
        init=Set{String}(),
    )
    for relative in _l1_tree_files(root, "raw"; allow_missing=true)
        relative in referenced && continue
        folder = _l1_mkpath_relative(root, "interrupted", "interrupted folder")
        Base.Filesystem.rename(
            _l1_resolve_relative(root, relative, "raw object path"),
            joinpath(folder, basename(relative)),
        )
        @warn "Set aside an L1 response without a receipt record" file=basename(relative)
    end
    return nothing
end

function _l1_install_record!(root::AbstractString, source,
                                 response, request_started::DateTime,
                                 receipt_completed::DateTime,
                                 monotonic_started_ns::Int,
                                 monotonic_completed_ns::Int;
                                 ephemeris_capture=nothing)
    status = Int(getproperty(response, :status))
    100 <= status <= 599 || throw(ArgumentError(
        "static stack L1 HTTP status must lie between 100 and 599",
    ))
    body = _l1_response_body(response)
    diagnostic = _l1_body_diagnostics(body)
    _l1_metadata_diagnostics(
        body, source.url;
        ephemeris_capture=ephemeris_capture,
        request_started=request_started,
        receipt_completed=receipt_completed,
        monotonic_started_ns=monotonic_started_ns,
    )
    prior = _l1_validate_predecessor(root, source, receipt_completed)
    stored_ephemeris = ephemeris_capture === nothing ? nothing :
                       _l1_store_ephemeris!(root, ephemeris_capture)
    metadata = _l1_metadata_diagnostics(
        body, source.url;
        ephemeris_capture=stored_ephemeris,
        request_started=request_started,
        receipt_completed=receipt_completed,
        monotonic_started_ns=monotonic_started_ns,
    )
    raw_relative, body_sha256 = _l1_store_raw!(root, body)
    evidence = (
        capture_outcome="http_response",
        transport_error_type="",
        transport_error_message="",
        http_status=status,
        http_date=_l1_header(response, "date"),
        http_etag=_l1_header(response, "etag"),
        http_last_modified=_l1_header(response, "last-modified"),
        body_bytes=length(body),
        body_sha256=body_sha256,
        raw_relative_path=raw_relative,
        json_valid=diagnostic.json_valid,
        array_valid=diagnostic.array_valid,
        row_count=diagnostic.row_count,
        minimum_time_tag=diagnostic.minimum_time_tag,
        maximum_time_tag=diagnostic.maximum_time_tag,
        metadata_provenance=metadata,
    )
    # Revalidation inside commit closes the gap between raw installation and
    # advancing the chain head.
    prior == _l1_read_latest(root, source.name) || error(
        "static stack L1 predecessor changed before record commit",
    )
    return _l1_commit_record!(
        root, source, request_started, receipt_completed,
        monotonic_started_ns, monotonic_completed_ns, evidence,
    )
end

function _l1_install_transport_error!(root::AbstractString, source,
                                          error_value,
                                          request_started::DateTime,
                                          receipt_completed::DateTime,
                                          monotonic_started_ns::Int,
                                          monotonic_completed_ns::Int;
                                          ephemeris_capture=nothing)
    prior = _l1_validate_predecessor(root, source, receipt_completed)
    stored_ephemeris = ephemeris_capture === nothing ? nothing :
                       _l1_store_ephemeris!(root, ephemeris_capture)
    evidence = (
        capture_outcome="transport_error",
        transport_error_type=string(typeof(error_value)),
        transport_error_message=sprint(showerror, error_value),
        http_status=0,
        http_date="",
        http_etag="",
        http_last_modified="",
        body_bytes=0,
        body_sha256=L1_RECEIPT_ZERO_SHA256,
        raw_relative_path="",
        json_valid=false,
        array_valid=false,
        row_count=0,
        minimum_time_tag="",
        maximum_time_tag="",
        metadata_provenance=_l1_no_response_metadata(stored_ephemeris),
    )
    prior == _l1_read_latest(root, source.name) || error(
        "static stack L1 predecessor changed before transport-error record commit",
    )
    return _l1_commit_record!(
        root, source, request_started, receipt_completed,
        monotonic_started_ns, monotonic_completed_ns, evidence,
    )
end

function _l1_with_lock(work::Function, root::AbstractString;
                           timeout_sec::Real=30.0)
    timeout = Float64(timeout_sec)
    isfinite(timeout) && timeout >= 0.0 || throw(ArgumentError(
        "static stack L1 lock timeout must be finite and nonnegative",
    ))
    lock_path = joinpath(root, ".collector.lock")
    deadline = time() + timeout
    owner = false
    while owner === false
        !islink(lock_path) || throw(ArgumentError(
            "static stack L1 collector lock must not be a symbolic link",
        ))
        owner = Pidfile.trymkpidlock(
            lock_path; stale_age=900.0, refresh=300.0,
        )
        owner === false || break
        time() < deadline || error("timed out waiting for static stack L1 collector lock")
        sleep(0.05)
    end
    try
        return work()
    finally
        close(owner)
    end
end

function capture_l1_receipts!(root::AbstractString;
        sources=L1_RECEIPT_SOURCES,
        http_get::Function=HTTP.get,
        ephemeris_http_get::Union{Nothing,Function}=nothing,
        utc_clock::Function=() -> now(UTC),
        monotonic_clock::Function=time_ns,
        lock_timeout_sec::Real=30.0,
        verify_existing::Bool=true)
    isempty(sources) && throw(ArgumentError("static stack L1 sources must not be empty"))
    validated_sources = map(_l1_validate_source, sources)
    length(unique(lowercase(source.name) for source in validated_sources)) ==
        length(validated_sources) || throw(ArgumentError(
            "static stack L1 source names must be unique ignoring case",
        ))
    _l1_reject_reused_source_urls(validated_sources)
    storage = _l1_validate_root(root; create=true)
    return _l1_with_lock(storage; timeout_sec=lock_timeout_sec) do
        for source in validated_sources
            _l1_finish_interrupted_record!(storage, source)
        end
        _l1_reject_existing_source_url_reuse(
            storage, validated_sources,
        )
        if verify_existing
            verified = map(validated_sources) do source
                # Forgetting the memo first makes this a complete audit, and storing it lets the
                # next issue step verify only the records that follow.
                _l1_memo_forget!(storage, source)
                _l1_verify_source(
                    storage, source; require_nonempty=false, memo=true,
                )
            end
            _l1_set_aside_unrecorded_raw!(storage, verified)
        end
        ephemeris_capture = ephemeris_http_get === nothing ? nothing :
                            _l1_capture_ephemeris(
                                ephemeris_http_get,
                                utc_clock,
                                monotonic_clock,
                            )
        records = NamedTuple[]
        for source in validated_sources
            started_utc = utc_clock()
            started_ns = Int(monotonic_clock())
            transport_error = nothing
            response = try
                http_get(
                    String(source.url);
                    connect_timeout=15,
                    read_idle_timeout=30,
                    retries=0,
                    status_exception=false,
                )
            catch error_value
                error_value isa InterruptException && rethrow()
                transport_error = error_value
                nothing
            end
            completed_ns = Int(monotonic_clock())
            completed_utc = utc_clock()
            record = if transport_error !== nothing
                _l1_install_transport_error!(
                    storage, source, transport_error, started_utc, completed_utc,
                    started_ns, completed_ns;
                    ephemeris_capture=ephemeris_capture,
                )
            else
                _l1_install_record!(
                    storage, source, response, started_utc, completed_utc,
                    started_ns, completed_ns;
                    ephemeris_capture=ephemeris_capture,
                )
            end
            push!(records, record)
        end
        return records
    end
end

function _l1_source_record_files(root::AbstractString,
                                     source_name::AbstractString)
    relative_directory = joinpath("records", String(source_name))
    directory = _l1_resolve_relative(
        root, relative_directory, "source record directory",
    )
    ispath(directory) || return Set{String}()
    isdir(directory) && !islink(directory) || error(
        "static stack L1 source record directory is not regular: $directory",
    )
    files = Set{String}()
    for entry in readdir(directory)
        relative = joinpath(relative_directory, entry)
        path = _l1_resolve_relative(root, relative, "source record entry")
        isfile(path) && !islink(path) || error(
            "static stack L1 source record entry is not a regular file: $path",
        )
        push!(files, relative)
    end
    return files
end

function _l1_ephemeris_capture_from_metadata(root::AbstractString,
                                                  metadata,
                                                  raw_paths::Set{String})
    outcome = String(metadata.ephemeris_capture_outcome)
    outcome == "not_requested" && return nothing
    request_started = _l1_parse_utc(metadata.ephemeris_request_started_utc)
    receipt_completed = _l1_parse_utc(metadata.ephemeris_receipt_completed_utc)
    receipt_completed >= request_started || error(
        "static stack L1 ephemeris receipt completion precedes request start",
    )
    monotonic_started = Int(metadata.ephemeris_monotonic_started_ns)
    monotonic_completed = Int(metadata.ephemeris_monotonic_completed_ns)
    monotonic_completed >= monotonic_started || error(
        "static stack L1 ephemeris monotonic completion precedes request start",
    )

    if outcome == "transport_error"
        isempty(String(metadata.ephemeris_transport_error_type)) && error(
            "static stack L1 ephemeris transport error omits its exception type",
        )
        Int(metadata.ephemeris_http_status) == 0 &&
            isempty(String(metadata.ephemeris_http_date)) &&
            isempty(String(metadata.ephemeris_http_etag)) &&
            isempty(String(metadata.ephemeris_http_last_modified)) &&
            Int(metadata.ephemeris_source_object_bytes) == 0 &&
            String(metadata.ephemeris_source_object_sha256) ==
                L1_RECEIPT_ZERO_SHA256 &&
            isempty(String(metadata.ephemeris_source_object_raw_relative_path)) ||
            error("static stack L1 ephemeris transport-error evidence is inconsistent")
        return (
            capture_outcome=outcome,
            transport_error_type=String(metadata.ephemeris_transport_error_type),
            transport_error_message=String(
                metadata.ephemeris_transport_error_message,
            ),
            request_started_utc=String(metadata.ephemeris_request_started_utc),
            receipt_completed_utc=String(metadata.ephemeris_receipt_completed_utc),
            monotonic_started_ns=monotonic_started,
            monotonic_completed_ns=monotonic_completed,
            http_status=0,
            http_date=String(metadata.ephemeris_http_date),
            http_etag=String(metadata.ephemeris_http_etag),
            http_last_modified=String(metadata.ephemeris_http_last_modified),
            body=UInt8[],
            body_bytes=0,
            body_sha256=L1_RECEIPT_ZERO_SHA256,
            raw_relative_path="",
        )
    end
    outcome == "http_response" || error(
        "static stack L1 ephemeris capture has an unknown outcome",
    )
    isempty(String(metadata.ephemeris_transport_error_type)) &&
        isempty(String(metadata.ephemeris_transport_error_message)) || error(
            "static stack L1 ephemeris HTTP response contains transport-error metadata",
        )
    status = Int(metadata.ephemeris_http_status)
    100 <= status <= 599 || error(
        "static stack L1 ephemeris HTTP response has an invalid status",
    )
    checksum = String(metadata.ephemeris_source_object_sha256)
    occursin(r"^[0-9a-f]{64}$", checksum) || error(
        "static stack L1 ephemeris source-object checksum is malformed",
    )
    expected_relative = joinpath("raw", checksum[1:2], checksum * ".raw")
    relative = normpath(String(
        metadata.ephemeris_source_object_raw_relative_path,
    ))
    relative == expected_relative || error(
        "static stack L1 ephemeris source-object path is not content addressed",
    )
    path = _l1_resolve_relative(root, relative, "ephemeris raw path")
    isfile(path) && !islink(path) || error(
        "static stack L1 ephemeris source object is missing or not regular",
    )
    _l1_count_read!(:ephemeris_raw)
    body = read(path)
    _l1_sha256(body) == checksum || error(
        "static stack L1 ephemeris source-object checksum mismatch",
    )
    length(body) == Int(metadata.ephemeris_source_object_bytes) || error(
        "static stack L1 ephemeris source-object size mismatch",
    )
    push!(raw_paths, relative)
    return (
        capture_outcome=outcome,
        transport_error_type="",
        transport_error_message="",
        request_started_utc=String(metadata.ephemeris_request_started_utc),
        receipt_completed_utc=String(metadata.ephemeris_receipt_completed_utc),
        monotonic_started_ns=monotonic_started,
        monotonic_completed_ns=monotonic_completed,
        http_status=status,
        http_date=String(metadata.ephemeris_http_date),
        http_etag=String(metadata.ephemeris_http_etag),
        http_last_modified=String(metadata.ephemeris_http_last_modified),
        body=body,
        body_bytes=length(body),
        body_sha256=checksum,
        raw_relative_path=relative,
    )
end

# Archived metadata is recomputed under the contract version it declares, so
# pre-amendment operational records keep verifying with their DSCOVR-only rules.
function _l1_record_contract(record)
    value = _l1_object_field(record.metadata_provenance,
                                 :metadata_contract_version)
    value isa AbstractString || error(
        "static stack L1 metadata contract version is missing",
    )
    return _l1_check_contract(value)
end

function _l1_verify_response_evidence(root::AbstractString, record,
                                          raw_paths::Set{String})
    isempty(String(record.transport_error_type)) &&
        isempty(String(record.transport_error_message)) || error(
            "static stack L1 HTTP response contains transport-error metadata",
        )
    status = Int(record.http_status)
    100 <= status <= 599 || error("static stack L1 HTTP response has an invalid status")
    body_sha256 = String(record.body_sha256)
    occursin(r"^[0-9a-f]{64}$", body_sha256) || error(
        "static stack L1 raw response checksum is malformed",
    )
    expected_relative = joinpath(
        "raw", body_sha256[1:2], body_sha256 * ".raw",
    )
    raw_relative = normpath(String(record.raw_relative_path))
    raw_relative == expected_relative || error(
        "static stack L1 raw response path is not content addressed",
    )
    raw_path = _l1_resolve_relative(root, raw_relative, "raw path")
    isfile(raw_path) && !islink(raw_path) || error(
        "static stack L1 raw response is missing or not regular",
    )
    _l1_count_read!(:raw)
    bytes = read(raw_path)
    _l1_sha256(bytes) == body_sha256 || error(
        "static stack L1 raw response checksum mismatch",
    )
    length(bytes) == Int(record.body_bytes) || error(
        "static stack L1 raw response size mismatch",
    )
    diagnostic = _l1_body_diagnostics(bytes)
    diagnostic.json_valid == Bool(record.json_valid) &&
        diagnostic.array_valid == Bool(record.array_valid) &&
        diagnostic.row_count == Int(record.row_count) &&
        diagnostic.minimum_time_tag == String(record.minimum_time_tag) &&
        diagnostic.maximum_time_tag == String(record.maximum_time_tag) || error(
            "static stack L1 raw-response diagnostics changed",
        )
    ephemeris_capture = _l1_ephemeris_capture_from_metadata(
        root, record.metadata_provenance, raw_paths,
    )
    _l1_metadata_payload(record.metadata_provenance) ==
        _l1_metadata_diagnostics(
            bytes, record.source_url;
            ephemeris_capture=ephemeris_capture,
            request_started=_l1_parse_utc(record.request_started_utc),
            receipt_completed=_l1_parse_utc(record.receipt_completed_utc),
            monotonic_started_ns=Int(record.monotonic_started_ns),
            contract=_l1_record_contract(record),
        ) || error(
            "static stack L1 raw-response metadata provenance changed",
        )
    push!(raw_paths, raw_relative)
    return nothing
end

function _l1_verify_transport_error(root::AbstractString, record,
                                        raw_paths::Set{String})
    isempty(String(record.transport_error_type)) && error(
        "static stack L1 transport-error record omits its exception type",
    )
    Int(record.http_status) == 0 &&
        isempty(String(record.http_date)) &&
        isempty(String(record.http_etag)) &&
        isempty(String(record.http_last_modified)) &&
        Int(record.body_bytes) == 0 &&
        String(record.body_sha256) == L1_RECEIPT_ZERO_SHA256 &&
        isempty(String(record.raw_relative_path)) &&
        !Bool(record.json_valid) &&
        !Bool(record.array_valid) &&
        Int(record.row_count) == 0 &&
        isempty(String(record.minimum_time_tag)) &&
        isempty(String(record.maximum_time_tag)) || error(
            "static stack L1 transport-error evidence fields are inconsistent",
        )
    ephemeris_capture = _l1_ephemeris_capture_from_metadata(
        root, record.metadata_provenance, raw_paths,
    )
    _l1_metadata_payload(record.metadata_provenance) ==
        _l1_no_response_metadata(
            ephemeris_capture; contract=_l1_record_contract(record),
        ) || error(
            "static stack L1 transport-error metadata provenance is inconsistent",
        )
    return nothing
end

# Instrumentation for the per-issue cost tests (G11-06/G11-08): counts archive
# file reads by kind (:record, :raw, :ephemeris_raw, :cutoff). Counting only.
const _L1_READ_COUNTS = Dict{Symbol,Int}()
_l1_count_read!(kind::Symbol) =
    (_L1_READ_COUNTS[kind] = get(_L1_READ_COUNTS, kind, 0) + 1; nothing)
_l1_reset_read_counts!() = (empty!(_L1_READ_COUNTS); nothing)
_l1_read_count(kind::Symbol) = get(_L1_READ_COUNTS, kind, 0)

# In-process memo of fully verified source-chain prefixes (G11-06/G11-08).
# Keyed by (storage realpath, source name, source URL). A memo is used only when
# its head record still hashes to the memoized checksum and its last FULL
# verification is younger than L1_VERIFY_MEMO_MAX_AGE_SEC[] (default 24 h);
# otherwise the whole chain is verified again. Incremental verifications keep the
# original full-verification time, so a full re-check happens at least once per
# maximum age. The prospective scheduler lifts the maximum age while it runs,
# because re-reading a long archive does not fit into an issue window; run
# `verify_l1_receipts` separately for a complete audit. Public verifiers default
# to full verification without the memo.
const L1_VERIFY_MEMO_MAX_AGE_SEC = Ref(24.0 * 3600.0)
const _L1_VERIFY_MEMO = Dict{Tuple{String,String,String},Any}()
const _L1_VERIFY_MEMO_LOCK = ReentrantLock()

_l1_memo_key(root::AbstractString, source) =
    (String(root), String(source.name), String(source.url))

function _l1_clear_verify_memo!()
    lock(() -> empty!(_L1_VERIFY_MEMO), _L1_VERIFY_MEMO_LOCK)
    return nothing
end

function _l1_memo_lookup(root::AbstractString, source)
    key = _l1_memo_key(root, source)
    entry = lock(() -> get(_L1_VERIFY_MEMO, key, nothing),
                 _L1_VERIFY_MEMO_LOCK)
    entry === nothing && return nothing
    age_sec = (time_ns() - entry.verified_ns) / 1.0e9
    if !(0.0 <= age_sec <= Float64(L1_VERIFY_MEMO_MAX_AGE_SEC[]))
        lock(() -> delete!(_L1_VERIFY_MEMO, key), _L1_VERIFY_MEMO_LOCK)
        return nothing
    end
    return entry
end

function _l1_memo_store!(root::AbstractString, source, entry)
    key = _l1_memo_key(root, source)
    lock(() -> (_L1_VERIFY_MEMO[key] = entry), _L1_VERIFY_MEMO_LOCK)
    return nothing
end

function _l1_memo_forget!(root::AbstractString, source)
    key = _l1_memo_key(root, source)
    lock(() -> delete!(_L1_VERIFY_MEMO, key), _L1_VERIFY_MEMO_LOCK)
    return nothing
end

# Re-read and rehash one memoized record: the memo is trusted only while the
# record file at its sequence path still carries the memoized checksum.
function _l1_memo_head_intact(root::AbstractString, source, entry,
                                  sequence::Int)
    1 <= sequence <= entry.records || return false
    relative = entry.paths[sequence]
    relative == _l1_record_relative(source.name, sequence) || return false
    path = _l1_resolve_relative(root, relative, "memoized record path")
    isfile(path) && !islink(path) || return false
    record = try
        _l1_count_read!(:record)
        JSON3.read(read(path, String))
    catch error
        error isa InterruptException && rethrow()
        return false
    end
    return try
        _l1_record_sha256(record) == String(record.record_sha256) ==
            entry.shas[sequence] && Int(record.sequence) == sequence
    catch error
        error isa InterruptException && rethrow()
        false
    end
end

function _l1_source_result(source, entry, sequence::Int)
    return (
        source_name=String(source.name),
        records=sequence,
        latest_record_sha256=entry.shas[sequence],
        latest_receipt_completed_utc=entry.receipts[sequence],
        record_relative_paths=Set{String}(entry.paths[1:sequence]),
        raw_relative_paths=reduce(union!, entry.raws[1:sequence];
                                  init=Set{String}()),
    )
end

# Backward hash-chain walk from `current` that fully verifies every record with
# sequence > stop_sequence. Returns per-record evidence in descending sequence.
function _l1_walk_source(root::AbstractString, source, current;
                             head_only::Bool, stop_sequence::Int)
    seen = Set{String}()
    shas = String[]
    receipts = DateTime[]
    paths = String[]
    raws = Set{String}[]
    expected_sequence = current.sequence
    newer_receipt = nothing
    while !isempty(current.record_relative_path) &&
          (stop_sequence == 0 || expected_sequence > stop_sequence)
        relative = normpath(current.record_relative_path)
        relative in seen && error("static stack L1 receipt chain contains a cycle")
        push!(seen, relative)
        path = _l1_resolve_relative(root, relative, "record path")
        isfile(path) && !islink(path) || error(
            "static stack L1 receipt record is missing or not regular: $path",
        )
        _l1_count_read!(:record)
        record = JSON3.read(read(path, String))
        String(record.schema_version) == L1_RECEIPT_SCHEMA_VERSION || error(
            "static stack L1 receipt record has the wrong schema",
        )
        String(record.source_name) == String(source.name) || error(
            "static stack L1 receipt source chain changed identity",
        )
        String(record.source_url) == String(source.url) || error(
            "static stack L1 receipt source URL changed identity",
        )
        Int(record.sequence) == expected_sequence || error(
            "static stack L1 receipt sequence is discontinuous",
        )
        checksum = _l1_record_sha256(record)
        checksum == String(record.record_sha256) == current.record_sha256 || error(
            "static stack L1 receipt record checksum mismatch",
        )
        relative == _l1_record_relative(source.name, expected_sequence) ||
            error("static stack L1 record path is not sequence addressed")

        record_raws = Set{String}()
        outcome = String(record.capture_outcome)
        if outcome == "http_response"
            _l1_verify_response_evidence(root, record, record_raws)
        elseif outcome == "transport_error"
            _l1_verify_transport_error(root, record, record_raws)
        else
            error("static stack L1 receipt record has an unknown capture outcome")
        end

        request_started = _l1_parse_utc(record.request_started_utc)
        receipt_completed = _l1_parse_utc(record.receipt_completed_utc)
        receipt_completed >= request_started || error(
            "static stack L1 receipt completion precedes request start",
        )
        if newer_receipt !== nothing
            newer_receipt >= receipt_completed || error(
                "static stack L1 receipt UTC regresses across sequence order",
            )
        end
        newer_receipt = receipt_completed
        Int(record.monotonic_completed_ns) >= Int(record.monotonic_started_ns) ||
            error("static stack L1 monotonic completion precedes request start")

        previous_path = String(record.previous_record_relative_path)
        previous_sha = String(record.previous_record_sha256)
        if isempty(previous_path)
            previous_sha == L1_RECEIPT_ZERO_SHA256 || error(
                "static stack L1 chain origin checksum is invalid",
            )
        else
            occursin(r"^[0-9a-f]{64}$", previous_sha) || error(
                "static stack L1 predecessor checksum is malformed",
            )
        end
        push!(shas, checksum)
        push!(receipts, receipt_completed)
        push!(paths, relative)
        push!(raws, record_raws)
        head_only && break
        current = (
            sequence=expected_sequence - 1,
            record_relative_path=previous_path,
            record_sha256=previous_sha,
        )
        expected_sequence -= 1
    end
    return (
        current=current, expected_sequence=expected_sequence, seen=seen,
        shas=shas, receipts=receipts, paths=paths, raws=raws,
    )
end

function _l1_verify_source(root::AbstractString, source;
                               require_nonempty::Bool,
                               head_only::Bool=false,
                               fixed_head=nothing,
                               require_complete_tree::Bool=true,
                               memo::Bool=false)
    current = fixed_head === nothing ?
        _l1_read_latest(root, source.name) : fixed_head
    if current.sequence == 0
        require_nonempty && error(
            "static stack L1 source has no receipt records: $(source.name)",
        )
        if require_complete_tree
            isempty(_l1_source_record_files(root, source.name)) || error(
                "static stack L1 source has orphan records without a latest pointer",
            )
        end
        return (
            source_name=String(source.name), records=0,
            latest_record_sha256=L1_RECEIPT_ZERO_SHA256,
            latest_receipt_completed_utc=nothing,
            record_relative_paths=Set{String}(),
            raw_relative_paths=Set{String}(),
        )
    end
    latest = current

    if head_only
        walk = _l1_walk_source(
            root, source, current; head_only=true, stop_sequence=0,
        )
        isempty(walk.shas) && error("static stack L1 receipt chain ended early")
        return (
            source_name=String(source.name),
            records=latest.sequence,
            latest_record_sha256=latest.record_sha256,
            latest_receipt_completed_utc=only(walk.receipts),
            record_relative_paths=walk.seen,
            raw_relative_paths=only(walk.raws),
        )
    end

    entry = memo ? _l1_memo_lookup(root, source) : nothing
    if entry !== nothing && current.sequence <= entry.records
        # Requested head lies inside the memoized prefix: trust it only if the
        # head identity matches and its record file still hashes correctly.
        sequence = Int(current.sequence)
        if normpath(current.record_relative_path) == entry.paths[sequence] &&
           current.record_sha256 == entry.shas[sequence] &&
           _l1_memo_head_intact(root, source, entry, sequence)
            result = _l1_source_result(source, entry, sequence)
            if require_complete_tree
                _l1_source_record_files(root, source.name) ==
                    result.record_relative_paths || error(
                    "static stack L1 source contains orphan or unchained record files",
                )
            end
            return result
        end
        _l1_memo_forget!(root, source)
        entry = nothing
    end

    stop_sequence = entry === nothing ? 0 : Int(entry.records)
    walk = _l1_walk_source(
        root, source, current; head_only=false, stop_sequence=stop_sequence,
    )
    if entry !== nothing
        # Suffix verified; require chain continuity into the memoized head.
        boundary = walk.current
        continuous = walk.expected_sequence == stop_sequence &&
            !isempty(boundary.record_relative_path) &&
            normpath(boundary.record_relative_path) == entry.paths[stop_sequence] &&
            boundary.record_sha256 == entry.shas[stop_sequence] &&
            last(walk.receipts) >= entry.receipts[stop_sequence] &&
            _l1_memo_head_intact(root, source, entry, stop_sequence)
        if !continuous
            _l1_memo_forget!(root, source)
            return _l1_verify_source(
                root, source; require_nonempty=require_nonempty,
                fixed_head=fixed_head,
                require_complete_tree=require_complete_tree, memo=memo,
            )
        end
        shas = vcat(entry.shas, reverse(walk.shas))
        receipts = vcat(entry.receipts, reverse(walk.receipts))
        paths = vcat(entry.paths, reverse(walk.paths))
        raws = vcat(entry.raws, reverse(walk.raws))
        verified_ns = entry.verified_ns
    else
        walk.expected_sequence == 0 || error("static stack L1 receipt chain ended early")
        shas = reverse(walk.shas)
        receipts = reverse(walk.receipts)
        paths = reverse(walk.paths)
        raws = reverse(walk.raws)
        verified_ns = time_ns()
    end
    merged = (
        records=length(shas), shas=shas, receipts=receipts, paths=paths,
        raws=raws, verified_ns=verified_ns,
    )
    merged.records == latest.sequence || error(
        "static stack L1 receipt chain ended early",
    )
    result = _l1_source_result(source, merged, merged.records)
    if require_complete_tree
        _l1_source_record_files(root, source.name) ==
            result.record_relative_paths || error(
            "static stack L1 source contains orphan or unchained record files",
        )
    end
    memo && _l1_memo_store!(root, source, merged)
    return result
end

function _l1_shallow_entries(root::AbstractString,
                                 relative::AbstractString,
                                 field::AbstractString)
    directory = _l1_resolve_relative(root, relative, field)
    isdir(directory) && !islink(directory) || error(
        "static stack L1 $field is missing or not a regular directory",
    )
    return readdir(directory)
end

function _l1_tree_files(root::AbstractString,
                            relative::AbstractString;
                            allow_missing::Bool)
    directory = _l1_resolve_relative(root, relative, "$relative directory")
    if !ispath(directory)
        allow_missing && return Set{String}()
        error("static stack L1 $relative directory is missing")
    end
    isdir(directory) && !islink(directory) || error(
        "static stack L1 $relative path is not a regular directory",
    )
    files = Set{String}()
    for (current, directories, names) in walkdir(directory; follow_symlinks=false)
        for name in directories
            path = joinpath(current, name)
            islink(path) && error(
                "static stack L1 $relative tree contains a symbolic-link directory: $path",
            )
        end
        for name in names
            path = joinpath(current, name)
            isfile(path) && !islink(path) || error(
                "static stack L1 $relative tree contains a non-regular file: $path",
            )
            relative_path = normpath(relpath(path, root))
            _l1_resolve_relative(root, relative_path, "$relative file")
            push!(files, relative_path)
        end
    end
    return files
end

function verify_l1_receipts(root::AbstractString;
                                 sources=L1_RECEIPT_SOURCES,
                                 memo::Bool=false)
    isempty(sources) && throw(ArgumentError(
        "static stack L1 verification sources must not be empty",
    ))
    storage = _l1_validate_root(root; create=false)
    validated_sources = map(_l1_validate_source, sources)
    length(unique(lowercase(source.name) for source in validated_sources)) ==
        length(validated_sources) || throw(ArgumentError(
            "static stack L1 source names must be unique ignoring case",
        ))
    _l1_reject_reused_source_urls(validated_sources)

    expected_names = Set(source.name for source in validated_sources)
    Set(_l1_shallow_entries(storage, "records", "records directory")) ==
        expected_names || error(
            "static stack L1 records directory does not match the configured sources",
        )
    expected_latest = Set(source.name * ".json" for source in validated_sources)
    Set(_l1_shallow_entries(storage, "latest", "latest directory")) ==
        expected_latest || error(
            "static stack L1 latest directory does not match the configured sources",
        )

    result = NamedTuple[]
    expected_raw = Set{String}()
    for source in validated_sources
        verified = _l1_verify_source(
            storage, source; require_nonempty=true, memo=memo,
        )
        union!(expected_raw, verified.raw_relative_paths)
        push!(result, (
            source_name=verified.source_name,
            records=verified.records,
            latest_record_sha256=verified.latest_record_sha256,
            latest_receipt_completed_utc=
                _l1_utc(verified.latest_receipt_completed_utc),
        ))
    end
    actual_raw = _l1_tree_files(
        storage, "raw"; allow_missing=isempty(expected_raw),
    )
    actual_raw == expected_raw || error(
        "static stack L1 raw store contains missing or orphan content",
    )
    return result
end

function _l1_issue_cutoff_relative(issue_time_utc::DateTime)
    token = Dates.format(issue_time_utc, dateformat"yyyymmddTHHMMSSsss") * "Z"
    return joinpath("issue_cutoffs", token * ".json")
end

const _L1_ISSUE_CUTOFF_FIELDS = (
    :schema_version,
    :receipt_schema_version,
    :issue_time_utc,
    :cutoff_relative_path,
    :sources,
)

const _L1_ISSUE_CUTOFF_SOURCE_FIELDS = (
    :source_name,
    :source_url,
    :sequence,
    :record_relative_path,
    :record_sha256,
    :latest_receipt_completed_utc,
)

function _l1_issue_cutoff_payload(cutoff)
    source_rows = [(
        source_name=String(row.source_name),
        source_url=String(row.source_url),
        sequence=Int(row.sequence),
        record_relative_path=String(row.record_relative_path),
        record_sha256=String(row.record_sha256),
        latest_receipt_completed_utc=String(row.latest_receipt_completed_utc),
    ) for row in cutoff.sources]
    return (
        schema_version=String(cutoff.schema_version),
        receipt_schema_version=String(cutoff.receipt_schema_version),
        issue_time_utc=String(cutoff.issue_time_utc),
        cutoff_relative_path=String(cutoff.cutoff_relative_path),
        sources=source_rows,
    )
end

_l1_issue_cutoff_sha256(cutoff) = _l1_sha256(
    codeunits(JSON3.write(_l1_issue_cutoff_payload(cutoff))),
)

function _l1_validate_cutoff_sources(sources)
    isempty(sources) && throw(ArgumentError(
        "static stack L1 cutoff sources must not be empty",
    ))
    validated = map(_l1_validate_source, sources)
    length(unique(lowercase(source.name) for source in validated)) ==
        length(validated) || throw(ArgumentError(
            "static stack L1 cutoff source names must be unique ignoring case",
        ))
    _l1_reject_reused_source_urls(validated)
    return validated
end

function _l1_verify_issue_cutoff(
        storage::AbstractString,
        issue_time_utc::DateTime,
        cutoff_relative_path::AbstractString,
        sources;
        memo::Bool=false)
    expected_relative = _l1_issue_cutoff_relative(issue_time_utc)
    relative = normpath(String(cutoff_relative_path))
    relative == expected_relative || throw(ArgumentError(
        "static stack L1 cutoff path does not match its issue time",
    ))
    path = _l1_resolve_relative(storage, relative, "issue cutoff path")
    isfile(path) && !islink(path) || throw(ArgumentError(
        "static stack L1 issue cutoff must be a regular non-symlink file",
    ))
    cutoff = JSON3.read(read(path, String))
    Set(propertynames(cutoff)) ==
        Set((_L1_ISSUE_CUTOFF_FIELDS..., :cutoff_sha256)) ||
        throw(ArgumentError("static stack L1 issue-cutoff schema fields changed"))
    String(cutoff.schema_version) == L1_ISSUE_CUTOFF_SCHEMA_VERSION ||
        throw(ArgumentError("static stack L1 issue-cutoff schema is unsupported"))
    String(cutoff.receipt_schema_version) == L1_RECEIPT_SCHEMA_VERSION ||
        throw(ArgumentError("static stack L1 cutoff receipt schema changed"))
    _l1_parse_utc(cutoff.issue_time_utc) == issue_time_utc ||
        throw(ArgumentError("static stack L1 cutoff issue time changed"))
    String(cutoff.cutoff_relative_path) == relative || throw(ArgumentError(
        "static stack L1 cutoff location is not self-consistent",
    ))
    checksum = String(cutoff.cutoff_sha256)
    occursin(r"^[0-9a-f]{64}$", checksum) &&
        _l1_issue_cutoff_sha256(cutoff) == checksum ||
        throw(ArgumentError("static stack L1 issue-cutoff checksum mismatch"))
    length(cutoff.sources) == length(sources) || throw(ArgumentError(
        "static stack L1 cutoff source count changed",
    ))

    prefixes = NamedTuple[]
    for (index, source) in pairs(sources)
        row = cutoff.sources[index]
        Set(propertynames(row)) == Set(_L1_ISSUE_CUTOFF_SOURCE_FIELDS) ||
            throw(ArgumentError("static stack L1 cutoff source fields changed"))
        String(row.source_name) == String(source.name) &&
            String(row.source_url) == String(source.url) ||
            throw(ArgumentError("static stack L1 cutoff source identity changed"))
        sequence = Int(row.sequence)
        sequence >= 1 || throw(ArgumentError(
            "static stack L1 cutoff source sequence must be positive",
        ))
        record_relative = String(row.record_relative_path)
        record_relative == _l1_record_relative(source.name, sequence) ||
            throw(ArgumentError("static stack L1 cutoff head path changed"))
        record_sha = String(row.record_sha256)
        occursin(r"^[0-9a-f]{64}$", record_sha) || throw(ArgumentError(
            "static stack L1 cutoff head checksum is malformed",
        ))
        latest_receipt = _l1_parse_utc(
            row.latest_receipt_completed_utc,
        )
        latest_receipt <= issue_time_utc || throw(ArgumentError(
            "static stack L1 cutoff contains a post-issue receipt",
        ))
        verified = _l1_verify_source(
            storage,
            source;
            require_nonempty=true,
            fixed_head=(
                sequence=sequence,
                record_relative_path=record_relative,
                record_sha256=record_sha,
            ),
            require_complete_tree=false,
            memo=memo,
        )
        verified.records == sequence &&
            verified.latest_record_sha256 == record_sha &&
            verified.latest_receipt_completed_utc == latest_receipt ||
            throw(ArgumentError(
                "static stack L1 cutoff head disagrees with its verified prefix",
            ))
        push!(prefixes, (
            source_name=String(source.name),
            records=sequence,
            latest_record_sha256=record_sha,
            latest_receipt_completed_utc=_l1_utc(latest_receipt),
        ))
    end
    return (
        schema_version=L1_ISSUE_CUTOFF_SCHEMA_VERSION,
        issue_time_utc=_l1_utc(issue_time_utc),
        cutoff_relative_path=relative,
        cutoff_sha256=checksum,
        prefixes=Tuple(prefixes),
    )
end

"Verify an immutable issue cutoff and only the exact record/raw prefixes it binds."
function verify_l1_issue_cutoff(
        root::AbstractString,
        issue_time_utc::DateTime,
        cutoff_relative_path::AbstractString;
        sources=L1_RECEIPT_SOURCES)
    storage = _l1_validate_root(root; create=false)
    validated = _l1_validate_cutoff_sources(sources)
    return _l1_verify_issue_cutoff(
        storage, issue_time_utc, cutoff_relative_path, validated,
    )
end

function _l1_capture_issue_cutoff_unlocked(
        storage::AbstractString,
        issue_time_utc::DateTime,
        sources)
    # Issue-time cutoffs reuse the in-process verified-prefix memo (G11-06).
    verified = verify_l1_receipts(storage; sources=sources, memo=true)
    rows = NamedTuple[]
    for (source, result) in zip(sources, verified)
        latest_receipt = _l1_parse_utc(
            result.latest_receipt_completed_utc,
        )
        latest_receipt <= issue_time_utc || throw(ArgumentError(
            "static stack L1 live cutoff requires the full archive to contain no post-issue receipts",
        ))
        push!(rows, (
            source_name=String(source.name),
            source_url=String(source.url),
            sequence=Int(result.records),
            record_relative_path=_l1_record_relative(
                source.name, Int(result.records),
            ),
            record_sha256=String(result.latest_record_sha256),
            latest_receipt_completed_utc=_l1_utc(latest_receipt),
        ))
    end
    relative = _l1_issue_cutoff_relative(issue_time_utc)
    payload = (
        schema_version=L1_ISSUE_CUTOFF_SCHEMA_VERSION,
        receipt_schema_version=L1_RECEIPT_SCHEMA_VERSION,
        issue_time_utc=_l1_utc(issue_time_utc),
        cutoff_relative_path=relative,
        sources=rows,
    )
    record = merge(payload, (
        cutoff_sha256=_l1_issue_cutoff_sha256(payload),
    ))
    path = _l1_resolve_relative(storage, relative, "issue cutoff path")
    if ispath(path)
        existing = _l1_verify_issue_cutoff(
            storage, issue_time_utc, relative, sources; memo=true,
        )
        existing.cutoff_sha256 == record.cutoff_sha256 || throw(ArgumentError(
            "static stack L1 immutable issue cutoff already exists with different heads",
        ))
        return existing
    end
    _l1_atomic_text(storage, relative, JSON3.write(record))
    return _l1_verify_issue_cutoff(
        storage, issue_time_utc, relative, sources; memo=true,
    )
end

"Capture immutable per-source archive heads for a live forecast issue."
function capture_l1_issue_cutoff!(
        root::AbstractString,
        issue_time_utc::DateTime;
        sources=L1_RECEIPT_SOURCES,
        lock_timeout_sec::Real=30.0)
    storage = _l1_validate_root(root; create=false)
    validated = _l1_validate_cutoff_sources(sources)
    return _l1_with_lock(storage; timeout_sec=lock_timeout_sec) do
        _l1_capture_issue_cutoff_unlocked(
            storage, issue_time_utc, validated,
        )
    end
end

function _l1_argument(args, prefix, fallback)
    match = findfirst(argument -> startswith(argument, prefix), args)
    match === nothing && return fallback
    return split(args[match], '='; limit=2)[2]
end

function main_l1_receipt_collector(args=ARGS)
    root = _l1_argument(
        args, "--root=", joinpath(@__DIR__, "..", "var", "l1_receipts"),
    )
    interval = parse(Float64, _l1_argument(
        args, "--interval-sec=", string(L1_RECEIPT_DEFAULT_INTERVAL_SEC),
    ))
    isfinite(interval) && interval > 0.0 || error(
        "--interval-sec must be finite and positive",
    )
    once = "--once" in args
    first_cycle = true
    while true
        records = capture_l1_receipts!(
            root;
            ephemeris_http_get=HTTP.get,
            verify_existing=first_cycle,
        )
        first_cycle = false
        println("captured static stack L1 receipts: ", join(
            (record.source_name * "=" * record.record_sha256[1:12]
             for record in records), ", ",
        ))
        once && break
        sleep(interval)
    end
    verify_l1_receipts(root)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_l1_receipt_collector()
end
