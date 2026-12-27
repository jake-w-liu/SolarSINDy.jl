"""Utilities for byte-stable PlotlySupply PDF exports."""

const PLOTLY_PDF_FIXED_DATE = "D:20000101000000+00'00'"

function _pdf_find_bytes(data::Vector{UInt8}, needle::Vector{UInt8}, start::Int=1)
    isempty(needle) && return start
    last_start = length(data) - length(needle) + 1
    start > last_start && return nothing
    for first_index in max(start, 1):last_start
        matched = true
        for offset in eachindex(needle)
            if data[first_index + offset - 1] != needle[offset]
                matched = false
                break
            end
        end
        matched && return first_index
    end
    return nothing
end

function _pdf_parenthesized_value(data::Vector{UInt8}, field::AbstractString)
    prefix = Vector{UInt8}(codeunits("/$field ("))
    prefix_start = _pdf_find_bytes(data, prefix)
    prefix_start === nothing && error("PlotlySupply PDF is missing /$field metadata")
    value_start = prefix_start + length(prefix)
    value_end_marker = _pdf_find_bytes(data, UInt8[')'], value_start)
    value_end_marker === nothing && error("PlotlySupply PDF has unterminated /$field metadata")
    return value_start:(value_end_marker - 1)
end

function _pdf_replace_same_length!(data::Vector{UInt8}, range::UnitRange{Int},
                                   replacement::AbstractString, field::AbstractString)
    bytes = Vector{UInt8}(codeunits(replacement))
    length(bytes) == length(range) || error(
        "PlotlySupply PDF /$field metadata length changed; refusing to invalidate xref offsets",
    )
    copyto!(data, first(range), bytes, 1, length(bytes))
    return data
end

"""
    normalize_plotlysupply_pdf!(path)

Replace Chromium's volatile creation/modification timestamps and temporary HTML title with
fixed, equal-length values. Equal-length substitution preserves every PDF object and xref offset,
so plotted content is untouched while repeated PlotlySupply exports become byte-identical.
PlotlySupply 1.8 titles a PDF with a random `jl_*.html` name; later versions always use `index.html`.
PlotlySupply 2.2 already removes both dates. Leave its normalized Chromium output unchanged.
"""
function normalize_plotlysupply_pdf!(path::AbstractString)
    lowercase(splitext(path)[2]) == ".pdf" || throw(ArgumentError(
        "PlotlySupply metadata normalization requires a PDF path",
    ))
    isfile(path) && !islink(path) || throw(ArgumentError(
        "PlotlySupply PDF must be a regular non-symlink file: $path",
    ))
    data = read(path)
    length(data) >= 5 && data[1:5] == Vector{UInt8}(codeunits("%PDF-")) || error(
        "PlotlySupply output is not a PDF: $path",
    )

    title_range = _pdf_parenthesized_value(data, "Title")
    title = String(copy(data[title_range]))
    contains_bytes(s) = _pdf_find_bytes(data, collect(codeunits(s))) !== nothing
    if !contains_bytes("/CreationDate") && !contains_bytes("/ModDate")
        # A single missing date, an unknown producer or a truncated file still
        # signals a bad export. Only the complete date-free format is accepted.
        title == "index.html" && contains_bytes("/Creator (Chromium)") &&
            contains_bytes("/Producer (Skia/PDF ") && contains_bytes("%%EOF") ||
            error("unrecognized or incomplete PlotlySupply PDF without dates: $path")
        return path
    end
    if title != "index.html"
        token = match(r"^jl_(.+)\.html$", title)
        token === nothing && error("unexpected PlotlySupply PDF title: $title")
        _pdf_replace_same_length!(
            data, title_range, "jl_" * repeat("0", ncodeunits(token[1])) * ".html", "Title",
        )
    end

    for field in ("CreationDate", "ModDate")
        range = _pdf_parenthesized_value(data, field)
        _pdf_replace_same_length!(data, range, PLOTLY_PDF_FIXED_DATE, field)
    end

    parent = dirname(abspath(path))
    temp_path, io = mktemp(parent)
    try
        write(io, data)
        close(io)
        chmod(temp_path, filemode(path) & 0o777)
        mv(temp_path, path; force=true)
    finally
        isopen(io) && close(io)
        ispath(temp_path) && rm(temp_path; force=true)
    end
    return path
end
