# These files and digests belong to the registered test in NEXT_TEST.md.
const FROZEN = Dict(
    "model_version1.toml"   => "0e6c16c2a79f23a4534306de634d5240abfc64bbcea0f7b20e7b7a463b2c3c0e",
    "model_version2.toml"   => "dfbd6cdb139281f2e97ec2b5022e32d157d22f5d6fb94f951a238df2d2336f7c",
    "model_version2.1.toml" => "0f78c5bc388c307f210e19288149157f320c7278f9aa5a8d8cbb8d08f57a8a3c",
    "comparison.toml"       => "1fc399282414c984174deccca21b49a53c991731364cdfd21919c4d5a60388e5")
function frozen_file(name)
    path = joinpath(@__DIR__,"..","versions",name)
    bytes2hex(sha256(replace(read(path,String),"\r\n"=>"\n"))) == FROZEN[name] || error("altered frozen file $name")
    path
end
frozen(version) = frozen_file("model_version$version.toml")
function parameters(path,version="2.1")
    C.load_model(path)
    reference = TOML.parsefile(frozen(version))
    z = TOML.parsefile(path)
    p = zeros(22)
    for section in ("other_activity","storm_in_progress","cme_size","cme_reach")
        keys(z[section]) == keys(reference[section]) || error("wrong $section parameters for version $version")
    end
    # Fitting changes only the coefficients. Refuse silent changes to the formula.
    for key in ("format","cme_arrival","arrival_with_simulation","arrival_without_simulation","limits")
        get(z,key,nothing)==get(reference,key,nothing) || error("different $key in $path")
    end
    for key in ("standard","waiting","waiting_hours")
        z["cme_reach"][key]==reference["cme_reach"][key] || error("different $key in $path")
    end
    for k in ("other_activity","storm_in_progress","cme_size")
        z[k]["tail"]==reference[k]["tail"] || error("different tail in $path")
    end
    o,q,s = z["other_activity"],z["storm_in_progress"],z["cme_size"]
    p[1] = o["log_median"]
    p[2:8] = [get(o,String(k),0.) for k in OTHER]
    version=="1" && (p[2]=o["storm_share"])
    p[9:14] = [o["log_shape"],q["log_median"],q["expected_size"],q["log_shape"],z["cme_reach"]["offset"],s["log_median"]]
    p[15:21] = [get(s,String(k),0.) for k in SIZE]
    p[22] = s["log_shape"]
    version=="1" || p[2]==p[19]==1. || error("yearly field exponent must equal one")
    p
end
function model_fallback(m,stop)
    field = yearly(m,stop)
    isfinite(field) && C.YEARLY[1]<=field<=C.YEARLY[2] ||
        error("no usable yearly field for the model fallback")
    field
end
function ranges(data,stop)
    states = WindState[]
    for k in keys(WEIGHTS)
        n = length(states)
        for w in data[k]
            isfinite(w.depth) && w.closes<stop && push!(states,w.state)
        end
        length(states)>n || error("no $k training windows")
    end
    inputs = (;dst=x->-x.dst,yearly_field=x->x.yearly_field,field=x->x.field,
              wind_speed=x->x.speed,southward=x->x.electric/x.speed*1000,ions=x->x.ions)
    result = Dict{String,Vector{Float64}}()
    for (k,f) in pairs(inputs)
        x = filter(isfinite,map(f,states))
        isempty(x) && error("no usable $k for the range of fit")
        result[String(k)] = round.(quantile(x,[.0005,.9995]);sigdigits=4)
    end
    result
end
function write_model(path,p,prepared,stop)
    (ispath(path) || islink(path)) && error("choose a new file")
    fallback = model_fallback(prepared.m,hours(stop))
    z = TOML.parsefile(frozen("2.1"))
    z["note"] = "version 2.1, windows of 2010-03 to $(Dates.format(stop-Day(1),"yyyy-mm")), repaired data"
    for (k,names,values) in (("other_activity",(:log_median,OTHER...,:log_shape),p[1:9]),
                  ("storm_in_progress",(:log_median,:expected_size,:log_shape),p[10:12]),
                  ("cme_size",(:log_median,SIZE[1:5]...,:log_shape),[p[14:19];p[22]]))
        for (name,v) in zip(names,values)
            z[k][String(name)] = v
        end
    end
    z["cme_reach"]["offset"] = p[13]
    z["fallback"] = Dict("yearly_field"=>fallback)
    z["range_of_fit"] = ranges(prepared.data,hours(stop))
    # Publish only a verified file. Linking on the same volume atomically
    # refuses an existing destination, including one created during the fit.
    mktemp(dirname(abspath(path))) do tmp,io
        TOML.print(io,z;sorted=true)
        close(io)
        parameters(tmp)==p || error("parameters changed on disk")
        hardlink(tmp,path)
    end
    path
end
