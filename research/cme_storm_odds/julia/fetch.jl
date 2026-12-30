# Downloads are explicit. An annual fit uses one immutable local snapshot.
struct Source
    path::String
    url::String
    kind::Symbol
    date::Date
    daily::Bool
end
function sources(raw,stop)
    files = Source[]
    donki = "https://ccmc.gsfc.nasa.gov/DONKI-API/get/"
    allversions = "&mostAccurateOnly=false&completeEntryOnly=false&version=ALL"
    nasa = "https://sohoftp.nascom.nasa.gov/sdb/goes/ace/"
    spdf = "https://spdf.gsfc.nasa.gov/pub/data/omni/"
    for d in months(FIRST,stop)
        next = d+Month(1)
        for (k,api) in ((:cmes,"CME"),(:cmes_latest,"CME"),(:analyses,"CMEAnalysis"),(:simulations,"WSAEnlilSimulations"))
            url = donki*api*"?startDate=$d&endDate=$(next-Day(1))"*(k in (:cmes,:analyses) ? allversions : "")
            push!(files,Source(catalogpath(raw,k,d),url,k,d,false))
        end
        hapi = "https://cdaweb.gsfc.nasa.gov/hapi/data?id=OMNI_HRO_1MIN&time.min=$(d)T00:00:00Z"*
               "&time.max=$(next)T00:00:00Z&parameters=SYM_H&format=csv"
        push!(files,Source(sympath(raw,d),hapi,:symh,d,false))
        daily = d>=CHANGE
        for t in d:Day(1):(daily ? next-Day(1) : d), k in keys(COLUMNS)
            path = acepath(raw,k,t,daily)
            url = nasa*(daily ? "daily/" : "monthly/")*basename(path)
            push!(files,Source(path,url,k,t,daily))
        end
    end
    for y in 2009:year(stop-Day(1)), k in (:hour,:five)
        y==2009 && k==:five && continue
        name = k==:five ? "omni_5min$y.asc" : "omni2_$y.dat"
        url = spdf*(k==:five ? "high_res_omni/" : "low_res_omni/")*name
        push!(files,Source(joinpath(raw,"omni",name),url,k,Date(y),false))
    end
    files
end
function amount(file,path;incoming=false)
    k,d = file.kind,file.date
    k in keys(REQUIRED) && return length(entries(path,k;incoming))
    k==:symh && return count(isfinite,symh(path,d))
    values = k in (:hour,:five) ? omni(path,year(d),k==:five) : ace(path,k,d,file.daily)
    sum(x->count(isfinite,x),values)
end
# Public archives need no credentials. Restrict redirects as well as the
# initial request. Leave the user's global Downloads client unchanged.
function archive_options(easy,_)
    curl = Downloads.Curl
    for (option,value) in ((curl.CURLOPT_PROTOCOLS,curl.CURLPROTO_HTTPS),
                           (curl.CURLOPT_REDIR_PROTOCOLS,curl.CURLPROTO_HTTPS),
                           (curl.CURLOPT_SSL_VERIFYPEER,true),(curl.CURLOPT_SSL_VERIFYHOST,2),
                           (curl.CURLOPT_NETRC,curl.CURL_NETRC_IGNORED))
        curl.setopt(easy,option,value)==0 || error("could not configure archive HTTPS")
    end
    nothing
end
const archive_client = Base.OncePerProcess() do
    d = Downloads.Downloader()
    d.easy_hook = archive_options
    d
end
function get_file(url,io;request=Downloads.request)
    startswith(url,"https://") || error("archive URL must use HTTPS")
    reply = request(url;output=io,timeout=120,headers=["User-Agent"=>"space-weather-client/1.0"],
                    downloader=archive_client())
    startswith(reply.url,"https://") || error("archive redirect left HTTPS")
    # These requests always ask for the full resource. Even a complete
    # JSON array may be only part of the requested catalogue.
    reply.status==200 && any(h->lowercase(first(h))=="content-range",reply.headers) &&
        error("partial archive response from $url")
    reply.status
end
# A caller may choose where to mount the archive. Reject links under that
# root, including linked parent directories and a redirected receipt file.
function check_target(raw,p)
    rel = relpath(abspath(p),abspath(raw))
    parts = splitpath(rel)
    !isabspath(rel) && !isempty(parts) && !(first(parts) in ("..",".")) ||
        error("path outside the archive $p")
    dir = raw
    for part in parts[1:end-1]
        dir = joinpath(dir,part)
        !islink(dir) && (!ispath(dir) || isdir(dir)) || error("invalid or linked directory $dir")
    end
    !islink(p) && (!ispath(p) || isfile(p)) || error("invalid or linked file $p")
end
include("transaction.jl")
function retrieve(file;request=get_file,raw=nothing,checkpoint=identity)
    p = file.path
    root = isnothing(raw) ? dirname(abspath(p)) : raw
    check_target(root,p)
    mkpath(dirname(p))
    tmp,io = mktemp(dirname(p);cleanup=false)
    owner = stat(io)
    try
        status = request(file.url,io)
        close(io)
        if status==404 && file.kind in keys(COLUMNS)
            write(tmp,NO_FILE*"\n")
        elseif status!=200
            error("unexpected HTTP status $status from $(file.url)")
        elseif file.kind in keys(REQUIRED) && isempty(strip(read(tmp,String)))
            write(tmp,"[]")
        end
        n = amount(file,tmp;incoming=true)
        check_target(root,p)
        if isfile(p)
            previous = amount(file,p)
            10n>=9previous || error("response has $n of $previous earlier observations at $p")
        end
        if isnothing(raw)
            Base.Filesystem.rename(tmp,p)
        else
            publish_download(raw,file,tmp;checkpoint)
        end
    finally
        isopen(io) && close(io)
        remove_own(tmp,owner)
    end
    nothing
end
filehash(path) = bytes2hex(open(sha256,path))
function inventory(raw,stop)
    check_archive(raw)
    rows = Dict{String,String}()
    for f in sources(raw,stop)
        check_target(raw,f.path)
        isfile(f.path) || error("missing input $(f.path)")
        rows[replace(relpath(f.path,raw),'\\'=>'/')] = filehash(f.path)
    end
    check_archive(raw)
    rows
end
function fetch(raw,stop;refresh=false)
    day(stop)==1 && stop<=firstdayofmonth(Date(now(UTC))) ||
        error("fetch requires an exclusive month boundary after completed months")
    mkpath(raw)
    with_fetch_lock(raw) do
        files = sources(raw,stop)
        recover_update(raw,files)
        check_target(raw,joinpath(raw,"julia-receipts.csv"))
        count = 0
        for file in files
            p = file.path
            check_target(raw,p)
            if !refresh && isfile(p)
                amount(file,p)
                continue
            end
            for delay in (0,5,15,45)
                sleep(delay)
                try
                    retrieve(file;raw)
                    break
                catch e
                    (e isa InterruptException || pending(raw) || delay==45) && rethrow()
                    @warn "Retrying $(file.url)" exception=e
                end
            end
            count += 1
            count%50==0 && println("verified $count downloads")
            sleep(.3)
        end
        println("completed $count downloads")
    end
end
