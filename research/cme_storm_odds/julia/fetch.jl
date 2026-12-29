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
function amount(file,path)
    k,d = file.kind,file.date
    k in keys(REQUIRED) && return length(entries(path,k))
    k==:symh && return count(isfinite,symh(path,d))
    values = k in (:hour,:five) ? omni(path,year(d),k==:five) : ace(path,k,d,file.daily)
    sum(x->count(isfinite,x),values)
end
function get_file(url,io)
    Downloads.request(url;output=io,timeout=120,headers=["User-Agent"=>"space-weather-client/1.0"]).status
end
function retrieve(file;request=get_file)
    p = file.path
    islink(p) && error("linked source $p")
    mkpath(dirname(p))
    tmp,io = mktemp(dirname(p);cleanup=false)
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
        n = amount(file,tmp)
        if isfile(p)
            previous = amount(file,p)
            10n>=9previous || error("response has $n of $previous earlier observations at $p")
        end
        # The validated file is on the same volume as the destination.
        Base.Filesystem.rename(tmp,p)
    finally
        isopen(io) && close(io)
        isfile(tmp) && rm(tmp)
    end
    nothing
end
filehash(path) = bytes2hex(open(sha256,path))
function inventory(raw,stop)
    rows = Dict{String,String}()
    for f in sources(raw,stop)
        isfile(f.path) && !islink(f.path) || error("missing or linked input $(f.path)")
        rows[replace(relpath(f.path,raw),'\\'=>'/')] = filehash(f.path)
    end
    rows
end
function fetch(raw,stop;refresh=false)
    mkpath(raw)
    lock = joinpath(raw,".julia-fetch-lock")
    mkdir(lock)
    try
        count = 0
        for file in sources(raw,stop)
            p = file.path
            if !refresh && isfile(p)
                islink(p) && error("linked source $p")
                amount(file,p)
                continue
            end
            for delay in (0,5,15,45)
                sleep(delay)
                try
                    retrieve(file)
                    break
                catch e
                    (e isa InterruptException || delay==45) && rethrow()
                    @warn "Retrying $(file.url)" exception=e
                end
            end
            digest = filehash(p)
            open(joinpath(raw,"julia-receipts.csv"),"a") do io
                println(io,join((Dates.format(now(UTC),"yyyy-mm-ddTHH:MM:SS")*"Z",replace(relpath(p,raw),'\\'=>'/'),
                                 file.url,filesize(p),digest),','))
            end
            count += 1
            count%50==0 && println("verified $count downloads")
            sleep(.3)
        end
        println("completed $count downloads")
    finally
        rm(lock)
    end
end
