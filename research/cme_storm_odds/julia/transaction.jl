# A download and its receipt live in different directories. Keep a verified
# previous version of each until the two replacements have both succeeded.
import FileWatching: Pidfile

pending_file(raw) = joinpath(raw,".julia-fetch-pending")
pending(raw) = ispath(pending_file(raw)) || islink(pending_file(raw))
function check_archive(raw)
    pending(raw) && error("unfinished archive update in $raw, rerun fetch for the same period")
end

function with_fetch_lock(f,raw)
    path = joinpath(raw,".julia-fetch-lock")
    check_target(raw,path)
    stale = 0.
    if isfile(path)
        pid,host,age = Pidfile.parse_pidfile(path)
        # Never reclaim an active, foreign or unrecognized lock by age.
        pid>0 && host==gethostname() && age>0 && !Pidfile.isvalidpid(host,pid) ||
            error("archive locked at $path")
        stale = min(age/2,1.)
    end
    Pidfile.mkpidlock(f,path;wait=false,stale_age=stale,refresh=0)
end

struct ArchiveFile
    path::String
    staged::String
    before::String
    after::String
end
previous(x::ArchiveFile) = x.staged*".previous"
function archive_hash(path)
    !islink(path) && (!ispath(path) || isfile(path)) || error("invalid archive file $path")
    isfile(path) ? filehash(path) : "-"
end
relative_source(raw,file) = replace(relpath(file.path,raw),'\\'=>'/')
function persist(io)
    flush(io)
    status = Sys.iswindows() ? ccall(:_commit,Cint,(Cint,),fd(io)) : ccall(:fsync,Cint,(Cint,),fd(io))
    Base.systemerror("syncing archive file",status!=0)
end
function remove_own(path,owner)
    !islink(path) && isfile(path) && Base.samefile(stat(path),owner) && rm(path)
end
function keep_previous(x)
    x.before=="-" && return
    backup = previous(x)
    !islink(backup) && !ispath(backup) || error("occupied archive backup $backup")
    try
        hardlink(x.path,backup)
    catch e
        (e isa InterruptException || islink(backup) || ispath(backup)) && rethrow()
        cp(x.path,backup)
    end
    archive_hash(backup)==x.before || error("archive changed during backup")
end

function journal(raw,file,pair)
    fields = String["CME fetch 1",relative_source(raw,file)]
    for x in pair
        append!(fields,(basename(x.staged),x.before,x.after))
    end
    text = join(fields,'\n')*"\n"
    text*bytes2hex(sha256(text))*"\n"
end
function begin_update(raw,record)
    tmp,io = mktemp(raw;cleanup=false)
    owner = stat(io)
    try
        write(io,record)==sizeof(record) || error("short archive journal")
        persist(io)
        close(io)
        read(tmp,String)==record || error("damaged archive journal")
        check_archive(raw)
        Base.Filesystem.rename(tmp,pending_file(raw))
    finally
        isopen(io) && close(io)
        remove_own(tmp,owner)
    end
end
function discard_copy(path,hash)
    try
        hash!="-" && !islink(path) && isfile(path) && filehash(path)==hash && rm(path)
    catch e
        e isa InterruptException && rethrow()
        # Both targets have already committed. Retrying the download here
        # would append a second receipt for the same publication.
        @warn "Could not remove archive copy" path exception=e
    end
end
function finish_update(raw,record,pair)
    path = pending_file(raw)
    !islink(path) && isfile(path) && read(path,String)==record || error("changed archive journal")
    rm(path)
    for x in pair
        discard_copy(previous(x),x.before)
        discard_copy(x.staged,x.after)
    end
end

function recover_update(raw,files;checkpoint=identity)
    pending(raw) || return
    path = pending_file(raw)
    !islink(path) && isfile(path) && filesize(path)<=4096 || error("invalid archive journal")
    record = read(path,String)
    fields = split(chomp(record),'\n')
    length(fields)==9 || error("invalid archive journal")
    i = findfirst(f->relative_source(raw,f)==fields[2],files)
    isnothing(i) && error("rerun fetch for the period containing $(fields[2])")
    file = files[i]
    function target(p,j)
        check_target(raw,p)
        name,old,new = fields[j:j+2]
        occursin(r"^jl_[a-zA-Z0-9]+(?:\.tmp)?$",name) &&
            (old=="-" || occursin(r"^[a-f0-9]{64}$",old)) && occursin(r"^[a-f0-9]{64}$",new) ||
            error("invalid archive journal fields")
        ArchiveFile(p,joinpath(dirname(p),name),old,new)
    end
    pair = (target(file.path,3),target(joinpath(raw,"julia-receipts.csv"),6))
    journal(raw,file,pair)==record || error("damaged archive journal")
    # Validate both sides before touching either one. A changed file needs
    # inspection. Never guess which version an unrelated writer intended.
    function verify(x)
        saved = archive_hash(previous(x))
        live = archive_hash(x.path)
        saved in ("-",x.before) && archive_hash(x.staged) in ("-",x.after) &&
            (live==x.before || (live==x.after && saved==x.before)) ||
            error("archive changed during interrupted update at $(x.path)")
        live
    end
    foreach(verify,pair)
    for x in pair
        verify(x)==x.before && continue
        x.before=="-" ? rm(x.path) : Base.Filesystem.rename(previous(x),x.path)
        checkpoint(:restored)
    end
    finish_update(raw,record,pair)
end

function publish_download(raw,file,tmp;checkpoint=identity)
    check_archive(raw)
    receipt = joinpath(raw,"julia-receipts.csv")
    check_target(raw,receipt)
    staged,io = mktemp(raw;cleanup=false)
    owner = stat(io)
    saved = ArchiveFile[]
    try
        open(persist,tmp,"r+")
        data = ArchiveFile(file.path,tmp,archive_hash(file.path),filehash(tmp))
        old = archive_hash(receipt)
        row = (Dates.format(now(UTC),"yyyy-mm-ddTHH:MM:SS")*"Z",relative_source(raw,file),
               file.url,filesize(tmp),data.after)
        if old!="-"
            bytes = read(receipt)
            isempty(bytes) || last(bytes)==0x0a || error("incomplete previous archive receipt")
            bytes2hex(sha256(bytes))==old && write(io,bytes)==length(bytes) || error("short archive receipt")
        end
        checkpoint(:append)
        line = join(row,',')*"\n"
        write(io,line)==sizeof(line) || error("short archive receipt")
        persist(io)
        close(io)
        log = ArchiveFile(receipt,staged,old,filehash(staged))
        pair = (data,log)
        record = journal(raw,file,pair)
        checkpoint(:staged)
        for x in pair
            keep_previous(x)
            x.before!="-" && push!(saved,x)
        end
        checkpoint(:backups)
        begin_update(raw,record)
        try
            checkpoint(:pending)
            for (x,step) in zip(pair,(:source,:receipt))
                archive_hash(x.path)==x.before && archive_hash(x.staged)==x.after ||
                    error("changed archive file $(x.path)")
                Base.Filesystem.rename(x.staged,x.path)
                checkpoint(step)
            end
            all(x->archive_hash(x.path)==x.after,pair) || error("changed archive after replacement")
            finish_update(raw,record,pair)
        catch
            recover_update(raw,(file,))
            rethrow()
        end
    finally
        isopen(io) && close(io)
        if !pending(raw)
            for x in saved
                discard_copy(previous(x),x.before)
            end
            remove_own(staged,owner)
        end
    end
end
