using Test, Dates, TOML
include("odds.jl")
const R = OddsResearch

function ready(stop;field=6.,hours=4381,ions=-.6)
    first = R.hours(stop)-45*24-hours
    m = (hourly=(field=R.Series(first,1,fill(field,hours)),),)
    state = R.WindState((15.,.03,5.5,5.,420.,0.,ions))
    row = R.Window(0.,0.,24.,40.,.5,15.,10.,state,R.Cloud[],"launch","",NaN)
    (;m,data=(random=[row],catalogue=[row],realtime=[row]))
end

# Make a second publisher win the race after the first absence check.
struct OtherWriter{T}
    prepared::T
    destination::String
end
function Base.getproperty(w::OtherWriter,k::Symbol)
    k===:m && write(getfield(w,:destination),read(R.frozen("2.1")))
    getproperty(getfield(w,:prepared),k)
end

@testset "Only a complete checked CME candidate can be published" begin
    mktempdir() do folder
        path,stop = joinpath(folder,"candidate.toml"),Date(2017)
        p = R.initial()
        for f in (ready(stop;field=NaN),ready(stop;hours=4380),ready(stop;field=1.99),ready(stop;field=20.01))
            @test_throws "yearly field" R.write_model(path,p,f,stop)
            @test isempty(readdir(folder))
        end
        @test_throws "no usable ions" R.write_model(path,p,ready(stop;ions=NaN),stop)
        @test isempty(readdir(folder))
        @test_throws "yearly field" R.refit(ready(Date(2026,12);hours=4380),Date(2026,12),R.frozen("2.1"))
        complete = ready(stop)
        for kind in (:random,:catalogue,:realtime)
            empty_group = merge(complete.data,NamedTuple{(kind,)}((R.Window[],)))
            missing = merge(complete,(data=empty_group,))
            @test_throws "no $kind training windows" R.write_model(path,p,missing,stop)
            @test isempty(readdir(folder))
        end
        for (j,x) in ((1,NaN),(2,.5),(9,1000.),(20,.2))
            invalid = copy(p)
            invalid[j] = x
            @test_throws ErrorException R.write_model(path,invalid,ready(stop),stop)
            @test isempty(readdir(folder))
        end
        if Sys.isunix()
            target = joinpath(folder,"missing")
            symlink(target,path)
            @test_throws "choose a new file" R.write_model(path,p,ready(stop),stop)
            @test islink(path) && !ispath(target)
            rm(path)
        end
        competing = OtherWriter(ready(stop),path)
        @test_throws Base.IOError R.write_model(path,p,competing,stop)
        @test read(path)==read(R.frozen("2.1"))
        @test readdir(folder)==["candidate.toml"]
        rm(path)
        for field in (2.,6.,20.)
            file = R.write_model(path,p,ready(stop;field),stop)
            @test file==path && R.parameters(file)==p
            @test R.C.load_model(file).usual_field==field
            @test readdir(folder)==["candidate.toml"]
            bytes = read(file)
            @test_throws ErrorException R.write_model(file,p,ready(stop;field=NaN),stop)
            @test read(file)==bytes
            rm(file)
        end
    end
end

@testset "Fresh result folders with a trailing separator" begin
    withenv("PATH"=>"") do
        mktempdir() do root
            out = joinpath(root,"private folder π")
            path = joinpath(out,"")
            @test_throws "interrupted" R.publish(_->error("interrupted"),path)
            @test isempty(readdir(root))
            @test_throws "destination changed" R.publish(path) do tmp
                write(joinpath(tmp,"stale"),"first writer")
                R.publish(out) do concurrent
                    write(joinpath(concurrent,"saved"),"second writer")
                end
            end
            @test readdir(root)==[basename(out)]
            @test readdir(out)==["SHA256SUMS","saved"]
            @test read(joinpath(out,"saved"),String)=="second writer"
            @test_throws "fresh result" R.publish(_->error("existing output"),path)
            next = joinpath(root,"checked")
            result = R.publish(joinpath(next,"")) do tmp
                @test !ispath(next)
                write(joinpath(mkpath(joinpath(tmp,"a")),"b"),"ok")
            end
            @test result==next
            digest = R.filehash(joinpath(next,"a","b"))
            @test readchomp(joinpath(next,"SHA256SUMS"))==digest*"  a/b"
            if Sys.isunix()
                blocked = joinpath(root,"link")
                @test_throws "destination changed" R.publish(blocked) do tmp
                    symlink(joinpath(root,"absent"),blocked)
                end
                @test islink(blocked) && !ispath(blocked)
            end
        end
    end
end
