using Sockets

@testset "Collector uses the bounded HTTP transport" begin
    function loopback(dir, response)
        port, server = listenany(ip"127.0.0.1",18081)
        sockets = TCPSocket[]
        request = String[]
        task = @async begin
            io = accept(server)
            push!(sockets,io)
            try
                while !eof(io)
                    line = readline(io)
                    isempty(line) && break
                    push!(request,line)
                end
                write(io,response)
            finally
                close(io)
            end
        end
        # Exercise HTTP.get with all the real collector options. Only
        # the destination changes, with no access to a proxy or feed.
        getlocal(url;kw...) = SS.HTTP.get("http://127.0.0.1:$(Int(port))/wind";proxy=nothing,kw...)
        try
            return capture_receipt(dir,:mag;http_get=getlocal,clock=()->T),request
        finally
            close(server)
            foreach(close,sockets)
            wait(task)
        end
    end
    mktempdir() do root
        body = JSON.json(wind[1:2])
        response(n) = "HTTP/1.1 200 OK\r\nContent-Length: $n\r\nConnection: close\r\n\r\n$body"
        record, request = loopback(root,response(ncodeunits(body)))
        @test first(request)=="GET /wind HTTP/1.1"
        @test !any(x->occursin(r"(?i)^(authorization|cookie|referer):",x),request)
        @test record.bytes==ncodeunits(body)
        @test read(joinpath(root,record.file),String)==body
        @test record.received==SS.stamp(T)
        file = joinpath(root,record.file)
        rm(file)
        # A short transfer whose prefix happens to be valid JSON must
        # still fail transport verification and leave no receipt.
        @test_throws Exception loopback(root,response(ncodeunits(body)+1))
        @test isempty(readdir(root))
    end
end
