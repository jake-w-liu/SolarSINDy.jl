# Downloads of the live service: time limits, compression, a second try, and what is known about each source.

const NEVER = DateTime(1)
const REQUEST_HEADERS = ["User-Agent" => "space-weather-client/1.0"]
const LARGEST_BODY = 100_000_000

"A download that failed, with a short reason."
struct SourceError <: Exception
    reason::String
end
Base.showerror(io::IO, e::SourceError) = print(io, e.reason)

"""
State of one source. It is asked at most once in `every` seconds (0: in every cycle), or once in `when_silent` seconds while its newest value is older than half
a day or it has answered without any value. `received` is the time of the last good answer, `newest` the time of its newest value; `failures` counts the failures since
the last good answer and `problem` describes the last one.
"""
mutable struct Source
    const name::String
    const every::Int
    const when_silent::Int
    asked::DateTime
    received::DateTime
    newest::DateTime
    failures::Int
    problem::String
end
Source(name::AbstractString, every::Integer; when_silent::Integer=every) = Source(name, every, when_silent, NEVER, NEVER, NEVER, 0, "")

silent(s::Source, now::DateTime) = (s.received != NEVER || s.newest != NEVER) && now - s.newest > Hour(12)
# half a minute of tolerance, because the cycles do not begin at exactly the same second; a request that lies in the future was made before the clock was set back
due(s::Source, now::DateTime) = s.asked > now || now - s.asked >= Second(silent(s, now) ? s.when_silent : s.every) - Second(30)

"Notes a good answer with the time of its newest value. An answer that lacks a part of the data also has a `problem`."
function good_answer!(s::Source, now::DateTime, newest::DateTime, problem::AbstractString="")
    s.received = now; s.failures = isempty(problem) ? 0 : s.failures + 1; s.problem = problem; s.newest = max(s.newest, newest)
    return s
end
good_answer!(s::Source, now::DateTime, result::Tuple) = good_answer!(s, now, result...)
function failed_answer!(s::Source, problem)
    s.failures += 1; s.problem = problem isa SourceError ? problem.reason : first(split(sprint(showerror, problem), '\n'))
    return s
end

"One request with compression; gives the status, the body and the time of the server (`NEVER` when it does not say)."
function plain_request(url::AbstractString, timeout::Real)
    loader = Downloads.Downloader(); loader.easy_hook = (easy, _) -> Downloads.Curl.setopt(easy, Downloads.Curl.CURLOPT_ACCEPT_ENCODING, "")
    body = IOBuffer(; maxsize=LARGEST_BODY)
    answer = Downloads.request(url; output=body, headers=REQUEST_HEADERS, timeout, downloader=loader, throw=false)
    answer isa Downloads.RequestError && throw(SourceError(answer.message))
    position(body) >= LARGEST_BODY && throw(SourceError("the answer is larger than expected"))
    return answer.status, String(take!(body)), server_time(answer.headers)
end
"Time of an answer from its header; `age` counts the seconds that a copy has waited on the way."
function server_time(headers)
    field(name) = (i = findfirst(h -> lowercase(first(h)) == name, headers); i === nothing ? "" : String(last(headers[i])))
    date = tryparse(DateTime, replace(field("date"), " GMT" => ""), dateformat"e, d u yyyy HH:MM:SS")
    return date === nothing ? NEVER : date + Second(something(tryparse(Int, field("age")), 0))
end

"Whether a JSON text has its end. The feeds sometimes send only the first part of a file."
complete_json(text) = endswith(rstrip(text), (']', '}'))

"""
Text at `url` and the time of the server. A failure or an answer for which `complete` is false is tried again once, unless the service says that
the request itself is wrong.
"""
function download(url::AbstractString; timeout::Real=25, pause::Real=3, complete=text -> true, request=plain_request, stop::Real=Inf)
    problem = SourceError("no answer")
    for attempt in 1:2
        try
            remaining = stop - time()
            remaining > 0 || throw(SourceError("the request deadline has passed"))
            status, body, server = request(url, min(timeout, remaining))
            body = String(rstrip(body, '\0'))          # NOAA sometimes adds NUL bytes after the end of a file
            time() <= stop || throw(SourceError("the request deadline has passed"))
            status == 200 && complete(body) && return body, server
            problem = SourceError(status == 200 ? "the answer is not complete" : "HTTP status $status")
            400 <= status < 500 && status != 408 && status != 429 && break
        catch e
            e isa InterruptException && rethrow()
            problem = e isa SourceError ? e : SourceError(first(split(sprint(showerror, e), '\n')))
        end
        time() + pause >= stop && break
        attempt == 1 && sleep(pause)
    end
    throw(problem)
end

download_text(url; options...) = first(download(url; options...))

"The deadline passed before this source had a turn."
struct NotAsked <: Exception end
Base.showerror(io::IO, ::NotAsked) = print(io, "not asked, because the others took too long")

"""
    run_jobs(jobs, limit; at_once=length(jobs))

Start jobs in queue order, with at most `at_once` requests in flight. Each slot holds the answer,
an error, or `NotAsked()` if the deadline passed before dispatch. Ignore replies after the deadline.
"""
function run_jobs(jobs, limit::Real; at_once::Integer=max(length(jobs), 1))
    at_once > 0 || throw(ArgumentError("at_once must be positive"))
    results = Any[NotAsked() for _ in jobs]
    (isempty(jobs) || limit <= 0) && return results
    timeout = SourceError("no answer within $(round(Int, limit)) s")
    guard = ReentrantLock(); next = Ref(1); begun = time_ns()
    remaining() = limit - (time_ns() - begun) / 1e9
    function worker()
        while true
            i = @lock guard begin
                next[] <= length(jobs) && remaining() > 0 || return
                j = next[]; next[] += 1
                results[j] = timeout
                j
            end
            answer = try jobs[i]() catch e; e end
            @lock guard begin
                remaining() > 0 || return
                results[i] = answer
            end
        end
    end
    tasks = [Threads.@spawn worker() for _ in 1:min(length(jobs), at_once)]
    left = remaining()
    left > 0 && timedwait(() -> all(istaskdone, tasks), left; pollint=0.1)
    for task in tasks
        istaskfailed(task) && fetch(task)
    end
    # Close the queue before inspecting it, even if a worker is still waiting for a reply.
    @lock guard begin
        next[] = length(jobs) + 1
        for result in results
            result isa InterruptException && throw(result)
        end
        return copy(results)
    end
end
