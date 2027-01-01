function watch_case(hours,storms,depth)
    n = length(hours)
    d = outage_case(60 .* (hours .+ 1),zeros(Int,n))
    d.y .= [t+j in storms ? depth : 0. for j in 1:7,t in hours]
    return (;d...,full=1:n,tail=0.)
end
function watch_output(d)
    io = IOBuffer()
    R.watch_rates(d;io)
    split(String(take!(io)),'\n')
end

@testset "Point alerts, watch expiry and lead time" begin
    d = watch_case(0:39,[29],-120.)
    d.q[:,8,[10,28]] .-= 120.
    d.point[8,29] = -120.
    # At these issues the separately fitted minimum crosses with
    # probability one, yet none of the seven hours can cross.
    for mode in (:default,:recovery)
        raw = watch_output(merge(d,(;mode)))
        pos = findfirst(startswith("(limit = -100.0,"),raw)
        @test count(contains("hours = 0, known_hours = 0,"),raw[pos+2:pos+5])==4
    end
    # Seven hourly probabilities of .05 permit a .35 crossing chance.
    # This triggers all four watches with no single hour above .05.
    d.q[:,1:7,[10,28]] .-= 98.
    lines = watch_output(d)
    intense = findfirst(startswith("(limit = -100.0,"),lines)
    point = lines[intense+1]
    rates = lines[intense+2:intense+5]
    @test occursin("hours = 1, known_hours = 1, hit_hours = 1, episodes = 1, resolved = 1, hits = 1,",point)
    @test count(contains("hours = 2, known_hours = 2, hit_hours = 1, episodes = 2, resolved = 2, hits = 1,"),rates)==4
    @test occursin("threshold = 0.2,",rates[3])
    @test occursin("storms = 1, announced = 1, median_lead_hours = 2.0",rates[3])
end

@testset "A missing quiet hour and unresolved warnings" begin
    hours = [0:10;21:68]
    d = watch_case(hours,[29,54],-250.)
    @test R.watch_outcomes(hours,d.y,-200.).starts==[54]
    lines = watch_output(d)
    @test count(x->!occursin(":point",x) && occursin("storms = 1,",x),lines)==16
    d.y .= 0
    @test count(x->occursin(":point",x) && occursin("storms = 0,",x),watch_output(d))==4
    d = watch_case([0,9,18],Int[],0.)
    d.y[:,1:2] .= NaN
    d.y[1,2] = -250.
    d.point .= -250.
    lines = watch_output(d)
    @test count(contains("crossings = 1, known = 2, unknown = 1"),lines)==4
    @test count(contains("hours = 3, known_hours = 2, hit_hours = 1, episodes = 3, resolved = 2, hits = 1,"),lines)==4
end
