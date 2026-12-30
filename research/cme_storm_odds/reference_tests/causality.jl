# Visit the issues in reverse time. Each observation becomes a future value
# only once, so a long archive needs just one scratch copy of each series.
# Derive the boundaries from integer milliseconds, independently of R.index.
function obscure!(starts,s,instant,rule)
    elapsed = Dates.value(instant-C.datetime(s.first))*s.rate
    n = if rule==:before_stamp
        cld(elapsed,3_600_000)
    elseif rule==:through_stamp
        fld(elapsed,3_600_000)+1
    elseif rule==:complete_bin
        fld(elapsed,3_600_000)
    else
        error("unknown time convention")
    end
    first = clamp(n,0,length(s.v))+1
    previous = get(starts,s.v,length(s.v)+1)
    first<=previous || error("counterfactuals applied out of order")
    extremes = (-3000.,9000.,9000.,-3000.,9000.)
    for i in first:previous-1
        s.v[i] = extremes[mod1(i,5)]
    end
    starts[s.v] = first
end
function replace_future!(starts,m,early,issue)
    obscure!(starts,m.hourly.dst,issue-Hour(2),:through_stamp)
    obscure!(starts,m.hourly.field,issue-Day(45),:before_stamp)
    for s in m.ace
        obscure!(starts,s,issue-Minute(66),:through_stamp)
    end
    for s in m.five
        obscure!(starts,s,issue,:complete_bin)
    end
    obscure!(starts,m.symh,issue,:before_stamp)
    # A separate control also changes OMNI measurements from the last day,
    # detecting hours when the proxy replaces a missing ACE measurement.
    for s in early.five
        obscure!(starts,s,issue-Day(1),:before_stamp)
    end
end
function future_catalogue(cat,issue)
    order = copy(cat.order)
    cone(t) = C.ConeFit(t,5900.,0.,0.,90.,issue-Hour(30);analysis=1_000_000,version=99)
    run(t) = C.Simulation(t,issue+Hour(30))
    for (i,c) in pairs(order)
        issue-Hour(150)<c.start<issue+Hour(100) || continue
        cones = [x.known<=issue ? x : cone(x.known) for x in c.cones]
        runs = [r.known<=issue ? r : run(r.known) for r in c.runs]
        push!(cones,cone(issue+Second(36)))
        push!(runs,run(issue+Second(36)))
        order[i] = C.CME(c.id,c.start,cones,runs)
    end
    (;order,times=cat.times)
end
function perturb(m,cat,stop,n;synthetic=false)
    start = DateTime(2010,4)
    span = Dates.value(DateTime(stop)-Hour(120)-start)
    span>0 && n>0 || error("choose a positive sample and at least five months of data")
    rng = Xoshiro(7)
    dates = [start+Millisecond(rand(rng,0:span-1)) for _ in 1:n]
    synthetic && append!(dates,[ISSUE_DT,ISSUE_DT+Minute(1),ISSUE_DT+Minute(36)])
    future = deepcopy(m)
    early = merge(m,(five=deepcopy(m.five),))
    starts = IdDict{Vector{Float64},Int}()
    total,proxies = 0,0
    for dt in sort!(dates;rev=true)
        t = C.hours(dt)
        a = t+rand(rng,(0,18,42,66))
        b = a+rand(rng,(24,36,48))
        original = forecast_window(m,cat,t,a,b)
        replace_future!(starts,future,early,dt)
        w = forecast_window(future,future_catalogue(cat,dt),t,a,b)
        @test same_inputs(original,w)
        @test w.depth==3000.  # prove the intervention reached the target
        total += length(w.clouds)
        proxies += !isequal(R.windstate(early,t),original.state)
    end
    (n=length(dates),first=year(last(dates)),last=year(first(dates)),cmes=total,proxies=proxies)
end
function causal_checks(m,cat,options)
    @testset "downloaded_data" begin
        @test parse_options(String[]).n==0
        @test_throws ErrorException parse_options(["--data","1","--until","2010-06-15"])
        @test_throws ErrorException parse_options(["--raw","unrequested"])
        @test_throws ErrorException parse_options(["--data","-1"])
        # Always execute this check on invented inputs, including an ACE gap.
        synthetic = deepcopy(m)
        fill!(synthetic.ace.bt.v,NaN)
        counts = perturb(synthetic,cat,STOP,48;synthetic=true)
        @test counts.proxies==counts.n
        @test counts.cmes>0
        if options.n>0
            (;raw,stop,n) = options
            before = R.inventory(raw,stop)
            data = R.measurements(raw,stop)
            catalogue = R.read_catalogue(raw,stop)
            results = perturb(data,catalogue,stop,n)
            @test before==R.inventory(raw,stop)
            println(results.n," local windows in ",results.first,"–",results.last,", ",results.cmes,
                    " CMEs, ",results.proxies," windows using an OMNI proxy")
        end
    end
end
