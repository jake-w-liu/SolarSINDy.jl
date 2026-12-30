# Independently generated shock and disturbance lists. Odd entries have an
# Earth shock with a known transit law. Every fourth entry also supplies a
# disturbance without a shock, leaving one undisturbed group of the same size.
function invented_lists(raw)
    n = 216
    by_month = Dict{Tuple{Symbol,Date},Vector{Any}}()
    for d in Date(2010):Month(1):Date(2023,1), kind in (:cmes,:analyses,:simulations,:shocks)
        by_month[kind,d] = Any[]
    end
    stamp(t) = string(t,"Z")
    html(t) = Dates.format(t,"yyyy/mm/dd HHMM")
    table = joinpath(mkpath(joinpath(raw,"icme")),"icmetable2.htm")
    open(table,"w") do io
        write(io,UInt8[0xc9,0xe9])
        println(io,"<table><tr><td>Header</td></tr>")
        for i in 1:n
            t = DateTime(2012)+Day(5i)
            d = firstdayofmonth(Date(t))
            v = 300+10mod(i,83)
            t21 = t+Hour(5)
            shock = t21+Millisecond(round(Int,3.6e6*70*(v/600)^(-.33)))
            id = "$t-CME-$i"
            ips = "$t-IPS-$i"
            data = (;time21_5=stamp(t21),speed=v,latitude=0,longitude=mod(i*11,58),halfAngle=20+mod(i*17,40))
            events = isodd(i) ? [(;activityID=ips)] : nothing
            push!(by_month[:cmes,d],(;activityID=id,startTime=stamp(t),versionId=1,linkedEvents=events))
            push!(by_month[:shocks,d],(;activityID=ips,location="Earth",versionId=1,eventTime=stamp(shock)))
            push!(by_month[:analyses,d],(;associatedCMEID=id,link="analysis/$i/1",versionId=1,
                  submissionTime=stamp(t+Hour(8)),isMostAccurate=true,featureCode="LE",data...))
            if i%3!=0
                arrival = i%3==1 ? stamp(shock-Hour(5)) : nothing
                push!(by_month[:simulations,d],(;simulationID="run-$i",modelCompletionTime=stamp(t+Hour(7)),
                      estimatedShockArrivalTime=arrival,isEarthGB=i%5==1,cmeInputs=[(;CMEID=id,data...)]))
            end
            if i%4 in (0,1)
                println(io,"<TR><TD>$(html(t+Hour(70)))</TD><TD>$(html(t-Hour(1)))</TD>",
                        "<TD></TD><TD><a>&nbsp;$(html(t))</a></TD><TD></TD></TR>")
            end
        end
        println(io,"</table>")
    end
    for ((kind,d),entries) in by_month
        folder = mkpath(joinpath(raw,"donki",String(kind)))
        write(joinpath(folder,Dates.format(d,"yyyy-mm")*".json"),JSON.json(entries))
    end
    raw
end

# Inverse CDFs of the three causes, sampled separately. The common depth is
# the maximum. The synthetic data contain an extra complete group after the
# selection boundary. Including that group would change the count and loss.
function invented_windows(rng,n)
    logit(p) = log(p/(1-p))
    function windows(kind)
        rows = R.Window[]
        for i in 1:n+3
            t = i>n ? R.CHOICES : R.hours("2012-01-01")+i
            opens = t+96rand(rng)
            duration = rand(rng,(24.,36.,36.,48.))
            closes = opens+duration
            annual = 4+4rand(rng)
            wind = R.WindState((25rand(rng),.03,annual,2+8rand(rng),300+350rand(rng),3rand(rng),randn(rng)))
            drivers = R.Cloud[]
            for _ in 1:rand(rng,0:3)
                speed = 300+1200rand(rng)
                eta = opens+duration*rand(rng)
                run = rand(rng)<.7
                hit = run && rand(rng)<.85
                arrival = hit ? eta+10randn(rng) : NaN
                age = 72rand(rng)
                push!(drivers,R.Cloud(eta,arrival,speed,-20+60rand(rng),20.,45.,run,hit,hit && rand(rng,Bool),t-age,age,false))
            end
            issue = kind==:random ? "" : R.EVENT_ISSUES[mod1(i,3)]
            season = 2rand(rng)-1
            recurring = 20rand(rng)
            progress = 10+30rand(rng)
            window(y) = R.Window(t,opens,closes,y,season,recurring,progress,wind,drivers,issue,"",NaN)
            other = 28*(annual/5.5)*max(0.,1+.6*logit(rand(rng)^(36/duration))/exp(.6))^(1/.6)
            depth = max(other,26exp(logit(rand(rng))/exp(1.6)))
            for c in R.design(window(20.)).drivers
                if rand(rng)<c.inside/(1+exp(.2-c.reach))
                    depth = max(depth,30*(annual/5.5)*exp(logit(rand(rng))/exp(1.1)))
                end
            end
            push!(rows,window(depth))
        end
        rows
    end
    (;random=windows(:random),catalogue=windows(:catalogue),realtime=windows(:realtime))
end
