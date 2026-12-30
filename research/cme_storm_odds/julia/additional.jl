# Optional descriptive comparison with a refit. These files are separate from
# the frozen comparison. Re-use precisely its replay rows, outage flags and
# historical arithmetic, including the archive rules for the annual field.
function additional(result,data,dir,file)
    (;rows,chosen,down,predictions) = result
    length(rows)==length(chosen)==length(down)>0 || error("incomplete replay for extra model")
    base = predictions["version 2.1"]
    size(base)==(length(rows),7) || error("wrong size of version 2.1 predictions")
    probabilities = stack(eachindex(rows);dims=1) do i
        R.odds(file.p,R.design(rows[i];version=file.version,live=true,down=down[i]))
    end
    all(p->0<=p<=1,probabilities) || error("invalid extra probabilities")
    open(joinpath(dir,"additional_probabilities.csv"),"w") do io
        println(io,"row,p30,p50,p75,p100,p150,p200,p300")
        for i in eachindex(rows)
            println(io,join((i,probabilities[i,:]...),','))
        end
    end
    open(joinpath(dir,"additional_scores.csv"),"w") do io
        println(io,"kind,issue,n,depth,observed,expected,ratio,ratio_low,ratio_high,skill,skill_low,skill_high,v21_minus_additional,low,high")
        for k in (:realtime,:daily), issue in R.ISSUES[k]
            ids = findall(f->f.kind==k && f.issue==issue,chosen)
            isempty(ids) && continue
            p = R.shares(data[k],issue,CUTOFF)
            starts = [rows[i].opens for i in ids]
            for (label,levels) in (("50",2:2),("100",4:4),("ranked",1:7))
                observed = [rows[i].depth>R.DEPTHS[j] for i in ids,j in levels]
                prob = probabilities[ids,levels]
                frequency = repeat(reshape(collect(p)[levels],1,:),length(ids),1)
                errors(x) = vec(sum(abs2,x.-observed;dims=2))
                ref = errors(frequency)
                skill = R.block_score(starts,errors(prob),ref,ref)
                gain = R.block_score(starts,errors(base[ids,levels]),errors(prob),ref)
                if label=="ranked"
                    counts = ("","","","","")
                elseif sum(prob)==0
                    counts = (sum(observed),0.,"","","")
                else
                    ratio = R.block_score(starts,vec(observed),vec(prob),vec(prob))
                    counts = (sum(observed),sum(prob),1-ratio.skill/100,1-ratio.skill_interval[2]/100,1-ratio.skill_interval[1]/100)
                end
                println(io,join((k,issue,length(ids),label,counts...,skill.skill,skill.skill_interval...,
                                 gain.gain,gain.gain_interval...),','))
            end
        end
    end
    note = file.content["note"]
    cut = match(r"windows of \S+ to (\d{4}-\d\d)",note)
    stop = isnothing(cut) ? nothing : Date(cut[1]*"-01")+Month(1)
    earlier = isnothing(stop) ? "unknown" : count(w->w.t<R.hours(stop),rows)
    open(joinpath(dir,"additional.toml"),"w") do io
        R.TOML.print(io,Dict("role"=>"descriptive comparison outside the registered test",
             "model"=>basename(file.path),"version"=>file.version,"sha256"=>file.sha,
             "training_end_exclusive"=>(isnothing(stop) ? "unknown" : string(stop)),
             "issued_before_training_end"=>earlier);sorted=true)
    end
    println("Supplementary comparison only. Issues before the end of this model's training period ",earlier)
    nothing
end
