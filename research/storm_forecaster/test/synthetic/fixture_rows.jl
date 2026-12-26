# Only substitute row enumeration. Keep every forecast and comparison in the installed candidate.
@eval TableRows function rows()
    issue = [60*(t+1) for t in 720:49300]
    push!(issue,60*(2000+1)+5)
    kind=fill(none,length(issue))
    v=zeros(Int8,length(issue)); v[end]=1
    return issue,kind,v
end
