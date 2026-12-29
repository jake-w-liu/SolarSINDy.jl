# Isolated bounded solar wind for the full Julia training test.
using Random
function generate_fixture(dest)
    mkdir(dest)
    home = joinpath(dest, "fixture")
    a,r,s,dir = (mkpath(joinpath(home,k)) for k in ("archive","realtime","shown","runs/synthetic"))
    mkpath(joinpath(home,"table"))
    rng = Xoshiro(562)
    n = 49380
    b = 6 .+ 63 .* rand(rng,n)
    bz = -b .* rand(rng,n)
    v = 350 .+ 400 .* rand(rng,n)
    p = 2 .+ 20 .* rand(rng,n)
    temp = 3e4 .+ 2.2e5 .* rand(rng,n)
    density = p ./ (2e-6 .* v.^2)
    dst = zeros(n)
    for i in 2:n
        dst[i] = .82dst[i-1] + .0019v[i-1]*bz[i-1] + 3randn(rng) + 6(sqrt(p[i])-sqrt(p[i-1]))
    end
    for (k,col) in pairs((sqrt.(max.(0.,b.^2 .- bz.^2)),zeros(n),bz,b,v,density,temp,p,dst))
        series = repeat(col;inner=12)
        k == 9 && (series .+= .2 .* randn(rng,length(series)))
        write(joinpath(a,"$k.f64"),series)
        k < 9 && write(joinpath(r,"$k.f64"),series)
    end
    write(joinpath(a,"10.f64"),dst)
    write(joinpath(a,"history.bin"),"0")
    for key in ("early","late")
        write(joinpath(s,"shown_$key.f64"),dst)
    end
    e = fill(NaN32,14,24*11655+1)
    e[13:14,n+2] = [-15,1]
    write(joinpath(r,"start_values.f32"),e)
    write(joinpath(r,"start_rows.f32"),fill(NaN32,26))
    write(joinpath(r,"start_rows.i64"),Int64[60*2001+5,0])
    write(joinpath(r,"start_late.f32"),Float32[])
    write(joinpath(dir,"split.json"),"""{"train":[720,43608],"test":[43824,49300]}""")
    return home
end
abspath(PROGRAM_FILE) == @__FILE__() && generate_fixture(abspath(only(ARGS)))
