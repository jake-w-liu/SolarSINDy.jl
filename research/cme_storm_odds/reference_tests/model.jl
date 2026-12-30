const FORMS = ("1","2","2.1")
function situation(;closes=24.,depth=NaN,season=0.,recurrence=10.,dst=15.,yearly=6.,field=5.,speed=420.,
                   southward=0.,ions=-.6,clouds=R.Cloud[],progress=C.decaying_storm(dst,speed*southward*1e-3,0.,closes))
    s = R.WindState((dst,.03,yearly,field,speed,speed*southward*1e-3,ions))
    R.Window(0.,0.,closes,depth,season,recurrence,progress,s,clouds,"","",NaN)
end

# Version 1 is prediction-only. Exercise the loss on the occupied columns of
# the padded representation without enabling any new fit or changing a model.
free_indices(v) = v=="1" ? [1:6;9:18;22] : R.active(v)
function random_parameters(rng,version,scale)
    p = R.initial()
    version=="1" && (p[[2,19]] .= 0.)
    free = free_indices(version)
    p[free] .+= scale.*randn(rng,length(free))
    p
end
function random_observations(rng)
    clouds = [R.Driver[] for _ in 1:60]
    for i in rand(rng,1:60,90)
        push!(clouds[i],R.Driver(randn(rng),rand(rng),ntuple(_->randn(rng),7)))
    end
    map(clouds) do drivers
        u = 3.5+.8randn(rng)
        R.Observation(max(u,log(20)),u>log(20),rand(rng),.6+.8rand(rng),
                      ntuple(_->randn(rng),7),randn(rng),drivers)
    end
end
# The old file comparison flattened TOML numbers, including array elements.
# Use that convention here as an independent check on the native writer.
function numbers_of(content,prefix="")
    out = Dict{String,Float64}()
    for (name,x) in content
        if x isa AbstractDict
            merge!(out,numbers_of(x,"$prefix$name."))
        elseif x isa Number || x isa AbstractVector
            for (i,v) in enumerate(x isa Number ? (x,) : x)
                out["$prefix$name[$(i-1)]"] = v
            end
        end
    end
    out
end

function model_checks()
    @testset "inputs_by_hand" begin
        state = R.WindState((50.,.055,11.,30.,520.,1.5,1.4))
        clouds = [R.Cloud(30.,NaN,1200.,10.,0.,40.,false,false,false,-24.,12.,false),
                  R.Cloud(40.,17.7,300.,-10.,0.,40.,true,true,true,-48.,48.,false)]
        w = R.Window(0.,12.,60.,80.,-.5,40.,50.,state,clouds,"","",NaN)
        # Live version 1 uses the current knee. Its archived comparison
        # retained the earlier unbent field when no limits were supplied.
        @test R.design(w;version="1").other[4] ≈ 5exp(-.5)
        for version in FORMS
            d = R.design(w,.25;version,live=true)
            @test maximum(abs.(d.other .- (.693147,-.5,.606531,4.700812*.606531,.606531,2.,1.386294*.606531))) < 1e-5
            @test maximum(abs.(d.drivers[1].x .- (.5,2.,.606531,.420415,.693147,.606531,.976174))) < 1e-5
            @test maximum(abs.(d.drivers[2].x .- (-.5,2.,.135335,-.093807,.693147,.606531,.976174))) < 1e-5
            @test d.seen && d.weight==.25 && d.duration==48/36
            @test exp(d.u) ≈ 80
            @test d.progress ≈ .693147 atol=1e-5
            @test maximum(abs.(getfield.(d.drivers,:reach).- [1.075188,-.982695])) < 1e-5
            q = [1/(1+exp(-x/8.5)) for x in (24,-28,25.7,-26.3)]
            @test maximum(abs.(getfield.(d.drivers,:inside).- [q[1]-q[2],q[3]-q[4]])) < 1e-9
        end
    end
    @testset "odds_by_hand" begin
        p = zeros(22)
        p[[1,10,11,14,22]] .= (log(30.),log(25.),1.,log(60.),log(2.))
        c = R.Cloud(18.,13.7,600.,0.,0.,60.,true,true,false,-40.,40.,false)
        w = situation(;closes=36.,yearly=5.5,recurrence=0.,progress=25.,clouds=[c])
        prob = only(R.odds(p,R.design(w),(60.,)))
        @test prob ≈ 1-.405433 atol=1e-6
        @test prob ≈ 1-.702562*.705882*(1-.475021*.768271*.5) atol=2e-6
    end
    @testset "gradient" begin
        rng = Xoshiro(1)
        for version in FORMS
            observations = random_observations(rng)
            @test sum(d->length(d.drivers),observations)==90
            p = random_parameters(rng,version,.1)
            free = free_indices(version)
            g = similar(p)
            @test isfinite(R.derivative!(g,p,observations,free))
            loss(q) = R.derivative!(similar(q),q,observations,free)
            for i in free
                step = zeros(22)
                step[i] = 1e-5
                @test abs(g[i]-(loss(p+step)-loss(p-step))/2e-5) <= 1e-5*(1+abs(g[i]))
            end
        end
        @test_throws ErrorException R.active("1")
    end
    @testset "likelihood" begin
        p = R.parameters(R.frozen("2.1"))
        d = [R.design(situation(;depth=y,dst,clouds=[R.strong(0.)])) for (y,dst) in ((45.,15.),(12.,80.))]
        odds(i,y) = only(R.odds(p,d[i],(y,)))
        density = (odds(1,45-.001)-odds(1,45+.001))*45/.002
        penalty = (3sum(abs2,p[[2:8;11]])+sum(abs2,p[15:21]))/2
        loss = R.derivative!(similar(p),p,d,R.active("2.1"))
        @test loss-penalty ≈ -log(density)-log1p(-odds(2,20.)) atol=1e-5
        @test d[1].seen && !d[2].seen && d[2].u==log(20)
    end
    @testset "rules_of_the_odds" begin
        rng = Xoshiro(2)
        values = [(field=1+59rand(rng),speed=250+950rand(rng),southward=30rand(rng),
                   dst=-30+330rand(rng),season=2rand(rng)-1,ions=6rand(rng)-2) for _ in 1:200]
        for _ in 1:5, version in FORMS
            p = random_parameters(rng,version,.3)
            c = R.Cloud(-20+80rand(rng),6.,300+2700rand(rng),-40+100rand(rng),0.,60.,true,true,false,-40.,40.,false)
            function probabilities(;kw...)
                stack(values;dims=1) do x
                    w = situation(;x...,kw...)
                    R.odds(p,R.design(w;version,live=true),(20.,50.,100.,200.,400.))
                end
            end
            base = probabilities()
            longer = probabilities(;closes=30.)
            more = probabilities(;clouds=[c])
            @test all(x->0<=x<=1,base) && all(diff(base;dims=2).<=1e-15)
            @test all(longer .>= base .- 1e-12)
            @test all(more .>= base .- 1e-12) && any(more .> base)
        end
    end
    @testset "list_of_simulations_is_down" begin
        function reach(age;down=false)
            c = R.Cloud(6.,NaN,1500.,30.,0.,60.,false,false,false,-40.,age,false)
            only(R.design(situation(;clouds=[c]);down).drivers).reach
        end
        @test reach(40.) ≈ -.087013 atol=1e-5
        @test reach(20.) ≈ 2.239571 atol=1e-5
        @test reach(40.;down=true) == reach(20.)
    end
    @testset "parameter_file" begin
        @test numbers_of(Dict("note"=>"text","a"=>2,"part"=>Dict("b"=>[1,3.5]))) ==
            Dict("a[0]"=>2.,"part.b[0]"=>1.,"part.b[1]"=>3.5)
        for v in FORMS
            p = R.parameters(R.frozen(v),v)
            @test length(p)==22 && all(isfinite,p)
            @test_throws ErrorException R.parameters(R.frozen(v),v=="1" ? "2.1" : "1")
        end
        mktempdir() do folder
            original = R.frozen("2.1")
            path = joinpath(folder,"model.toml")
            p = R.parameters(original).*1.0123456789
            p[[2,19]] .= 1.
            sample = [situation(;depth=42.,southward=3.)]
            data = (;random=sample,realtime=sample,catalogue=sample)
            m = (hourly=(field=R.Series(R.hours(STOP)-11000,1,fill(6.5,11000)),),)
            R.write_model(path,p,(;data,m),STOP)
            @test R.parameters(path)==p
            file = TOML.parsefile(path)
            @test file["fallback"]["yearly_field"]==6.5
            expected = Dict("dst"=>-15.,"field"=>5.,"wind_speed"=>420.,"southward"=>3.,"ions"=>-.6,"yearly_field"=>6.)
            @test file["range_of_fit"] == Dict(k=>[x,x] for (k,x) in expected)
            fixed = ["cme_arrival","arrival_with_simulation","arrival_without_simulation","limits"]
            source = TOML.parsefile(original)
            @test all(k->numbers_of(file[k])==numbers_of(source[k]),fixed)
            @test_throws ErrorException R.write_model(path,p,(;data,m),STOP)
            for (a,b) in (("softness = 8.5","softness = 8.0"),("[cme_size]","[cme_size]\nmoon = 0.1"))
                text = read(original,String)
                @test occursin(a,text)
                write(path,replace(text,a=>b))
                @test_throws Exception R.parameters(path)
            end
        end
    end
end
