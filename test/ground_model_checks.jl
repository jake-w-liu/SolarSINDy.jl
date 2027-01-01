# Small, transparent model. The first two quantiles lie at the same
# residual. This is also possible in the deployed empirical table.
function reference_ground_model()
    rows = fill("0.0 0.0 1.0 3.0", 2length(GR.GROUPS)*2)
    ["ground-rate-forecast 2"; "Example"; "max3"; "0.001"; "4 15 8"; "1";
     "0.1 0.5 0.995 0.999"; rows;
     "ensemble centre 1 0"; "2"; "1"; "1.0"; "8"; "-1"; "-2"; "1 2";
     "ensemble spread 1 0"; "1"; "0"]
end

@testset "Ground model structure and split decisions" begin
    mktempdir() do dir
        path = joinpath(dir, "model")
        function load_example(lines)
            write(path,join(lines,'\n'))
            load_forecaster(path)
        end
        valid = reference_ground_model()
        m = load_example(valid)
        @test length(m.inputs)==1
        @test m.centre([1.])==1
        @test m.centre([nextfloat(1.)])==2
        @test m.centre([NaN])==2
        @test iszero(m.spread([NaN]))
        @test_throws BoundsError m.centre(Float64[])
        for (i,text) in (
            (3,""),(3,"max3 max3"),(4,"-0.1"),(4,"Inf"),
            (5,"1 NaN 3"),(5,"1 2"),(6,"NaN"),(6,"2 1"),(6,"1 1"),
            (7,"0.5 0.5 0.995 0.999"),(7,"0.1 0.5 0.995 1"),(7,"0.1 0.5 0.99 0.999"),
            (7,"-1 0.5 0.995 0.999"),(9,"0 1 2 Inf"),(9,"-Inf 0 1 2"),
            (20,"ensemble centre 1 NaN"),(20,"ensemble centre -1 0"),
            (20,"ensemble centre 1 0 extra"),(20,"ensemble"),(21,"0"),
            (22,"0"),(22,"2"),(23,"NaN"),(23,"-Inf"),(24,"7"),(24,"1"),
            (25,"0"),(25,"1"),(26,"-1"),(26,"-3"),(27,"1 NaN"),
            (30,"0 1"),(30,"Inf"),(30,""))
            trial = copy(valid)
            trial[i] = text
            @test_throws ErrorException load_example(trial)
        end
        @test_throws "extra model" load_example([valid;"unexpected"])
        @test_throws "incomplete residual" load_example(valid[1:9])
        @test_throws "missing ensemble" load_example(valid[1:27])
        @test_throws "incomplete tree" load_example(valid[1:26])
        # Test both directions of a split on missingness without
        # approximating infinity with an arbitrary large threshold.
        for (cut,code,present,absent) in (("Inf","8",1.,2.),("-Inf","10",2.,1.))
            lines = copy(valid)
            lines[23:24] = [cut,code]
            tree = load_example(lines).centre
            @test tree([NaN])==absent
            @test tree([floatmax(Float32)])==tree([-floatmax(Float32)])==present
        end
        # A valid tree need not store parents before their children.
        tree = ["ensemble test 1 0","4","1 1 1","0 2 1","8 8 8",
                "-1 -3 -2","2 -4 1","10 20 30 40"]
        _, forest, _ = GR.read_ensemble(tree,1,1)
        @test [forest([x]) for x in (0.,1.,2.,3.)]==[10,20,30,40]
        tree[6] = "-1 -3 2"
        @test_throws "repeated child" GR.read_ensemble(tree,1,1)
        # Manual edits after loading must not cause an unbounded traversal.
        m.centre.left[1] = 1
        @test_throws "cycle" m.centre([1.])
    end
end

@testset "Strict ground-rate exceedance at tied quantiles" begin
    mktempdir() do dir
        p = joinpath(dir,"model")
        write(p,join(reference_ground_model(),'\n'))
        m = load_forecaster(p)
        o = Outlook("BOU",DateTime(2004),0.,1.,1,1,5)
        @test limit(m,o,0.1)==limit(m,o,0.5)==0.
        @test probability(m,o,0.)==0.5
        @test probability(m,o,-1.)==1.
        @test probability(m,o,Inf)==0.
        @test probability(m,o,expm1(0.5))≈1-(0.5+0.995)/2
        @test isinf(limit(m,o,1.))
        for q in (-eps(),nextfloat(1.),NaN)
            @test_throws DomainError limit(m,o,q)
        end
        @test_throws DomainError probability(m,o,NaN)
        @test_throws ArgumentError limit(m,o,0.5;shift=NaN)
        @test_throws ArgumentError probability(m,o,10.;shift=Inf)
        for shift in (0.2, 0.7)
            x = expm1(shift)
            @test probability(m,o,prevfloat(x);shift)==0.9
            @test probability(m,o,x;shift)==0.5
            @test probability(m,o,nextfloat(x);shift)<=0.5
        end
        m.residual[1,:] .= (-1.,0.,0.,3.)
        @test probability(m,o,0.)≈0.005
        @test probability(m,o,expm1(1.);shift=1.)≈0.005
        m.residual[1,:] .= (-2.,-1.,1.,3.)
        @test probability(m,o,0.)≈1-(0.5+0.995)/2
    end
end

@testset "Failed correction updates preserve the previous state" begin
    mktempdir() do dir
        p = joinpath(dir,"state")
        for invalid in (0.,-1.,NaN,Inf)
            @test_throws ArgumentError Corrector(f;minutes=invalid)
        end
        c = Corrector(f)
        issue = DateTime(2004)
        o = Outlook("FRD",issue,0.,1.,1,1,5)
        u = record!(c,f,o)
        pending = copy(c.waiting)
        for bad in (nothing,missing,Inf,-Inf)
            @test_throws ArgumentError settle!(c,"FRD",issue,bad)
            @test c.waiting==pending && isempty(c.shift)
        end
        high = Outlook("FRD",issue,1000.,1.,1,1,5)
        @test_throws ArgumentError record!(c,f,high)
        @test c.waiting==pending
        write(p*".part","independent")
        save_corrector(p,c)
        @test read(p*".part",String)=="independent"
        saved = read(p)
        corrupt = deepcopy(c)
        corrupt.waiting[("BOU",issue)] = (true,Inf)
        @test_throws "invalid ground correction" save_corrector(p,corrupt)
        @test read(p)==saved
        @test load_corrector(p).waiting==pending
        corrupt = deepcopy(c)
        corrupt.shift[("FRD",false)] = 2.
        @test_throws "ground correction changed" save_corrector(p,corrupt)
        @test read(p)==saved
        @test sort(readdir(dir))==["state","state.part"]
        settle!(c,"FRD",issue,u+1)
        @test isempty(c.waiting) && correction(c,o)≈0.9*f.rate
        save_corrector(p,c)
        @test load_corrector(p).shift==c.shift
        @test isempty(load_corrector(p).waiting)
        @test sort(readdir(dir))==["state","state.part"]
    end
end

@testset "Checkpoint sharing conflicts have a bounded retry" begin
    attempts = Ref(0)
    function access(failure,until)
        attempts[] = 0
        GR.correction_io() do
            attempts[] += 1
            attempts[]<=until && throw(failure)
            :complete
        end
    end
    denied = SystemError("open",Base.Libc.EACCES)
    busy = Base.IOError("rename",Base.UV_EBUSY)
    for err in (denied,busy)
        if Sys.iswindows()
            @test access(err,2)==:complete
            @test attempts[]==3
        end
        @test_throws typeof(err) access(err,20)
        @test attempts[]==(Sys.iswindows() ? 7 : 1)
    end
    for err in (ArgumentError("bad record"),SystemError("open",Base.Libc.ENOENT),
                Base.IOError("rename",Base.UV_ENOENT))
        @test_throws typeof(err) access(err,2)
        @test attempts[]==1
    end
    @test access(denied,0)==:complete && attempts[]==1
end
