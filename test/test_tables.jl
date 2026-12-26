using Test, SolarSINDy, DataFrames, Dates

@testset "Reading and writing of tables" begin
    folder = mktempdir()
    path = joinpath(folder, "table.csv")

    @testset "Kinds of the columns" begin
        write(path, "time,day,clock,number,whole,flag,text,mixed\n" *
                    "2026-01-02T03:04:05.0,2026-01-02,2026-01-02T03:04:05Z,1.5,7,true,abc,1\n" *
                    "2026-01-02T03:04:05,2026-01-03,,,8,false,\"a,b\",x\n")
        table = read_table(path)
        @test eltype.(eachcol(table)) == [DateTime, Date, Union{Missing,String}, Union{Missing,Float64},
                                          Int, Bool, String, String]
        @test table.time == fill(DateTime(2026, 1, 2, 3, 4, 5), 2)
        @test ismissing(table.number[2]) && ismissing(table.clock[2])
        @test table.clock[1] == "2026-01-02T03:04:05Z"
        @test isequal(read_table(IOBuffer(read(path))), table)
        @test names(read_table(path; select=[:whole, :time])) == ["time", "whole"]
        @test read_table(path; types=Dict(:time => String)).time[1] == "2026-01-02T03:04:05.0"
    end

    @testset "Round trip" begin
        table = DataFrame(time=[DateTime(2026, 1, 2, 3, 4, 5), DateTime(2026, 1, 2, 3, 4, 5, 60)],
                          number=[0.1 + 0.2, -0.0], text=["", "a \"b\", c"], flag=[true, false],
                          lost=[missing, 3])
        before = deepcopy(table)
        @test write_table(path, table) == path
        @test isequal(table, before)
        # The text of a time has one form in all files, and an empty text is an empty field.
        @test readlines(path)[2:3] == ["2026-01-02T03:04:05.0,0.30000000000000004,,true,",
                                       "2026-01-02T03:04:05.06,-0.0,\"a \"\"b\"\", c\",false,3"]
        again = read_table(path)
        @test again.time == table.time
        @test reinterpret(UInt64, again.number) == reinterpret(UInt64, table.number)
        @test ismissing(again.text[1]) && again.text[2] == table.text[2]
        @test isequal(again.lost, table.lost)
        write_table(path, [(; time=DateTime(2026, 1, 3), number=1.0, text="", flag=true, lost=4)]; append=true)
        longer = read_table(path)
        @test nrow(longer) == 3 && ismissing(longer.text[3]) && longer.lost[3] == 4
        buffer = IOBuffer()
        write_table(buffer, [(; a=1, b="")]; header=false)
        @test String(take!(buffer)) == "1,\n"
        # A column of mixed values, and rows that arrive one after the other.
        rows = Iterators.flatten((eachrow(table), ((; time=missing, number=1.5, text="x", flag=false, lost=1),)))
        write_table(path, (NamedTuple(row) for row in rows))
        @test nrow(read_table(path)) == 3 && ismissing(read_table(path).time[3])
    end

    @testset "A file can be rewritten as soon as it was read" begin
        # Windows refuses this while the file is mapped into memory. The collector must not be what makes it work.
        table = DataFrame(number=collect(1.0:100_000.0), text=fill("some text", 100_000))
        write_table(path, table)
        @test filesize(path) > 1_000_000
        GC.enable(false)
        try
            @test isequal(read_table(path), table)
            maps = "/proc/self/maps"
            ispath(maps) && @test !occursin(path, read(maps, String))
            write_table(path, table[1:10, :])
            @test nrow(read_table(path)) == 10
        finally
            GC.enable(true)
        end
    end

    @testset "A damaged file is refused" begin
        for text in ("a,b\n\"open,2026-01-01T00:00:00\n", "a,b\nx,1\n\"y,2\nz,3\n",
                     "a,b\n\"x\"y,1\nz,2\n", "a,\"b\n1,2\n", "a,b\n1,2\n3,4,5\n")
            write(path, text)
            @test_throws ArgumentError read_table(path)
            @test_throws ArgumentError read_table(IOBuffer(text); on_error=:collect)
        end
        # Behind many short rows as well.
        write(path, "a,b\n" * "1\n"^20_000 * "\"open,2\n")
        @test_throws ArgumentError read_table(path; on_error=:collect)
        # A row that was cut at the end keeps what it has.
        cut = read_table(IOBuffer("a,b,c\n1,2,3\n4,5"); on_error=:collect)
        @test cut.b == [2, 5] && ismissing(cut.c[2])
        # A value that does not fit the wanted type is missing.
        wrong = read_table(IOBuffer("a,b\n1,2\nx,4\n"); types=Dict(:a => Int), on_error=:collect)
        @test wrong.a[1] == 1 && ismissing(wrong.a[2])
    end
end
