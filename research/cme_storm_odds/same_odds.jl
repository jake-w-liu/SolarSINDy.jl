# Odds of the served program for the windows that same_odds.py wrote.
# usage: julia same_odds.jl CMEStormOdds.jl PARAMETERS.toml WINDOWS.txt OUT.txt
include(abspath(ARGS[1]))
using .CMEStormOdds, Dates

time(x) = x == "nothing" ? nothing : DateTime(2000) + Millisecond(parse(Int64, x))
number(x) = parse(Float64, x)

function main(parameters, windows, out)
    model, refused = load_model(parameters), 0
    blocks = split(read(windows, String), "window "; keepempty=false)
    open(out, "w") do file
        for block in blocks
            lines = split.(split(chomp(block), '\n'))
            issue, opens, closes = time.(lines[1][1:3])
            dst, field, wind_speed, southward, ions, yearly_field, storm_share = number.(lines[1][5:11])
            past_dst = HourlySeries(time(lines[2][2]), number.(lines[2][3:end]))
            cmes = CME[]
            for w in lines[3:end]
                if w[1] == "cme"
                    push!(cmes, CME(w[2], time(w[3]), ConeFit[]))
                elseif w[1] == "cone"
                    try
                        push!(cmes[end].cones, ConeFit(time(w[2]), number.(w[3:6])..., time(w[7]); marked=w[8] == "1",
                              shock_front=w[9] == "1", analysis=parse(Int, w[10]), version=parse(Int, w[11])))
                    catch e
                        e isa ArgumentError || rethrow()
                        refused += 1
                    end
                else
                    push!(cmes[end].runs, Simulation(time(w[2]), time(w[3]), w[4] == "1"))
                end
            end
            state = EarthState(; dst, field, wind_speed, southward, ions, yearly_field, storm_share, past_dst)
            f = forecast(model, state, cmes, issue, opens, closes; about=lines[1][4] == "None" ? nothing : lines[1][4])
            println(file, join((storm_odds(f, size) for size in (30, 50, 75, 100, 150, 200, 300)), ' '))
        end
    end
    println("sets of cone values that Julia refused: ", refused)
end
main(ARGS[2:4]...)
