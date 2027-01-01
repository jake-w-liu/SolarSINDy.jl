using Test, SolarSINDy, LinearAlgebra, Dates

    @testset "metrics retain independent numerical expectations" begin
        predicted, observed = [1.0, 2.0, 4.0], [0.0, 2.0, 2.0]
        summary = metrics_summary(predicted, observed)
        @test summary.rmse ≈ sqrt(5 / 3) rtol=4eps(Float64)
        @test summary.mae == 1.0
        @test summary.corr ≈ 2 / sqrt(7) rtol=4eps(Float64)
        @test summary.pe ≈ -0.875 rtol=8eps(Float64)
        @test skill_score(predicted, observed, observed .+ 2) ≈ 7 / 12 rtol=4eps(Float64)
        base = Int64(2)^60
        @test rmse([base], [base + 1]) == 1.0
        @test mae([base], [base + 1]) == 1.0
        for T in (Float16, Float32)
            high = floatmax(T)
            exact_span = 2 * Float64(high)
            @test rmse([high], [-high]) == exact_span
            @test mae([high], [-high]) == exact_span
            @test fit_conformal([high], [-high], [1.0], [0.0]).global_stratum.half_width ==
                  exact_span
        end
        tiny = BigFloat("1e-1000")
        @test_throws ArgumentError rmse(BigFloat[tiny], BigFloat[0])
        @test_throws ArgumentError mae(BigFloat[tiny], BigFloat[0])
        @test_throws ArgumentError fit_conformal(BigFloat[tiny], BigFloat[0], [1.0], [0.0])
    end


    @testset "Mixed measurements and ratios near ties" begin
        for (a,b) in ((2049,Float16(2048)),(16_777_217,Float32(16_777_216)),((Int64(1)<<60)+1,2.0^60))
            @test rmse([a],[b]) == 1.
            @test mae([b],[a]) == 1.
            @test skill_score([b],[a],[a+2]) == .75
            @test fit_conformal([b],[a],[1.],[0.]).global_stratum.half_width == 1.
        end
        @test rmse([70_000],[Float16(1)]) == 69_999.
        @test rmse([typemax(Int)//3],[(typemax(Int)-1)//2]) == Float64((big(typemax(Int))-3)//6)
        large=Int64(1)<<60
        @test correlation(Real[Float64(large),large+1,large+2],[0,1,2]) ≈ 1
        @test prediction_efficiency([large,large+1,large+2],Real[Float64(large),large+1,large+2]) == 1.
        @test skill_score([1.,1.],zeros(2),[1.,nextfloat(1.)]) ≈ eps(1.)
        @test skill_score([1.,nextfloat(1.)],zeros(2),[1.,1.]) ≈ -eps(1.)
        @test prediction_efficiency([0.,2.0^-54],[1.,-1.]) ≈ -2.0^-54
        @test prediction_efficiency([0.,-2.0^-54],[1.,-1.]) ≈ 2.0^-54
        u=nextfloat(0.)
        @test skill_score([0.,u],zeros(2),[u,u]) == .5
        @test prediction_efficiency([0.,0.],[0.,u]) == -1.
        @test correlation([0.,u],[0.,1.]) ≈ 1.
        @test correlation([0.,u,u],[0.,1.,1.]) ≈ 1.
        @test skill_score([1.,1.,0.],zeros(3),[1.,0.,1.]) == 0.
        @test isnan(prediction_efficiency([1.,0.],zeros(2)))
    end

    @testset "Ranks preserve ordering before conversion" begin
        s=Int64(1)<<60
        @test wilcoxon_signed_rank_p([s,-s-1]).w == 1.
        @test wilcoxon_signed_rank_p([typemin(Int64),typemax(Int64)]).w == 1.
        @test wilcoxon_signed_rank_p(Real[Float64(s),-s-1]).w == 1.
        @test wilcoxon_signed_rank_p([s//3,(-s-1)//3]).w == 1.
        @test wilcoxon_signed_rank_p([s,-s]).w == 1.5
        @test wilcoxon_signed_rank_p([big"1e-900",-big"2e-900"]).w == 1.
        @test wilcoxon_signed_rank_p([big"1e-900",-big"1e-900"]).w == 1.5
        @test wilcoxon_signed_rank_p([big"1e-900",big"2e-900"]).w == 0.
        @test_throws ArgumentError wilcoxon_signed_rank_p([big"1e900"])
    end
    @testset "Extreme scales and centered variance" begin
        u=nextfloat(0.0)
        @test_throws ArgumentError rmse([u,0.,0.,0.,0.],zeros(5))
        @test_throws ArgumentError mae([u,0.,0.],zeros(3))
        M=floatmax(Float64)
        @test correlation([0.,M,M,-M],[0.,1.,1.,-1.]) ≈ 1.
        @test prediction_efficiency(zeros(4),[0.,M,M,-M]) ≈ -1/11
        @test correlation([-M,M],[-1.,1.]) ≈ 1.
        @test rmse([Float32(0.1)],Int16[-150]) == Float64(Float32(0.1))+150
        @test rmse([2049],[Float16(2048)]) == 1.
    end
