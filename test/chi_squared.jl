nested_test("chi_squared") do
    # Manual reference implementation for verification
    function chi2_manual(a, c_val, col_sum1, col_sum2; yates = true)
        a, c_val, col_sum1, col_sum2 = Float64(a), Float64(c_val), Float64(col_sum1), Float64(col_sum2)
        b = col_sum1 - a
        d = col_sum2 - c_val
        n_total = col_sum1 + col_sum2
        c1 = a + c_val
        c2 = b + d
        denom = col_sum1 * col_sum2 * c1 * c2
        if denom == 0.0
            return (chi2 = 0.0, pval = 1.0)  # UNTESTED
        end
        ad_bc = abs(a * d - b * c_val)
        if yates
            numerator = max(ad_bc - n_total / 2.0, 0.0)
        else
            numerator = ad_bc
        end
        chi2_val = numerator^2 * n_total / denom
        pval = erfc(sqrt(chi2_val / 2.0))
        return (chi2 = chi2_val, pval = pval)
    end

    function chi2_expected(x; yates = true)
        col_sum1 = sum(x[:, 1])
        col_sum2 = sum(x[:, 2])
        n = size(x, 1)
        result = Matrix{Float64}(undef, n, 3)
        for i in 1:n
            ref = chi2_manual(x[i, 1], x[i, 2], col_sum1, col_sum2; yates)
            result[i, 1] = ref.chi2
            result[i, 2] = ref.pval
        end
        # Benjamini-Hochberg FDR
        p_values = result[:, 2]
        order = sortperm(p_values)
        for (rank, row_index) in enumerate(order)
            result[row_index, 3] = min(p_values[row_index] * n / rank, 1.0)
        end
        for rank in (n - 1):-1:1
            result[order[rank], 3] = min(result[order[rank], 3], result[order[rank + 1], 3])
        end
        return result
    end

    nested_test("matches manual reference with Yates") do
        x = [10 20; 30 40; 50 60; 5 15; 25 35]
        result = chi_squared(x; yates = true)
        expected = chi2_expected(x; yates = true)
        @test isapprox(result, expected; rtol = 1e-6)
    end

    nested_test("matches manual reference without Yates") do
        x = [10 20; 30 40; 50 60; 5 15; 25 35]
        result = chi_squared(x; yates = false)
        expected = chi2_expected(x; yates = false)
        @test isapprox(result, expected; rtol = 1e-6)
    end

    nested_test("integer matrix") do
        x = Int[10 20; 30 40; 50 60]
        result = chi_squared(x)
        expected = chi2_expected(x)
        @test isapprox(result, expected; rtol = 1e-6)
    end

    nested_test("float matrix") do
        x = Float64[10 20; 30 40; 50 60]
        result = chi_squared(x)
        expected = chi2_expected(x)
        @test isapprox(result, expected; rtol = 1e-6)
    end

    nested_test("sparse matrix") do
        x_dense = [0 5; 10 0; 0 0; 3 7; 0 12]
        x_sparse = sparse(x_dense)
        result_dense = chi_squared(x_dense)
        result_sparse = chi_squared(x_sparse)
        @test isapprox(result_dense, result_sparse; rtol = 1e-6)
    end

    nested_test("zero row gives chi2=0, pval=1") do
        x = [10 5; 0 0; 3 7]
        result = chi_squared(x)
        @test result[2, 1] == 0.0
        @test result[2, 2] == 1.0
    end

    nested_test("single row gives chi2=0, pval=1") do
        x = reshape([10, 20], 1, 2)
        result = chi_squared(x)
        @test result[1, 1] == 0.0
        @test result[1, 2] == 1.0
    end

    nested_test("all-zero column gives chi2=0, pval=1") do
        x = [10 0; 20 0; 30 0]
        result = chi_squared(x)
        @test all(result[:, 1] .== 0.0)
        @test all(result[:, 2] .== 1.0)
    end

    nested_test("errors on NaN") do
        @test_throws AssertionError chi_squared([10.0, NaN], [20.0, 25.0])
        @test_throws AssertionError chi_squared([10.0, 30.0], [NaN, 25.0])
    end

    nested_test("Yates reduces chi2") do
        x = [10 20; 30 40; 50 60; 5 15]
        result_yates = chi_squared(x; yates = true)
        result_no_yates = chi_squared(x; yates = false)
        @test all(result_yates[:, 1] .<= result_no_yates[:, 1] .+ 1e-12)
        @test all(result_yates[:, 2] .>= result_no_yates[:, 2] .- 1e-12)
    end

    nested_test("chi2 >= 0 and pval in [0, 1]") do
        x = rand(0:100, 50, 2)
        for yates in (true, false)
            result = chi_squared(x; yates)
            @test all(result[:, 1] .>= 0)
            @test all(0 .<= result[:, 2] .<= 1)
        end
    end

    nested_test("counts above 2^31") do
        for x in (
            Int32[1_500_000_000 1_000_000_000; 10 20; 20 10],
            Int64[2^31+1 0; 10 20; 20 10],
            UInt64[2^32+1 5; 10 20; 20 10],
        )
            for yates in (true, false)
                @test isapprox(chi_squared(x; yates), chi2_expected(x; yates); rtol = 1e-6)
            end
        end
    end

    nested_test("narrow and Bool counts") do
        x = [10 20; 30 40; 50 60; 5 15; 25 35]
        for element_type in (UInt8, Int8, UInt16, Int16)
            @test chi_squared(element_type.(x)) == chi_squared(x)
        end
        mask = Bool[1 0; 0 1; 1 1; 0 0; 1 0]
        @test chi_squared(mask) == chi_squared(Int.(mask))
    end

    nested_test("large counts numerical stability") do
        x = [1_000_000 1_000_100; 500_000 500_100; 10_000_000 9_999_950]
        result = chi_squared(x; yates = false)
        expected = chi2_expected(x; yates = false)
        @test isapprox(result, expected; rtol = 1e-6)
    end

    nested_test("results are float32") do
        @test eltype(chi_squared(Int[10 20; 30 40; 50 60])) == Float32
        @test eltype(chi_squared(Float32[10 20; 30 40; 50 60])) == Float32
    end

    nested_test("errors on wrong number of columns") do
        @test_throws AssertionError chi_squared(rand(3, 3))
        @test_throws AssertionError chi_squared(rand(3, 1))
    end

    nested_test("errors on negative counts") do
        @test_throws AssertionError chi_squared([-1 3; 2 4])
    end
end
