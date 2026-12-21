nested_test("strip_major_matrices") do
    rng = Random.MersenneTwister(123456)
    matrix = rand(rng, Float32, 37, 11)

    # Each row of a strip of the product, added to its initial value with `fma`, in the order of the columns.
    function expected_strip(strip_index, initial_per_strip_row, column_indices, weight_per_column)
        strip_rows = length(initial_per_strip_row)
        return ntuple(strip_rows) do strip_row_index
            row_index = (strip_index - 1) * strip_rows + strip_row_index
            expected_sum = initial_per_strip_row[strip_row_index]
            if row_index <= size(matrix, 1)
                for (column_index, weight) in zip(column_indices, weight_per_column)
                    value = Float64(log2(1 + matrix[row_index, column_index]))
                    expected_sum = fma(Float64(weight), value, expected_sum)
                end
            end
            return expected_sum
        end
    end

    nested_test("layout") do
        strips = StripMajorMatrix(value -> log2(1 + value), matrix; strip_rows = 8)
        @test strips isa StripMajorMatrix{Float32, 8}
        @test strips.n_rows == 37
        @test n_strips(strips) == 5
        @test strips.value_per_strip_row_per_column_per_strip[5, 3, 2] == log2(1 + matrix[13, 3])
        @test all(strips.value_per_strip_row_per_column_per_strip[6:8, :, 5] .== 0)
        return nothing
    end

    nested_test("value_type") do
        strips = StripMajorMatrix(value -> Float64(value), [1 2; 3 4]; strip_rows = 1)
        @test strips isa StripMajorMatrix{Float64, 1}
        @test n_strips(strips) == 2
        return nothing
    end

    nested_test("squared_norm_per_row") do
        for strip_rows in (1, 8, 32)
            strips = StripMajorMatrix(value -> log2(1 + value), matrix; strip_rows)
            @test squared_norm_per_row(strips) ==
                  vec(sum(value -> Float64(log2(1 + value))^2, matrix; dims = 2, init = 0.0))
        end
        return nothing
    end

    nested_test("strip_of_product") do
        column_indices = [2, 5, 6, 11]
        weight_per_column = Float32[0.5, -2, 3, 0.25]
        for strip_rows in (1, 2, 8, 16, 32, 64)
            strips = StripMajorMatrix(value -> log2(1 + value), matrix; strip_rows)
            for strip_index in 1:n_strips(strips)
                initial_per_strip_row = ntuple(strip_row_index -> Float64(strip_row_index), strip_rows)
                @test strip_of_product(
                    strips,
                    strip_index,
                    initial_per_strip_row,
                    column_indices,
                    weight_per_column,
                ) === expected_strip(strip_index, initial_per_strip_row, column_indices, weight_per_column)
            end
        end
        return nothing
    end

    nested_test("empty") do
        strips = StripMajorMatrix(value -> log2(1 + value), matrix; strip_rows = 8)
        initial_per_strip_row = ntuple(Float64, 8)
        @test strip_of_product(strips, 1, initial_per_strip_row, Int[], Float32[]) === initial_per_strip_row
        return nothing
    end

    nested_test("!strip_rows") do
        @test_throws "strip_rows > 0" StripMajorMatrix(identity, matrix; strip_rows = 0)
        return nothing
    end

    nested_test("!strip_index") do
        strips = StripMajorMatrix(identity, matrix; strip_rows = 8)
        @test_throws "1 <= strip_index <=" strip_of_product(strips, 6, ntuple(Float64, 8), [1], [1.0])
        return nothing
    end

    nested_test("!column_index") do
        strips = StripMajorMatrix(identity, matrix; strip_rows = 8)
        @test_throws "1 <= column_index <= n_columns" strip_of_product(strips, 1, ntuple(Float64, 8), [12], [1.0])
        return nothing
    end

    nested_test("!weight_per_column") do
        strips = StripMajorMatrix(identity, matrix; strip_rows = 8)
        @test_throws "length(column_indices) == length(weight_per_column)" strip_of_product(
            strips,
            1,
            ntuple(Float64, 8),
            [1, 2],
            [1.0],
        )
        return nothing
    end
end
