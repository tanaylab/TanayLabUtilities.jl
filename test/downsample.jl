nested_test("downsample") do
    nested_test("dense vector matches sparse") do
        dense = [0, 5, 0, 0, 3, 7, 0, 1]
        @test downsample(dense, 10; rng = Random.Xoshiro(7)) == downsample(sparse(dense), 10; rng = Random.Xoshiro(7))
    end

    nested_test("sparse vector keeps zeros and the total") do
        dense = [0, 5, 0, 0, 3, 7, 0, 1]
        for _ in 1:100
            downsampled = downsample(sparse(dense), 10)
            @test downsampled isa Vector{Int}
            @test sum(downsampled) == 10
            @test all(0 .<= downsampled .<= dense)
        end
        @test downsample(sparse(dense), 100) == dense
        @test downsample(sparse([0, 4, 0]), 2) == [0, 2, 0]
        @test downsample(sparse([0, 0, 0]), 2) == [0, 0, 0]
    end

    nested_test("sparse vector samples with the counts as weights") do
        dense = [0, 1, 0, 3]
        n_draws = 20_000
        total_per_value = zeros(Int, 4)
        for _ in 1:n_draws
            total_per_value .+= downsample(sparse(dense), 1)
        end
        @test all(abs.(total_per_value ./ n_draws .- dense ./ 4) .< 0.02)
    end

    nested_test("sparse matrix keeps zeros and the totals") do
        dense = [0 5 0; 2 0 3; 0 4 0; 6 0 9]
        for (matrix, dims, samples_per_slice) in (
            (sparse(dense), Columns, vec(sum(dense; dims = 1))),
            (flip(sparse(flip(dense))), Rows, vec(sum(dense; dims = 2))),
        )
            downsampled = downsample(matrix, 4; dims)
            @test all(0 .<= downsampled .<= dense)
            @test vec(sum(downsampled; dims = other_axis(dims))) == min.(samples_per_slice, 4)
        end
    end

    nested_test("round_counts") do
        n_draws = 20_000

        nested_test("a single unit is placed with the fractions as probabilities") do
            values = [0.25, 0.25, 0.5]
            total_per_value = zeros(Int, 3)
            for _ in 1:n_draws
                rounded = round_counts(values)
                @test sum(rounded) == 1
                @test all((rounded .== 0) .| (rounded .== 1))
                total_per_value .+= rounded
            end
            @test all(abs.(total_per_value ./ n_draws .- values) .< 0.02)
        end

        nested_test("expected values hold when the fractions sum to more than one") do
            values = [0.9, 0.9, 0.2]
            total_per_value = zeros(Int, 3)
            for _ in 1:n_draws
                rounded = round_counts(values)
                @test sum(rounded) == 2
                total_per_value .+= rounded
            end
            @test all(abs.(total_per_value ./ n_draws .- values) .< 0.02)
        end

        nested_test("integer parts are kept and the total is preserved") do
            values = [1.5, 2.25, 0.25, 3.0]
            for _ in 1:100
                rounded = round_counts(values)
                @test sum(rounded) == 7
                @test all((rounded .== floor.(values)) .| (rounded .== ceil.(values)))
            end
        end

        nested_test("a fractional total rounds to its floor or ceil") do
            values = [0.3, 0.4]
            total = 0
            for _ in 1:n_draws
                rounded_total = sum(round_counts(values))
                @test rounded_total in (0, 1)
                total += rounded_total
            end
            @test abs(total / n_draws - 0.7) < 0.02
        end

        nested_test("real input gives uint32 counts") do
            @test eltype(round_counts([0.5, 1.5, 2.0])) == UInt32
            @test eltype(round_counts([0.5 1.5; 2.0 0.25]; dims = 2)) == UInt32
        end

        nested_test("integer input is copied") do
            values = [3, 0, 5, 1]
            @test round_counts(values) == values
            @test round_counts([2.0, 0.0, 4.0]) == [2, 0, 4]
        end

        nested_test("trivial inputs") do
            @test round_counts(Float64[]) == Int[]
            @test round_counts([0.0, 0.0]) == [0, 0]
            @test round_counts([3.0]) == [3]
            @test round_counts([0.5]) in ([0], [1])
        end

        nested_test("negative input is rejected") do
            @test_throws AssertionError round_counts([1.5, -0.5])
        end

        nested_test("given output is filled") do
            output = fill(-1, 3)
            @test round_counts([1.0, 2.0, 3.0]; output) === output
            @test output == [1, 2, 3]

            output = fill(-1, 2, 2)
            @test round_counts([1.0 2.0; 3.0 4.0]; dims = Columns, output) === output
            @test output == [1 2; 3 4]
        end

        nested_test("sparse vector matches dense") do
            dense = [0.0, 1.5, 0.0, 0.25, 2.75, 0.0, 0.5]
            @test round_counts(sparse(dense); rng = Random.Xoshiro(7)) == round_counts(dense; rng = Random.Xoshiro(7))
        end

        nested_test("sparse matrix matches dense") do
            dense = [0.0 1.5 0.0; 0.25 0.0 2.75; 0.5 0.0 0.0; 0.0 3.25 0.75]
            @test round_counts(sparse(dense); dims = Columns, rng = Random.Xoshiro(7)) ==
                  round_counts(dense; dims = Columns, rng = Random.Xoshiro(7))
            @test round_counts(flip(sparse(dense)); dims = Rows, rng = Random.Xoshiro(7)) ==
                  round_counts(flip(dense); dims = Rows, rng = Random.Xoshiro(7))
        end
    end
end
