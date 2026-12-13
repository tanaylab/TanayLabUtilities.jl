nested_test("parallel_distances") do
    nested_test("parallel_pairwise of two row inputs matches pairwise for every policy") do
        m1 = rand(3, 4)
        m2 = rand(5, 4)
        expected = pairwise(Euclidean(), m1, m2; dims = 1)
        for policy in (:serial, :greedy, :dynamic, :static)
            @test isapprox(parallel_pairwise(Euclidean(), m1, m2; dims = 1, policy), expected; atol = 1e-6)
        end
    end

    nested_test("parallel_pairwise of one row input matches pairwise for every policy") do
        m1 = rand(5, 4)
        expected = pairwise(Euclidean(), m1; dims = 1)
        for policy in (:serial, :greedy, :dynamic, :static)
            @test isapprox(parallel_pairwise(Euclidean(), m1; dims = 1, policy), expected; atol = 1e-6)
        end
    end

    nested_test("parallel_pairwise of one row input advances the progress") do
        progress = Progress(5)
        parallel_pairwise(Euclidean(), rand(5, 4); dims = 1, policy = :greedy, progress, progress_chunk = 2)
        @test progress.counter == 5
    end

    nested_test("parallel_pairwise of two inputs advances the progress") do
        progress = Progress(5)
        parallel_pairwise(Euclidean(), rand(4, 3), rand(4, 5); dims = 2, policy = :greedy, progress, progress_chunk = 2)
        @test progress.counter == 5
    end

    nested_test("parallel_pairwise handles no columns") do
        result = parallel_pairwise(Euclidean(), zeros(Float32, 3, 0); dims = 2, policy = :greedy)
        @test result isa Matrix{Float32}
        @test size(result) == (0, 0)
        @test size(parallel_pairwise(Euclidean(), zeros(3, 0), zeros(3, 2); dims = 2, policy = :greedy)) == (0, 2)
        @test size(parallel_pairwise(Euclidean(), zeros(3, 2), zeros(3, 0); dims = 2, policy = :greedy)) == (2, 0)
    end

    nested_test("parallel_pairwise writes its result in place") do
        X = rand(20, 500)
        Y = rand(20, 400)
        @test isapprox(
            parallel_pairwise(Euclidean(), X, Y; dims = 2, policy = :greedy),
            pairwise(Euclidean(), X, Y; dims = 2),
        )
        @test isapprox(
            parallel_pairwise(Euclidean(), X; dims = 2, policy = :greedy),
            pairwise(Euclidean(), X; dims = 2),
        )
        # A vector per column would add up to the size of the result (or half of it, for one input).
        @test @allocated(parallel_pairwise(Euclidean(), X, Y; dims = 2, policy = :greedy)) <
              1.25 * sizeof(Float64) * 500 * 400
        @test @allocated(parallel_pairwise(Euclidean(), X; dims = 2, policy = :greedy)) <
              1.25 * sizeof(Float64) * 500 * 500
    end

    nested_test("parallel_pairwise_closest handles no columns") do
        closest_index = Int[]
        parallel_pairwise_closest(Euclidean(), zeros(3, 0), zeros(3, 0); dims = 2, closest_index)
        @test isempty(closest_index)
        @test_throws "no columns in X" parallel_pairwise_closest(
            Euclidean(),
            zeros(3, 0),
            zeros(3, 2);
            dims = 2,
            closest_index = zeros(Int, 2),
        )
    end

    nested_test("parallel_colwise matches colwise for every policy") do
        m1 = rand(10, 20)
        m2 = rand(10, 20)
        expected = colwise(Euclidean(), m1, m2)
        for policy in (:serial, :greedy, :dynamic, :static)
            @test isapprox(parallel_colwise(Euclidean(), m1, m2; policy), expected; atol = 1e-6)
        end
    end

    nested_test("parallel_colwise works with non-Euclidean distances") do
        m1 = rand(8, 15)
        m2 = rand(8, 15)
        for distance in (Cityblock(), Chebyshev(), CosineDist())
            expected = colwise(distance, m1, m2)
            @test isapprox(parallel_colwise(distance, m1, m2; policy = :static), expected; atol = 1e-6)
        end
    end

    nested_test("parallel_colwise handles a single column") do
        m1 = reshape(collect(1.0:5.0), 5, 1)
        m2 = reshape(collect(2.0:6.0), 5, 1)
        expected = colwise(Euclidean(), m1, m2)
        @test isapprox(parallel_colwise(Euclidean(), m1, m2; policy = :greedy), expected; atol = 1e-6)
    end

    nested_test("parallel_colwise handles no columns") do
        result = parallel_colwise(Euclidean(), zeros(Float32, 3, 0), zeros(Float32, 3, 0); policy = :greedy)
        @test result isa Vector{Float32}
        @test isempty(result)
    end

    nested_test("parallel_colwise preserves element type") do
        m1 = rand(Float32, 6, 12)
        m2 = rand(Float32, 6, 12)
        result = parallel_colwise(Euclidean(), m1, m2; policy = :greedy)
        @test eltype(result) === Float32
        @test isapprox(result, colwise(Euclidean(), m1, m2); atol = 1.0f-5)
    end

    nested_test("parallel_colwise rejects invalid policy") do
        m1 = rand(4, 6)
        m2 = rand(4, 6)
        @test_throws AssertionError parallel_colwise(Euclidean(), m1, m2; policy = :bogus)
    end

    nested_test("parallel_colwise rejects mismatched matrix sizes") do
        @test_throws AssertionError parallel_colwise(Euclidean(), rand(5, 4), rand(5, 6); policy = :greedy)
        @test_throws AssertionError parallel_colwise(Euclidean(), rand(5, 4), rand(7, 4); policy = :greedy)
    end
end
