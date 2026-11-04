nested_test("parallel_distances") do
    nested_test("parallel_colwise matches colwise for every policy") do
        m1 = rand(10, 20)
        m2 = rand(10, 20)
        expected = colwise(Euclidean(), m1, m2)
        for policy in (:serial, :greedy, :dynamic, :static)
            @test parallel_colwise(Euclidean(), m1, m2; policy) ≈ expected atol = 1e-6
        end
    end

    nested_test("parallel_colwise works with non-Euclidean distances") do
        m1 = rand(8, 15)
        m2 = rand(8, 15)
        for distance in (Cityblock(), Chebyshev(), CosineDist())
            expected = colwise(distance, m1, m2)
            @test parallel_colwise(distance, m1, m2; policy = :static) ≈ expected atol = 1e-6
        end
    end

    nested_test("parallel_colwise handles a single column") do
        m1 = reshape(collect(1.0:5.0), 5, 1)
        m2 = reshape(collect(2.0:6.0), 5, 1)
        expected = colwise(Euclidean(), m1, m2)
        @test parallel_colwise(Euclidean(), m1, m2; policy = :greedy) ≈ expected atol = 1e-6
    end

    nested_test("parallel_colwise preserves element type") do
        m1 = rand(Float32, 6, 12)
        m2 = rand(Float32, 6, 12)
        result = parallel_colwise(Euclidean(), m1, m2; policy = :greedy)
        @test eltype(result) === Float32
        @test result ≈ colwise(Euclidean(), m1, m2) atol = 1.0f-5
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
