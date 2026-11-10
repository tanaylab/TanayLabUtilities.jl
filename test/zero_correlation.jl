nested_test("zero_correlation") do
    float32_matrix = Float32[1 2 3 4; 1 3 2 5; 2 1 4 3]
    integer_matrix = [1 2 3 4; 1 3 2 5; 2 1 4 3]

    nested_test("float32 input gives float32") do
        @test eltype(zero_cor_between_matrix_columns(float32_matrix)) == Float32
        @test eltype(zero_cor_between_matrices_columns(float32_matrix, float32_matrix)) == Float32
        @test eltype(zero_cor_between_vector_and_matrix_columns(float32_matrix[:, 2], float32_matrix)) == Float32
    end

    nested_test("integer input gives float32") do
        @test eltype(zero_cor_between_matrix_columns(integer_matrix)) == Float32
        @test eltype(zero_cor_between_matrices_columns(integer_matrix, integer_matrix)) == Float32
        @test eltype(zero_cor_between_vector_and_matrix_columns(integer_matrix[:, 2], integer_matrix)) == Float32
    end

    nested_test("column of unit centered norm matches cor") do
        matrix = Float64[0 1; 0.5 2; 0.5 3; -0.5 5; -0.5 4]
        @test zero_cor_between_matrix_columns(matrix) ≈ cor(matrix)
    end

    nested_test("constant column correlates 0 with every column") do
        matrix = Float64[1 2 7; 1 3 5; 1 1 4; 1 5 3]
        correlations = zero_cor_between_matrix_columns(matrix)
        @test correlations[:, 1] == zeros(3)
        @test correlations[1, :] == zeros(3)
        @test correlations[2:3, 2:3] ≈ cor(matrix[:, 2:3])
        vector_correlations = zero_cor_between_vector_and_matrix_columns(matrix[:, 2], matrix)
        @test vector_correlations[1] == 0
        @test vector_correlations[2:3] ≈ vec(cor(matrix[:, 2], matrix[:, 2:3]))
    end

    nested_test("no rows gives zeros") do
        @test zero_cor_between_matrix_columns(zeros(Float32, 0, 3)) == zeros(Float32, 3, 3)
        @test zero_cor_between_vector_and_matrix_columns(zeros(Float32, 0), zeros(Float32, 0, 3)) == zeros(Float32, 3)
    end

    nested_test("vectors give their float type") do
        @test zero_cor_between_vectors(Float32[1, 2, 3], Float32[1, 3, 2]) isa Float32
        @test zero_cor_between_vectors(Float32[1, 1, 1], Float32[1, 3, 2]) isa Float32
        @test zero_cor_between_vectors([1, 2, 3], [1, 3, 2]) isa Float32
        @test zero_cor_between_vectors([1, 1, 1], [1, 3, 2]) isa Float32
        @test zero_cor_between_vectors([1.0, 2.0, 3.0], [1.0, 3.0, 2.0]) isa Float64
        @test zero_cor_between_vectors([1.0, 1.0, 1.0], [1.0, 3.0, 2.0]) isa Float64
    end

    nested_test("vectors of many float32 values are precise") do
        n_values = 1_000_000
        is_expressed_per_value = rand(n_values) .< 0.05
        left_vector = log2.(is_expressed_per_value .* rand(Float32, n_values) .+ 1.0f-5)
        right_vector = 0.7f0 .* left_vector .+ 0.3f0 .* randn(Float32, n_values)
        expected_correlation = cor(Float64.(left_vector), Float64.(right_vector))
        @test zero_cor_between_vectors(left_vector, right_vector) ≈ expected_correlation atol = 1e-7
    end

    # BLAS sums a matrix-vector product differently for each number of its threads.
    nested_test("vector and matrix columns don't depend on the BLAS threads") do
        left_vector = randn(Random.Xoshiro(1), Float32, 2_000)
        right_matrix = randn(Random.Xoshiro(2), Float32, 2_000, 3_000)
        n_blas_threads = LinearAlgebra.BLAS.get_num_threads()
        try
            LinearAlgebra.BLAS.set_num_threads(1)
            one_thread_correlations = zero_cor_between_vector_and_matrix_columns(left_vector, right_matrix)
            LinearAlgebra.BLAS.set_num_threads(4)
            four_threads_correlations = zero_cor_between_vector_and_matrix_columns(left_vector, right_matrix)
            @test one_thread_correlations == four_threads_correlations
        finally
            LinearAlgebra.BLAS.set_num_threads(n_blas_threads)
        end
        expected_correlations = vec(cor(Float64.(left_vector), Float64.(right_matrix)))
        @test zero_cor_between_vector_and_matrix_columns(left_vector, right_matrix) ≈ expected_correlations atol = 1e-6
    end
end
