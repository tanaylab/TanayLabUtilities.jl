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
        @test isapprox(zero_cor_between_matrix_columns(matrix), cor(matrix))
    end

    nested_test("constant columns correlate 1 with each other and 0 with the others") do
        matrix = Float64[1 2 7 5; 1 3 5 5; 1 1 4 5; 1 5 3 5]
        expected_correlations = zeros(4, 4)
        expected_correlations[[1, 4], [1, 4]] .= 1
        expected_correlations[2:3, 2:3] .= cor(matrix[:, 2:3])
        @test isapprox(zero_cor_between_matrix_columns(matrix), expected_correlations)
        @test isapprox(zero_cor_between_matrices_columns(matrix, matrix[:, [4, 2]]), expected_correlations[:, [4, 2]])
        @test isapprox(zero_cor_between_matrices_columns(matrix[:, [4, 2]], matrix), expected_correlations[[4, 2], :])
        @test isapprox(zero_cor_between_vector_and_matrix_columns(matrix[:, 1], matrix), expected_correlations[1, :])
        @test isapprox(zero_cor_between_vector_and_matrix_columns(matrix[:, 2], matrix), expected_correlations[2, :])
        @test zero_cor_between_vectors(matrix[:, 1], matrix[:, 4]) == 1
        @test zero_cor_between_vectors(matrix[:, 1], matrix[:, 2]) == 0
        @test zero_cor_between_vectors(matrix[:, 2], matrix[:, 4]) == 0
    end

    # With more than 256 columns, the means and scales of the streamed columns are computed before their blocks.
    nested_test("constant columns in blocks") do
        matrix = randn(Random.Xoshiro(8), Float32, 50, 300)
        matrix[:, 5] .= 2
        matrix[:, 290] .= -1
        constant_columns = [5, 290]
        other_columns = setdiff(1:300, constant_columns)
        buffers = ZeroCorrelationBuffers(; n_rows = 50, n_left_columns = 300, n_right_columns = 300)
        buffers_result = Matrix{Float32}(undef, 300, 300)
        zero_cor_between_matrix_columns(matrix; result = buffers_result, buffers)
        for correlations in (
            zero_cor_between_matrix_columns(matrix),
            buffers_result,
            zero_cor_between_matrices_columns(matrix, matrix),
            zero_cor_between_matrices_columns(matrix[:, 1:10], matrix),
            zero_cor_between_matrices_columns(matrix, matrix[:, 1:10]),
        )
            n_left_columns, n_right_columns = size(correlations)
            left_constant_columns = filter(column -> column <= n_left_columns, constant_columns)
            right_constant_columns = filter(column -> column <= n_right_columns, constant_columns)
            left_other_columns = filter(column -> column <= n_left_columns, other_columns)
            right_other_columns = filter(column -> column <= n_right_columns, other_columns)
            @test all(correlations[left_constant_columns, right_constant_columns] .== 1)
            @test all(correlations[left_constant_columns, right_other_columns] .== 0)
            @test all(correlations[left_other_columns, right_constant_columns] .== 0)
        end
    end

    nested_test("no rows gives ones") do
        @test zero_cor_between_matrix_columns(zeros(Float32, 0, 3)) == ones(Float32, 3, 3)
        @test zero_cor_between_vector_and_matrix_columns(zeros(Float32, 0), zeros(Float32, 0, 3)) == ones(Float32, 3)
        @test zero_cor_between_vectors(zeros(Float32, 0), zeros(Float32, 0)) == 1
    end

    nested_test("no columns gives an empty result") do
        @test size(zero_cor_between_matrix_columns(zeros(Float32, 3, 0))) == (0, 0)
        @test size(zero_cor_between_matrices_columns(zeros(Float32, 3, 2), zeros(Float32, 3, 0))) == (2, 0)
    end

    nested_test("sparse inputs give the dense results") do
        matrix = Float64[0 1 0; 0.5 0 3; 0 3 0; -0.5 0 4; 0 4 0]
        sparse_matrix = sparse(matrix)
        @test isapprox(
            zero_cor_between_vectors(sparse_matrix[:, 1], sparse_matrix[:, 2]),
            zero_cor_between_vectors(matrix[:, 1], matrix[:, 2]),
        )
        @test isapprox(
            zero_cor_between_vector_and_matrix_columns(sparse_matrix[:, 2], sparse_matrix),
            zero_cor_between_vector_and_matrix_columns(matrix[:, 2], matrix),
        )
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
        @test isapprox(zero_cor_between_vectors(left_vector, right_vector), expected_correlation; atol = 1e-7)
    end

    nested_test("matrix columns of many float32 values are precise") do
        n_values = 200_000
        is_expressed_per_value = rand(n_values) .< 0.05
        first_column = log2.(is_expressed_per_value .* rand(Float32, n_values) .+ 1.0f-5)
        matrix =
            hcat(first_column, 0.7f0 .* first_column .+ 0.3f0 .* randn(Float32, n_values), randn(Float32, n_values))
        expected_correlations = cor(Float64.(matrix))
        @test isapprox(zero_cor_between_matrix_columns(matrix), expected_correlations; atol = 1e-7)
        @test isapprox(zero_cor_between_matrices_columns(matrix, matrix), expected_correlations; atol = 1e-7)
    end

    nested_test("matrix columns don't depend on the BLAS threads") do
        left_matrix = randn(Random.Xoshiro(1), Float32, 700, 200)
        right_matrix = randn(Random.Xoshiro(2), Float32, 700, 300)
        n_blas_threads = LinearAlgebra.BLAS.get_num_threads()
        try
            LinearAlgebra.BLAS.set_num_threads(1)
            one_thread_correlations = zero_cor_between_matrix_columns(right_matrix)
            one_thread_cross_correlations = zero_cor_between_matrices_columns(left_matrix, right_matrix)
            LinearAlgebra.BLAS.set_num_threads(4)
            @test zero_cor_between_matrix_columns(right_matrix) == one_thread_correlations
            @test zero_cor_between_matrices_columns(left_matrix, right_matrix) == one_thread_cross_correlations
        finally
            LinearAlgebra.BLAS.set_num_threads(n_blas_threads)
        end
    end

    nested_test("matrix columns of views, sparse and lazy matrices") do
        matrix = randn(Random.Xoshiro(3), Float32, 300, 40)
        rows = collect(1:2:300)
        columns = [3, 1, 7, 20, 40, 2]

        nested_test("views") do
            @test isapprox(
                zero_cor_between_matrices_columns(view(matrix, rows, 1:10), view(matrix, rows, columns)),
                zero_cor_between_matrices_columns(matrix[rows, 1:10], matrix[rows, columns]),
            )
            @test isapprox(
                zero_cor_between_matrix_columns(view(matrix, rows, columns)),
                zero_cor_between_matrix_columns(matrix[rows, columns]),
            )
            @test isapprox(
                zero_cor_between_matrix_columns(view(matrix, 51:250, columns)),
                zero_cor_between_matrix_columns(matrix[51:250, columns]),
            )
            wide_matrix = randn(Random.Xoshiro(5), Float32, 300, 300)
            @test isapprox(
                zero_cor_between_matrix_columns(view(wide_matrix, rows, :)),
                zero_cor_between_matrix_columns(wide_matrix[rows, :]),
            )
        end

        # With more than 256 columns, the correlations of a matrix with itself read each column once per block.
        sparse_matrix = sprand(Random.Xoshiro(4), Float32, 300, 300, 0.1)
        dense_matrix = Matrix(sparse_matrix)

        nested_test("sparse") do
            @test isapprox(
                zero_cor_between_matrices_columns(dense_matrix[:, 1:40], sparse_matrix),
                zero_cor_between_matrices_columns(dense_matrix[:, 1:40], dense_matrix),
            )
            @test isapprox(
                zero_cor_between_matrix_columns(sparse_matrix[:, 1:40]),
                zero_cor_between_matrix_columns(dense_matrix[:, 1:40]),
            )
            @test_throws "materializing a matrix for its correlations" zero_cor_between_matrix_columns(sparse_matrix)
            TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = IgnoreHandler
            try
                @test isapprox(
                    zero_cor_between_matrix_columns(sparse_matrix),
                    zero_cor_between_matrix_columns(dense_matrix),
                )
            finally
                TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = ErrorHandler
            end
        end

        nested_test("lazy") do
            values = Float64.(dense_matrix)
            lazy_matrix = LazyColumnsMatrix(values, Threads.Atomic{Int}(0))
            @test isapprox(
                zero_cor_between_matrices_columns(values[:, 1:40], lazy_matrix),
                zero_cor_between_matrices_columns(values[:, 1:40], values),
            )
            @test_throws "materializing a matrix for its correlations" zero_cor_between_matrix_columns(lazy_matrix)
            TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = IgnoreHandler
            try
                @test isapprox(zero_cor_between_matrix_columns(lazy_matrix), zero_cor_between_matrix_columns(values))
            finally
                TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = ErrorHandler
            end
        end

        nested_test("row-major") do
            row_major_matrix = transpose(Matrix(transpose(matrix)))
            @test_throws "inefficient" zero_cor_between_matrices_columns(matrix, row_major_matrix)
            TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = IgnoreHandler
            try
                @test isapprox(
                    zero_cor_between_matrices_columns(matrix, row_major_matrix),
                    zero_cor_between_matrices_columns(matrix, matrix),
                )
            finally
                TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = ErrorHandler
            end
        end
    end

    nested_test("matrix columns with buffers don't allocate") do
        left_matrix = randn(Random.Xoshiro(5), Float32, 261, 186)
        right_matrix = randn(Random.Xoshiro(6), Float32, 261, 1_000)
        buffers = ZeroCorrelationBuffers(; n_rows = 261, n_left_columns = 186, n_right_columns = 1_000)
        cross_result = Matrix{Float32}(undef, 186, 1_000)
        zero_cor_between_matrices_columns(left_matrix, right_matrix; result = cross_result, buffers)
        @test @allocated(
            zero_cor_between_matrices_columns(left_matrix, right_matrix; result = cross_result, buffers)
        ) == 0
        @test isapprox(cross_result, zero_cor_between_matrices_columns(left_matrix, right_matrix))

        square_buffers = ZeroCorrelationBuffers(; n_rows = 261, n_left_columns = 186, n_right_columns = 186)
        square_result = Matrix{Float32}(undef, 186, 186)
        zero_cor_between_matrix_columns(left_matrix; result = square_result, buffers = square_buffers)
        @test @allocated(
            zero_cor_between_matrix_columns(left_matrix; result = square_result, buffers = square_buffers)
        ) == 0
        @test isapprox(square_result, zero_cor_between_matrix_columns(left_matrix))

        wide_matrix = randn(Random.Xoshiro(7), Float32, 261, 300)
        wide_buffers = ZeroCorrelationBuffers(; n_rows = 261, n_left_columns = 300, n_right_columns = 300)
        wide_result = Matrix{Float32}(undef, 300, 300)
        zero_cor_between_matrix_columns(wide_matrix; result = wide_result, buffers = wide_buffers)
        @test @allocated(zero_cor_between_matrix_columns(wide_matrix; result = wide_result, buffers = wide_buffers)) ==
              0
        @test wide_result == zero_cor_between_matrix_columns(wide_matrix)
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
        @test isapprox(
            zero_cor_between_vector_and_matrix_columns(left_vector, right_matrix),
            expected_correlations;
            atol = 1e-6,
        )
    end
end
