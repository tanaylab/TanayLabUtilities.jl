nested_test("sparse_statistics") do
    nested_test("matches Statistics.quantile on dense vectors") do
        for vector in (Float64[1, 2, 3, 4, 5], Float64[-3, -1, 0, 0, 2, 4], Float64[7], Float64[1, 1, 1, 1])
            for p in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
                @test isapprox(sparse_quantile(vector, p), quantile(vector, p))
            end
            @test isapprox(sparse_median(vector), median(vector))
        end
    end

    nested_test("matches Statistics.quantile on sparse vectors") do
        for dense_vector in
            ([0, 0, 1, 2, 3, 0, 0], [-3, 0, -1, 0, 0, 2, 4, 0], [0, 0, 0, 0, 0], [5, 5, 5, 5], [-1, 0, 1])
            sparse_vec = sparse(dense_vector)
            for p in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
                @test isapprox(sparse_quantile(sparse_vec, p), quantile(dense_vector, p))
            end
            @test isapprox(sparse_median(sparse_vec), median(dense_vector))
        end
    end

    nested_test("in place with implicit zeros") do
        for dense_vector in ([0, 0, 1, 2, 3, 0, 0], [-3, 0, -1, 0, 0, 2, 4, 0], [5, 5, 5, 5], [-1, 0, 1])
            stored_values = Float64.(filter(!iszero, dense_vector))
            n_implicit_zero = count(iszero, dense_vector)
            for p in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
                @test isapprox(sparse_quantile!(copy(stored_values), p; n_implicit_zero), quantile(dense_vector, p))
            end
        end
    end

    nested_test("rolling_quantile") do
        values = Float32[3, -1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8]
        scratch = zeros(Float32, 6)

        nested_test("windows") do
            for window_size in (2, 3, 4, 5), p in (0.0, 0.25, 0.5, 1.0)
                results = zeros(Float32, length(values))
                rolling_quantile!(results, values, p; window_size, scratch)
                n_before_center = div(window_size - 1, 2)
                n_after_center = window_size - n_before_center - 1
                expected = zeros(Float32, length(values))
                for center in (n_before_center + 1):(length(values) - n_after_center)
                    window = values[(center - n_before_center):(center + n_after_center)]
                    expected[center] = quantile(window, p)
                end
                expected[1:n_before_center] .= expected[n_before_center + 1]
                expected[(end - n_after_center + 1):end] .= expected[end - n_after_center]
                @test isapprox(results, expected)
            end
        end

        nested_test("random") do
            random_values = Float32.(rand(Random.MersenneTwister(123456), 0:50, 2000)) ./ 50
            results = zeros(Float32, 2000)
            rolling_quantile!(results, random_values, 0.9; window_size = 100, scratch = zeros(Float32, 100))
            expected = Float32[quantile(random_values[(center - 49):(center + 50)], 0.9) for center in 50:1950]
            @test isapprox(results[50:1950], expected)
            @test all(results[1:49] .== results[50])
            @test all(results[1951:2000] .== results[1950])
        end

        nested_test("short") do
            results = zeros(Float32, 4)
            rolling_quantile!(results, values[1:4], 0.5; window_size = 6, scratch)
            @test isapprox(results, fill(quantile(values[1:4], 0.5), 4))
        end

        nested_test("allocations") do
            results = zeros(Float32, length(values))
            rolling_quantile!(results, values, 0.5; window_size = 5, scratch)
            @test @allocated(rolling_quantile!(results, values, 0.5; window_size = 5, scratch)) == 0
        end

        nested_test("empty") do
            @test rolling_quantile!(Float32[], Float32[], 0.5; window_size = 3, scratch) === nothing
        end
    end

    nested_test("views of sparse arrays") do
        dense_matrix = Float64[0 1 0; 2 0 3; 0 4 0; 5 0 6; 0 0 7]
        rows = [1, 2, 4, 5]
        sparse_rows = view(sparse(dense_matrix), rows, :)
        @test isapprox(sparse_median(sparse_rows; dims = Rows), vec(median(dense_matrix[rows, :]; dims = 1)))
        @test isapprox(
            sparse_quantile(sparse_rows, 0.25; dims = Rows),
            [quantile(dense_matrix[rows, column], 0.25) for column in 1:3],
        )
        @test isapprox(sparse_var(sparse_rows; dims = Rows), vec(var(dense_matrix[rows, :]; dims = 1)))
        @test isapprox(sparse_std(sparse_rows; dims = Rows), vec(std(dense_matrix[rows, :]; dims = 1)))
        sparse_column = view(sparse(dense_matrix), rows, 3)
        @test isapprox(sparse_median(sparse_column), median(dense_matrix[rows, 3]))
        @test isapprox(sparse_var(sparse_column), var(dense_matrix[rows, 3]))
    end

    nested_test("whole matrices read their plain storage") do
        dense_matrix = Float64[0 1 0; 2 0 3; 0 4 0; 5 0 6]
        counting = CountingMatrix(dense_matrix, Ref(0))
        @test_throws "without a layout" sparse_median(counting)
        @test_throws "without a layout" sparse_var(counting)
        TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = IgnoreHandler
        try
            @test isapprox(sparse_median(counting), median(dense_matrix))
            @test isapprox(sparse_quantile(counting, 0.25), quantile(vec(dense_matrix), 0.25))
            @test isapprox(sparse_var(counting), var(dense_matrix))
            @test isapprox(sparse_std(counting), std(dense_matrix))
        finally
            TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = ErrorHandler
        end
        @test counting.n_reads[] == 0
    end

    nested_test("positive flag matches when all values are non-negative") do
        sparse_vec = sparse([0, 0, 3, 0, 1, 4, 0, 1])
        for p in (0.0, 0.25, 0.5, 0.75, 1.0)
            @test isapprox(sparse_quantile(sparse_vec, p; positive = true), sparse_quantile(sparse_vec, p))
        end
        @test isapprox(sparse_median(sparse_vec; positive = true), sparse_median(sparse_vec))
    end

    nested_test("respects explicit zeros stored in nzval") do
        # SparseVector with an explicit zero entry should give the same answer as the dense vector.
        sparse_vec = SparseVector(6, [2, 4, 5], [0, 1, 2])
        dense_vec = [0, 0, 0, 1, 2, 0]
        for p in (0.0, 0.25, 0.5, 0.75, 1.0)
            @test isapprox(sparse_quantile(sparse_vec, p), quantile(dense_vec, p))
        end
    end

    nested_test("matrix per-column reduction matches dense") do
        dense_matrix = [
            0.0 1.0 0.0 4.0
            2.0 0.0 0.0 5.0
            0.0 3.0 0.0 6.0
            0.0 0.0 0.0 7.0
        ]
        sparse_matrix = sparse(dense_matrix)
        for p in (0.0, 0.25, 0.5, 0.75, 1.0)
            expected = [quantile(view(dense_matrix, :, j), p) for j in 1:4]
            @test isapprox(sparse_quantile(sparse_matrix, p; dims = Rows), expected)
            @test isapprox(sparse_quantile(dense_matrix, p; dims = Rows), expected)
        end
        expected_median = [median(view(dense_matrix, :, j)) for j in 1:4]
        @test isapprox(sparse_median(sparse_matrix; dims = Rows), expected_median)
        @test isapprox(sparse_median(dense_matrix; dims = Rows), expected_median)
    end

    nested_test("matrix per-row reduction matches dense for row-major inputs") do
        dense_matrix = [
            0.0 2.0 0.0 0.0
            1.0 0.0 3.0 0.0
            0.0 0.0 0.0 0.0
            4.0 5.0 6.0 7.0
        ]
        # Build a row-major sparse view by transposing a column-major sparse matrix.
        transposed_sparse = transpose(sparse(transpose(dense_matrix)))
        # Build a row-major dense view via flip.
        transposed_dense = flip(collect(transpose(dense_matrix)))
        for p in (0.0, 0.25, 0.5, 0.75, 1.0)
            expected = [quantile(view(dense_matrix, i, :), p) for i in 1:4]
            @test isapprox(sparse_quantile(transposed_sparse, p; dims = Columns), expected)
            @test isapprox(sparse_quantile(transposed_dense, p; dims = Columns), expected)
        end
    end

    nested_test("sparse_var and sparse_std match Statistics") do
        for vector in (Float64[1, 2, 3, 4, 5], Float64[-3, -1, 0, 0, 2, 4], Float64[5, 5, 5, 5])
            @test isapprox(sparse_var(vector), var(vector))
            @test isapprox(sparse_var(vector; corrected = false), var(vector; corrected = false))
            @test isapprox(sparse_std(vector), std(vector))
            @test isapprox(sparse_std(vector; corrected = false), std(vector; corrected = false))
        end

        for dense_vector in ([0, 0, 1, 2, 3, 0, 0], [-3, 0, -1, 0, 0, 2, 4, 0], [0, 0, 0, 0, 0], [-1, 0, 1])
            for sparse_vec in (sparse(dense_vector), SparseVector{Int, UInt64}(sparse(dense_vector)))
                @test isapprox(sparse_var(sparse_vec), var(dense_vector))
                @test isapprox(sparse_var(sparse_vec; corrected = false), var(dense_vector; corrected = false))
                @test isapprox(sparse_std(sparse_vec), std(dense_vector))
            end
        end

        # Single-element edge cases
        @test_throws AssertionError sparse_var([7.0])
        @test sparse_var([7.0]; corrected = false) == 0.0
        @test_throws AssertionError sparse_var(Float64[]; corrected = false)

        # Per-axis reductions
        dense_matrix = Float64[0 1 0 4; 2 0 0 5; 0 3 0 6; 0 0 0 7]
        sparse_matrix = sparse(dense_matrix)
        for corrected in (true, false)
            expected_per_col = [var(view(dense_matrix, :, j); corrected) for j in 1:4]
            @test isapprox(sparse_var(dense_matrix; dims = Rows, corrected), expected_per_col)
            @test isapprox(sparse_var(sparse_matrix; dims = Rows, corrected), expected_per_col)
            @test isapprox(sparse_std(sparse_matrix; dims = Rows, corrected), sqrt.(expected_per_col))
        end

        # Row-major dense / sparse for dims = Columns (avoids inefficient action handler)
        transposed_dense = flip(collect(transpose(dense_matrix)))
        transposed_sparse = transpose(sparse(transpose(dense_matrix)))
        expected_per_row = [var(view(dense_matrix, i, :)) for i in 1:4]
        @test isapprox(sparse_var(transposed_dense; dims = Columns), expected_per_row)
        @test isapprox(sparse_var(transposed_sparse; dims = Columns), expected_per_row)

        # Whole-matrix scalar reduction
        @test isapprox(sparse_var(dense_matrix), var(vec(dense_matrix)))
        @test isapprox(sparse_var(sparse_matrix), var(vec(Matrix(sparse_matrix))))
        @test isapprox(sparse_std(sparse_matrix), std(vec(Matrix(sparse_matrix))))

        @test_throws AssertionError sparse_var(dense_matrix; dims = 3)

        # Caller-provided result buffer (exercises the size-check assertion).
        provided_result = Vector{Float64}(undef, size(dense_matrix, 2))
        sparse_var(sparse_matrix; dims = Rows, result = provided_result)
        @test isapprox(provided_result, [var(view(dense_matrix, :, j)) for j in 1:size(dense_matrix, 2)])
    end

    nested_test("matrix scalar reduction without dims flattens") do
        dense_matrix = Float64[1 2 3; 4 5 6]
        @test isapprox(sparse_median(dense_matrix), median(vec(dense_matrix)))
        for p in (0.0, 0.25, 0.5, 0.75, 1.0)
            @test isapprox(sparse_quantile(dense_matrix, p), quantile(vec(dense_matrix), p))
        end

        sparse_matrix = sparse([0.0 1.0 0.0 4.0; 2.0 0.0 0.0 5.0; 0.0 3.0 0.0 6.0; 0.0 0.0 0.0 7.0])
        flat_dense = vec(Matrix(sparse_matrix))
        @test isapprox(sparse_median(sparse_matrix), median(flat_dense))
        for p in (0.0, 0.25, 0.5, 0.75, 1.0)
            @test isapprox(sparse_quantile(sparse_matrix, p), quantile(flat_dense, p))
        end

        row_major_sparse_matrix = transpose(sparse(transpose(Matrix(sparse_matrix))))
        @test isapprox(sparse_median(row_major_sparse_matrix), median(flat_dense))
        for p in (0.0, 0.25, 0.5, 0.75, 1.0)
            @test isapprox(sparse_quantile(row_major_sparse_matrix, p), quantile(flat_dense, p))
        end
        @test isapprox(sparse_var(row_major_sparse_matrix), var(flat_dense))
        @test isapprox(sparse_std(row_major_sparse_matrix), std(flat_dense))

        uint64_sparse_matrix = SparseMatrixCSC{Float64, UInt64}(sparse_matrix)
        @test isapprox(sparse_median(uint64_sparse_matrix), median(flat_dense))
        @test isapprox(sparse_quantile(uint64_sparse_matrix, 0.75), quantile(flat_dense, 0.75))
    end

    nested_test("errors on invalid p and dims") do
        @test_throws AssertionError sparse_quantile([1.0, 2.0], -0.1)
        @test_throws AssertionError sparse_quantile([1.0, 2.0], 1.1)
        @test_throws AssertionError sparse_quantile([1.0 2.0; 3.0 4.0], 0.5; dims = 3)
        @test_throws AssertionError sparse_median([1.0 2.0; 3.0 4.0]; dims = 0)
    end

    nested_test("errors on NaN values") do
        @test_throws "NaN" sparse_quantile([1.0, NaN, -1.0], 0.5)
        @test_throws "NaN" sparse_quantile([1.0, NaN, 2.0], 0.5; positive = true)
        @test_throws "NaN" sparse_quantile(sparse([0.0, NaN, 0.0, 1.0]), 0.5)
        @test_throws "NaN" sparse_quantile([1.0 NaN; 2.0 3.0], 0.5)
        @test_throws "NaN" sparse_quantile([1.0 NaN; 2.0 3.0], 0.5; dims = Rows)
        @test_throws "NaN" sparse_median([1.0, NaN, 2.0])
        @test_throws "NaN" sparse_quantile!([1.0, NaN, 2.0], 0.5)
        @test_throws "NaN" rolling_quantile!(zeros(3), [1.0, NaN, 2.0], 0.5; window_size = 3, scratch = zeros(3))
        @test_throws "NaN" rolling_quantile!(
            zeros(5),
            [1.0, 2.0, 3.0, 4.0, NaN],
            0.5;
            window_size = 3,
            scratch = zeros(3),
        )
    end

    nested_test("caller-provided result and scratch buffers") do
        sparse_vec = sparse([0, 0, 1, 2, 3])
        scratch_vec = Vector{Float64}(undef, nnz(sparse_vec))
        @test isapprox(sparse_quantile(sparse_vec, 0.5; scratch = scratch_vec), quantile([0, 0, 1, 2, 3], 0.5))

        dense_vec = Float64[1, 2, 3, 4, 5]
        dense_scratch = Vector{Float64}(undef, length(dense_vec))
        @test isapprox(sparse_quantile(dense_vec, 0.5; scratch = dense_scratch), quantile(dense_vec, 0.5))

        sparse_matrix = sparse([0 1 0 4; 2 0 0 5; 0 3 0 6; 0 0 0 7])
        sparse_result = Vector{Float64}(undef, size(sparse_matrix, 2))
        sparse_quantile(sparse_matrix, 0.5; dims = Rows, result = sparse_result)
        @test isapprox(sparse_result, [quantile(view(sparse_matrix, :, j), 0.5) for j in 1:size(sparse_matrix, 2)])

        dense_matrix = Float64[1 2 3 4; 5 6 7 8; 9 10 11 12]
        dense_result = Vector{Float64}(undef, size(dense_matrix, 2))
        sparse_quantile(dense_matrix, 0.5; dims = Rows, result = dense_result)
        @test isapprox(dense_result, [quantile(view(dense_matrix, :, j), 0.5) for j in 1:size(dense_matrix, 2)])

        flat_scratch = Vector{Float64}(undef, nnz(sparse_matrix))
        @test isapprox(
            sparse_quantile(sparse_matrix, 0.5; scratch = flat_scratch),
            quantile(vec(Matrix(sparse_matrix)), 0.5),
        )

        for dims in (Rows, Columns)
            @test_throws "a scratch is only used for a vector or for a whole matrix" sparse_quantile(
                dense_matrix,
                0.5;
                dims,
                scratch = Vector{Float64}(undef, length(dense_matrix)),
            )
        end
    end

    nested_test("per-slice results are float32") do
        matrix = Float32[1 2 3 4; 5 6 7 8; 9 10 11 12]
        for (dims, values) in ((Rows, matrix), (Columns, flip(matrix)))
            @test eltype(sparse_quantile(values, 0.5; dims)) == Float32
            @test eltype(sparse_var(values; dims)) == Float32
            @test eltype(sparse_std(values; dims)) == Float32
        end
    end

    nested_test("a scratch may hold integers") do
        sparse_vector = sparse(UInt32[0, 0, 1, 2, 3])
        scratch = Vector{UInt32}(undef, nnz(sparse_vector))
        @test isapprox(sparse_quantile(sparse_vector, 0.5; scratch), quantile([0, 0, 1, 2, 3], 0.5))
    end

    nested_test("lazy matrices are read one column at a time") do
        values = Float64[(row + column) % 3 == 0 ? row + column / 10 : 0 for row in 1:9, column in 1:6]
        lazy_values = LazyColumnsMatrix(values, Threads.Atomic{Int}(0))
        @test isapprox(sparse_var(lazy_values; dims = Rows), vec(var(values; dims = Rows)))
        @test isapprox(
            sparse_std(lazy_values; dims = Rows, corrected = false),
            vec(std(values; dims = Rows, corrected = false)),
        )
        @test isapprox(
            sparse_quantile(lazy_values, 0.3; dims = Rows),
            [quantile(values[:, column], 0.3) for column in 1:6],
        )
        @test isapprox(sparse_median(lazy_values; dims = Rows, positive = true), vec(median(values; dims = Rows)))
        @test lazy_values.n_scratches[] > 0

        flipped_lazy_values = flip(LazyColumnsMatrix(Matrix(transpose(values)), Threads.Atomic{Int}(0)))
        @test isapprox(sparse_var(flipped_lazy_values; dims = Columns), vec(var(values; dims = Columns)))
        @test isapprox(
            sparse_quantile(flipped_lazy_values, 0.3; dims = Columns),
            [quantile(values[row, :], 0.3) for row in 1:9],
        )
    end

    nested_test("per-column quantile buffers hold the stored values of one column") do
        sparse_matrix = sprand(Random.MersenneTwister(123), 1_000_000, 4, 1e-4)
        @test isapprox(
            sparse_quantile(sparse_matrix, 0.5; dims = Rows),
            [quantile(Vector(sparse_matrix[:, column]), 0.5) for column in 1:4],
        )
        # A buffer of all the rows of a column would take 8 MB per thread.
        @test @allocated(sparse_quantile(sparse_matrix, 0.5; dims = Rows)) < 1_000_000

        no_columns = spzeros(1_000_000, 0)
        @test isempty(sparse_quantile(no_columns, 0.5; dims = Rows))
        @test @allocated(sparse_quantile(no_columns, 0.5; dims = Rows)) < 100_000

        dense_matrix = Float64[0 1 0; 2 0 3; 0 4 0; 5 0 6; 0 0 7]
        for rows in ([5, 2, 4], [4, 4, 2, 4])
            @test isapprox(
                sparse_quantile(view(sparse(dense_matrix), rows, :), 0.75; dims = Rows),
                [quantile(dense_matrix[rows, column], 0.75) for column in 1:3],
            )
        end
    end

    nested_test("per-row quantiles copy no more than one row per thread") do
        rng = Random.MersenneTwister(123)
        row_major_dense = flip(rand(rng, 200, 1_000))
        sparse_quantile(row_major_dense, 0.5; dims = Columns)
        # A copy of the matrix would take 1.6 MB.
        @test @allocated(sparse_quantile(row_major_dense, 0.5; dims = Columns)) < 400_000

        row_major_sparse = transpose(sprand(rng, 50, 100_000, 1e-2))
        sparse_quantile(row_major_sparse, 0.5; dims = Columns)
        # The result takes 400 KB. A copy of the stored values would take 400 KB more.
        @test @allocated(sparse_quantile(row_major_sparse, 0.5; dims = Columns)) < 600_000
    end

    nested_test("per-row statistics of a column-major sparse matrix are relayouted") do
        dense_matrix = Float64[0 1 0 4; 2 0 0 5; 0 3 0 6; 0 0 0 7]
        sparse_matrix = sparse(dense_matrix)
        @test_throws "inefficient major axis" sparse_quantile(sparse_matrix, 0.5; dims = Columns)
        @test_throws "inefficient major axis" sparse_var(sparse_matrix; dims = Columns)

        large_sparse_matrix = sprand(Random.MersenneTwister(123), 200_000, 50, 1e-3)
        TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = IgnoreHandler
        try
            @test isapprox(
                sparse_quantile(sparse_matrix, 0.25; dims = Columns),
                [quantile(dense_matrix[row, :], 0.25) for row in 1:4],
            )
            @test isapprox(sparse_var(sparse_matrix; dims = Columns), vec(var(dense_matrix; dims = Columns)))
            sparse_quantile(large_sparse_matrix, 0.5; dims = Columns)
            # A dense copy would take 80 MB. A relayout takes about 2 MB.
            @test @allocated(sparse_quantile(large_sparse_matrix, 0.5; dims = Columns)) < 10_000_000
        finally
            TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = ErrorHandler
        end
    end

    nested_test("statistics of all the values of a masked input don't copy it") do
        rng = Random.MersenneTwister(123)
        sparse_matrix = sprand(rng, 4_000, 200, 0.1)
        rows = sort!(Random.randperm(rng, 4_000)[1:3_000])
        masked_sparse_matrix = view(sparse_matrix, rows, :)
        masked_values = Matrix(masked_sparse_matrix)
        n_stored = nnz(sparse_matrix[rows, :])
        @test isapprox(sparse_var(masked_sparse_matrix), var(masked_values))
        @test isapprox(sparse_std(masked_sparse_matrix; corrected = false), std(masked_values; corrected = false))
        @test isapprox(sparse_quantile(masked_sparse_matrix, 0.95), quantile(vec(masked_values), 0.95))
        @test isapprox(sparse_median(masked_sparse_matrix; positive = true), median(masked_values))
        # A copy of the stored values (and their rows) takes 16 bytes per stored value.
        @test @allocated(sparse_var(masked_sparse_matrix)) < 4 * n_stored
        # The quantile's scratch takes 8 bytes per stored value. A copy would take 16 more.
        @test @allocated(sparse_quantile(masked_sparse_matrix, 0.95)) < 16 * n_stored
        @test_throws "stored in bits" sparse_quantile(sparse(Bool[1 0; 0 1]), 0.5; scratch = falses(2))

        dense_vector = rand(rng, 100_000)
        indices = sort!(Random.randperm(rng, 100_000)[1:50_000])
        masked_dense_vector = view(dense_vector, indices)
        @test isapprox(sparse_var(masked_dense_vector), var(dense_vector[indices]))
        @test isapprox(sparse_quantile(masked_dense_vector, 0.3), quantile(dense_vector[indices], 0.3))
        # A copy of the vector takes 8 bytes per value.
        @test @allocated(sparse_var(masked_dense_vector)) < 1_000
        # The quantile's scratch takes 8 bytes per value.
        @test @allocated(sparse_quantile(masked_dense_vector, 0.3)) < 12 * length(indices)
    end

    nested_test("quickselect partition path on large shuffled inputs") do
        # Shuffled values with > 16 stored entries exercise median-of-three swaps and the Hoare
        # partition swap in `quickselect!`; sorted data leaves those branches dead.
        rng = Random.MersenneTwister(42)
        dense_vector = Random.shuffle!(rng, vcat(collect(1.0:80.0), collect(-40.0:-1.0)))
        @test length(dense_vector) >= 16
        for p in (0.0, 0.05, 0.25, 0.5, 0.6, 0.75, 0.95, 1.0)
            @test isapprox(sparse_quantile(dense_vector, p), quantile(dense_vector, p))
        end

        # Sparse matrix variant where each column has > 16 stored values and few implicit zeros,
        # so most quantile positions land on stored values and reach `quickselect!`.
        n_rows = 130
        column_values = Random.shuffle!(rng, vcat(collect(1.0:80.0), collect(-40.0:-1.0)))
        rows = sort!(Random.shuffle!(rng, collect(1:n_rows))[1:length(column_values)])
        sparse_matrix = sparse(rows, fill(1, length(column_values)), column_values, n_rows, 1)
        @test nnz(sparse_matrix) >= 16
        for p in (0.0, 0.05, 0.25, 0.5, 0.6, 0.75, 0.95, 1.0)
            expected = quantile(Vector(sparse_matrix[:, 1]), p)
            @test isapprox(sparse_quantile(sparse_matrix, p; dims = Rows)[1], expected)
            @test isapprox(sparse_quantile(sparse_matrix[:, 1], p), expected)
        end
    end

    nested_test("auc") do
        function reference_folded_auc(feature::AbstractVector{<:Real}, is_in_group::AbstractVector{Bool})::Float64
            in_group = feature[is_in_group]
            out_group = feature[.!is_in_group]
            if isempty(in_group) || isempty(out_group)
                return 0.0  # UNTESTED
            end
            wins = 0.0
            for value_in in in_group, value_out in out_group
                wins += value_in > value_out ? 1.0 : (value_in == value_out ? 0.5 : 0.0)
            end
            auc = wins / (length(in_group) * length(out_group))
            return max(auc, 1 - auc)
        end

        nested_test("matches a brute-force AUC") do
            rng = Random.MersenneTwister(1234)
            for _ in 1:20
                n = rand(rng, 5:40)
                feature = round.(rand(rng, n) .* 6 .- 2)  # includes negatives, zeros and ties
                category = rand(rng, 1:4, n)
                categories, aucs = auc_per_category(feature, category)
                for (group, value) in enumerate(categories)
                    @test isapprox(aucs[group], reference_folded_auc(feature, category .== value))
                end
            end
        end

        nested_test("sparse matches dense") do
            rng = Random.MersenneTwister(5678)
            for _ in 1:20
                n = rand(rng, 5:60)
                dense_feature = Float64.(rand(rng, -2:4, n))  # many zeros, some negatives
                category = rand(rng, 1:5, n)
                _, dense_aucs = auc_per_category(dense_feature, category)
                _, sparse_aucs = auc_per_category(sparse(dense_feature), category)
                @test isapprox(sparse_aucs, dense_aucs)
            end
        end

        nested_test("positive flag matches for non-negative features") do
            feature = sparse(Float64[0, 0, 3, 1, 0, 4, 2, 0])
            group_index_per_sample = [1, 2, 1, 2, 1, 2, 1, 2]
            n_samples_per_group = [4, 4]
            with_flag = auc_per_group!(;
                auc_per_group = zeros(2),
                feature_per_sample = feature,
                group_index_per_sample,
                n_samples_per_group,
                positive = true,
            )
            without_flag = auc_per_group!(;
                auc_per_group = zeros(2),
                feature_per_sample = feature,
                group_index_per_sample,
                n_samples_per_group,
            )
            @test isapprox(with_flag, without_flag)
        end

        nested_test("excluded samples and undefined groups") do
            # Group 0 excludes samples 4, 5; the population is samples 1..3 across groups 1 and 2.
            feature = Float64[1, 2, 3, 4, 5]
            auc = auc_per_group!(;
                auc_per_group = zeros(2),
                feature_per_sample = feature,
                group_index_per_sample = [1, 1, 2, 0, 0],
                n_samples_per_group = [2, 1],
            )
            @test isapprox(auc[1], reference_folded_auc(feature[1:3], [true, true, false]))
            @test isapprox(auc[2], reference_folded_auc(feature[1:3], [false, false, true]))

            # A group covering the whole population is undefined, reported as 0.
            one_group = auc_per_group!(;
                auc_per_group = zeros(1),
                feature_per_sample = Float64[1, 2, 3],
                group_index_per_sample = [1, 1, 1],
                n_samples_per_group = [3],
            )
            @test one_group[1] == 0.0

            # An all-zero feature cannot distinguish anything, so its folded AUC is 0.5 (not the undefined 0).
            flat = auc_per_group!(;
                auc_per_group = zeros(2),
                feature_per_sample = sparse(zeros(6)),
                group_index_per_sample = [1, 1, 1, 2, 2, 2],
                n_samples_per_group = [3, 3],
            )
            @test all(flat .== 0.5)
        end
    end
end
