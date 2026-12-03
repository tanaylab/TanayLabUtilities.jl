nested_test("matrix_layouts") do
    @test major_axis(falses(2, 3)) == Columns
    @test major_axis(transpose([1.0, 2.0])) == Rows
    @test major_axis(adjoint([1.0, 2.0])) == Rows

    # Relayout the `source` with the given budget and minimal write sizes, so large matrices are relayouted in bands.
    function relayout_with(source::AbstractMatrix; budget_kb::Integer, min_write_kb::Integer = 1)::AbstractMatrix
        saved_budget_kb = TanayLabUtilities.MatrixLayouts.RELAYOUT_BUDGET_KB
        saved_min_write_kb = TanayLabUtilities.MatrixLayouts.RELAYOUT_MIN_WRITE_KB
        TanayLabUtilities.MatrixLayouts.RELAYOUT_BUDGET_KB = budget_kb
        TanayLabUtilities.MatrixLayouts.RELAYOUT_MIN_WRITE_KB = min_write_kb
        try
            n_rows, n_columns = size(source)
            if issparse(source)
                colptr = fill(eltype(source.colptr)(nnz(source) + 1), n_rows + 1)
                colptr[1] = 1
                destination = SparseMatrixCSC(
                    n_columns,
                    n_rows,
                    colptr,
                    ones(eltype(source.rowval), nnz(source)),
                    zeros(eltype(source), nnz(source)),
                )
            else
                destination = similar(source, n_columns, n_rows)
            end
            return relayout!(flip(destination), source)
        finally
            TanayLabUtilities.MatrixLayouts.RELAYOUT_BUDGET_KB = saved_budget_kb
            TanayLabUtilities.MatrixLayouts.RELAYOUT_MIN_WRITE_KB = saved_min_write_kb
        end
    end

    # Whether the `relayout` of the `source` has the same data as `transpose!`, down to the stored arrays.
    function is_same_as_transpose(relayout::AbstractMatrix, source::AbstractMatrix)::Bool
        expected = copy(transpose(source))
        actual = parent(relayout)
        if issparse(source)
            return actual.colptr == expected.colptr &&
                   actual.rowval[1:nnz(source)] == expected.rowval &&
                   actual.nzval[1:nnz(source)] == expected.nzval
        else
            return actual == expected
        end
    end

    nested_test("dense relayout reads a lazy source by columns") do
        values = Float64[row + column / 10 for row in 1:300, column in 1:200]
        for budget_kb in (1, 1_000_000)
            lazy = LazyColumnsMatrix(values, Threads.Atomic{Int}(0))
            for (source, expected) in ((lazy, values), (view(lazy, 1:2:300, 10:150), values[1:2:300, 10:150]))
                result = relayout_with(source; budget_kb)
                @test result == expected
                @test major_axis(result) == Rows
            end
        end
    end

    nested_test("sparse relayout reads a view by columns") do
        large = sprand(Random.MersenneTwister(4), 3000, 2000, 0.01)
        saved_budget_kb = TanayLabUtilities.MatrixLayouts.RELAYOUT_BUDGET_KB
        try
            for budget_kb in (1, 1_000_000)
                TanayLabUtilities.MatrixLayouts.RELAYOUT_BUDGET_KB = budget_kb
                for source in (view(large, 1:3:3000, 10:1900), view(large, 1:0, :))
                    result = relayout(source)
                    @test result == source
                    @test issparse(result)
                    @test major_axis(result) == Rows
                end
            end
        finally
            TanayLabUtilities.MatrixLayouts.RELAYOUT_BUDGET_KB = saved_budget_kb
        end
    end

    nested_test("flipped reads a lazy matrix by columns") do
        values = Float64[row + column / 10 for row in 1:300, column in 1:200]
        result = flipped(LazyColumnsMatrix(values, Threads.Atomic{Int}(0)))
        @test result == transpose(values)
        @test major_axis(result) == Columns
    end

    nested_test("flipped widens a narrow index type when the result needs it") do
        full = ones(Float32, 300, 4)
        one_stored = sparse([1], [1], Float32[1], 2, 4)
        for (index_type, source, column_indices, result_index_type) in (
            (UInt16, full, [1, 1, 3], UInt16),
            (Int16, full, [3, 1, 1], Int16),
            # 400 columns of 300 rows store 120,000 values.
            (UInt16, full, repeat(1:4, 100), UInt32),
            # 40,001 columns are more rows than `Int16` can count.
            (Int16, one_stored, vcat(fill(2, 40_000), [1]), UInt16),
        )
            result = flipped(view(SparseMatrixCSC{Float32, index_type}(source), :, column_indices))
            @test SparseArrays.indtype(result) == result_index_type
            @test result == transpose(source[:, column_indices])
        end
    end

    nested_test("flipped of a row-major view is row-major") do
        sparse_values = sparse(Float64[row == column || row == 4 ? row + column / 10 : 0 for row in 1:4, column in 1:5])
        for values in (sparse_values, Matrix(sparse_values))
            source = view(transpose(values), :, 2:4)
            @test major_axis(source) == Rows
            result = flipped(source)
            @test major_axis(result) == Rows
            @test result == permutedims(Matrix(source))
        end
    end

    nested_test("sparse relayout in bands") do
        rng = Random.Xoshiro(123456)

        nested_test("one task and many bands") do
            source = SparseMatrixCSC{Float32, Int64}(sprand(rng, Float32, 200, 300, 0.1))
            @test is_same_as_transpose(relayout_with(source; budget_kb = 1), source)
        end

        nested_test("several tasks") do
            source = SparseMatrixCSC{Float32, Int64}(sprand(rng, Float32, 200, 300, 0.1))
            @test is_same_as_transpose(relayout_with(source; budget_kb = 64), source)
        end

        nested_test("narrow bands of Int32 indices") do
            source = SparseMatrixCSC{Bool, Int32}(sprand(rng, Bool, 3000, 1_100_000, 2e-6))
            @test is_same_as_transpose(relayout_with(source; budget_kb = 1), source)
        end

        nested_test("a column larger than a band") do
            source = sprand(rng, Float64, 50, 2000, 0.05)
            source[7, :] .= 1.0
            @test is_same_as_transpose(relayout_with(source; budget_kb = 1), source)
        end

        nested_test("empty columns") do
            source = sprand(rng, Float64, 200, 300, 0.1)
            source[1:50, :] .= 0.0
            dropzeros!(source)
            @test is_same_as_transpose(relayout_with(source; budget_kb = 1), source)
        end

        nested_test("a single row") do
            source = sprand(rng, Float64, 1, 5000, 0.5)
            @test is_same_as_transpose(relayout_with(source; budget_kb = 1), source)
        end

        nested_test("a single column") do
            source = sprand(rng, Float64, 5000, 1, 0.5)
            @test is_same_as_transpose(relayout_with(source; budget_kb = 1), source)
        end

        nested_test("an empty matrix") do
            source = spzeros(Float64, 0, 10)
            @test is_same_as_transpose(relayout_with(source; budget_kb = 1), source)
        end

        # The buffers hold at most the entries of the data, whatever the budget.
        nested_test("a small matrix allocates by its size") do
            source = SparseMatrixCSC{Float32, Int64}(sprand(rng, Float32, 2000, 1000, 0.01))
            relayout(source)
            @test @allocated(relayout(source)) < 1_000_000
            columns = view(source, :, 1:10:1000)
            flipped(columns)
            @test @allocated(flipped(columns)) < 1_000_000
        end

        # With few entries per row, the scratch of the passes doesn't grow with the rows times the tasks.
        nested_test("many rows with few entries allocate by their size") do
            source = SparseMatrixCSC{Float32, Int64}(sprand(rng, Float32, 200_000, 100, 0.01))
            columns = view(source, :, 1:10:100)
            result = flipped(columns)
            @test result == transpose(columns)
            output_bytes = sizeof(result.colptr) + sizeof(result.rowval) + sizeof(result.nzval)
            @test @allocated(flipped(columns)) < 5 * output_bytes
        end

        # With many entries per row in a single band, only one task sorts it.
        nested_test("many entries in one band allocate by their size") do
            source = SparseMatrixCSC{Float32, Int64}(sprand(rng, Float32, 2000, 1000, 0.1))
            columns = view(source, :, 1:1000)
            result = flipped(columns)
            @test result == transpose(columns)
            output_bytes = sizeof(result.colptr) + sizeof(result.rowval) + sizeof(result.nzval)
            @test @allocated(flipped(columns)) < 5 * output_bytes
        end
    end

    nested_test("dense relayout in bands") do
        rng = Random.Xoshiro(123456)

        nested_test("one task and many bands") do
            source = rand(rng, Float32, 37, 1000)
            @test is_same_as_transpose(relayout_with(source; budget_kb = 1), source)
        end

        nested_test("several tasks") do
            source = rand(rng, Float32, 37, 1000)
            @test is_same_as_transpose(relayout_with(source; budget_kb = 64), source)
        end

        nested_test("a column larger than a band") do
            source = rand(rng, 1:100, 3, 20000)
            @test is_same_as_transpose(relayout_with(source; budget_kb = 1), source)
        end

        nested_test("a single row") do
            source = rand(rng, Float64, 1, 5000)
            @test is_same_as_transpose(relayout_with(source; budget_kb = 1), source)
        end

        nested_test("a single column") do
            source = rand(rng, Float64, 5000, 1)
            @test is_same_as_transpose(relayout_with(source; budget_kb = 1), source)
        end

        # With bands of a single column there is nothing to transpose, so the bands get no scratch.
        nested_test("few large columns allocate by their size") do
            source = rand(rng, Float32, 2, 2_000_000)
            @test is_same_as_transpose(relayout_with(source; budget_kb = 1024), source)
            @test @allocated(relayout_with(source; budget_kb = 1024)) < 2 * sizeof(source)
        end

        # Each task buffers whole rows of the destination, so there are no more tasks than rows.
        nested_test("few large rows allocate by their size") do
            source = rand(rng, Float32, 2_000_000, 2)
            @test is_same_as_transpose(relayout_with(source; budget_kb = 1024), source)
            @test @allocated(relayout_with(source; budget_kb = 1024)) < 2.5 * sizeof(source)
        end
    end

    nested_test("dense relayout of strings") do
        source = [string(row, ",", column) for row in 1:37, column in 1:1000]
        @test parent(relayout_with(source; budget_kb = 1)) == permutedims(source)
        @test parent(relayout_with(source; budget_kb = 1024 * 1024)) == permutedims(source)
    end
end
