nested_test("sparse_columns") do
    matrix = sprand(Random.MersenneTwister(1), 200, 7, 0.3)
    matrix[:, 7] .= 0
    dropzeros!(matrix)
    row_indices_per_case =
        (Int[], [17], [3, 8, 12, 17, 150], [3, 3, 8, 17, 17, 17, 150], collect(1:2:200), collect(1:200))

    nested_test("stored_values_at_rows") do
        for indexed_matrix in (matrix, SparseMatrixCSC{Float64, UInt64}(matrix))
            for row_indices in row_indices_per_case, column_index in 1:7
                expected = [
                    (position, matrix[row_index, column_index]) for
                    (position, row_index) in enumerate(row_indices) if matrix[row_index, column_index] != 0
                ]
                @test collect(stored_values_at_rows(indexed_matrix, column_index, row_indices)) == expected
                @test collect(stored_values_at_rows(view(indexed_matrix, :, column_index), row_indices)) == expected
                @test collect(stored_values_at_rows(indexed_matrix[:, column_index], row_indices)) == expected
            end
        end
        @test_throws "row indices are not sorted" stored_values_at_rows(matrix, 1, [3, 2])
        @test_throws "row indices are not sorted" stored_values_at_rows(matrix[:, 1], [3, 2])
        @test eltype(stored_values_at_rows(matrix, 1, [1])) == Tuple{Int, eltype(matrix)}
    end

    nested_test("gather_sparse_column!") do
        for row_indices in row_indices_per_case, column_index in 1:7
            destination = fill(-1.0, length(row_indices))
            is_any_nonzero = gather_sparse_column!(destination, matrix, column_index, row_indices)
            @test destination == matrix[row_indices, column_index]
            @test is_any_nonzero == any(!iszero, destination)
            for column in (view(matrix, :, column_index), matrix[:, column_index])
                fill!(destination, -1.0)
                @test gather_sparse_column!(destination, column, row_indices) == is_any_nonzero
                @test destination == matrix[row_indices, column_index]
            end
            fill!(destination, -1.0)
            @test gather_sparse_column_at_sorted_rows!(destination, matrix, column_index, row_indices) == is_any_nonzero
            @test destination == matrix[row_indices, column_index]
            fill!(destination, -1.0)
            @test gather_sparse_column_at_sorted_rows!(destination, view(matrix, :, column_index), row_indices) ==
                  is_any_nonzero
            @test destination == matrix[row_indices, column_index]
        end
    end

    nested_test("gathered_rows") do
        dense = Matrix(matrix)
        spaced = zeros(400, 7)
        spaced[1:2:400, :] .= dense
        for row_indices in (row_indices_per_case..., [150, 3, 17, 8], [150, 3, 17, 3, 8, 150])
            result = gathered_rows(matrix, row_indices)
            @test result isa SparseMatrixCSC
            @test result == matrix[row_indices, :]
            for input in (dense, view(spaced, 1:2:400, :))
                result = gathered_rows(input, row_indices)
                @test result isa Matrix
                @test result == dense[row_indices, :]
            end
        end

        nested_test("wanted rows are read only near the stored values") do
            n_rows = 100_000
            few_stored = sparse([11, 50_000, 50_001, 99_991], [1, 1, 2, 2], [1.0, 2.0, 3.0, 4.0], n_rows, 2)
            wanted_rows = collect(1:2:n_rows)
            counting_rows = CountingIndices(wanted_rows, Threads.Atomic{Int}(0))
            @test gathered_rows(few_stored, counting_rows) == few_stored[wanted_rows, :]
            @test counting_rows.n_reads[] < length(wanted_rows) + 1000
        end

        nested_test("unsorted rows are reordered while they are gathered") do
            large = sprand(Random.MersenneTwister(2), 20_000, 300, 0.05)
            sorted_rows = collect(1:2:20_000)
            unsorted_rows = Random.shuffle(Random.MersenneTwister(3), sorted_rows)
            result = gathered_rows(large, unsorted_rows)
            @test result == large[unsorted_rows, :]
            @test all(issorted(view(rowvals(result), nzrange(result, column_index))) for column_index in 1:300)
            gathered_rows(large, sorted_rows)
            n_sorted_bytes = @allocated gathered_rows(large, sorted_rows)
            n_unsorted_bytes = @allocated gathered_rows(large, unsorted_rows)
            # A second copy of the result would double the bytes. They vary by about 10% between runs.
            @test n_unsorted_bytes < 1.5 * n_sorted_bytes
        end

        nested_test("narrow index types are widened when the result needs it") do
            full = ones(Float32, 4, 300)
            one_stored = sparse([1], [1], Float32[1], 4, 2)
            for (index_type, source, row_indices, result_index_type) in (
                (UInt16, full, [1, 1, 3], UInt16),
                (Int16, full, [3, 1, 1], Int16),
                # 400 rows of 300 columns store 120,000 values.
                (UInt16, full, sort(repeat(1:4, 100)), UInt32),
                (UInt16, full, repeat(1:4, 100), UInt32),
                # 40,001 rows are more than `Int16` can count.
                (Int16, one_stored, vcat([1], fill(2, 40_000)), UInt16),
                (Int16, one_stored, vcat(fill(2, 40_000), [1]), UInt16),
            )
                result = gathered_rows(SparseMatrixCSC{Float32, index_type}(source), row_indices)
                @test SparseArrays.indtype(result) == result_index_type
                @test result == source[row_indices, :]
            end
        end
    end

    nested_test("sum_sparse_columns_per_group!") do
        column_indices_per_group = [[1, 4], [2], [3, 5, 6, 7]]
        for row_indices in row_indices_per_case
            destination = fill(1.0, 3, length(row_indices))
            sum_sparse_columns_per_group!(destination, matrix, row_indices, column_indices_per_group)
            for (group_index, column_indices) in enumerate(column_indices_per_group)
                for (position, row_index) in enumerate(row_indices)
                    @test isapprox(destination[group_index, position], 1.0 + sum(matrix[row_index, column_indices]))
                end
            end
        end
    end
end
