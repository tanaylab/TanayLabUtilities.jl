nested_test("permute") do
    source = Bool[row == column || row + column == 9 for row in 1:3, column in 1:8]
    rows_permutation = [3, 1, 2]
    columns_permutation = collect(8:-1:1)

    nested_test("destinations stored in bits") do
        for destination in (falses(3, 8), view(falses(3, 9), :, 1:8))
            @test_throws "stored in bits" permute_dense_matrix_columns!(; destination, source, columns_permutation)
            @test_throws "stored in bits" permute_dense_matrix_rows!(; destination, source, rows_permutation)
            @test_throws "stored in bits" permute_dense_matrix_both!(;
                destination,
                source,
                rows_permutation,
                columns_permutation,
            )
        end
    end

    nested_test("sparse permutes sort in place") do
        rng = Random.Xoshiro(1)
        sparse_source = sprand(rng, 1_000, 400, 0.2)
        n_rows, n_columns = size(sparse_source)
        sparse_rows_permutation = Random.randperm(rng, n_rows)
        inverse_rows_permutation = invperm(sparse_rows_permutation)
        sparse_columns_permutation = Random.randperm(rng, n_columns)
        destination_colptr = Vector{Int}(undef, n_columns + 1)
        destination_rowval = Vector{Int}(undef, nnz(sparse_source))
        destination_nzval = Vector{Float64}(undef, nnz(sparse_source))
        destination() = SparseMatrixCSC(n_rows, n_columns, destination_colptr, destination_rowval, destination_nzval)

        function permute_rows()
            return permute_sparse_matrix_rows!(;
                destination_colptr,
                destination_rowval,
                destination_nzval,
                source = sparse_source,
                inverse_rows_permutation,
            )
        end
        permute_rows()
        @test destination() == sparse_source[sparse_rows_permutation, :]
        @test @allocated(permute_rows()) < sizeof(Int) * nnz(sparse_source)

        function permute_both()
            return permute_sparse_matrix_both!(;
                destination_colptr,
                destination_rowval,
                destination_nzval,
                source = sparse_source,
                inverse_rows_permutation,
                columns_permutation = sparse_columns_permutation,
            )
        end
        permute_both()
        @test destination() == sparse_source[sparse_rows_permutation, sparse_columns_permutation]
        @test @allocated(permute_both()) < sizeof(Int) * nnz(sparse_source)

        function permute_columns()
            return permute_sparse_matrix_columns!(;
                destination_colptr,
                destination_rowval,
                destination_nzval,
                source = sparse_source,
                columns_permutation = sparse_columns_permutation,
            )
        end
        permute_columns()
        @test destination() == sparse_source[:, sparse_columns_permutation]
        @test @allocated(permute_columns()) < sizeof(Int) * nnz(sparse_source)

        permute_sparse_matrix_rows_buffers!(;
            destination_colptr,
            destination_rowval,
            destination_nzval = nothing,
            source_n_rows = n_rows,
            source_colptr = sparse_source.colptr,
            source_rowval = sparse_source.rowval,
            source_nzval = nothing,
            inverse_rows_permutation,
        )
        @test SparseMatrixCSC(
            n_rows,
            n_columns,
            destination_colptr,
            destination_rowval,
            fill(true, nnz(sparse_source)),
        ) == (sparse_source .!= 0)[sparse_rows_permutation, :]
    end

    nested_test("sparse permutes of each index type") do
        rng = Random.Xoshiro(2)
        int_source = sprand(rng, 100, 30, 0.2)
        int_source[:, 7] .= 0
        dropzeros!(int_source)
        n_rows, n_columns = size(int_source)
        sparse_rows_permutation = Random.randperm(rng, n_rows)
        inverse_rows_permutation = invperm(sparse_rows_permutation)
        sparse_columns_permutation = Random.randperm(rng, n_columns)
        for index_type in (Int32, UInt32, UInt64, UInt16)
            sparse_source = SparseMatrixCSC{Float64, index_type}(int_source)
            destination_colptr = Vector{index_type}(undef, n_columns + 1)
            destination_rowval = Vector{index_type}(undef, nnz(sparse_source))
            destination_nzval = Vector{Float64}(undef, nnz(sparse_source))
            function destination()
                return SparseMatrixCSC(n_rows, n_columns, destination_colptr, destination_rowval, destination_nzval)
            end

            permute_sparse_matrix_rows!(;
                destination_colptr,
                destination_rowval,
                destination_nzval,
                source = sparse_source,
                inverse_rows_permutation,
            )
            @test destination() == int_source[sparse_rows_permutation, :]

            permute_sparse_matrix_both!(;
                destination_colptr,
                destination_rowval,
                destination_nzval,
                source = sparse_source,
                inverse_rows_permutation,
                columns_permutation = sparse_columns_permutation,
            )
            @test destination() == int_source[sparse_rows_permutation, sparse_columns_permutation]

            permute_sparse_matrix_columns!(;
                destination_colptr,
                destination_rowval,
                destination_nzval,
                source = sparse_source,
                columns_permutation = sparse_columns_permutation,
            )
            @test destination() == int_source[:, sparse_columns_permutation]
        end
    end

    nested_test("Bool destinations") do
        destination = zeros(Bool, 3, 8)
        permute_dense_matrix_both!(; destination, source, rows_permutation, columns_permutation)
        @test destination == source[rows_permutation, columns_permutation]
    end

    # A sparse vector with `UInt64` indices has a `UInt64` length.
    nested_test("progress by a UInt64 length") do
        vector_source = SparseVector{Float64, UInt64}(5, UInt64[1, 3, 5], [10.0, 30.0, 50.0])
        reversed_permutation = [5, 4, 3, 2, 1]

        nested_test("dense") do
            destination = zeros(5)
            progress = Progress(5)
            permute_vector!(; destination, source = vector_source, permutation = reversed_permutation, progress)
            @test destination == [50.0, 0.0, 30.0, 0.0, 10.0]
            @test progress.counter == 5
        end

        nested_test("sparse") do
            destination_nzind = Vector{UInt64}(undef, 3)
            destination_nzval = Vector{Float64}(undef, 3)
            progress = Progress(5)
            permute_sparse_vector!(;
                destination_nzind,
                destination_nzval,
                source = vector_source,
                inverse_permutation = reversed_permutation,
                progress,
            )
            @test SparseVector(5, destination_nzind, destination_nzval) == [50.0, 0.0, 30.0, 0.0, 10.0]
            @test progress.counter == 5
        end
    end
end
