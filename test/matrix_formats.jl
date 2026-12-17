nested_test("matrix_formats") do
    nested_test("brief of a view of a sparse matrix") do
        sparse_matrix = sparse([0 1 0; 2 0 3])
        @test brief(view(sparse_matrix, [2, 1], :)) == "2 x 3 x Int64 in Columns (Sparse ? [Int64])"
        @test brief(view(sparse_matrix, 1:2, :)) == "2 x 3 x Int64 in Columns (Sparse ? [Int64])"
        @test brief(view(sparse_matrix, :, 3)) == "2 x Int64 (Sparse 1 (50%) [Int64])"
        @test brief(view(read_only_array(sparse_matrix), [2, 1], :)) == "2 x 3 x Int64 in Columns (Sparse ? [Int64])"
        @test brief(view(sparse_matrix .> 0, [2, 1], :)) == "2 x 3 x Bool in Columns (Sparse ? [Int64]; 3 (50%) true)"
    end

    # A `colptr` holds offsets up to the number of stored values plus one.
    nested_test("indtype_for_size holds the offsets") do
        @test indtype_for_size(Int(typemax(UInt16)) - 1) == UInt16
        @test indtype_for_size(Int(typemax(UInt16))) == UInt32
        @test indtype_for_size(Int(typemax(UInt32))) == UInt64
        full_matrix = ones(Int8, 255, 257)
        @test length(full_matrix) == typemax(UInt16)
        @test sparse_matrix_csc(full_matrix) == full_matrix
    end

    matrix = sparse([0 1 0; 2 0 3])

    nested_test("sparse queries see through wrappers") do
        read_only = read_only_array(matrix)
        @test nnz(read_only) == 3
        @test SparseArrays.indtype(read_only) == SparseArrays.indtype(matrix)

        read_only_columns = view(read_only, :, 2:3)
        @test nnz(read_only_columns) == 2
        @test SparseArrays.indtype(read_only_columns) == SparseArrays.indtype(matrix)

        named = NamedArray(matrix)
        @test nnz(named) == 3
        @test SparseArrays.indtype(named) == SparseArrays.indtype(matrix)
    end

    nested_test("canonical_array") do
        dense = [1 2; 3 4]
        @test canonical_array(dense) === dense
        @test canonical_array(NamedArray(dense)) === dense

        values = [1, 2, 3]
        @test canonical_array(SparseArrays.ReadOnly(values)) === values

        column = view(dense, :, 1)
        @test canonical_array(column) === column

        read_only_column = canonical_array(view(SparseArrays.ReadOnly(dense), :, 1))
        @test parent(read_only_column) === dense
        @test read_only_column == [1, 3]

        matrix = Float64[row + column / 10 for row in 1:4, column in 1:5]
        strings = [string(row, column) for row in 1:4, column in 1:5]
        sparse_matrix = sparse(Float64[row == column ? row : 0 for row in 1:4, column in 1:5])

        # Each array, the wrapper of its canonical form (if any), and the array under that wrapper and any view.
        for (array, wrapper, data) in (
            (view(transpose(matrix), 2:3, 1:2), Transpose, matrix),
            (view(adjoint(matrix), 2:3, 1:2), Transpose, matrix),
            (view(PermutedDimsArray(matrix, (2, 1)), 2:3, 1:2), Transpose, matrix),
            (view(PermutedDimsArray(strings, (2, 1)), 2:3, 1:2), PermutedDimsArray, strings),
            (view(transpose(matrix), [3, 1], 2:3), Transpose, matrix),
            (view(transpose(sparse_matrix), 2:3, 1:2), Transpose, sparse_matrix),
            (view(view(transpose(matrix), 1:4, 1:3), 2:3, :), Transpose, matrix),
            (view(read_only_array(transpose(matrix)), 2:3, 1:2), Transpose, matrix),
            (view(PermutedDimsArray(matrix, (2, 1)), :, 2), nothing, matrix),
            (PermutedDimsArray(matrix, (1, 2)), nothing, matrix),
            (view(PermutedDimsArray(matrix, (1, 2)), 2:3, 1:2), nothing, matrix),
            (transpose(PermutedDimsArray(matrix, (2, 1))), nothing, matrix),
            (transpose(view(transpose(matrix), :, 2:3)), nothing, matrix),
            (transpose(view(matrix, 1:2, 2:3)), Transpose, matrix),
        )
            canonical = canonical_array(array)
            @test canonical == array
            if wrapper === nothing
                @test !(canonical isa Union{Transpose, Adjoint, PermutedDimsArray})
                unwrapped = canonical
            else
                @test canonical isa wrapper
                unwrapped = parent(canonical)
            end
            @test (unwrapped isa SubArray ? parent(unwrapped) : unwrapped) === data
        end

        @test canonical_array(view(transpose(matrix), 2:3, 1:2); flip_as = PermutedDimsArray) isa PermutedDimsArray
        @test canonical_array(view(transpose(matrix), 2:3, 1:2); flip_as = Adjoint) isa Adjoint
        @test canonical_array(transpose(transpose(matrix)); flip_as = PermutedDimsArray) === matrix
    end

    nested_test("the PermutedDiskArray of DiskArrays is a flip") do
        DiskArrays = TanayLabUtilities.MatrixLayouts.DiskArrays
        disk_strings = DiskArrays.TestTypes.AccessCountDiskArray([string(row, column) for row in 1:4, column in 1:5])
        permuted = PermutedDimsArray(disk_strings, (2, 1))
        @test permuted isa DiskArrays.PermutedDiskArray
        @test flip(permuted) === disk_strings
        @test canonical_array(PermutedDimsArray(permuted, (2, 1))) === disk_strings
    end

    nested_test("flip of a view of a flip is the view of its parent") do
        matrix = Float64[row + column / 10 for row in 1:4, column in 1:5]
        flipped_view = flip(view(transpose(matrix), 2:3, 1:2))
        @test flipped_view isa SubArray
        @test parent(flipped_view) === matrix
        @test flipped_view == transpose(view(transpose(matrix), 2:3, 1:2))
        @test flip(view(matrix, 1:2, 2:3)) isa Transpose
    end

    nested_test("columns of a flip of a view of a flip are read as a view") do
        matrix = Float64[row + column / 10 for row in 1:4, column in 1:5]
        flipped = transpose(view(transpose(matrix), :, 2:3))
        @test major_axis(flipped) == Columns
        @test column_sums(flipped) == vec(sum(flipped; dims = 1))
    end

    nested_test("brief of a view of a flip") do
        sparse_matrix = sparse(Float64[row == column ? row : 0 for row in 1:4, column in 1:5])
        @test brief(view(transpose(sparse_matrix), :, 1:2)) == "5 x 2 x Float64 in Rows (Transpose, Sparse ? [Int64])"
    end

    nested_test("brief of a dense view and of a BitMatrix") do
        @test brief(view(zeros(4, 4), :, 1:2)) == "4 x 2 x Float64 in Columns (SubArray; Dense)"
        @test brief(falses(3, 4)) == "3 x 4 x Bool in Columns (BitArray; 0 (0%) true)"
    end

    nested_test("sparse_matrix_csc of a wrapped sparse matrix doesn't read it element by element") do
        large = sparse(Int32[1, 50_000], Int32[1, 5_000], [1.0, 2.0], 50_000, 5_000)
        wrapped = NamedArray(read_only_array(large))
        sparse_matrix_csc(wrapped)
        elapsed = @elapsed copied = sparse_matrix_csc(wrapped)
        @test copied == large
        @test copied !== large
        @test SparseArrays.indtype(copied) == Int32
        @test elapsed < 0.1
    end

    nested_test("sparse_vector of a wrapped sparse vector keeps its index type") do
        sparse = sparsevec(Int32[1, 10], [1.0, 2.0], 10)
        copied = sparse_vector(NamedArray(read_only_array(sparse)))
        @test copied == sparse
        @test copied !== sparse
        @test SparseArrays.indtype(copied) == Int32
    end

    nested_test("sparse_vector of a sparse vector to another element type copies its storage once") do
        sparse = sparsevec(Int32.(1:2:20_000), Float32.(1:10_000), 20_000)
        sparse_vector(sparse; eltype = Float64)
        allocated = @allocated converted = sparse_vector(sparse; eltype = Float64)
        @test converted == sparse
        @test eltype(converted) == Float64
        @test SparseArrays.indtype(converted) == Int32
        @test converted.nzind !== sparse.nzind
        @test allocated < sizeof(converted.nzind) + sizeof(converted.nzval) + 4096
    end

    nested_test("sparse_vector of a wrapped vector doesn't read it element by element") do
        counting = CountingVector(sparsevec(Int32[1, 10], [1.0, 2.0], 10), Ref(0))
        @test sparse_vector(NamedArray(read_only_array(counting))) == counting.values
        @test counting.n_reads[] == 0
        @test counting[10] == 2.0
        @test counting.n_reads[] == 1
    end

    nested_test("sparse_matrix_csc of a lazy matrix reads its plain storage") do
        counting = CountingMatrix([0.0 1.0; 2.0 0.0], Ref(0))
        @test sparse_matrix_csc(counting) == [0.0 1.0; 2.0 0.0]
        @test counting.n_reads[] == 0
    end

    nested_test("copy_array reads a lazy matrix by columns") do
        values = Float64[row + column / 10 for row in 1:7, column in 1:5]
        copied = copy_array(LazyColumnsMatrix(values, Threads.Atomic{Int}(0)); eltype = Float32)
        @test copied isa Matrix{Float32}
        @test copied == Float32.(values)
    end

    nested_test("copy_array of a row-major view keeps its layout") do
        source = view(relayout(Float64[row + column / 10 for row in 1:7, column in 1:5]), :, 2:4)
        @test major_axis(source) == Rows
        copied = copy_array(source)
        @test major_axis(copied) == Rows
        @test copied == source
    end

    nested_test("copy_array of a sparse matrix copies its stored values once") do
        large = sprand(10_000, 1_000, 0.01)
        copy_array(large; eltype = Float32)
        allocated = @allocated copied = copy_array(large; eltype = Float32)
        @test copied == Float32.(large)
        @test SparseArrays.indtype(copied) == SparseArrays.indtype(large)
        # The result holds 12 bytes per stored value. Copying the values before converting them takes 20.
        @test allocated < 15 * nnz(large)
    end

    nested_test("densify reads a lazy matrix by columns") do
        values = Float64[row + column / 10 for row in 1:7, column in 1:5]
        densified = densify(LazyColumnsMatrix(values, Threads.Atomic{Int}(0)); eltype = Float32)
        @test densified isa Matrix{Float32}
        @test densified == Float32.(values)
    end

    nested_test("sparse_matrix_csc reads a dense matrix by columns") do
        values = Float64[(row + column) % 3 == 0 ? row + column / 10 : 0 for row in 1:7, column in 1:5]
        sparsified = sparse_matrix_csc(LazyColumnsMatrix(values, Threads.Atomic{Int}(0)); eltype = Float32)
        @test sparsified isa SparseMatrixCSC{Float32}
        @test sparsified == sparse(Float32.(values))

        sparsified = sparse_matrix_csc(relayout(values))
        @test sparsified isa SparseMatrixCSC{Float64}
        @test sparsified == sparse(values)
    end

    nested_test("sparse_matrix_csc of a row-major sparse matrix") do
        values = sparse(Int32[1, 2, 2], Int32[1, 1, 2], [1.0, 2.0, 3.0], 2, 3)
        for flipped_values in (transpose(values), adjoint(values), PermutedDimsArray(values, (2, 1)))
            sparsified = sparse_matrix_csc(flipped_values)
            @test sparsified isa SparseMatrixCSC{Float64, Int32}
            @test sparsified == permutedims(values)
        end
    end

    nested_test("embed a matrix in a larger sparse matrix") do
        rows_indices = collect(2:3:300)
        columns_indices = collect(1:2:400)
        dense_values = rand(Float32, length(rows_indices), length(columns_indices))
        embedded = embed_dense_matrix_in_sparse_matrix(
            dense_values;
            rows_indices,
            n_rows = 300,
            columns_indices,
            n_columns = 400,
        )
        expected = zeros(Float32, 300, 400)
        expected[rows_indices, columns_indices] .= dense_values
        @test embedded == expected
        @test nonzeros(embedded) === vec(dense_values) || pointer(nonzeros(embedded)) == pointer(dense_values)

        for wrapped_values in (flipped(flip(dense_values)), view(rand(Float32, 300, 200), rows_indices, :))
            embedded = embed_dense_matrix_in_sparse_matrix(
                wrapped_values;
                rows_indices,
                n_rows = 300,
                columns_indices,
                n_columns = 400,
            )
            expected = zeros(Float32, 300, 400)
            expected[rows_indices, columns_indices] .= wrapped_values
            @test embedded == expected
        end

        sparse_values = sprand(Float32, length(rows_indices), length(columns_indices), 0.1)
        embedded = embed_sparse_matrix_in_sparse_matrix(
            sparse_values;
            rows_indices,
            n_rows = 300,
            columns_indices,
            n_columns = 400,
        )
        expected = zeros(Float32, 300, 400)
        expected[rows_indices, columns_indices] .= sparse_values
        @test embedded == expected
        @test nnz(embedded) == nnz(sparse_values)
    end

    nested_test("bestify of a dense matrix counts its non-zeros once") do
        values = Float64[(row + column) % 9 == 0 ? row + column / 10 : 0 for row in 1:70, column in 1:50]
        lazy_values = LazyColumnsMatrix(values, Threads.Atomic{Int}(0))
        sparse_matrix_csc(lazy_values)
        n_sparse_scratches = lazy_values.n_scratches[]
        lazy_values.n_scratches[] = 0
        bestified = bestify(lazy_values)
        @test bestified isa SparseMatrixCSC
        @test bestified == sparse(values)
        @test lazy_values.n_scratches[] == n_sparse_scratches
    end

    nested_test("densify of a row-major sparse view keeps its layout") do
        sparse_values = sparse(Float64[row == column || row == 7 ? row + column / 10 : 0 for row in 1:7, column in 1:5])
        source = view(transpose(sparse_values), :, 2:6)
        @test major_axis(source) == Rows
        densified = densify(source)
        @test major_axis(densified) == Rows
        @test !issparse(densified)
        @test densified == source
    end

    nested_test("bestify of a dense matrix counts its non-zeros without copying it") do
        dense = rand(2000, 2000) .+ 1
        @test bestify(dense) === dense
        # A copy would take 32 MB. The count of each column takes 16 KB.
        @test @allocated(bestify(dense)) < 1_000_000
    end

    nested_test("bestify of a matrix without a layout") do
        values = reshape(1.0:12.0, 3, 4)
        @test major_axis(values) === nothing
        bestified = bestify(values)
        @test bestified isa Matrix{Float64}
        @test bestified == values
    end

    nested_test("bestify of a sparse view of some rows") do
        sparse_values =
            sparse(Float64[row == column || row == 7 ? row + column / 10 : 0 for row in 1:70, column in 1:50])
        for source in (view(sparse_values, 1:2:70, :), view(sparse_values, [12, 3, 9], 2:40))
            bestified = bestify(source; min_sparse_saving_kb = 0)
            @test issparse(bestified)
            @test bestified == source
        end
        # Row 7 is all stored, so with 64-bit indices these rows are denser than sparse storage saves.
        dense_rows = view(sparse_values, [7, 3, 9], 2:40)
        bestified = bestify(dense_rows; min_sparse_saving_kb = 0, indtype = Int64)
        @test !issparse(bestified)
        @test bestified == dense_rows
    end

    nested_test("bestify of a sparse matrix uses a smaller index type") do
        values = Float32[(row + column) % 50 == 0 ? 1 : 0 for row in 1:1000, column in 1:1000]
        wide_sparse = SparseMatrixCSC{Float32, Int64}(values)
        bestified = bestify(wide_sparse)
        @test bestified isa SparseMatrixCSC{Float32, UInt16}
        @test bestified == wide_sparse
        @test bestify(wide_sparse; indtype = Int64) === wide_sparse
    end

    nested_test("bestify keeps a small saving") do
        dense = zeros(Int32, 5, 5)
        dense[1, 1] = 1
        @test bestify(dense) === dense
        @test issparse(bestify(dense; min_sparse_saving_kb = 0))

        # Int64 to UInt16 indices saves 1,206 bytes.
        narrow_sparse =
            SparseMatrixCSC{Float32, Int64}(Float32[row == column ? 1 : 0 for row in 1:100, column in 1:100])
        @test bestify(narrow_sparse) === narrow_sparse
        @test bestify(narrow_sparse; min_sparse_saving_kb = 0) isa SparseMatrixCSC{Float32, UInt16}
    end

    nested_test("copy_array of a view of a flipped sparse matrix keeps its layout") do
        sparse_values = sparse(Float64[row == column || row == 7 ? row + column / 10 : 0 for row in 1:7, column in 1:5])
        source = view(transpose(sparse_values), :, 2:6)
        @test major_axis(source) == Rows
        copied = copy_array(source)
        @test issparse(copied)
        @test major_axis(copied) == Rows
        @test copied == source
    end

    nested_test("canonical_array of a DiskArrays view is its SubArray") do
        DiskArrays = TanayLabUtilities.MatrixLayouts.DiskArrays
        disk_values = DiskArrays.TestTypes.AccessCountDiskArray(rand(3, 4))
        canonical = canonical_array(view(disk_values, 1:2, :))
        @test canonical isa SubArray
        @test parent(canonical) === disk_values
    end

    nested_test("plain_array of a flip of row-major plain storage is the storage") do
        values = rand(3, 4)
        @test plain_array(transpose(RowMajorMatrix(values))) === values
    end

    nested_test("brief of a costly Bool array doesn't count its true values") do
        DiskArrays = TanayLabUtilities.MatrixLayouts.DiskArrays
        disk_mask = DiskArrays.TestTypes.AccessCountDiskArray([true false; false true])
        @test is_costly_to_read(disk_mask)
        @test endswith(brief(disk_mask), "; ? true)")
        @test endswith(brief(view(disk_mask, :, 1)), "; ? true)")
    end

    nested_test("brief of a Bool array reads it once") do
        counting = CountingBools([true, false, true], Ref(0))
        brief(counting)
        @test counting.n_reads[] == 3
    end

    nested_test("plain_array") do
        dense = Float64[1 2 3; 4 5 6]
        strings = ["a" "b"; "c" "d"]
        sparse_matrix = sparse(dense)

        nested_test("plain is itself") do
            @test plain_array(dense) === dense
            @test plain_array(sparse_matrix) === sparse_matrix
            @test plain_array(sparse(Float64[0, 1])) isa SparseVector
        end

        nested_test("wrappers of plain are unwrapped") do
            @test plain_array(read_only_array(dense)) === dense
            @test plain_array(NamedArray(read_only_array(sparse_matrix))) === sparse_matrix
        end

        nested_test("transposes are rewrapped, not copied") do
            for transposed in (transpose(dense), PermutedDimsArray(dense, (2, 1)), read_only_array(flip(dense)))
                result = plain_array(transposed)
                @test result isa Transpose
                @test parent(result) === dense
                result = plain_array(transposed; flip_as = PermutedDimsArray)
                @test result isa PermutedDimsArray
                @test parent(result) === dense
            end
            result = plain_array(read_only_array(flip(sparse_matrix)); flip_as = Adjoint)
            @test result isa Adjoint
            @test parent(result) === sparse_matrix
            result = plain_array(PermutedDimsArray(dense, (2, 1)); flip_as = Transpose)
            @test result isa Transpose
            @test parent(result) === dense
            result = plain_array(PermutedDimsArray(strings, (2, 1)))
            @test result isa PermutedDimsArray
            @test parent(result) === strings
            @test plain_array(transpose(PermutedDimsArray(dense, (2, 1)))) === dense

            transposed_vector = transpose([1.0, 2.0])
            result = plain_array(transposed_vector)
            @test result isa Matrix
            @test result == transposed_vector
        end

        nested_test("views of flips keep their layout") do
            for flipped_view in (
                view(transpose(dense), 2:3, 1:2),
                view(PermutedDimsArray(strings, (2, 1)), 1:2, 1:2),
                transpose(view(transpose(dense), :, 1:2)),
            )
                result = plain_array(flipped_view)
                @test result == flipped_view
                @test major_axis(result) == major_axis(flipped_view)
                @test !(result isa Array)
            end

            result = plain_array(view(transpose(dense), 2:3, 1:2); flip_as = Adjoint)
            @test result isa Adjoint
            @test parent(parent(result)) === dense

            sparse_view = view(transpose(sparse_matrix), 2:3, 1:2)
            result = plain_array(sparse_view)
            @test result == sparse_view
            @test major_axis(result) == Rows
            @test parent(result) isa SparseMatrixCSC
        end

        nested_test("strided views are kept") do
            for strided in (view(dense, :, 1:2:3), view(dense, :, 1:2), view(read_only_array(dense), :, 1:2:3))
                result = plain_array(strided)
                @test result isa SubArray
                @test parent(result) === dense
                @test result == strided
            end
        end

        nested_test("contiguous copies only views with gaps") do
            contiguous_view = view(dense, :, 1:2)
            @test plain_array(contiguous_view; contiguous = true) === contiguous_view
            gapped_view = view(dense, :, 1:2:3)
            result = plain_array(gapped_view; contiguous = true)
            @test result isa Matrix{Float64}
            @test result == gapped_view
            result = plain_array(transpose(gapped_view); contiguous = true)
            @test result isa Transpose
            @test parent(result) isa Matrix{Float64}
            @test parent(result) == gapped_view
        end

        nested_test("other arrays are copied") do
            result = plain_array(falses(2))
            @test result isa Vector{Bool}
            @test result == [false, false]
        end

        nested_test("views of other arrays copy only the view") do
            counting = CountingMatrix(dense, Ref(0))
            result = plain_array(view(counting, :, 2))
            @test result == [2.0, 5.0]
            @test counting.n_reads[] == 2
        end

        nested_test("sparse views are copied") do
            sparse_columns = view(sparse_matrix, :, 1:2:3)
            result = plain_array(sparse_columns)
            @test result isa SparseMatrixCSC
            @test result == sparse_columns
        end
    end

    nested_test("reinterpreted_array") do
        nested_test("shares the bytes") do
            bytes = Vector{UInt8}(reinterpret(UInt8, Float64[1, 2, 3, 4]))
            matrix = reinterpreted_array(Float64, bytes, (2, 2))
            @test matrix == [1.0 3.0; 2.0 4.0]
            matrix[1, 1] = 5
            @test reinterpret(Float64, bytes)[1] == 5
        end

        nested_test("offset") do
            bytes = Vector{UInt8}(reinterpret(UInt8, Float64[1, 2, 3, 4]))
            @test reinterpreted_array(Float64, bytes, 2; offset = 16) == [3.0, 4.0]
            @test reinterpreted_array(Float64, view(bytes, 17:32), 2) == [3.0, 4.0]
        end

        nested_test("empty") do
            @test reinterpreted_array(Float64, UInt8[], 0) == Float64[]
        end

        nested_test("keeps the bytes alive") do
            function collect_garbage()::Nothing
                for _ in 1:5
                    GC.gc(true)
                end
                return nothing
            end

            # Each reference is dropped by returning from the function holding it. Setting a variable to `nothing`
            # inside a running function doesn't reliably drop the old value.

            # Only a `reshape` of the result survives this.
            @noinline function wrapped_bytes(; is_view::Bool)::Tuple{Matrix{Float64}, WeakRef}
                bytes = Vector{UInt8}(reinterpret(UInt8, Float64.(0:1000)))
                if is_view
                    vector = reinterpreted_array(Float64, view(bytes, 9:length(bytes)), 1000)
                else
                    vector = reinterpreted_array(Float64, bytes, 1000; offset = 8)
                end
                return (reshape(vector, 10, 100), WeakRef(bytes))
            end

            # Whether the bytes stayed alive while the `reshape` was used. It is dropped when this returns.
            @noinline function used_then_dropped(; is_view::Bool, is_collecting::Bool)::Tuple{Bool, WeakRef}
                reshaped_matrix, weak_bytes = wrapped_bytes(; is_view)
                if is_collecting
                    collect_garbage()
                end
                is_alive = weak_bytes.value !== nothing && vec(reshaped_matrix) == Float64.(1:1000)
                return (is_alive, weak_bytes)
            end

            for is_view in (false, true)
                nested_test("is_view: $(is_view)") do
                    is_alive, weak_bytes = used_then_dropped(; is_view, is_collecting = true)
                    @test is_alive
                    collect_garbage()
                    @test weak_bytes.value === nothing
                end
            end

            nested_test("threads") do
                weak_bytes_per_task = Vector{WeakRef}(undef, 1000)
                Threads.@threads for task_index in 1:1000
                    is_alive, weak_bytes = used_then_dropped(; is_view = isodd(task_index), is_collecting = false)
                    @assert is_alive
                    weak_bytes_per_task[task_index] = weak_bytes
                end
                collect_garbage()
                @test all(weak_bytes.value === nothing for weak_bytes in weak_bytes_per_task)
            end
        end

        nested_test("rejects bad input") do
            bytes = zeros(UInt8, 16)
            @test_throws AssertionError reinterpreted_array(Float64, bytes, 3)
            @test_throws AssertionError reinterpreted_array(Float64, bytes, 1; offset = 1)
            @test_throws AssertionError reinterpreted_array(String, bytes, 1)
        end
    end
end
