# The cases of the package's calls, each run on variants of its inputs. When the package is precompiled, the workload
# runs each case on its workload variants, the ones real data reaches, so that their first use in a session is fast. The
# compile test runs the same, to check that a session compiles none of them.
module Workloads

using PrecompileTools
using Random
using SparseArrays

using ..Downsample
using ..MatrixFormats
using ..MatrixLayouts
using ..MemoryMappings
using ..ParallelLoops
using ..Permute
using ..SparseColumns
using ..SparseStatistics
using ..ZeroCorrelation

import ..MemoryMappings.BackgroundSync

# A case: its `name`, the `call` to make on the inputs of a variant, which returns what it computed, and the
# `workload_index_types` of the variants which real data reaches, which the workload runs. A case with none is only run
# by the tests.
struct WorkloadCase
    name::String
    call::Function
    workload_index_types::Vector{DataType}
end

# The inputs of the calls in one variant: a sparse matrix (with an empty column), sparse counts, and a sparse vector.
struct WorkloadInputs
    matrix::SparseMatrixCSC{Float32}
    counts::SparseMatrixCSC{UInt32}
    vector::SparseVector{Float32}
end

# The sizes of the inputs. They are small enough for every index type to hold them.
const N_ROWS = 60
const N_COLUMNS = 10
const EMPTY_COLUMN = 7

# The sparse index types of the variants. The first, `Int64`, is the reference.
const INDEX_TYPES = (Int64, Int32, Int16, Int8, UInt64, UInt32, UInt16, UInt8)

# The rows and columns the calls select, and the permutations they apply.
const ROWS = collect(3:3:N_ROWS)
const UNSORTED_ROWS = shuffle(MersenneTwister(2), ROWS)
const COLUMNS = [2, 5, EMPTY_COLUMN, N_COLUMNS]
const GROUPS = [[1, 4], [2], [3, 5, 6, EMPTY_COLUMN], Int[]]
const ROWS_PERMUTATION = shuffle(MersenneTwister(3), 1:N_ROWS)
const COLUMNS_PERMUTATION = shuffle(MersenneTwister(4), 1:N_COLUMNS)

# The inputs of the variant whose sparse indices are of the `index_type`. Every variant holds the same values.
function workload_inputs(index_type::Type{<:Integer})::WorkloadInputs
    matrix = sprand(MersenneTwister(1), Float32, N_ROWS, N_COLUMNS, 0.15)
    matrix[:, EMPTY_COLUMN] .= 0
    dropzeros!(matrix)
    counts = SparseMatrixCSC{UInt32, Int64}(round.(matrix .* 20))
    dropzeros!(counts)
    return WorkloadInputs(
        SparseMatrixCSC{Float32, index_type}(matrix),
        SparseMatrixCSC{UInt32, index_type}(counts),
        SparseVector{Float32, index_type}(matrix[:, 3]),
    )
end

# The sum of each column of the `matrix`, read by a parallel loop over its columns.
function column_sums(matrix::AbstractMatrix{<:Real})::Vector{Float64}
    sums = zeros(Float64, size(matrix, 2))
    parallel_foreach_column_wo_rng(matrix) do _, column_index, column
        sums[column_index] = sum(Float64, column)
        return nothing
    end
    return sums
end

# The sparse matrix that `permute!` fills, given destination buffers of the `matrix`'s index type.
function permuted_matrix(permute!::Function, matrix::SparseMatrixCSC)::SparseMatrixCSC
    index_type = eltype(rowvals(matrix))
    destination_colptr = Vector{index_type}(undef, size(matrix, 2) + 1)
    destination_rowval = Vector{index_type}(undef, nnz(matrix))
    destination_nzval = Vector{eltype(matrix)}(undef, nnz(matrix))
    permute!(destination_colptr, destination_rowval, destination_nzval)
    return SparseMatrixCSC(size(matrix)..., destination_colptr, destination_rowval, destination_nzval)
end

# The values that `gather!` writes into a vector of the selected rows.
function gathered_values(gather!::Function)::Vector{Float32}
    destination = zeros(Float32, length(ROWS))
    gather!(destination)
    return destination
end

# The `vector` written to a new memory-mapped file, synced in the background, read back after the sync.
function synced_vector(vector::AbstractVector{Float32})::Vector{Float32}
    return mktempdir() do directory
        path = joinpath(directory, "vector")
        mapped = Core.invokelatest(mmap_new_file_with_small_pages, path, Vector{Float32}, length(vector))
        copyto!(mapped, vector)
        Core.invokelatest(sync_in_background, path)
        Core.invokelatest(wait_for_background_syncs)
        synced = copy(mapped)
        Core.invokelatest(release_written_files, directory)
        return synced
    end
end

# The cases, each with the calls a user makes. To cover a new case, add a line.
const WORKLOAD_CASES = WorkloadCase[
    # Distributed's `__init__` starts a background task, whose closure compiles when the task first runs. Sleeping lets
    # it run while the package is precompiled, so its compiled code is in this package's cache.
    WorkloadCase("distributed_gc_task", _ -> sleep(0.1), DataType[Int64]),
    WorkloadCase("sync_in_background", inputs -> synced_vector(inputs.vector), DataType[Int64]),
    WorkloadCase("downsample.columns", inputs -> downsample(inputs.counts, 10; dims = 1, rng = Xoshiro(7)), DataType[]),
    WorkloadCase("downsample.rows", inputs -> downsample(inputs.counts, 10; dims = 2, rng = Xoshiro(7)), DataType[]),
    WorkloadCase("downsample.vector", inputs -> downsample(inputs.counts[:, 3], 10; rng = Xoshiro(7)), DataType[]),
    WorkloadCase("round_counts", inputs -> round_counts(inputs.vector .* 3.3f0; rng = Xoshiro(7)), DataType[]),
    WorkloadCase("bestify", inputs -> bestify(inputs.matrix), DataType[]),
    WorkloadCase("copy_array", inputs -> copy_array(inputs.matrix), DataType[]),
    WorkloadCase("copy_array.eltype", inputs -> copy_array(inputs.matrix; eltype = Float64), DataType[]),
    WorkloadCase("copy_array.vector", inputs -> copy_array(inputs.vector), DataType[]),
    WorkloadCase("densify", inputs -> densify(inputs.matrix), DataType[]),
    WorkloadCase("densify.vector", inputs -> densify(inputs.vector), DataType[]),
    WorkloadCase("sparsify", inputs -> sparsify(inputs.matrix), DataType[]),
    WorkloadCase("sparse_matrix_csc", inputs -> sparse_matrix_csc(inputs.matrix), DataType[]),
    WorkloadCase("sparse_matrix_csc.flip", inputs -> sparse_matrix_csc(flip(inputs.matrix)), DataType[]),
    WorkloadCase("sparse_vector", inputs -> sparse_vector(inputs.vector), DataType[]),
    WorkloadCase(
        "sparse_mask_vector",
        inputs -> sparse_mask_vector(N_ROWS, SparseArrays.nonzeroinds(inputs.vector)),
        DataType[],
    ),
    WorkloadCase("similar_array", inputs -> size(similar_array(inputs.matrix)), DataType[]),
    WorkloadCase(
        "embed_sparse_matrix_in_sparse_matrix",
        inputs -> embed_sparse_matrix_in_sparse_matrix(
            inputs.matrix;
            rows_indices = collect(1:2:(2 * N_ROWS)),
            n_rows = 2 * N_ROWS,
            columns_indices = collect(1:N_COLUMNS),
            n_columns = N_COLUMNS + 3,
        ),
        DataType[],
    ),
    WorkloadCase("copy_columns!.dense", inputs -> let
        destination = zeros(Float32, N_ROWS, N_COLUMNS)
        copy_columns!(destination, inputs.matrix)
        destination
    end, DataType[]),
    WorkloadCase("parallel_foreach_column", inputs -> column_sums(inputs.matrix), DataType[]),
    WorkloadCase("parallel_foreach_column.rows", inputs -> column_sums(view(inputs.matrix, ROWS, :)), DataType[]),
    WorkloadCase(
        "parallel_foreach_column.unsorted_rows",
        inputs -> column_sums(view(inputs.matrix, UNSORTED_ROWS, :)),
        DataType[],
    ),
    WorkloadCase("parallel_foreach_column.columns", inputs -> column_sums(view(inputs.matrix, :, COLUMNS)), DataType[]),
    WorkloadCase("parallel_foreach_column.flip", inputs -> column_sums(flip(inputs.matrix)), DataType[]),
    WorkloadCase("parallel_foreach_column.transpose", inputs -> column_sums(transpose(inputs.matrix)), DataType[]),
    WorkloadCase("flipped", inputs -> flipped(inputs.matrix), DataType[]),
    WorkloadCase("flipped.view", inputs -> flipped(view(inputs.matrix, ROWS, COLUMNS)), DataType[]),
    WorkloadCase("relayout", inputs -> relayout(inputs.matrix), DataType[]),
    WorkloadCase("plain_array.view", inputs -> plain_array(view(inputs.matrix, ROWS, COLUMNS)), DataType[]),
    WorkloadCase(
        "permute_sparse_matrix_rows!",
        inputs -> permuted_matrix(inputs.matrix) do destination_colptr, destination_rowval, destination_nzval
            return permute_sparse_matrix_rows!(;
                destination_colptr,
                destination_rowval,
                destination_nzval,
                source = inputs.matrix,
                inverse_rows_permutation = invperm(ROWS_PERMUTATION),
            )
        end,
        DataType[],
    ),
    WorkloadCase(
        "permute_sparse_matrix_columns!",
        inputs -> permuted_matrix(inputs.matrix) do destination_colptr, destination_rowval, destination_nzval
            return permute_sparse_matrix_columns!(;
                destination_colptr,
                destination_rowval,
                destination_nzval,
                source = inputs.matrix,
                columns_permutation = COLUMNS_PERMUTATION,
            )
        end,
        DataType[],
    ),
    WorkloadCase(
        "permute_sparse_matrix_both!",
        inputs -> permuted_matrix(inputs.matrix) do destination_colptr, destination_rowval, destination_nzval
            return permute_sparse_matrix_both!(;
                destination_colptr,
                destination_rowval,
                destination_nzval,
                source = inputs.matrix,
                inverse_rows_permutation = invperm(ROWS_PERMUTATION),
                columns_permutation = COLUMNS_PERMUTATION,
            )
        end,
        DataType[],
    ),
    WorkloadCase(
        "permute_sparse_vector!",
        inputs -> let
            destination_nzind = similar(SparseArrays.nonzeroinds(inputs.vector))
            destination_nzval = similar(nonzeros(inputs.vector))
            permute_sparse_vector!(;
                destination_nzind,
                destination_nzval,
                source = inputs.vector,
                inverse_permutation = invperm(ROWS_PERMUTATION),
            )
            (destination_nzind, destination_nzval)
        end,
        DataType[],
    ),
    WorkloadCase("stored_values_at_rows", inputs -> collect(stored_values_at_rows(inputs.matrix, 3, ROWS)), DataType[]),
    WorkloadCase(
        "stored_values_at_rows.vector",
        inputs -> collect(stored_values_at_rows(inputs.vector, ROWS)),
        DataType[],
    ),
    WorkloadCase(
        "gather_sparse_column!",
        inputs -> gathered_values(destination -> gather_sparse_column!(destination, inputs.matrix, 3, ROWS)),
        DataType[],
    ),
    WorkloadCase(
        "gather_sparse_column!.vector",
        inputs -> gathered_values(destination -> gather_sparse_column!(destination, inputs.vector, ROWS)),
        DataType[],
    ),
    WorkloadCase(
        "gather_sparse_column_at_sorted_rows!",
        inputs -> gathered_values(
            destination -> gather_sparse_column_at_sorted_rows!(destination, inputs.matrix, 3, ROWS),
        ),
        DataType[],
    ),
    WorkloadCase("gathered_rows", inputs -> gathered_rows(inputs.matrix, ROWS), DataType[]),
    WorkloadCase("gathered_rows.unsorted", inputs -> gathered_rows(inputs.matrix, UNSORTED_ROWS), DataType[]),
    WorkloadCase(
        "sum_sparse_columns_per_group!",
        inputs -> let
            destination = zeros(Float32, length(GROUPS), length(ROWS))
            sum_sparse_columns_per_group!(destination, inputs.matrix, ROWS, GROUPS)
            destination
        end,
        DataType[],
    ),
    WorkloadCase("sparse_median", inputs -> sparse_median(inputs.vector), DataType[]),
    WorkloadCase("sparse_quantile", inputs -> sparse_quantile(inputs.vector, 0.3), DataType[]),
    WorkloadCase("sparse_var.vector", inputs -> sparse_var(inputs.vector), DataType[]),
    WorkloadCase("sparse_var.rows", inputs -> sparse_var(inputs.matrix; dims = Rows), DataType[]),
    WorkloadCase("sparse_var.columns", inputs -> sparse_var(inputs.matrix; dims = Columns), DataType[]),
    WorkloadCase("sparse_std.columns", inputs -> sparse_std(inputs.matrix; dims = Columns), DataType[]),
    WorkloadCase(
        "auc_per_category",
        inputs -> auc_per_category(inputs.vector, [isodd(row) ? "odd" : "even" for row in 1:N_ROWS]),
        DataType[],
    ),
    WorkloadCase(
        "zero_cor_between_matrix_columns",
        inputs -> zero_cor_between_matrix_columns(inputs.matrix),
        DataType[],
    ),
    WorkloadCase(
        "zero_cor_between_matrices_columns",
        inputs -> zero_cor_between_matrices_columns(inputs.matrix, inputs.matrix[:, 1:5]),
        DataType[],
    ),
    WorkloadCase(
        "zero_cor_between_vector_and_matrix_columns",
        inputs -> zero_cor_between_vector_and_matrix_columns(inputs.vector, inputs.matrix),
        DataType[],
    ),
    WorkloadCase(
        "zero_cor_between_vectors",
        inputs -> zero_cor_between_vectors(inputs.vector, inputs.matrix[:, 4]),
        DataType[],
    ),
]

# Run each case on each of its workload variants. This runs when the package is precompiled.
function run_workload()::Nothing
    inputs_per_index_type = Dict{DataType, WorkloadInputs}()
    for workload_case in WORKLOAD_CASES
        for index_type in workload_case.workload_index_types
            inputs = get!(() -> workload_inputs(index_type), inputs_per_index_type, index_type)
            workload_case.call(inputs)
        end
    end
    return nothing
end

@compile_workload begin
    run_workload()
end

# Precompiling holds no written file's descriptor, so the `sync_in_background` case spawns no `BackgroundSync` then. The
# compile test runs that case in a fresh process, where it does, so this must match what it runs.
precompile(Tuple{BackgroundSync})

end  # module
