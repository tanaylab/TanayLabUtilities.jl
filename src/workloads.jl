# The cases of the package's calls, each run on variants of its inputs. When the package is precompiled, the workload
# runs each case on its workload variants, the ones real data reaches, so that their first use in a session is fast. The
# compile test runs the same, to check that a session compiles none of them.
module Workloads

using DataStructures
using NamedArrays
using PrecompileTools
using Random
using SparseArrays

using ..Brief
using ..CachedIsPath
using ..Downsample
using ..ExtendedReadWriteLocks
using ..MatrixFormats
using ..MatrixLayouts
using ..MemoryMappings
using ..ParallelLoops
using ..Permute
using ..ReadOnlyArrays
using ..SparseColumns
using ..SparseStatistics
using ..Types
using ..UniqueNames
using ..ZeroCorrelation

import ..MemoryMappings.BackgroundSync

# How a variant wraps its arrays: as they are, read-only, or named over read-only (as `DataAxesFormats` returns them).
@enum WorkloadWrapper PlainWrapper ReadOnlyWrapper NamedWrapper

# A variant of the inputs: their `element_type`, their sparse `index_type` (or `nothing` if they are dense), and their
# `wrapper`.
struct WorkloadVariant
    element_type::Type
    index_type::Maybe{Type}
    wrapper::WorkloadWrapper
end

# A case: its `name`, the `call` to make on the inputs of a variant, which returns what it computed, and the
# `workload_variants` which real data reaches, which the workload runs. A case with none is only run by the tests.
struct WorkloadCase
    name::String
    call::Function
    workload_variants::Vector{WorkloadVariant}
end

# The inputs of the calls in one variant, each in the variant's layout and wrapper: a matrix (with an empty column) and
# a vector of the variant's element type, and counts.
struct WorkloadInputs
    matrix::AbstractMatrix
    counts::AbstractMatrix{UInt32}
    vector::AbstractVector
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

# The inputs of the `variant`. Every variant of an element type holds the same values.
function workload_inputs(variant::WorkloadVariant)::WorkloadInputs
    rng = MersenneTwister(1)
    fractions = sprand(rng, Float32, N_ROWS, N_COLUMNS, 0.15)
    fractions[:, EMPTY_COLUMN] .= 0
    dropzeros!(fractions)
    counts = dropzeros!(round.(UInt32, fractions .* 20))
    matrix = variant_values(variant.element_type, fractions, counts)
    return WorkloadInputs(
        variant_array(variant, matrix),
        variant_array(variant, counts),
        variant_array(variant, matrix[:, 3]),
    )
end

# The values of the `element_type`: the `fractions` for a float, the `counts` above 10 for `Bool`, and otherwise the
# `counts`.
function variant_values(
    element_type::Type,
    fractions::SparseMatrixCSC{Float32},
    counts::SparseMatrixCSC{UInt32},
)::SparseMatrixCSC
    if element_type <: AbstractFloat
        return element_type.(fractions)
    elseif element_type === Bool
        return dropzeros!(counts .> 10)
    else
        return element_type.(counts)
    end
end

# The `array` in the layout and the wrapper of the `variant`.
function variant_array(variant::WorkloadVariant, array::AbstractArray)::AbstractArray
    if variant.index_type === nothing
        laid_out = Array(array)
    elseif array isa AbstractMatrix
        laid_out = SparseMatrixCSC{eltype(array), variant.index_type}(array)
    else
        laid_out = SparseVector{eltype(array), variant.index_type}(array)
    end
    if variant.wrapper == PlainWrapper
        return laid_out
    elseif variant.wrapper == ReadOnlyWrapper
        return Core.invokelatest(read_only_array, laid_out)
    else
        @assert variant.wrapper == NamedWrapper
        if laid_out isa AbstractMatrix
            return NamedArray(
                Core.invokelatest(read_only_array, laid_out),
                (names_dictionary("R", size(laid_out, 1)), names_dictionary("C", size(laid_out, 2))),
                ("rows", "columns"),
            )
        else
            return NamedArray(
                Core.invokelatest(read_only_array, laid_out),
                (names_dictionary("R", length(laid_out)),),
                ("rows",),
            )
        end
    end
end

# The names of the `n_entries` of an axis, each the `prefix` and its index, by their indices, as `DataAxesFormats`
# builds them.
function names_dictionary(prefix::AbstractString, n_entries::Integer)::OrderedDict{String, UInt32}
    return OrderedDict{String, UInt32}("$(prefix)$(index)" => index for index in 1:n_entries)
end

# The name of the `variant`: its element type, its index type or `dense`, and its wrapper, joined by `.`.
function variant_name(variant::WorkloadVariant)::String
    layout = variant.index_type === nothing ? "dense" : string(variant.index_type)
    if variant.wrapper == PlainWrapper
        wrapper = "plain"
    elseif variant.wrapper == ReadOnlyWrapper
        wrapper = "read_only"
    else
        @assert variant.wrapper == NamedWrapper
        wrapper = "named"
    end
    return "$(variant.element_type).$(layout).$(wrapper)"
end

# The workload's element types, those that real data has.
const WORKLOAD_ELEMENT_TYPES = (Bool, UInt32, UInt64, Float32, Float64)

# The workload's sparse index types: `Int64` from SparseArrays, `Int32` from AnnData, and those `indtype_for_size`
# picks.
const WORKLOAD_INDEX_TYPES = (Int64, Int32, UInt16, UInt32, UInt64)

# The variants of each of the `element_types` with each of the `wrappers`: dense if `is_dense`, and sparse with each of
# the workload's index types if `is_sparse`.
function workload_variants(;  # ONLY SEEMS UNTESTED
    element_types::Tuple = WORKLOAD_ELEMENT_TYPES,
    wrappers::Tuple,
    is_dense::Bool,
    is_sparse::Bool,
)::Vector{WorkloadVariant}
    index_types = Any[]
    if is_dense
        push!(index_types, nothing)
    end
    if is_sparse
        append!(index_types, WORKLOAD_INDEX_TYPES)
    end
    return WorkloadVariant[
        WorkloadVariant(element_type, index_type, wrapper) for element_type in element_types for
        index_type in index_types for wrapper in wrappers
    ]
end

# The sum of each column of the `matrix`, read by a parallel loop over its columns.
function column_sums(matrix::AbstractMatrix{<:Real})::Vector{Float64}
    sums = zeros(Float64, size(matrix, 2))
    function sum_column(_, column_index, column)::Nothing
        sums[column_index] = sum(Float64, column)
        return nothing
    end
    Core.invokelatest(parallel_foreach_column_wo_rng, sum_column, matrix)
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

# The columns of the `matrix` copied by `copy_columns!` into a new dense matrix.
function copied_columns(matrix::AbstractMatrix{T})::Matrix{T} where {T}
    destination = zeros(T, size(matrix))
    Core.invokelatest(copy_columns!, destination, matrix)
    return destination
end

# The median of a copy of the `vector` by `sparse_quantile!`, with some implicit zeros, as a `Median` reduction asks.
function copied_quantile(vector::AbstractVector{<:Real})::Float64
    return Core.invokelatest(sparse_quantile!, copy(vector), 0.5; n_implicit_zero = 3)
end

# The median of a view of a copy of the `vector` by `sparse_quantile!`, as a reduction inside a parallel loop asks.
function copied_view_quantile(vector::AbstractVector{<:Real})::Float64
    return Core.invokelatest(sparse_quantile!, view(copy(vector), 2:N_ROWS), 0.5; n_implicit_zero = 3)
end

# The `matrix` relaid out by `relayout!` into a plain matrix of its flipped layout, as a format writes a relayout.
function relaid_out(matrix::AbstractMatrix)::AbstractMatrix
    destination = Core.invokelatest(flipped, Core.invokelatest(plain_array, matrix))
    Core.invokelatest(relayout!, Core.invokelatest(flip, destination), matrix)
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

# An array of the `ArrayT` and `dims` memory-mapped from a file of zeros by its path, as a format maps a stored
# property. If `dims` is `nothing`, the array is the whole file, of `N_ROWS` elements.
function mapped_file_array(
    ::Type{ArrayT},
    dims::Maybe{Union{Integer, Tuple{Vararg{Integer}}}},
)::ArrayT where {T, ArrayT <: Array{T}}
    return mktempdir() do directory
        path = joinpath(directory, "array")
        write(path, zeros(UInt8, (dims === nothing ? N_ROWS : prod(dims)) * sizeof(T)))
        if dims === nothing
            mapped = Core.invokelatest(mmap_with_small_pages, path, ArrayT; mode = "r")::ArrayT
        else
            mapped = Core.invokelatest(mmap_with_small_pages, path, ArrayT, dims; mode = "r")::ArrayT
        end
        return copy(mapped)
    end
end

# An array of the `ArrayT` and `dims` memory-mapped from an open stream of a file of zeros, starting `offset` bytes into
# it (if not `nothing`), as a format maps part of an open file.
function mapped_stream_array(
    ::Type{ArrayT},
    dims::Union{Integer, Tuple{Vararg{Integer}}},
    offset::Maybe{Integer},
)::ArrayT where {T, ArrayT <: Array{T}}
    return mktempdir() do directory
        path = joinpath(directory, "array")
        write(path, zeros(UInt8, something(offset, 0) + prod(dims) * sizeof(T)))
        return open(path, "r") do io
            if offset === nothing
                mapped = Core.invokelatest(mmap_with_small_pages, io, ArrayT, dims)::ArrayT
            else
                mapped = Core.invokelatest(mmap_with_small_pages, io, ArrayT, dims, offset)::ArrayT
            end
            return copy(mapped)
        end
    end
end

# The cases, each with the calls a user makes. To cover a new case, add a line.
const WORKLOAD_CASES = WorkloadCase[
    # Distributed's `__init__` starts a background task, whose closure compiles when the task first runs. Sleeping lets
    # it run while the package is precompiled, so its compiled code is in this package's cache.
    WorkloadCase("distributed_gc_task", _ -> sleep(0.1), [WorkloadVariant(Float32, Int64, PlainWrapper)]),
    WorkloadCase(
        "sync_in_background",
        inputs -> synced_vector(inputs.vector),
        [WorkloadVariant(Float32, Int64, PlainWrapper)],
    ),
    WorkloadCase(
        "downsample.rows",
        inputs -> let rng = Xoshiro(7)
            Core.invokelatest(downsample, inputs.counts, 10; dims = 2, rng)
        end,
        WorkloadVariant[],
    ),
    WorkloadCase(
        "downsample.vector",
        inputs -> let rng = Xoshiro(7)
            Core.invokelatest(downsample, inputs.counts[:, 3], 10; rng)
        end,
        WorkloadVariant[],
    ),
    WorkloadCase(
        "round_counts",
        inputs -> let rng = Xoshiro(7)
            Core.invokelatest(round_counts, inputs.vector .* 3.3f0; rng)
        end,
        WorkloadVariant[],
    ),
    WorkloadCase(
        "bestify",
        inputs -> Core.invokelatest(bestify, inputs.matrix),
        vcat(
            workload_variants(;
                element_types = (Float32, UInt32, Bool),
                wrappers = (PlainWrapper,),
                is_dense = true,
                is_sparse = false,
            ),
            workload_variants(;
                element_types = (UInt32, UInt64),
                wrappers = (ReadOnlyWrapper,),
                is_dense = true,
                is_sparse = false,
            ),
        ),
    ),
    WorkloadCase(
        "bestify.keywords",
        inputs -> Core.invokelatest(
            bestify,
            inputs.matrix;
            min_sparse_saving_fraction = 0.25,
            eltype = eltype(inputs.matrix),
        ),
        workload_variants(; wrappers = (NamedWrapper,), is_dense = true, is_sparse = true),
    ),
    WorkloadCase(
        "bestify.vector",
        inputs -> Core.invokelatest(bestify, inputs.vector),
        workload_variants(;
            element_types = (Float32, Bool),
            wrappers = (PlainWrapper,),
            is_dense = true,
            is_sparse = false,
        ),
    ),
    WorkloadCase(
        "bestify.vector.keywords",
        inputs -> Core.invokelatest(
            bestify,
            inputs.vector;
            min_sparse_saving_fraction = 0.25,
            eltype = eltype(inputs.vector),
        ),
        workload_variants(; wrappers = (NamedWrapper,), is_dense = true, is_sparse = true),
    ),
    WorkloadCase("copy_array", inputs -> Core.invokelatest(copy_array, inputs.matrix), WorkloadVariant[]),
    WorkloadCase(
        "copy_array.eltype",
        inputs -> Core.invokelatest(copy_array, inputs.matrix; eltype = Float64),
        WorkloadVariant[],
    ),
    WorkloadCase(
        "copy_array.vector",
        inputs -> Core.invokelatest(copy_array, inputs.vector),
        workload_variants(; wrappers = (PlainWrapper,), is_dense = true, is_sparse = true),
    ),
    WorkloadCase(
        "densify",
        inputs -> Core.invokelatest(densify, inputs.matrix),
        workload_variants(;
            element_types = (Float32, UInt32, Bool),
            wrappers = (PlainWrapper, ReadOnlyWrapper, NamedWrapper),
            is_dense = false,
            is_sparse = true,
        ),
    ),
    WorkloadCase(
        "densify.vector",
        inputs -> Core.invokelatest(densify, inputs.vector),
        workload_variants(;
            element_types = (Float32, UInt32, Bool),
            wrappers = (PlainWrapper, ReadOnlyWrapper, NamedWrapper),
            is_dense = false,
            is_sparse = true,
        ),
    ),
    WorkloadCase(
        "densify.eltype",
        inputs -> Core.invokelatest(densify, inputs.matrix; eltype = eltype(inputs.matrix)),
        workload_variants(;
            element_types = (Float32, UInt32),
            wrappers = (PlainWrapper,),
            is_dense = false,
            is_sparse = true,
        ),
    ),
    WorkloadCase(
        "plain_array",
        inputs -> Core.invokelatest(plain_array, inputs.matrix),
        vcat(
            workload_variants(; wrappers = (ReadOnlyWrapper, NamedWrapper), is_dense = true, is_sparse = true),
            workload_variants(;
                element_types = (Float32, UInt32),
                wrappers = (PlainWrapper,),
                is_dense = true,
                is_sparse = false,
            ),
        ),
    ),
    WorkloadCase(
        "plain_array.vector",
        inputs -> Core.invokelatest(plain_array, inputs.vector),
        vcat(
            workload_variants(; wrappers = (ReadOnlyWrapper, NamedWrapper), is_dense = true, is_sparse = true),
            workload_variants(;
                element_types = (Float32, UInt32),
                wrappers = (PlainWrapper,),
                is_dense = true,
                is_sparse = false,
            ),
        ),
    ),
    WorkloadCase(
        "read_only_array",
        inputs -> Core.invokelatest(read_only_array, inputs.matrix),
        workload_variants(;
            wrappers = (PlainWrapper, ReadOnlyWrapper, NamedWrapper),
            is_dense = true,
            is_sparse = true,
        ),
    ),
    WorkloadCase(
        "read_only_array.vector",
        inputs -> Core.invokelatest(read_only_array, inputs.vector),
        workload_variants(;
            wrappers = (PlainWrapper, ReadOnlyWrapper, NamedWrapper),
            is_dense = true,
            is_sparse = true,
        ),
    ),
    WorkloadCase("sparsify", inputs -> Core.invokelatest(sparsify, inputs.matrix), WorkloadVariant[]),
    WorkloadCase(
        "sparse_matrix_csc",
        inputs -> Core.invokelatest(sparse_matrix_csc, inputs.matrix),
        vcat(
            workload_variants(; wrappers = (ReadOnlyWrapper,), is_dense = false, is_sparse = true),
            workload_variants(; wrappers = (PlainWrapper,), is_dense = true, is_sparse = false),
        ),
    ),
    WorkloadCase(
        "sparse_matrix_csc.flip",
        inputs -> Core.invokelatest(sparse_matrix_csc, Core.invokelatest(flip, inputs.matrix)),
        WorkloadVariant[],
    ),
    WorkloadCase(
        "sparse_vector",
        inputs -> Core.invokelatest(sparse_vector, inputs.vector),
        workload_variants(; wrappers = (PlainWrapper,), is_dense = true, is_sparse = false),
    ),
    WorkloadCase(
        "sparse_mask_vector",
        inputs -> Core.invokelatest(sparse_mask_vector, N_ROWS, SparseArrays.nonzeroinds(inputs.vector)),
        WorkloadVariant[],
    ),
    WorkloadCase("similar_array", inputs -> size(Core.invokelatest(similar_array, inputs.matrix)), WorkloadVariant[]),
    WorkloadCase(
        "embed_sparse_matrix_in_sparse_matrix",
        inputs -> Core.invokelatest(
            embed_sparse_matrix_in_sparse_matrix,
            inputs.matrix;
            rows_indices = collect(1:2:(2 * N_ROWS)),
            n_rows = 2 * N_ROWS,
            columns_indices = collect(1:N_COLUMNS),
            n_columns = N_COLUMNS + 3,
        ),
        workload_variants(; wrappers = (PlainWrapper,), is_dense = false, is_sparse = true),
    ),
    WorkloadCase(
        "embed_dense_matrix_in_sparse_matrix",
        inputs -> Core.invokelatest(
            embed_dense_matrix_in_sparse_matrix,
            inputs.matrix;
            rows_indices = collect(1:2:(2 * N_ROWS)),
            n_rows = 2 * N_ROWS,
            columns_indices = collect(1:N_COLUMNS),
            n_columns = N_COLUMNS + 3,
        ),
        workload_variants(; wrappers = (PlainWrapper,), is_dense = true, is_sparse = false),
    ),
    WorkloadCase(
        "copy_columns!.dense",
        inputs -> copied_columns(inputs.matrix),
        workload_variants(;
            wrappers = (PlainWrapper, ReadOnlyWrapper, NamedWrapper),
            is_dense = false,
            is_sparse = true,
        ),
    ),
    WorkloadCase("parallel_foreach_column", inputs -> column_sums(inputs.matrix), WorkloadVariant[]),
    WorkloadCase(
        "parallel_foreach_column.rows",
        inputs -> column_sums(view(inputs.matrix, ROWS, :)),
        WorkloadVariant[],
    ),
    WorkloadCase(
        "parallel_foreach_column.unsorted_rows",
        inputs -> column_sums(view(inputs.matrix, UNSORTED_ROWS, :)),
        WorkloadVariant[],
    ),
    WorkloadCase(
        "parallel_foreach_column.columns",
        inputs -> column_sums(view(inputs.matrix, :, COLUMNS)),
        WorkloadVariant[],
    ),
    WorkloadCase(
        "flipped",
        inputs -> Core.invokelatest(flipped, inputs.matrix),
        vcat(
            workload_variants(; wrappers = (ReadOnlyWrapper, NamedWrapper), is_dense = true, is_sparse = true),
            workload_variants(;
                element_types = (Float32,),
                wrappers = (PlainWrapper,),
                is_dense = true,
                is_sparse = false,
            ),
        ),
    ),
    WorkloadCase(
        "flip",
        inputs -> Core.invokelatest(flip, inputs.matrix),
        workload_variants(; wrappers = (PlainWrapper,), is_dense = true, is_sparse = true),
    ),
    WorkloadCase(
        "relayout!",
        inputs -> relaid_out(inputs.matrix),
        vcat(
            workload_variants(; wrappers = (PlainWrapper, ReadOnlyWrapper), is_dense = false, is_sparse = true),
            workload_variants(; wrappers = (PlainWrapper,), is_dense = true, is_sparse = false),
        ),
    ),
    WorkloadCase(
        "flipped.view",
        inputs -> Core.invokelatest(flipped, view(inputs.matrix, ROWS, COLUMNS)),
        WorkloadVariant[],
    ),
    WorkloadCase("relayout", inputs -> Core.invokelatest(relayout, inputs.matrix), WorkloadVariant[]),
    WorkloadCase(
        "plain_array.view",
        inputs -> Core.invokelatest(plain_array, view(inputs.matrix, ROWS, COLUMNS)),
        WorkloadVariant[],
    ),
    WorkloadCase(
        "permute_sparse_matrix_rows!",
        inputs -> permuted_matrix(inputs.matrix) do destination_colptr, destination_rowval, destination_nzval
            return Core.invokelatest(
                permute_sparse_matrix_rows!;
                destination_colptr,
                destination_rowval,
                destination_nzval,
                source = inputs.matrix,
                inverse_rows_permutation = invperm(ROWS_PERMUTATION),
            )
        end,
        WorkloadVariant[],
    ),
    WorkloadCase(
        "permute_sparse_matrix_columns!",
        inputs -> permuted_matrix(inputs.matrix) do destination_colptr, destination_rowval, destination_nzval
            return Core.invokelatest(
                permute_sparse_matrix_columns!;
                destination_colptr,
                destination_rowval,
                destination_nzval,
                source = inputs.matrix,
                columns_permutation = COLUMNS_PERMUTATION,
            )
        end,
        WorkloadVariant[],
    ),
    WorkloadCase(
        "permute_sparse_matrix_both!",
        inputs -> permuted_matrix(inputs.matrix) do destination_colptr, destination_rowval, destination_nzval
            return Core.invokelatest(
                permute_sparse_matrix_both!;
                destination_colptr,
                destination_rowval,
                destination_nzval,
                source = inputs.matrix,
                inverse_rows_permutation = invperm(ROWS_PERMUTATION),
                columns_permutation = COLUMNS_PERMUTATION,
            )
        end,
        WorkloadVariant[],
    ),
    WorkloadCase(
        "permute_sparse_vector!",
        inputs -> let
            destination_nzind = similar(SparseArrays.nonzeroinds(inputs.vector))
            destination_nzval = similar(nonzeros(inputs.vector))
            Core.invokelatest(
                permute_sparse_vector!;
                destination_nzind,
                destination_nzval,
                source = inputs.vector,
                inverse_permutation = invperm(ROWS_PERMUTATION),
            )
            (destination_nzind, destination_nzval)
        end,
        WorkloadVariant[],
    ),
    WorkloadCase(
        "stored_values_at_rows",
        inputs -> collect(Core.invokelatest(stored_values_at_rows, inputs.matrix, 3, ROWS)),
        WorkloadVariant[],
    ),
    WorkloadCase(
        "stored_values_at_rows.vector",
        inputs -> collect(Core.invokelatest(stored_values_at_rows, inputs.vector, ROWS)),
        WorkloadVariant[],
    ),
    WorkloadCase(
        "gather_sparse_column!",
        inputs -> gathered_values(
            destination -> Core.invokelatest(gather_sparse_column!, destination, inputs.matrix, 3, ROWS),
        ),
        WorkloadVariant[],
    ),
    WorkloadCase(
        "gather_sparse_column!.vector",
        inputs -> gathered_values(
            destination -> Core.invokelatest(gather_sparse_column!, destination, inputs.vector, ROWS),
        ),
        WorkloadVariant[],
    ),
    WorkloadCase(
        "gather_sparse_column_at_sorted_rows!",
        inputs -> gathered_values(
            destination ->
                Core.invokelatest(gather_sparse_column_at_sorted_rows!, destination, inputs.matrix, 3, ROWS),
        ),
        WorkloadVariant[],
    ),
    WorkloadCase(
        "gathered_rows",
        inputs -> Core.invokelatest(gathered_rows, inputs.matrix, UInt32.(ROWS)),
        workload_variants(; wrappers = (ReadOnlyWrapper,), is_dense = true, is_sparse = true),
    ),
    WorkloadCase(
        "gathered_rows.int64_rows",
        inputs -> Core.invokelatest(gathered_rows, inputs.matrix, ROWS),
        workload_variants(; wrappers = (PlainWrapper, ReadOnlyWrapper), is_dense = true, is_sparse = true),
    ),
    WorkloadCase(
        "gathered_rows.unsorted",
        inputs -> Core.invokelatest(gathered_rows, inputs.matrix, UNSORTED_ROWS),
        WorkloadVariant[],
    ),
    WorkloadCase(
        "sum_sparse_columns_per_group!",
        inputs -> let
            destination = zeros(Float32, length(GROUPS), length(ROWS))
            Core.invokelatest(sum_sparse_columns_per_group!, destination, inputs.matrix, ROWS, GROUPS)
            destination
        end,
        WorkloadVariant[],
    ),
    WorkloadCase("sparse_median", inputs -> Core.invokelatest(sparse_median, inputs.vector), WorkloadVariant[]),
    WorkloadCase(
        "sparse_quantile",
        inputs -> Core.invokelatest(sparse_quantile, inputs.vector, 0.3),
        WorkloadVariant[],
    ),
    WorkloadCase(
        "sparse_quantile!",
        inputs -> copied_quantile(inputs.vector),
        workload_variants(; wrappers = (PlainWrapper,), is_dense = true, is_sparse = false),
    ),
    WorkloadCase(
        "sparse_quantile!.view",
        inputs -> copied_view_quantile(inputs.vector),
        workload_variants(; wrappers = (PlainWrapper,), is_dense = true, is_sparse = false),
    ),
    WorkloadCase("sparse_var.vector", inputs -> Core.invokelatest(sparse_var, inputs.vector), WorkloadVariant[]),
    WorkloadCase(
        "sparse_var.rows",
        inputs -> Core.invokelatest(sparse_var, inputs.matrix; dims = Rows),
        WorkloadVariant[],
    ),
    WorkloadCase(
        "auc_per_category",
        inputs -> Core.invokelatest(
            auc_per_category,
            inputs.vector,
            String[isodd(row) ? "odd" : "even" for row in 1:N_ROWS],
        ),
        WorkloadVariant[],
    ),
    WorkloadCase(
        "zero_cor_between_matrix_columns",
        inputs -> Core.invokelatest(zero_cor_between_matrix_columns, inputs.matrix),
        WorkloadVariant[],
    ),
    WorkloadCase(
        "zero_cor_between_matrices_columns",
        inputs -> Core.invokelatest(zero_cor_between_matrices_columns, inputs.matrix, inputs.matrix[:, 1:5]),
        WorkloadVariant[],
    ),
    WorkloadCase(
        "zero_cor_between_vector_and_matrix_columns",
        inputs -> Core.invokelatest(zero_cor_between_vector_and_matrix_columns, inputs.vector, inputs.matrix),
        WorkloadVariant[],
    ),
    WorkloadCase(
        "zero_cor_between_vectors",
        inputs -> Core.invokelatest(zero_cor_between_vectors, inputs.vector, inputs.matrix[:, 4]),
        WorkloadVariant[],
    ),
    WorkloadCase(
        "cached_ispath",
        _ -> Core.invokelatest(cached_ispath, tempdir()),
        [WorkloadVariant(Float32, Int64, PlainWrapper)],
    ),
    WorkloadCase(
        "mmap_with_small_pages",
        inputs -> mapped_file_array(Vector{eltype(inputs.vector)}, N_ROWS),
        workload_variants(; wrappers = (PlainWrapper,), is_dense = true, is_sparse = false),
    ),
    WorkloadCase(
        "mmap_with_small_pages.matrix",
        inputs -> mapped_file_array(Matrix{eltype(inputs.matrix)}, (N_ROWS, N_COLUMNS)),
        workload_variants(; wrappers = (PlainWrapper,), is_dense = true, is_sparse = false),
    ),
    WorkloadCase(
        "mmap_with_small_pages.bytes",
        _ -> mapped_file_array(Vector{UInt8}, N_ROWS),
        [WorkloadVariant(Float32, Int64, PlainWrapper)],
    ),
    WorkloadCase(
        "mmap_with_small_pages.whole",
        _ -> mapped_file_array(Vector{UInt8}, nothing),
        [WorkloadVariant(Float32, Int64, PlainWrapper)],
    ),
    WorkloadCase(
        "mmap_with_small_pages.stream",
        _ -> mapped_stream_array(Vector{UInt8}, N_ROWS, nothing),
        [WorkloadVariant(Float32, Int64, PlainWrapper)],
    ),
    WorkloadCase(
        "mmap_with_small_pages.stream_offset",
        inputs -> mapped_stream_array(Vector{eltype(inputs.vector)}, (N_ROWS,), UInt64(8)),
        workload_variants(; wrappers = (PlainWrapper,), is_dense = true, is_sparse = false),
    ),
    WorkloadCase(
        "mmap_with_small_pages.stream_offset.matrix",
        inputs -> mapped_stream_array(Matrix{eltype(inputs.matrix)}, (N_ROWS, N_COLUMNS), UInt64(8)),
        workload_variants(; wrappers = (PlainWrapper,), is_dense = true, is_sparse = false),
    ),
    WorkloadCase(
        "reinterpreted_array",
        inputs -> Core.invokelatest(
            reinterpreted_array,
            eltype(inputs.vector),
            Vector{UInt8}(undef, 8 * N_ROWS * N_COLUMNS),
            N_ROWS,
        ),
        workload_variants(; wrappers = (PlainWrapper,), is_dense = true, is_sparse = false),
    ),
    WorkloadCase(
        "reinterpreted_array.matrix",
        inputs -> Core.invokelatest(
            reinterpreted_array,
            eltype(inputs.matrix),
            Vector{UInt8}(undef, 8 * N_ROWS * N_COLUMNS),
            (N_ROWS, N_COLUMNS),
        ),
        workload_variants(; wrappers = (PlainWrapper,), is_dense = true, is_sparse = false),
    ),
    WorkloadCase(
        "reinterpreted_array.indices",
        inputs -> Core.invokelatest(
            reinterpreted_array,
            SparseArrays.indtype(inputs.matrix),
            Vector{UInt8}(undef, 8 * N_ROWS * N_COLUMNS),
            N_ROWS,
        ),
        workload_variants(; element_types = (Float32,), wrappers = (PlainWrapper,), is_dense = false, is_sparse = true),
    ),
    WorkloadCase(
        "reinterpreted_array.offset",
        inputs -> Core.invokelatest(
            reinterpreted_array,
            eltype(inputs.vector),
            Vector{UInt8}(undef, 8 * (N_ROWS + 1) * N_COLUMNS),
            N_ROWS;
            offset = UInt64(8),
        ),
        workload_variants(; wrappers = (PlainWrapper,), is_dense = true, is_sparse = false),
    ),
    WorkloadCase(
        "reinterpreted_array.offset.matrix",
        inputs -> Core.invokelatest(
            reinterpreted_array,
            eltype(inputs.matrix),
            Vector{UInt8}(undef, 8 * (N_ROWS + 1) * N_COLUMNS),
            (N_ROWS, N_COLUMNS);
            offset = UInt64(8),
        ),
        workload_variants(; wrappers = (PlainWrapper,), is_dense = true, is_sparse = false),
    ),
    WorkloadCase(
        "reinterpreted_array.bytes",
        _ -> Core.invokelatest(reinterpreted_array, UInt8, Vector{UInt8}(undef, 2 * N_ROWS), N_ROWS; offset = 1),
        [WorkloadVariant(Float32, Int64, PlainWrapper)],
    ),
    WorkloadCase(
        "reinterpreted_array.view",
        _ ->
            Core.invokelatest(reinterpreted_array, UInt8, view(Vector{UInt8}(undef, 2 * N_ROWS), 1:N_ROWS), N_ROWS),
        [WorkloadVariant(Float32, Int64, PlainWrapper)],
    ),
    WorkloadCase(
        "unique_name",
        _ -> Core.invokelatest(unique_name, "workload"),
        [WorkloadVariant(Float32, Int64, PlainWrapper)],
    ),
    WorkloadCase(
        "unique_name.separator",
        _ -> Core.invokelatest(unique_name, "workload", ";#"),
        [WorkloadVariant(Float32, Int64, PlainWrapper)],
    ),
    WorkloadCase(
        "ExtendedReadWriteLock",
        _ -> let
            read_write_lock = Core.invokelatest(ExtendedReadWriteLock)
            (
                Core.invokelatest(has_read_lock, read_write_lock; read_only = true),
                Core.invokelatest(has_write_lock, read_write_lock),
            )
        end,
        [WorkloadVariant(Float32, Int64, PlainWrapper)],
    ),
    WorkloadCase(
        "canonical_array",
        inputs -> Core.invokelatest(canonical_array, inputs.matrix),
        workload_variants(; wrappers = (ReadOnlyWrapper,), is_dense = true, is_sparse = true),
    ),
    WorkloadCase(
        "canonical_array.vector",
        inputs -> Core.invokelatest(canonical_array, inputs.vector),
        workload_variants(; wrappers = (PlainWrapper, ReadOnlyWrapper), is_dense = true, is_sparse = false),
    ),
    WorkloadCase(
        "major_axis",
        inputs -> Core.invokelatest(major_axis, inputs.matrix),
        workload_variants(; wrappers = (NamedWrapper,), is_dense = true, is_sparse = true),
    ),
    WorkloadCase(
        "require_major_axis",
        inputs -> Core.invokelatest(require_major_axis, inputs.matrix),
        workload_variants(; wrappers = (NamedWrapper,), is_dense = true, is_sparse = true),
    ),
    WorkloadCase(
        "column_scratch",
        inputs -> Core.invokelatest(column_scratch, inputs.matrix),
        workload_variants(; wrappers = (ReadOnlyWrapper,), is_dense = true, is_sparse = true),
    ),
    WorkloadCase(
        "read_column",
        inputs -> Core.invokelatest(
            with_column_reader_per_worker,
            reader_per_worker -> Core.invokelatest(read_column, first(reader_per_worker), 1),
            inputs.matrix;
            n_positions = N_COLUMNS,
        ),
        workload_variants(; wrappers = (ReadOnlyWrapper,), is_dense = true, is_sparse = true),
    ),
    WorkloadCase(
        "undef_vectors_per_worker",
        inputs -> Core.invokelatest(undef_vectors_per_worker, eltype(inputs.vector), N_ROWS, 2),
        workload_variants(;
            element_types = (Float32, Float64),
            wrappers = (PlainWrapper,),
            is_dense = true,
            is_sparse = false,
        ),
    ),
    WorkloadCase(
        "undef_vectors_per_worker.int",
        _ -> Core.invokelatest(undef_vectors_per_worker, Int, N_ROWS, 2),
        [WorkloadVariant(Float32, Int64, PlainWrapper)],
    ),
    WorkloadCase(
        "filled_vectors_per_worker",
        _ -> Core.invokelatest(filled_vectors_per_worker, 0, N_ROWS, 2),
        [WorkloadVariant(Float32, Int64, PlainWrapper)],
    ),
    WorkloadCase(
        "DebugProgress",
        _ -> Core.invokelatest(DebugProgress, N_ROWS; group = :daf_loops, desc = "workload"),
        [WorkloadVariant(Float32, Int64, PlainWrapper)],
    ),
    WorkloadCase(
        "is_read_only_array",
        inputs -> Core.invokelatest(is_read_only_array, inputs.matrix),
        workload_variants(; wrappers = (PlainWrapper, ReadOnlyWrapper), is_dense = true, is_sparse = true),
    ),
    WorkloadCase(
        "is_read_only_array.vector",
        inputs -> Core.invokelatest(is_read_only_array, inputs.vector),
        workload_variants(; wrappers = (PlainWrapper, ReadOnlyWrapper), is_dense = true, is_sparse = false),
    ),
    WorkloadCase(
        "is_contiguous_array",
        inputs -> Core.invokelatest(
            matrix -> Core.invokelatest(is_contiguous_array, view(matrix, 1:2, 1:3)),
            inputs.matrix,
        ),
        workload_variants(; wrappers = (PlainWrapper,), is_dense = true, is_sparse = false),
    ),
    WorkloadCase(
        "is_contiguous_array.one_to",
        inputs -> Core.invokelatest(
            matrix -> Core.invokelatest(is_contiguous_array, view(matrix, Base.OneTo(2), Base.OneTo(3))),
            inputs.matrix,
        ),
        workload_variants(; wrappers = (PlainWrapper,), is_dense = true, is_sparse = false),
    ),
    WorkloadCase(
        "nzval",
        inputs -> Core.invokelatest(nzval, inputs.vector),
        workload_variants(; wrappers = (PlainWrapper,), is_dense = false, is_sparse = true),
    ),
    WorkloadCase(
        "delimited_number",
        _ -> Core.invokelatest(delimited_number, N_ROWS),
        [WorkloadVariant(Float32, Int64, PlainWrapper)],
    ),
    WorkloadCase(
        "percent",
        _ -> Core.invokelatest(percent, N_ROWS, N_ROWS * N_COLUMNS),
        [WorkloadVariant(Float32, Int64, PlainWrapper)],
    ),
    WorkloadCase(
        "brief",
        inputs -> Core.invokelatest(vector -> Core.invokelatest(brief, first(vector)), inputs.vector),
        workload_variants(; wrappers = (PlainWrapper,), is_dense = true, is_sparse = false),
    ),
    WorkloadCase(
        "brief.string",
        _ -> Core.invokelatest(brief, "workload"),
        [WorkloadVariant(Float32, Int64, PlainWrapper)],
    ),
]

# Run each case on each of its workload variants. This runs when the package is precompiled.
function run_workload()::Nothing
    inputs_per_variant = Dict{WorkloadVariant, WorkloadInputs}()
    for workload_case in WORKLOAD_CASES
        for variant in workload_case.workload_variants
            inputs = get!(() -> workload_inputs(variant), inputs_per_variant, variant)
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
