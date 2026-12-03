"""
Read the values of some of the rows of the columns of a `SparseMatrixCSC`.

Reading `matrix[row, column]` for many rows costs a binary search per row, while walking a whole column visits every
stored value of the column, wanted or not. The functions here take the wanted rows as a sorted vector of row indices,
and merge it with the sorted rows of each column. The merge gallops forward in whichever of the two is behind. This
costs about `m * log(M / m)`, where `m` is the smaller and `M` is the larger of the number of wanted rows and the number
of stored values in the column. So few wanted rows cost about a binary search each, and so do few stored values.

The position of a wanted row is its index in the vector of wanted rows. Callers use it to index their own buffers.

These functions take a plain `SparseMatrixCSC` and a column index. A caller with a lazy matrix converts it once, outside
its loop, using `plain_array` for all of it or `matrix[:, columns]` for a few of its columns. Most of them also take a
single sparse column (a `SparseVector`, or a view of a column of a `SparseMatrixCSC`), such as the columns
[`parallel_foreach_column_wo_rng`](@ref TanayLabUtilities.ParallelLoops.parallel_foreach_column_wo_rng) gives, which
reads a lazy matrix one column at a time. [`gathered_rows`](@ref) uses it to read some of the rows of all the columns.
"""
module SparseColumns

export gather_sparse_column!
export gather_sparse_column_at_sorted_rows!
export gathered_rows
export stored_values_at_rows
export sum_sparse_columns_per_group!

using ..MatrixFormats
using ..ParallelLoops
using ..Types
using Base.Threads
using SparseArrays

import SparseArrays.SparseVectorUnion

"""
    stored_values_at_rows(
        matrix::SparseMatrixCSC,
        column_index::Integer,
        row_indices::AbstractVector{<:Integer},
    )

    stored_values_at_rows(
        column::SparseArrays.SparseVectorUnion,
        row_indices::AbstractVector{<:Integer},
    )

Iterate on the stored values of one column of a sparse `matrix`, or of a sparse `column` (a `SparseVector`, or a view
of a column of a `SparseMatrixCSC`), in some of its rows. The wanted `row_indices` must be sorted, and may repeat. This
yields `(position, value)` for each wanted row that has a stored value, where `position` is the index of the row in
`row_indices`. Wanted rows that have no stored value (that is, are zero) are skipped.

```jldoctest
using SparseArrays
using TanayLabUtilities.SparseColumns

matrix = sparse([0 1; 2 0; 3 4; 0 5])

@assert collect(stored_values_at_rows(matrix, 1, [1, 3, 4])) == [(2, 3)]
@assert collect(stored_values_at_rows(matrix, 2, [1, 3, 4])) == [(1, 1), (2, 4), (3, 5)]
@assert collect(stored_values_at_rows(view(matrix, :, 2), [1, 3, 4])) == [(1, 1), (2, 4), (3, 5)]
@assert collect(stored_values_at_rows(matrix, 2, [1, 1, 4])) == [(1, 1), (2, 1), (3, 5)]

# output

```
"""
function stored_values_at_rows(
    matrix::SparseMatrixCSC,
    column_index::Integer,
    row_indices::AbstractVector{<:Integer},
)::StoredValuesAtRows
    @assert issorted(row_indices) "row indices are not sorted"
    return stored_values_at_sorted_rows(matrix, column_index, row_indices)
end

function stored_values_at_rows(column::SparseVectorUnion, row_indices::AbstractVector{<:Integer})::StoredValuesAtRows
    @assert issorted(row_indices) "row indices are not sorted"
    return stored_values_at_sorted_rows(column, row_indices)
end

# Like `stored_values_at_rows`, for a caller that checked once that the `row_indices` are sorted. Checking them for each
# column would read all of them for each column.
function stored_values_at_sorted_rows(
    matrix::SparseMatrixCSC,
    column_index::Integer,
    row_indices::AbstractVector{<:Integer},
)::StoredValuesAtRows
    return StoredValuesAtRows(
        rowvals(matrix),
        nonzeros(matrix),
        UnitRange{Int}(nzrange(matrix, column_index)),
        row_indices,
    )
end

function stored_values_at_sorted_rows(
    column::SparseVectorUnion,
    row_indices::AbstractVector{<:Integer},
)::StoredValuesAtRows
    return StoredValuesAtRows(SparseArrays.nonzeroinds(column), nonzeros(column), 1:Int(nnz(column)), row_indices)
end

struct StoredValuesAtRows{T, I <: AbstractVector{<:Integer}, V <: AbstractVector{T}, R <: AbstractVector{<:Integer}}
    row_index_per_stored::I
    value_per_stored::V
    stored_indices::UnitRange{Int}
    row_indices::R
end

Base.IteratorSize(::Type{<:StoredValuesAtRows}) = Base.SizeUnknown()

function Base.eltype(::Type{<:StoredValuesAtRows{T}}) where {T}  # ONLY SEEMS UNTESTED
    return Tuple{Int, T}
end

function Base.iterate(
    iterator::StoredValuesAtRows{T},
    state::Tuple{Int, Int} = (1, first(iterator.stored_indices)),
)::Union{Nothing, Tuple{Tuple{Int, T}, Tuple{Int, Int}}} where {T}
    position, stored_index = state
    row_indices = iterator.row_indices
    n_wanted = length(row_indices)
    row_index_per_stored = iterator.row_index_per_stored
    last_stored_index = last(iterator.stored_indices)
    @inbounds while position <= n_wanted && stored_index <= last_stored_index
        row_index = row_indices[position]
        stored_index = first_index_at_or_after(row_index_per_stored, stored_index, last_stored_index, row_index)
        if stored_index > last_stored_index
            break
        end
        stored_row_index = row_index_per_stored[stored_index]
        if stored_row_index == row_index
            # The stored index stays, so a repeated wanted row matches the same stored value.
            return ((position, iterator.value_per_stored[stored_index]), (position + 1, stored_index))
        end
        position = first_index_at_or_after(row_indices, position, n_wanted, stored_row_index)
    end
    return nothing
end

# The first index from `first_index` to `last_index` of the increasing `sorted_values` whose value is at least `value`,
# or `last_index + 1` if there is none. Gallops forward from `first_index`, doubling the step, then searches the last
# step.
function first_index_at_or_after(
    sorted_values::AbstractVector{<:Integer},
    first_index::Integer,
    last_index::Integer,
    value::Integer,
)::Int
    @inbounds if sorted_values[first_index] >= value
        return first_index
    end
    low_index = first_index
    step = 1
    @inbounds while low_index + step <= last_index && sorted_values[low_index + step] < value
        low_index += step
        step *= 2
    end
    high_index = min(low_index + step, last_index + 1)
    return searchsortedfirst(sorted_values, value, low_index + 1, high_index - 1, Base.Order.Forward)
end

"""
    gather_sparse_column!(
        destination::AbstractVector,
        matrix::SparseMatrixCSC,
        column_index::Integer,
        row_indices::AbstractVector{<:Integer},
    )::Bool

    gather_sparse_column!(
        destination::AbstractVector,
        column::SparseArrays.SparseVectorUnion,
        row_indices::AbstractVector{<:Integer},
    )::Bool

Gather the values of one column of a sparse `matrix`, or of a sparse `column`, in some of its rows, into a dense
`destination`. The wanted `row_indices` must be sorted, and may repeat. The value of each wanted row is placed in the
`destination` at the row's position in `row_indices`. Returns whether any of the gathered values is non-zero.

```jldoctest
using SparseArrays
using TanayLabUtilities.SparseColumns

matrix = sparse([0 1; 2 0; 3 4])
destination = Vector{Int}(undef, 2)

@assert gather_sparse_column!(destination, matrix, 1, [2, 3])
@assert destination == [2, 3]

destination = Vector{Int}(undef, 1)
@assert !gather_sparse_column!(destination, matrix, 2, [2])
@assert destination == [0]

@assert gather_sparse_column!(destination, view(matrix, :, 2), [3])
@assert destination == [4]

# output

```
"""
function gather_sparse_column!(
    destination::AbstractVector,
    matrix::SparseMatrixCSC,
    column_index::Integer,
    row_indices::AbstractVector{<:Integer},
)::Bool
    return gather_stored_values!(destination, stored_values_at_rows(matrix, column_index, row_indices))
end

function gather_sparse_column!(
    destination::AbstractVector,
    column::SparseVectorUnion,
    row_indices::AbstractVector{<:Integer},
)::Bool
    return gather_stored_values!(destination, stored_values_at_rows(column, row_indices))
end

"""
    gather_sparse_column_at_sorted_rows!(
        destination::AbstractVector,
        matrix::SparseMatrixCSC,
        column_index::Integer,
        row_indices::AbstractVector{<:Integer},
    )::Bool

    gather_sparse_column_at_sorted_rows!(
        destination::AbstractVector,
        column::SparseArrays.SparseVectorUnion,
        row_indices::AbstractVector{<:Integer},
    )::Bool

Like [`gather_sparse_column!`](@ref), but doesn't check that the `row_indices` are sorted. The check reads all of them.
A caller that gathers many columns at the same rows checks them once, and then calls this for each column.

```jldoctest
using SparseArrays
using TanayLabUtilities.SparseColumns

matrix = sparse([0 1; 2 0; 3 4])
row_indices = [2, 3]
@assert issorted(row_indices)
destination = Vector{Int}(undef, 2)

@assert gather_sparse_column_at_sorted_rows!(destination, matrix, 1, row_indices)
@assert destination == [2, 3]

@assert gather_sparse_column_at_sorted_rows!(destination, view(matrix, :, 2), row_indices)
@assert destination == [0, 4]

# output

```
"""
function gather_sparse_column_at_sorted_rows!(
    destination::AbstractVector,
    matrix::SparseMatrixCSC,
    column_index::Integer,
    row_indices::AbstractVector{<:Integer},
)::Bool
    return gather_stored_values!(destination, stored_values_at_sorted_rows(matrix, column_index, row_indices))
end

function gather_sparse_column_at_sorted_rows!(
    destination::AbstractVector,
    column::SparseVectorUnion,
    row_indices::AbstractVector{<:Integer},
)::Bool
    return gather_stored_values!(destination, stored_values_at_sorted_rows(column, row_indices))
end

# Gather the `stored_values` of the wanted rows into the `destination`, which has an entry per wanted row.
function gather_stored_values!(destination::AbstractVector, stored_values::StoredValuesAtRows)::Bool
    @assert length(destination) == length(stored_values.row_indices)
    fill!(destination, 0)
    is_any_nonzero = false
    for (position, value) in stored_values
        destination[position] = value
        is_any_nonzero |= !iszero(value)
    end
    return is_any_nonzero
end

"""
    gathered_rows(matrix::AbstractMatrix, row_indices::AbstractVector{<:Integer})::AbstractMatrix

The values of a column-major `matrix` in some of its rows, as a new column-major matrix, which is sparse if the `matrix`
is. The result is the same as `matrix[row_indices, :]`. For a sparse `matrix`, that visits every stored value of every
column, on one thread. Here, the columns are read in parallel, once each, using
[`parallel_foreach_column_wo_rng`](@ref TanayLabUtilities.ParallelLoops.parallel_foreach_column_wo_rng). So a lazy
`matrix` is read one column at a time. The `row_indices` may repeat. If they aren't sorted, the stored values of each
sparse column are reordered as they are gathered.

```jldoctest
using SparseArrays
using TanayLabUtilities.SparseColumns

matrix = sparse([0 1; 2 0; 3 4; 0 5])

@assert gathered_rows(matrix, [1, 3, 4]) == [0 1; 3 4; 0 5]
@assert gathered_rows(matrix, [4, 2]) == [0 5; 2 0]
@assert gathered_rows(matrix, [3, 1, 3]) == [3 4; 0 1; 3 4]
@assert gathered_rows(Matrix(matrix), [4, 2]) == [0 5; 2 0]

# output

```
"""
function gathered_rows(matrix::AbstractMatrix, row_indices::AbstractVector{<:Integer})::AbstractMatrix
    if !issparse(matrix)
        output = Matrix{eltype(matrix)}(undef, length(row_indices), size(matrix, 2))
        parallel_foreach_column_wo_rng(matrix; name = "gathered_rows") do _, column_index, column
            @views output[:, column_index] .= column[row_indices]
            return nothing
        end
        return output
    elseif issorted(row_indices)
        return gathered_sorted_rows(matrix, row_indices, nothing)
    else
        order = sortperm(row_indices)
        return gathered_sorted_rows(matrix, row_indices[order], order)
    end
end

# The rows of a sparse `matrix` at the sorted `row_indices`. Each worker appends the stored values it gathers from its
# columns to its own buffers, and the buffers are then copied into the result. If the rows were sorted by an `order`,
# each column's stored values are renumbered by it as they are gathered, so the result has the rows in the original
# order. The result keeps the index type of the `matrix` unless it is too small for it (e.g., when rows repeat).
function gathered_sorted_rows(
    matrix::AbstractMatrix{T},
    row_indices::AbstractVector{<:Integer},
    order::Maybe{AbstractVector{<:Integer}},
)::SparseMatrixCSC{T} where {T}
    position_type = indtype_for_size(length(row_indices); preferred_indtype = SparseArrays.indtype(matrix))
    return gathered_sorted_rows(matrix, row_indices, order, position_type)
end

function gathered_sorted_rows(
    matrix::AbstractMatrix{T},
    row_indices::AbstractVector{<:Integer},
    order::Maybe{AbstractVector{<:Integer}},
    ::Type{I},
)::SparseMatrixCSC{T} where {T, I <: Integer}
    n_columns = size(matrix, 2)
    n_workers = max_worker_id(n_columns)
    position_per_stored_per_worker = Vector{I}[I[] for _ in 1:n_workers]
    value_per_stored_per_worker = Vector{T}[T[] for _ in 1:n_workers]
    renumbered_per_worker = Vector{Tuple{I, T}}[Tuple{I, T}[] for _ in 1:n_workers]
    worker_per_column = Vector{Int}(undef, n_columns)
    first_stored_per_column = Vector{Int}(undef, n_columns)
    n_stored_per_column = Vector{Int}(undef, n_columns)

    parallel_foreach_column_wo_rng(matrix; name = "gathered_rows") do column_position, column_index, column
        worker_id = current_worker_id(column_position, n_columns)
        position_per_stored = position_per_stored_per_worker[worker_id]
        value_per_stored = value_per_stored_per_worker[worker_id]
        first_stored = length(position_per_stored) + 1
        for (position, value) in stored_values_at_sorted_rows(column, row_indices)
            push!(position_per_stored, position)
            push!(value_per_stored, value)
        end
        if order !== nothing
            stored_range = first_stored:length(position_per_stored)
            renumber_stored_values!(
                view(position_per_stored, stored_range),
                view(value_per_stored, stored_range),
                order,
                renumbered_per_worker[worker_id],
            )
        end
        worker_per_column[column_index] = worker_id
        first_stored_per_column[column_index] = first_stored
        n_stored_per_column[column_index] = length(position_per_stored) - first_stored + 1
        return nothing
    end

    n_rows = length(row_indices)
    index_type = indtype_for_size(max(n_rows, sum(n_stored_per_column)); preferred_indtype = I)
    return assembled_gathered_rows(
        index_type,
        n_rows,
        position_per_stored_per_worker,
        value_per_stored_per_worker,
        worker_per_column,
        first_stored_per_column,
        n_stored_per_column,
    )
end

# The result of `gathered_sorted_rows`, with indices of the type `I`, from the stored values each worker gathered.
function assembled_gathered_rows(
    ::Type{I},
    n_rows::Integer,
    position_per_stored_per_worker::AbstractVector{<:AbstractVector{<:Integer}},
    value_per_stored_per_worker::AbstractVector{<:AbstractVector{T}},
    worker_per_column::AbstractVector{<:Integer},
    first_stored_per_column::AbstractVector{<:Integer},
    n_stored_per_column::AbstractVector{<:Integer},
)::SparseMatrixCSC{T, I} where {T, I <: Integer}
    n_columns = length(n_stored_per_column)
    colptr = Vector{I}(undef, n_columns + 1)
    colptr[1] = 1
    colptr[2:end] .= n_stored_per_column
    cumsum!(colptr, colptr)
    rowval = Vector{I}(undef, colptr[end] - 1)
    nzval = Vector{T}(undef, colptr[end] - 1)
    parallel_loop_wo_rng(1:n_columns; name = "gathered_rows") do column_index
        worker_id = worker_per_column[column_index]
        first_stored = first_stored_per_column[column_index]
        n_stored = n_stored_per_column[column_index]
        copyto!(rowval, colptr[column_index], position_per_stored_per_worker[worker_id], first_stored, n_stored)
        copyto!(nzval, colptr[column_index], value_per_stored_per_worker[worker_id], first_stored, n_stored)
        return nothing
    end
    return SparseMatrixCSC(n_rows, n_columns, colptr, rowval, nzval)
end

# Renumber the `positions` of some stored values in sorted rows to their positions in the original rows, given by the
# `order` that sorted them, and reorder them (and their `values`) so the new positions increase. The `renumbered`
# buffer is reused between calls, so this allocates nothing once it is large enough.
function renumber_stored_values!(
    positions::AbstractVector{<:Integer},
    values::AbstractVector,
    order::AbstractVector{<:Integer},
    renumbered::Vector{<:Tuple},
)::Nothing
    n_stored = length(positions)
    resize!(renumbered, n_stored)
    for index in 1:n_stored
        renumbered[index] = (order[positions[index]], values[index])
    end
    sort!(renumbered; by = first, alg = QuickSort)
    for index in 1:n_stored
        positions[index], values[index] = renumbered[index]
    end
    return nothing
end

# A sparse column of a view of some of the rows (see `parallel_foreach_column_wo_rng`). It holds the stored values of
# the `parent_column` in the increasing `row_indices`, renumbered by their position in them.
function ParallelLoops.gathered_view_rows(
    parent_column::SparseVectorUnion,
    row_indices::AbstractVector{<:Integer},
    buffer::SparseVector,
)::AbstractVector
    position_per_kept = SparseArrays.nonzeroinds(buffer)
    value_per_kept = nonzeros(buffer)
    empty!(position_per_kept)
    empty!(value_per_kept)
    for (position, value) in stored_values_at_sorted_rows(parent_column, row_indices)
        push!(position_per_kept, position)
        push!(value_per_kept, value)
    end
    return buffer
end

# A sparse column of a view of some of the rows, which were sorted by the `order` in the `buffer`. The stored values are
# gathered in the sorted `row_indices`, then renumbered to the positions of the rows in the view.
function ParallelLoops.gathered_view_rows(
    parent_column::SparseVectorUnion,
    row_indices::AbstractVector{<:Integer},
    buffer::NamedTuple,
)::AbstractVector
    column = ParallelLoops.gathered_view_rows(parent_column, row_indices, buffer.column)
    renumber_stored_values!(SparseArrays.nonzeroinds(column), nonzeros(column), buffer.order, buffer.renumbered)
    return column
end

"""
    sum_sparse_columns_per_group!(
        destination::AbstractMatrix,
        matrix::SparseMatrixCSC,
        row_indices::AbstractVector{<:Integer},
        column_indices_per_group::AbstractVector{<:AbstractVector{<:Integer}},
    )::Nothing

Add the sums of groups of columns of a sparse `matrix`, in some of its rows, into a dense `destination`. The wanted
`row_indices` must be sorted, and may repeat. The `destination` has a row per group and a column per position in
`row_indices`. The value of each wanted row in each group is the sum of the row's values in the
group's `column_indices_per_group`. This is added to the `destination`, which isn't cleared first.

```jldoctest
using SparseArrays
using TanayLabUtilities.SparseColumns

matrix = sparse([1 0 2; 0 3 0; 4 5 6])
destination = zeros(Int, 2, 2)

sum_sparse_columns_per_group!(destination, matrix, [1, 3], [[1, 3], [2]])
@assert destination == [3 10; 0 5]

# output

```
"""
function sum_sparse_columns_per_group!(
    destination::AbstractMatrix,
    matrix::SparseMatrixCSC,
    row_indices::AbstractVector{<:Integer},
    column_indices_per_group::AbstractVector{<:AbstractVector{<:Integer}},
)::Nothing
    @assert size(destination) == (length(column_indices_per_group), length(row_indices))
    @assert issorted(row_indices) "row indices are not sorted"
    for (group_index, column_indices) in enumerate(column_indices_per_group)
        for column_index in column_indices
            for (position, value) in stored_values_at_sorted_rows(matrix, column_index, row_indices)
                destination[group_index, position] += value
            end
        end
    end
    return nothing
end

end  # module
