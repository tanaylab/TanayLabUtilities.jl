"""
Median, quantile, variance and standard-deviation reductions optimized for sparse vectors and matrices.

A quantile of a sparse vector with `nnz` non-zero values out of `n` total entries can be located in `O(nnz)` expected
time instead of the dense `O(n * log(n))` time spent on a full sort. The key observation is that the values, if
conceptually sorted, lay out as `[sorted negatives... | zeros... | sorted positives...]`, where any explicit zero
entries that may be stored in `nzval` are folded together with the structural zeros. Once we know how many negatives and
how many positives are stored in `nzval`, mapping a quantile position to a value just requires running an in-place
quickselect on (a copy of) `nzval` to extract the one or two values needed. The implementation is allocation-free when
the caller provides a `scratch` buffer of the appropriate size.

The variance is computed in `O(nnz)` by running Welford's algorithm over `nzval` and merging the resulting stream stats
`(n, mean, M2)` with the all-zeros stream `(n_zero, 0, 0)` via the standard pairwise variance combiner; this is exact
and numerically stable, with no scratch buffer needed. The standard deviation is just the square root of the variance.

If the data is known to be non-negative (e.g., UMI counts), passing `positive = true` to the median/quantile functions
skips the negativity scan entirely and yields a small additional speedup.

The functions exposed here mirror the calling convention of `Statistics.var` and `Statistics.std`: they accept either an
`AbstractVector` (returning a single value) or an `AbstractMatrix` together with a `dims` keyword argument (returning a
vector with one of the dimensions reduced to a single entry, or a scalar when `dims` is omitted).

The same `[negatives... | zeros... | positives...]` layout also speeds up the one-vs-rest AUC (area under the ROC curve)
of a feature across labeled samples: only the stored non-zero values need to be ranked, the many zero samples sharing a
single tied rank. See [`auc_per_group!`](@ref) and [`auc_per_category`](@ref).
"""
module SparseStatistics

export auc_per_category
export auc_per_group!
export rolling_quantile!
export sparse_median
export sparse_quantile
export sparse_quantile!
export sparse_std
export sparse_var

using ProgressMeter

import ProgressMeter.AbstractProgress
using SparseArrays
using StatsBase

using ..Documentation
using ..FlameTime
using ..MatrixFormats
using ..MatrixLayouts
using ..ParallelLoops
using ..Types

import ..MatrixLayouts.n_stored_values
import ..ParallelLoops.is_read_by_parent_columns
import ..ParallelLoops.is_serial_loop
import ..ParallelLoops.is_stored_in_bits
import ..ParallelLoops.new_scratch_per_worker
import Base.Threads.threadid
import SparseArrays.SparseVectorUnion

"""
    sparse_quantile(
        vector::AbstractVector{<:Real},
        p::Real;
        positive::Bool = false,
        scratch::Maybe{AbstractVector{<:Real}} = nothing,
    )::Float64

    sparse_quantile(
        matrix::AbstractMatrix{<:Real},
        p::Real;
        dims::Maybe{Integer} = nothing,
        positive::Bool = false,
        result::Maybe{AbstractVector{<:AbstractFloat}} = nothing,
        scratch::Maybe{AbstractVector{<:Real}} = nothing,
        progress::Maybe{AbstractProgress} = nothing,
        progress_chunk::Maybe{Integer} = nothing,
    )::Union{Float64, AbstractVector{<:AbstractFloat}}

Compute the `p`-quantile (`0 <= p <= 1`) of the values of a `vector`, or of each column (`dims = 1` / [`Rows`](@ref))
or each row (`dims = 2` / [`Columns`](@ref)) of a `matrix`, or of all the elements of a `matrix` when `dims` is omitted.
With `dims` given, the matrix variant returns a vector of length `n_columns` (`dims = Rows`) or `n_rows`
(`dims = Columns`), holding one quantile value per slice; without `dims`, it returns a scalar `Float64`.

The quantile is computed via the same linear interpolation rule as `Statistics.quantile` (corresponding to `R`'s default
"type 7"), so the result matches `quantile(Vector(input), p)` exactly. As in `quantile`, a `NaN` value is an error.
For a sparse `vector` (or each sparse column slice of a column-major sparse `matrix`, or each sparse row slice of a
row-major sparse `matrix`), the quantile is located in `O(nnz)` expected time using an in-place quickselect over a copy
of the stored non-zero values.

If `positive` is `true`, all input values are assumed to be non-negative; this lets the implementation skip the scan
that locates the boundary between negative and non-negative values. No validation is performed on this assumption.

If `scratch` is given for a `vector`, or for a whole `matrix` (without `dims`), the values are copied only into it. The
required `scratch` length is `nnz(input)` for sparse data and `length(input)` for dense data. A `scratch` for a whole
`matrix` can't be stored in bits (e.g. a `BitVector`), since its columns are copied into it in parallel. A `scratch`
can't be given with `dims`, which allocates its own buffers (one per thread, which holds the stored values of one
slice). If `result` is given for the matrix variant (length `n_columns` for `dims = Rows`, or `n_rows` for
`dims = Columns`), no result allocation is performed.

When operating on a `matrix`, the iteration is parallelized. The columns (`dims = Rows`, or all the values of the
`matrix` without `dims`) are read via [`parallel_foreach_column_wo_rng`](@ref), so a lazy `matrix` is read one column
at a time. The rows (`dims = Columns`) are read as the columns of the [`flip`](@ref) of the `matrix`, as are all the
values of a row-major `matrix`. Operating against the [`major_axis`](@ref) of a `matrix` will trigger the
[`GLOBAL_INEFFICIENT_ACTION_HANDLER`](@ref).

If `progress` is given (matrix variant only), it is advanced once per processed slice; that is, by `n_columns` ticks
when `dims = Rows`, and by `n_rows` ticks when `dims = Columns`. The `progress_chunk` is passed through to
[`parallel_loop_wo_rng`](@ref) to throttle the rate of `progress` updates.

```jldoctest
println(sparse_quantile([0, 0, 1, 2, 3], 0.5))
println(sparse_quantile([0, 0, 1, 2, 3], 0.5; positive = true))
println(sparse_quantile([-2, 0, 0, 1, 3], 0.25))

# output

1.0
1.0
0.0
```

```jldoctest
using SparseArrays

matrix = sparse([0 1 0; 2 0 3; 0 4 0; 5 0 6])
sparse_quantile(matrix, 0.5; dims = Rows)

# output

3-element Vector{Float32}:
 1.0
 0.5
 1.5
```

```jldoctest
sparse_quantile([1.0 4.0; 2.0 5.0; 3.0 6.0], 0.5; dims = Rows)

# output

2-element Vector{Float32}:
 2.0
 5.0
```
"""
function sparse_quantile(
    vector::AbstractVector{<:Real},
    p::Real;
    positive::Bool = false,
    scratch::Maybe{AbstractVector{<:Real}} = nothing,
)::Float64
    @assert 0 <= p <= 1 "quantile p: $(p) is not in [0, 1]"
    return flame_timed("sparse_quantile") do
        return compute_sparse_quantile_of_vector(vector, p; positive, scratch)
    end
end

function sparse_quantile(
    matrix::AbstractMatrix{<:Real},
    p::Real;
    dims::Maybe{Integer} = nothing,
    positive::Bool = false,
    result::Maybe{AbstractVector{<:AbstractFloat}} = nothing,
    scratch::Maybe{AbstractVector{<:Real}} = nothing,
    progress::Maybe{AbstractProgress} = nothing,
    progress_chunk::Maybe{Integer} = nothing,
)::Union{Float64, AbstractVector{<:AbstractFloat}}
    @assert 0 <= p <= 1 "quantile p: $(p) is not in [0, 1]"
    if dims === nothing
        @assert result === nothing "result is only valid with dims"
        @assert progress === nothing "progress is only valid with dims"
        @assert progress_chunk === nothing "progress_chunk is only valid with dims"
        return flame_timed("sparse_quantile") do
            return compute_sparse_quantile_of_flat_matrix(matrix, p; positive, scratch)
        end
    end
    @assert dims == Rows || dims == Columns "invalid dims: $(dims)"
    return flame_timed("sparse_quantile") do
        return compute_sparse_quantile_of_matrix(matrix, p; dims, positive, result, scratch, progress, progress_chunk)
    end
end

"""
    sparse_quantile!(
        values::AbstractVector{<:Real},
        p::Real;
        n_implicit_zero::Integer = 0,
        positive::Bool = false,
    )::Float64

Compute the `p`-quantile (`0 <= p <= 1`) of the `values` together with `n_implicit_zero` zero values which aren't in the
`values`, as [`sparse_quantile`](@ref) does. This reorders the `values`, as `Statistics.quantile!` does, and allocates
nothing. The `values` are typically the stored values of some sparse data, copied into a buffer the caller reuses.

```jldoctest
values = [3.0, 1.0, 2.0]
println(sparse_quantile!(values, 0.5; n_implicit_zero = 2))

# output

1.0
```
"""
function sparse_quantile!(
    values::AbstractVector{<:Real},
    p::Real;
    n_implicit_zero::Integer = 0,
    positive::Bool = false,
)::Float64
    @assert 0 <= p <= 1 "quantile p: $(p) is not in [0, 1]"
    return sparse_quantile_from_buffer!(values, length(values), n_implicit_zero, p; positive)
end

"""
    rolling_quantile!(
        results::AbstractVector{<:Real},
        values::AbstractVector{<:Real},
        p::Real;
        window_size::Integer,
        scratch::AbstractVector{<:Real},
    )::Nothing

Set each of the `results` to the `p`-quantile (`0 <= p <= 1`) of the window of `window_size` `values` around it, as
[`sparse_quantile!`](@ref) computes it. The window of an entry has `div(window_size - 1, 2)` values before it. The first
and last entries, whose window would go past the ends of the `values`, get the quantile of the first or last full
window. If there are no more `values` than `window_size`, all the `results` are the quantile of all of them. The
`scratch` holds at least `window_size` values. This allocates nothing.

```jldoctest
results = zeros(5)
rolling_quantile!(results, [5.0, 1.0, 4.0, 2.0, 3.0], 0.5; window_size = 3, scratch = zeros(3))
println(results)

# output

[4.0, 4.0, 2.0, 3.0, 3.0]
```
"""
function rolling_quantile!(
    results::AbstractVector{<:Real},
    values::AbstractVector{<:Real},
    p::Real;
    window_size::Integer,
    scratch::AbstractVector{<:Real},
)::Nothing
    @assert window_size > 1
    @assert length(results) == length(values)
    @assert length(scratch) >= window_size

    n_values = length(values)
    if n_values == 0
        return nothing
    end

    if n_values <= window_size
        @views scratch_values = scratch[1:n_values]
        scratch_values .= values
        fill!(results, sparse_quantile!(scratch_values, p))
        return nothing
    end

    # The window's values are kept sorted. Each step removes the value which leaves the window and inserts the one which
    # enters it.
    @views sorted_window = scratch[1:window_size]
    for index in 1:window_size
        insert_sorted!(sorted_window, index - 1, values[index])
    end

    n_before_center = div(window_size - 1, 2)
    n_after_center = window_size - n_before_center - 1
    results[1 + n_before_center] = quantile_of_sorted(sorted_window, p)
    for first_index in 2:(n_values - window_size + 1)
        leaving_value = values[first_index - 1]
        entering_value = values[first_index + window_size - 1]
        if !isequal(leaving_value, entering_value)
            leaving_index = searchsortedfirst(sorted_window, leaving_value)::Int
            @inbounds for index in leaving_index:(window_size - 1)
                sorted_window[index] = sorted_window[index + 1]
            end
            insert_sorted!(sorted_window, window_size - 1, entering_value)
        end
        results[first_index + n_before_center] = quantile_of_sorted(sorted_window, p)
    end

    @views results[1:n_before_center] .= results[n_before_center + 1]
    @views results[(n_values - n_after_center + 1):n_values] .= results[n_values - n_after_center]
    return nothing
end

# Insert a `value` into the first `n_sorted` (sorted) entries of `sorted_values`, which has room for it.
function insert_sorted!(sorted_values::AbstractVector{<:Real}, n_sorted::Integer, value::Real)::Nothing
    @assert !isnan(value) "NaN value in a quantile"
    @views insert_index = searchsortedfirst(sorted_values[1:n_sorted], value)::Int
    @inbounds for index in n_sorted:-1:insert_index
        sorted_values[index + 1] = sorted_values[index]
    end
    sorted_values[insert_index] = value
    return nothing
end

# The `p`-quantile of the `sorted_values`, interpolated as in `sparse_quantile_from_buffer!`.
function quantile_of_sorted(sorted_values::AbstractVector{<:Real}, p::Real)::Float64
    n_values = length(sorted_values)
    fractional_position = (n_values - 1) * Float64(p) + 1.0
    lower_position = floor(Int, fractional_position)
    if lower_position >= n_values
        return Float64(sorted_values[n_values])
    end
    lower_value = Float64(sorted_values[lower_position])
    if lower_position == fractional_position
        return lower_value
    end
    upper_value = Float64(sorted_values[lower_position + 1])
    return lower_value + (fractional_position - lower_position) * (upper_value - lower_value)
end

"""
    sparse_median(
        vector::AbstractVector{<:Real};
        positive::Bool = false,
        scratch::Maybe{AbstractVector{<:Real}} = nothing,
    )::Float64

    sparse_median(
        matrix::AbstractMatrix{<:Real};
        dims::Maybe{Integer} = nothing,
        positive::Bool = false,
        result::Maybe{AbstractVector{<:AbstractFloat}} = nothing,
        scratch::Maybe{AbstractVector{<:Real}} = nothing,
        progress::Maybe{AbstractProgress} = nothing,
        progress_chunk::Maybe{Integer} = nothing,
    )::Union{Float64, AbstractVector{<:AbstractFloat}}

Compute the median of the values of a `vector`, or of each column (`dims = 1` / [`Rows`](@ref)) or each row
(`dims = 2` / [`Columns`](@ref)) of a `matrix`, or of all the elements of a `matrix` when `dims` is omitted. This is
equivalent to [`sparse_quantile`](@ref) with `p = 0.5` and shares its calling convention, optimizations, `positive`
flag, optional `result`/`scratch` buffers, and `progress` / `progress_chunk` reporting.

```jldoctest
using SparseArrays

vector = sparse([0, 0, 1, 2, 3])
println(sparse_median(vector))
println(sparse_median(vector; positive = true))

# output

1.0
1.0
```

```jldoctest
using SparseArrays

matrix = sparse([0 1 0; 2 0 3; 0 4 0; 5 0 6])
sparse_median(matrix; dims = Rows)

# output

3-element Vector{Float32}:
 1.0
 0.5
 1.5
```
"""
function sparse_median(
    vector::AbstractVector{<:Real};
    positive::Bool = false,
    scratch::Maybe{AbstractVector{<:Real}} = nothing,
)::Float64
    return flame_timed("sparse_median") do
        return compute_sparse_quantile_of_vector(vector, 0.5; positive, scratch)
    end
end

function sparse_median(
    matrix::AbstractMatrix{<:Real};
    dims::Maybe{Integer} = nothing,
    positive::Bool = false,
    result::Maybe{AbstractVector{<:AbstractFloat}} = nothing,
    scratch::Maybe{AbstractVector{<:Real}} = nothing,
    progress::Maybe{AbstractProgress} = nothing,
    progress_chunk::Maybe{Integer} = nothing,
)::Union{Float64, AbstractVector{<:AbstractFloat}}
    if dims === nothing
        @assert result === nothing "result is only valid with dims"
        @assert progress === nothing "progress is only valid with dims"
        @assert progress_chunk === nothing "progress_chunk is only valid with dims"
        return flame_timed("sparse_median") do
            return compute_sparse_quantile_of_flat_matrix(matrix, 0.5; positive, scratch)
        end
    end
    @assert dims == Rows || dims == Columns "invalid dims: $(dims)"
    return flame_timed("sparse_median") do
        return compute_sparse_quantile_of_matrix(matrix, 0.5; dims, positive, result, scratch, progress, progress_chunk)
    end
end

"""
    sparse_var(
        vector::AbstractVector{<:Real};
        corrected::Bool = true,
    )::Float64

    sparse_var(
        matrix::AbstractMatrix{<:Real};
        dims::Maybe{Integer} = nothing,
        corrected::Bool = true,
        result::Maybe{AbstractVector{<:AbstractFloat}} = nothing,
        progress::Maybe{AbstractProgress} = nothing,
        progress_chunk::Maybe{Integer} = nothing,
    )::Union{Float64, AbstractVector{<:AbstractFloat}}

Compute the variance of the values of a `vector`, or of each column (`dims = 1` / [`Rows`](@ref)) or each row
(`dims = 2` / [`Columns`](@ref)) of a `matrix`, or of all the elements of a `matrix` when `dims` is omitted. The shape
conventions match `Statistics.var`: with `dims` the matrix variant returns a vector of length `n_columns`
(`dims = Rows`) or `n_rows` (`dims = Columns`); without `dims` it returns a scalar `Float64`.

If `corrected` is `true` (the default), the bias-corrected sample variance is returned (sum of squared deviations
divided by `n - 1`), which requires at least 2 values; otherwise the population variance is returned (divided by `n`),
which requires at least 1 value.

The implementation runs Welford's algorithm over the stored non-zero values and merges the result with the all-zeros
stream `(n_zero, 0, 0)` using the standard pairwise variance combiner. This is `O(nnz)` for sparse inputs, numerically
stable, and allocates only the result vector (without `dims`, a count, mean and sum of squares per column instead). No
`scratch` buffer is needed.

When operating on a `matrix`, the iteration is parallelized. The columns (`dims = Rows`, or all the values of the
`matrix` without `dims`) are read via [`parallel_foreach_column_wo_rng`](@ref), so a lazy `matrix` is read one column
at a time. The rows (`dims = Columns`) are read as the columns of the [`flip`](@ref) of the `matrix`, as are all the
values of a row-major `matrix`. Without `dims`, the statistics of the columns are merged in their order, so the result
doesn't depend on the number of threads. Operating against the [`major_axis`](@ref) of a `matrix` will trigger the
[`GLOBAL_INEFFICIENT_ACTION_HANDLER`](@ref).

If `progress` is given (matrix variant only), it is advanced once per processed slice (`n_columns` ticks for
`dims = Rows`, `n_rows` for `dims = Columns`). The `progress_chunk` is passed through to [`parallel_loop_wo_rng`](@ref).

```jldoctest
println(sparse_var([1.0, 2.0, 3.0, 4.0]))
println(sparse_var([1.0, 2.0, 3.0, 4.0]; corrected = false))

# output

1.6666666666666667
1.25
```

```jldoctest
using SparseArrays

matrix = sparse([0 1 0; 2 0 3; 0 4 0; 5 0 6])
sparse_var(matrix; dims = Rows)

# output

3-element Vector{Float32}:
 5.5833335
 3.5833333
 8.25
```
"""
function sparse_var(vector::AbstractVector{<:Real}; corrected::Bool = true)::Float64
    return flame_timed("sparse_var") do
        return compute_sparse_var_of_vector(vector; corrected)
    end
end

function sparse_var(
    matrix::AbstractMatrix{<:Real};
    dims::Maybe{Integer} = nothing,
    corrected::Bool = true,
    result::Maybe{AbstractVector{<:AbstractFloat}} = nothing,
    progress::Maybe{AbstractProgress} = nothing,
    progress_chunk::Maybe{Integer} = nothing,
)::Union{Float64, AbstractVector{<:AbstractFloat}}
    if dims === nothing
        @assert result === nothing "result is only valid with dims"
        @assert progress === nothing "progress is only valid with dims"
        @assert progress_chunk === nothing "progress_chunk is only valid with dims"
        return flame_timed("sparse_var") do
            return compute_sparse_var_of_flat_matrix(matrix; corrected)
        end
    end
    @assert dims == Rows || dims == Columns "invalid dims: $(dims)"
    return flame_timed("sparse_var") do
        return compute_sparse_var_of_matrix(matrix; corrected, dims, result, progress, progress_chunk)
    end
end

"""
    sparse_std(
        vector::AbstractVector{<:Real};
        corrected::Bool = true,
    )::Float64

    sparse_std(
        matrix::AbstractMatrix{<:Real};
        dims::Maybe{Integer} = nothing,
        corrected::Bool = true,
        result::Maybe{AbstractVector{<:AbstractFloat}} = nothing,
        progress::Maybe{AbstractProgress} = nothing,
        progress_chunk::Maybe{Integer} = nothing,
    )::Union{Float64, AbstractVector{<:AbstractFloat}}

Compute the standard deviation of the values; equivalent to taking `sqrt` of [`sparse_var`](@ref). Shares the
calling convention, `corrected` flag, and optional `result` / `progress` / `progress_chunk` parameters of
[`sparse_var`](@ref).

```jldoctest
using SparseArrays

matrix = sparse([0 1 0; 2 0 3; 0 4 0; 5 0 6])
sparse_std(matrix; dims = Rows)

# output

3-element Vector{Float32}:
 2.362908
 1.8929694
 2.8722813
```
"""
function sparse_std(vector::AbstractVector{<:Real}; corrected::Bool = true)::Float64
    return flame_timed("sparse_std") do
        return sqrt(compute_sparse_var_of_vector(vector; corrected))
    end
end

function sparse_std(
    matrix::AbstractMatrix{<:Real};
    dims::Maybe{Integer} = nothing,
    corrected::Bool = true,
    result::Maybe{AbstractVector{<:AbstractFloat}} = nothing,
    progress::Maybe{AbstractProgress} = nothing,
    progress_chunk::Maybe{Integer} = nothing,
)::Union{Float64, AbstractVector{<:AbstractFloat}}
    if dims === nothing
        @assert result === nothing "result is only valid with dims"
        @assert progress === nothing "progress is only valid with dims"
        @assert progress_chunk === nothing "progress_chunk is only valid with dims"
        return flame_timed("sparse_std") do
            return sqrt(compute_sparse_var_of_flat_matrix(matrix; corrected))
        end
    end
    @assert dims == Rows || dims == Columns "invalid dims: $(dims)"
    return flame_timed("sparse_std") do
        variances = compute_sparse_var_of_matrix(matrix; corrected, dims, result, progress, progress_chunk)
        variances .= sqrt.(variances)
        return variances
    end
end

function compute_sparse_var_of_vector(vector::AbstractVector{<:Real}; corrected::Bool)::Float64
    if issparse(vector)
        return welford_variance(nzval(plain_array(vector)), length(vector); corrected)
    else
        return welford_variance(vector, length(vector); corrected)
    end
end

function compute_sparse_var_of_flat_matrix(matrix::AbstractMatrix{<:Real}; corrected::Bool)::Float64
    columns_matrix = column_major_values(matrix)
    stream_per_column = Vector{Tuple{Int, Float64, Float64}}(undef, size(columns_matrix, 2))
    parallel_foreach_column_wo_rng(columns_matrix; name = "sparse_var") do _, column_index, column
        stream_per_column[column_index] = welford_stream(stored_column_values(column))
        return nothing
    end
    # Merged in the order of the columns, so the result doesn't depend on the number of threads.
    stream = (0, 0.0, 0.0)
    for column_stream in stream_per_column
        stream = merged_streams(stream, column_stream)
    end
    return variance_with_zeros(stream, length(matrix); corrected)
end

# The `matrix`, or its flip if it is row-major. A statistic of all the values doesn't depend on their layout.
function column_major_values(matrix::AbstractMatrix)::AbstractMatrix
    if major_axis(matrix) == Rows
        return flip(matrix)
    else
        return matrix
    end
end

function compute_sparse_var_of_matrix(
    matrix::AbstractMatrix{<:Real};
    corrected::Bool,
    dims::Integer,
    result::Maybe{AbstractVector{<:AbstractFloat}},
    progress::Maybe{AbstractProgress},
    progress_chunk::Maybe{Integer},
)::AbstractVector{<:AbstractFloat}
    # Each slice is a column of the `matrix_of_slices`.
    matrix_of_slices = dims == Rows ? matrix : flip(matrix)
    n_rows, n_columns = size(matrix_of_slices)
    output = result_or_new_vector(result, n_columns)

    parallel_foreach_column_wo_rng(
        matrix_of_slices;
        name = "sparse_var",
        progress,
        progress_chunk,
    ) do _, column_index, column
        output[column_index] = welford_variance(stored_column_values(column), n_rows; corrected)
        return nothing
    end
    return output
end

# The `result` vector given by the caller, or a new one, of the `result_length`.
function result_or_new_vector(
    result::Maybe{AbstractVector{<:AbstractFloat}},
    result_length::Integer,
)::AbstractVector{<:AbstractFloat}
    if result === nothing
        return Vector{Float32}(undef, result_length)
    end
    @assert length(result) == result_length "result length: $(length(result)) is not the expected: $(result_length)"
    return result
end

# The values of a `parallel_foreach_column_wo_rng` column which may be non-zero: all the values of a dense column, or
# the stored values of a sparse one.
function stored_column_values(column::AbstractVector)::AbstractVector
    return column
end

function stored_column_values(column::SparseVectorUnion)::AbstractVector
    return nonzeros(column)
end

# The most `stored_column_values` of one column of the `matrix`. The stored column pointers of a sparse matrix bound
# them. For a view of a sparse matrix, the pointers of its parent bound them, if the rows of the view don't repeat.
# Otherwise, this is the number of rows.
function max_stored_column_values(matrix::AbstractMatrix)::Int
    n_rows = size(matrix, 1)
    if !issparse(matrix)
        return n_rows
    end

    canonical_matrix = canonical_array(matrix)
    if canonical_matrix isa SparseArrays.AbstractSparseMatrixCSC
        column_pointers = SparseArrays.getcolptr(canonical_matrix)
        column_indices = 1:size(matrix, 2)
    elseif canonical_matrix isa SubArray &&
           parent(canonical_matrix) isa SparseArrays.AbstractSparseMatrixCSC &&
           is_read_by_parent_columns(canonical_matrix)
        column_pointers = SparseArrays.getcolptr(parent(canonical_matrix))
        column_indices = parentindices(canonical_matrix)[2]
    else
        return n_rows
    end

    max_stored = 0
    for column_index in column_indices
        max_stored = max(max_stored, Int(column_pointers[column_index + 1] - column_pointers[column_index]))
    end
    return min(max_stored, n_rows)
end

# The variance of the stored `values` together with the implicit zeros, up to `n_total` values.
function welford_variance(values::AbstractVector, n_total::Integer; corrected::Bool)::Float64
    return variance_with_zeros(welford_stream(values), n_total; corrected)
end

# The count, mean and sum of squared deviations of the `values` (Welford's algorithm, in `Float64`).
function welford_stream(values::AbstractVector)::Tuple{Int, Float64, Float64}
    n_values = 0
    mean = 0.0
    m2 = 0.0
    @inbounds for value in values
        x = Float64(value)
        n_values += 1
        delta = x - mean
        mean += delta / n_values
        m2 += delta * (x - mean)
    end
    return (n_values, mean, m2)
end

# The count, mean and sum of squared deviations of two streams together. The Chan/Golub/LeVeque combiner gives:
#   M2 = M2_A + M2_B + (mean_B - mean_A)^2 * n_A * n_B / n
function merged_streams(
    first_stream::Tuple{Int, Float64, Float64},
    second_stream::Tuple{Int, Float64, Float64},
)::Tuple{Int, Float64, Float64}
    n_first, mean_first, m2_first = first_stream
    n_second, mean_second, m2_second = second_stream
    if n_first == 0
        return second_stream
    elseif n_second == 0
        return first_stream
    end
    n = n_first + n_second
    delta = mean_second - mean_first
    mean = mean_first + delta * n_second / n
    m2 = m2_first + m2_second + delta^2 * n_first * n_second / n
    return (n, mean, m2)
end

# The variance of a `stream` of stored values together with the implicit zeros, up to `n_total` values.
function variance_with_zeros(stream::Tuple{Int, Float64, Float64}, n_total::Integer; corrected::Bool)::Float64
    n_zero = Int(n_total) - stream[1]
    @assert n_zero >= 0
    _, _, m2 = merged_streams(stream, (n_zero, 0.0, 0.0))
    if corrected
        @assert n_total >= 2
        return m2 / (n_total - 1)
    else
        @assert n_total >= 1
        return m2 / n_total
    end
end

function compute_sparse_quantile_of_vector(
    vector::AbstractVector{<:Real},
    p::Real;
    positive::Bool,
    scratch::Maybe{AbstractVector{<:Real}},
)::Float64
    if issparse(vector)
        nonzero_values = nzval(plain_array(vector))
        n_nonzero = length(nonzero_values)
        n_implicit_zero = length(vector) - n_nonzero
    else
        nonzero_values = vector
        n_nonzero = length(vector)
        n_implicit_zero = 0
    end

    if scratch === nothing
        scratch = Vector{eltype(nonzero_values)}(undef, n_nonzero)
    else
        @assert length(scratch) >= n_nonzero "scratch length: $(length(scratch)) is below required: $(n_nonzero)"
    end

    @views scratch[1:n_nonzero] .= nonzero_values

    return sparse_quantile_from_buffer!(scratch, n_nonzero, n_implicit_zero, p; positive)
end

function compute_sparse_quantile_of_flat_matrix(
    matrix::AbstractMatrix{<:Real},
    p::Real;
    positive::Bool,
    scratch::Maybe{AbstractVector{<:Real}},
)::Float64
    columns_matrix = column_major_values(matrix)
    n_stored = n_stored_column_values(columns_matrix)
    if scratch !== nothing
        @assert length(scratch) >= n_stored "scratch length: $(length(scratch)) is below required: $(n_stored)"
        @assert !is_stored_in_bits(scratch) "parallel tasks can't write a scratch stored in bits"
    end
    values_buffer = scratch === nothing ? Vector{eltype(matrix)}(undef, n_stored) : scratch

    # The order of the values doesn't change their quantile, so each column takes the next free range of the buffer.
    next_position = Threads.Atomic{Int}(1)
    parallel_foreach_column_wo_rng(columns_matrix; name = "sparse_quantile") do _, _, column
        values = stored_column_values(column)
        n_values = Int(length(values))
        first_position = Threads.atomic_add!(next_position, n_values)
        @views values_buffer[first_position:(first_position + n_values - 1)] .= values
        return nothing
    end
    @assert next_position[] == n_stored + 1

    return sparse_quantile_from_buffer!(values_buffer, n_stored, length(matrix) - n_stored, p; positive)
end

# The number of `stored_column_values` of all the columns of the `matrix`. If a sparse `matrix` can't count them
# without reading them (e.g. a view of some of its rows), its columns are read to count them.
function n_stored_column_values(matrix::AbstractMatrix)::Int
    if !issparse(matrix)
        return length(matrix)
    end
    n_stored = n_stored_values(matrix)
    if n_stored !== nothing
        return n_stored
    end
    n_stored_per_column = Vector{Int}(undef, size(matrix, 2))
    parallel_foreach_column_wo_rng(matrix; name = "n_stored_column_values") do _, column_index, column
        n_stored_per_column[column_index] = length(stored_column_values(column))
        return nothing
    end
    return sum(n_stored_per_column)
end

function compute_sparse_quantile_of_matrix(
    matrix::AbstractMatrix{<:Real},
    p::Real;
    dims::Integer,
    positive::Bool,
    result::Maybe{AbstractVector{<:AbstractFloat}},
    scratch::Maybe{AbstractVector{<:Real}},
    progress::Maybe{AbstractProgress},
    progress_chunk::Maybe{Integer},
)::AbstractVector{<:AbstractFloat}
    @assert scratch === nothing "a scratch is only used for a vector or for a whole matrix (without dims)"
    # Each slice is a column of the `matrix_of_slices`.
    matrix_of_slices = dims == Rows ? matrix : flip(matrix)
    n_rows, n_columns = size(matrix_of_slices)
    output = result_or_new_vector(result, n_columns)
    if n_columns == 0
        return output
    end

    n_buffer_values = max_stored_column_values(matrix_of_slices)
    create_buffer = () -> Vector{eltype(matrix_of_slices)}(undef, n_buffer_values)
    buffer_per_worker = new_scratch_per_worker(
        create_buffer(),
        create_buffer,
        matrix_of_slices,
        max_worker_id(n_columns);
        is_serial = is_serial_loop(:greedy_sticky),
    )
    parallel_foreach_column_wo_rng(
        matrix_of_slices;
        name = "sparse_quantile",
        progress,
        progress_chunk,
    ) do position, column_index, column
        values = stored_column_values(column)
        n_values = length(values)
        @views buffer = buffer_per_worker[current_worker_id(position, n_columns)][1:n_values]
        copyto!(buffer, values)
        output[column_index] = sparse_quantile_from_buffer!(buffer, n_values, n_rows - n_values, p; positive)
        return nothing
    end
    return output
end

function sparse_quantile_from_buffer!(
    buffer::AbstractVector{<:Real},
    n_in_buffer::Integer,
    n_implicit_zero::Integer,
    p::Real;
    positive::Bool,
)::Float64
    n_total = n_in_buffer + n_implicit_zero
    @assert n_total >= 1 "empty input"
    @assert n_in_buffer >= 0
    @assert n_implicit_zero >= 0

    if n_in_buffer == 0
        return 0.0
    end

    n_negative = 0
    n_positive = 0
    if positive
        @inbounds for index in 1:n_in_buffer
            value = buffer[index]
            if value > 0
                n_positive += 1
            else
                @assert !isnan(value) "NaN value in a quantile"
            end
        end
    else
        @inbounds for index in 1:n_in_buffer
            value = buffer[index]
            if value < 0
                n_negative += 1
            elseif value > 0
                n_positive += 1
            else
                @assert !isnan(value) "NaN value in a quantile"
            end
        end
    end
    n_explicit_zero = n_in_buffer - n_negative - n_positive
    n_zero_total = n_implicit_zero + n_explicit_zero

    fractional_position = (n_total - 1) * Float64(p) + 1.0
    lower_position = floor(Int, fractional_position)

    if lower_position >= n_total
        return value_at_conceptual_position!(buffer, n_total, n_in_buffer, n_negative, n_zero_total, n_implicit_zero)
    end

    if lower_position == fractional_position
        return value_at_conceptual_position!(
            buffer,
            lower_position,
            n_in_buffer,
            n_negative,
            n_zero_total,
            n_implicit_zero,
        )
    end

    lower_value, upper_value = values_at_conceptual_positions!(
        buffer,
        lower_position,
        lower_position + 1,
        n_in_buffer,
        n_negative,
        n_zero_total,
        n_implicit_zero,
    )
    return lower_value + (fractional_position - lower_position) * (upper_value - lower_value)
end

@inline function buffer_index_for_conceptual_position(
    position::Integer,
    n_negative::Integer,
    n_zero_total::Integer,
    n_implicit_zero::Integer,
)::Int
    if position <= n_negative
        return Int(position)
    elseif position <= n_negative + n_zero_total
        return 0
    else
        return Int(position - n_implicit_zero)
    end
end

function value_at_conceptual_position!(
    buffer::AbstractVector{<:Real},
    position::Integer,
    n_in_buffer::Integer,
    n_negative::Integer,
    n_zero_total::Integer,
    n_implicit_zero::Integer,
)::Float64
    buffer_index = buffer_index_for_conceptual_position(position, n_negative, n_zero_total, n_implicit_zero)
    if buffer_index == 0
        return 0.0
    end
    quickselect!(buffer, buffer_index, 1, n_in_buffer)
    return Float64(buffer[buffer_index])
end

function values_at_conceptual_positions!(
    buffer::AbstractVector{<:Real},
    lower_position::Integer,
    upper_position::Integer,
    n_in_buffer::Integer,
    n_negative::Integer,
    n_zero_total::Integer,
    n_implicit_zero::Integer,
)::Tuple{Float64, Float64}
    lower_buffer_index = buffer_index_for_conceptual_position(lower_position, n_negative, n_zero_total, n_implicit_zero)
    upper_buffer_index = buffer_index_for_conceptual_position(upper_position, n_negative, n_zero_total, n_implicit_zero)

    if lower_buffer_index == 0 && upper_buffer_index == 0
        return (0.0, 0.0)
    end

    if lower_buffer_index == 0
        quickselect!(buffer, upper_buffer_index, 1, n_in_buffer)
        return (0.0, Float64(buffer[upper_buffer_index]))
    end

    if upper_buffer_index == 0
        quickselect!(buffer, lower_buffer_index, 1, n_in_buffer)
        return (Float64(buffer[lower_buffer_index]), 0.0)
    end

    quickselect!(buffer, lower_buffer_index, 1, n_in_buffer)
    if upper_buffer_index != lower_buffer_index
        quickselect!(buffer, upper_buffer_index, lower_buffer_index + 1, n_in_buffer)
    end
    return (Float64(buffer[lower_buffer_index]), Float64(buffer[upper_buffer_index]))
end

function quickselect!(buffer::AbstractVector{<:Real}, target_index::Integer, low::Integer, high::Integer)::Nothing
    @assert low <= target_index <= high
    while low < high
        if high - low < 16
            insertion_sort!(buffer, low, high)
            return nothing
        end

        middle = (low + high) >> 1
        if buffer[middle] < buffer[low]
            buffer[low], buffer[middle] = buffer[middle], buffer[low]
        end
        if buffer[high] < buffer[low]
            buffer[low], buffer[high] = buffer[high], buffer[low]
        end
        if buffer[high] < buffer[middle]
            buffer[middle], buffer[high] = buffer[high], buffer[middle]
        end
        pivot = buffer[middle]
        buffer[middle], buffer[high - 1] = buffer[high - 1], buffer[middle]

        low_index = low
        high_index = high - 1
        while true
            low_index += 1
            while buffer[low_index] < pivot
                low_index += 1
            end
            high_index -= 1
            while buffer[high_index] > pivot
                high_index -= 1
            end
            if low_index >= high_index
                break
            end
            buffer[low_index], buffer[high_index] = buffer[high_index], buffer[low_index]
        end
        buffer[low_index], buffer[high - 1] = buffer[high - 1], buffer[low_index]

        if target_index == low_index
            return nothing
        elseif target_index < low_index
            high = low_index - 1
        else
            low = low_index + 1
        end
    end
    return nothing
end

function insertion_sort!(buffer::AbstractVector{<:Real}, low::Integer, high::Integer)::Nothing
    @inbounds for outer_index in (low + 1):high
        value = buffer[outer_index]
        inner_index = outer_index - 1
        while inner_index >= low && buffer[inner_index] > value
            buffer[inner_index + 1] = buffer[inner_index]
            inner_index -= 1
        end
        buffer[inner_index + 1] = value
    end
    return nothing
end

"""
    auc_per_group!(;
        auc_per_group::AbstractVector{Float64},
        feature_per_sample::AbstractVector{<:Real},
        group_index_per_sample::AbstractVector{<:Integer},
        n_samples_per_group::AbstractVector{<:Integer},
        positive::Bool = false,
    )::AbstractVector{Float64}

Fill `auc_per_group` with the one-vs-rest AUC of the `feature_per_sample`, distinguishing each group (the samples whose
`group_index_per_sample` holds that group's `1`-based index) from the rest of the included samples. Samples with a group
index of `0` are excluded from the population. `n_samples_per_group[group]` is the number of samples in each group,
supplied by the caller so that scoring many features against the same grouping computes it just once.

The AUC measures how predictive the feature is of membership in the group, regardless of direction: it is
`max(a, 1 - a)` of the Mann-Whitney statistic `a = (rank_sum - n * (n + 1) / 2) / (n * (N - n))` (tie-averaged ranks),
where `n` is the group size and `N` the number of included samples. It is thus always `>= 0.5`, so a group covering none
or all of the included samples - where the AUC is undefined - is reported as `0`. Being rank based, any monotonic
transform of the feature (e.g. a logarithm) yields the same result.

When `feature_per_sample` is sparse this costs `O(nnz * log(nnz))` rather than the dense `O(N * log(N))`: the many zero
samples share the single tied rank of the `[negatives... | zeros... | positives...]` layout, so only the stored non-zero
values are ranked. Pass `positive = true` when the feature is known to be non-negative (e.g. UMI counts) to skip the
negative-value handling.
"""
function auc_per_group!(;
    auc_per_group::AbstractVector{Float64},
    feature_per_sample::AbstractVector{<:Real},
    group_index_per_sample::AbstractVector{<:Integer},
    n_samples_per_group::AbstractVector{<:Integer},
    positive::Bool = false,
)::AbstractVector{Float64}
    n_groups = length(n_samples_per_group)
    @assert length(auc_per_group) == n_groups (
        "auc_per_group length: $(length(auc_per_group)) is not the number of groups: $(n_groups)"
    )
    @assert length(group_index_per_sample) == length(feature_per_sample) (
        "group_index_per_sample length: $(length(group_index_per_sample)) " *
        "is not the feature length: $(length(feature_per_sample))"
    )
    return flame_timed("auc_per_group") do
        n_included_samples = sum(n_samples_per_group)
        rank_sum_per_group = zeros(Float64, n_groups)
        if issparse(feature_per_sample)
            sparse_rank_sum_per_group!(;
                rank_sum_per_group,
                feature_per_sample = plain_array(feature_per_sample),
                group_index_per_sample,
                n_samples_per_group,
                n_included_samples,
                positive,
            )
        else
            dense_rank_sum_per_group!(; rank_sum_per_group, feature_per_sample, group_index_per_sample)
        end
        finalize_auc_per_group!(; auc_per_group, rank_sum_per_group, n_samples_per_group, n_included_samples)
        return auc_per_group
    end
end

"""
    auc_per_category(
        feature_per_sample::AbstractVector{<:Real},
        category_per_sample::AbstractVector;
        positive::Bool = false,
    )::Tuple{Vector, Vector{Float64}}

Compute the one-vs-rest AUC of the `feature_per_sample` for each distinct value of `category_per_sample` (an integer or
string label per sample). Returns the distinct categories (in order of first appearance) aligned with their AUCs. See
[`auc_per_group!`](@ref) for the definition and the sparse-feature optimization; use it directly to avoid re-deriving
the categories when scoring many features against the same categories.

```jldoctest
using SparseArrays

feature = sparse([0, 0, 0, 1, 2, 3])
category = [1, 2, 3, 1, 2, 3]
categories, aucs = auc_per_category(feature, category)
println(categories)
println(aucs)

# output

[1, 2, 3]
[0.625, 0.5, 0.625]
```
"""
function auc_per_category(
    feature_per_sample::AbstractVector{<:Real},
    category_per_sample::AbstractVector;
    positive::Bool = false,
)::Tuple{Vector, Vector{Float64}}
    @assert length(feature_per_sample) == length(category_per_sample) (
        "feature length: $(length(feature_per_sample)) is not the category length: $(length(category_per_sample))"
    )
    category_per_group = unique(category_per_sample)
    n_groups = length(category_per_group)
    group_index_per_category =
        Dict(category => group_index for (group_index, category) in enumerate(category_per_group))
    group_index_per_sample = Int[group_index_per_category[category] for category in category_per_sample]
    n_samples_per_group = zeros(Int, n_groups)
    for group_index in group_index_per_sample
        n_samples_per_group[group_index] += 1
    end
    auc_per_group = Vector{Float64}(undef, n_groups)
    auc_per_group!(; auc_per_group, feature_per_sample, group_index_per_sample, n_samples_per_group, positive)
    return (category_per_group, auc_per_group)
end

# Gather the included samples (group index above zero), rank the feature over them, and sum the ranks per group.
function dense_rank_sum_per_group!(;
    rank_sum_per_group::AbstractVector{Float64},
    feature_per_sample::AbstractVector{<:Real},
    group_index_per_sample::AbstractVector{<:Integer},
)::Nothing
    n_included = count(>(0), group_index_per_sample)
    feature_per_included = Vector{Float64}(undef, n_included)
    group_index_per_included = Vector{Int}(undef, n_included)
    included = 0
    for sample in eachindex(feature_per_sample)
        group_index = group_index_per_sample[sample]
        if group_index > 0
            included += 1
            feature_per_included[included] = feature_per_sample[sample]
            group_index_per_included[included] = group_index
        end
    end
    rank_per_included = tiedrank(feature_per_included)
    for included in 1:n_included
        rank_sum_per_group[group_index_per_included[included]] += rank_per_included[included]
    end
    return nothing
end

# Sum the ranks per group for a sparse feature: rank only the stored non-zero values (negatives and positives ranked
# separately), while the zero samples share the tied rank of the `[negatives... | zeros... | positives...]` block.
function sparse_rank_sum_per_group!(;
    rank_sum_per_group::AbstractVector{Float64},
    feature_per_sample::AbstractVector{<:Real},
    group_index_per_sample::AbstractVector{<:Integer},
    n_samples_per_group::AbstractVector{<:Integer},
    n_included_samples::Integer,
    positive::Bool,
)::Nothing
    n_groups = length(n_samples_per_group)
    stored_sample_per_stored = nzind(feature_per_sample)
    stored_value_per_stored = nzval(feature_per_sample)

    negative_value_per_negative = Float64[]
    group_index_per_negative = Int[]
    positive_value_per_positive = Float64[]
    group_index_per_positive = Int[]
    nonzero_count_per_group = zeros(Int, n_groups)

    for stored in eachindex(stored_sample_per_stored)
        group_index = group_index_per_sample[stored_sample_per_stored[stored]]
        if group_index == 0
            continue  # UNTESTED
        end
        value = Float64(stored_value_per_stored[stored])
        if value > 0
            push!(positive_value_per_positive, value)
            push!(group_index_per_positive, group_index)
            nonzero_count_per_group[group_index] += 1
        elseif value < 0 && !positive
            push!(negative_value_per_negative, value)
            push!(group_index_per_negative, group_index)
            nonzero_count_per_group[group_index] += 1
        end
        # A value of zero (an explicitly stored zero) is folded into the zeros block, like a structural zero.
    end

    n_negative = length(negative_value_per_negative)
    n_positive = length(positive_value_per_positive)
    n_zero = n_included_samples - n_negative - n_positive
    average_zero_rank = n_negative + (n_zero + 1) / 2

    if n_negative > 0
        rank_per_negative = tiedrank(negative_value_per_negative)
        for negative in 1:n_negative
            rank_sum_per_group[group_index_per_negative[negative]] += rank_per_negative[negative]
        end
    end
    if n_positive > 0
        rank_per_positive = tiedrank(positive_value_per_positive)
        positive_rank_offset = n_negative + n_zero
        for positive in 1:n_positive
            rank_sum_per_group[group_index_per_positive[positive]] += rank_per_positive[positive] + positive_rank_offset
        end
    end
    for group_index in 1:n_groups
        n_zero_in_group = n_samples_per_group[group_index] - nonzero_count_per_group[group_index]
        rank_sum_per_group[group_index] += n_zero_in_group * average_zero_rank
    end
    return nothing
end

# Turn the per-group rank-sums into AUCs, folded to `max(a, 1 - a)` so they are always `>= 0.5` (`0` for a group
# covering none or all of the population, where the AUC is undefined).
function finalize_auc_per_group!(;
    auc_per_group::AbstractVector{Float64},
    rank_sum_per_group::AbstractVector{Float64},
    n_samples_per_group::AbstractVector{<:Integer},
    n_included_samples::Integer,
)::Nothing
    for group_index in eachindex(n_samples_per_group)
        n_in_group = n_samples_per_group[group_index]
        n_out_of_group = n_included_samples - n_in_group
        if n_in_group == 0 || n_out_of_group == 0
            auc_per_group[group_index] = 0.0
        else
            auc = (rank_sum_per_group[group_index] - n_in_group * (n_in_group + 1) / 2) / (n_in_group * n_out_of_group)
            auc_per_group[group_index] = max(auc, 1 - auc)
        end
    end
    return nothing
end

end  # module
