"""
A version of `cor` that returns 0.0 instead of NaN for undefined correlations.
"""
module ZeroCorrelation

export zero_cor_between_matrices_columns
export zero_cor_between_matrix_columns
export zero_cor_between_vector_and_matrix_columns
export zero_cor_between_vectors

using LinearAlgebra
using LoopVectorization

using ..FlameTime
using ..MatrixLayouts
using ..Types

# The element type of the correlations of values of type `T`: their own float type, or `Float32` for integers.
function correlation_eltype(::Type{T})::Type{<:AbstractFloat} where {T <: Real}
    return T <: AbstractFloat ? T : Float32
end

# The mean of the `values` in `Float64`, and whether they are all the same (as are no values).
function mean_and_is_constant(values::AbstractVector{<:Real})::Tuple{Float64, Bool}
    if isempty(values)
        return (0.0, true)
    end
    first_value = Float64(first(values))
    total = 0.0
    total_distance = 0.0
    @check_turbo_vector(values)
    @turbo for index in eachindex(values)
        value = Float64(values[index])
        total += value
        total_distance += abs(value - first_value)
    end
    return (total / length(values), total_distance == 0.0)
end

# The product of two vectors, centered by their means, and the squared norm of the centered right vector, summed in
# `Float64`. The order of the sums doesn't depend on any number of threads, unlike in a BLAS matrix-vector product.
function centered_product_and_squared_norm(
    left_vector::AbstractVector{<:Real},
    left_mean::Float64,
    right_vector::AbstractVector{<:Real},
    right_mean::Float64,
)::Tuple{Float64, Float64}
    product = 0.0
    squared_norm = 0.0
    @check_turbo_vector(left_vector)
    @check_turbo_vector(right_vector)
    @turbo for index in eachindex(left_vector)
        centered_right = Float64(right_vector[index]) - right_mean
        product += (Float64(left_vector[index]) - left_mean) * centered_right
        squared_norm += centered_right * centered_right
    end
    return (product, squared_norm)
end

"""
    zero_cor_between_matrix_columns(
        matrix::AbstractMatrix{<:Real};
        result::Maybe{AbstractMatrix{<:AbstractFloat}} = nothing,
        scratch_matrix::Maybe{AbstractMatrix{<:AbstractFloat}} = nothing,
        scratch_column::Maybe{AbstractVector{<:AbstractFloat}} = nothing,
    )::AbstractMatrix{<:AbstractFloat}

Same as `cor`, except that undefined cases return 0.0 instead of NaN. In addition, unlike `cor`, this doesn't set
entries to one when correlating matrices and a constant vector is correlated with itself. It properly sets all
correlations with such vectors to zero, even with themselves. This does zero allocations if the
optional parameters are provided.

This uses a BLAS matrix product, whose sums differ between one BLAS thread and more. Inside a parallel loop BLAS runs
one thread, so results that don't depend on the number of threads need this to be called outside parallel loops.

```jldoctest
m = [1 2 3 4; 1 3 2 5];
zero_cor_between_matrix_columns(m)

# output

4×4 Matrix{Float32}:
 0.0   0.0   0.0   0.0
 0.0   1.0  -1.0   1.0
 0.0  -1.0   1.0  -1.0
 0.0   1.0  -1.0   1.0
```
"""
function zero_cor_between_matrix_columns(
    matrix::AbstractMatrix{<:Real};
    result::Maybe{AbstractMatrix{<:AbstractFloat}} = nothing,
    scratch_matrix::Maybe{AbstractMatrix{<:AbstractFloat}} = nothing,
    scratch_row::Maybe{AbstractVector{<:AbstractFloat}} = nothing,
)::AbstractMatrix{<:AbstractFloat}
    return flame_timed("zero_cor_between_matrix_columns") do
        n_rows, n_columns = size(matrix)
        T = correlation_eltype(eltype(matrix))

        @assert result === nothing || size(result) == (n_columns, n_columns)
        output = result === nothing ? Matrix{T}(undef, n_columns, n_columns) : result

        @assert scratch_matrix === nothing || size(scratch_matrix) == size(matrix)
        normalized = scratch_matrix === nothing ? Matrix{T}(undef, n_rows, n_columns) : scratch_matrix

        @assert scratch_row === nothing || length(scratch_row) == n_columns
        norms = scratch_row === nothing ? Vector{T}(undef, n_columns) : scratch_row

        for column_index in 1:n_columns
            @views column = matrix[:, column_index]
            @views normalized_column = normalized[:, column_index]
            mean_column = sum(column) / n_rows
            normalized_column .= column .- mean_column
            column_norm = norm(normalized_column)
            if column_norm == 0 || minimum(column) == maximum(column)
                normalized_column .= 0
                norms[column_index] = 1
            else
                norms[column_index] = column_norm
            end
        end

        normalized ./= transpose(norms)
        mul!(output, transpose(normalized), normalized)

        return output
    end
end

"""
    zero_cor_between_matrices_columns(
        left_matrix::AbstractMatrix{<:Real},
        right_matrix::AbstractMatrix{<:Real};
        result::Maybe{AbstractMatrix{<:AbstractFloat}} = nothing,
        left_scratch_matrix::Maybe{AbstractMatrix{<:AbstractFloat}} = nothing,
        right_scratch_matrix::Maybe{AbstractMatrix{<:AbstractFloat}} = nothing,
        left_scratch_row::Maybe{AbstractVector{<:AbstractFloat}} = nothing,
        right_scratch_row::Maybe{AbstractVector{<:AbstractFloat}} = nothing,
    )::AbstractMatrix{<:AbstractFloat}

Same as `cor`, except that undefined cases return 0.0 instead of NaN. This does zero allocations if the optional
parameters are provided.

This uses a BLAS matrix product, whose sums differ between one BLAS thread and more. Inside a parallel loop BLAS runs
one thread, so results that don't depend on the number of threads need this to be called outside parallel loops.

```jldoctest
m = [1 2 3 4; 1 3 2 5];
n = [1 2 3; 1 3 2];
zero_cor_between_matrices_columns(m, n)

# output

4×3 Matrix{Float32}:
 0.0   0.0   0.0
 0.0   1.0  -1.0
 0.0  -1.0   1.0
 0.0   1.0  -1.0
```
"""
function zero_cor_between_matrices_columns(
    left_matrix::AbstractMatrix{<:Real},
    right_matrix::AbstractMatrix{<:Real};
    result::Maybe{AbstractMatrix{<:AbstractFloat}} = nothing,
    left_scratch_matrix::Maybe{AbstractMatrix{<:AbstractFloat}} = nothing,
    right_scratch_matrix::Maybe{AbstractMatrix{<:AbstractFloat}} = nothing,
    left_scratch_row::Maybe{AbstractVector{<:AbstractFloat}} = nothing,
    right_scratch_row::Maybe{AbstractVector{<:AbstractFloat}} = nothing,
)::AbstractMatrix{<:AbstractFloat}
    return flame_timed("zero_cor_between_matrices_columns") do
        n_rows, n_left_columns = size(left_matrix)
        n_right_columns = size(right_matrix, 2)
        @assert size(right_matrix, 1) == n_rows
        T = correlation_eltype(promote_type(eltype(left_matrix), eltype(right_matrix)))

        @assert result === nothing || size(result) == (n_left_columns, n_right_columns)
        output = result === nothing ? Matrix{T}(undef, n_left_columns, n_right_columns) : result

        @assert left_scratch_matrix === nothing || size(left_scratch_matrix) == size(left_matrix)
        left_normalized =
            left_scratch_matrix === nothing ? Matrix{T}(undef, n_rows, n_left_columns) : left_scratch_matrix

        @assert right_scratch_matrix === nothing || size(right_scratch_matrix) == size(right_matrix)
        right_normalized =
            right_scratch_matrix === nothing ? Matrix{T}(undef, n_rows, n_right_columns) : right_scratch_matrix

        @assert left_scratch_row === nothing || length(left_scratch_row) == n_left_columns
        left_column_norms = left_scratch_row === nothing ? Vector{T}(undef, n_left_columns) : left_scratch_row

        @assert right_scratch_row === nothing || length(right_scratch_row) == n_right_columns
        right_column_norms = right_scratch_row === nothing ? Vector{T}(undef, n_right_columns) : right_scratch_row

        for column_index in 1:n_left_columns
            @views left_column = left_matrix[:, column_index]
            @views left_normalized_column = left_normalized[:, column_index]
            mean_column = sum(left_column) / n_rows
            left_normalized_column .= left_column .- mean_column
            left_norm = norm(left_normalized_column)
            if left_norm == 0 || minimum(left_column) == maximum(left_column)
                left_normalized_column .= 0
                left_column_norms[column_index] = 1
            else
                left_column_norms[column_index] = left_norm
            end
        end
        left_normalized ./= transpose(left_column_norms)

        for column_index in 1:n_right_columns
            @views right_column = right_matrix[:, column_index]
            @views right_normalized_column = right_normalized[:, column_index]
            mean_column = sum(right_column) / n_rows
            right_normalized_column .= right_column .- mean_column
            right_norm = norm(right_normalized_column)
            if right_norm == 0 || minimum(right_column) == maximum(right_column)
                right_normalized_column .= 0
                right_column_norms[column_index] = 1
            else
                right_column_norms[column_index] = right_norm
            end
        end
        right_normalized ./= transpose(right_column_norms)

        mul!(output, transpose(left_normalized), right_normalized)

        for column_index in 1:n_right_columns
            for row_index in 1:n_left_columns
                if isnan(output[row_index, column_index])
                    output[row_index, column_index] = 0  # UNTESTED
                end
            end
        end

        return output
    end
end

"""
    zero_cor_between_vectors(left_vector::AbstractVector, right_vector::AbstractVector)::AbstractFloat

Same as `cor`, except that undefined cases return 0.0 instead of NaN.

```jldoctest
using StatsBase

println(cor([1.0, 1.0], [1.0, 2.0]))
println(cor([1.0, 2.0], [1.0, 2.0]))

# output

NaN
1.0
```

```jldoctest
println(zero_cor_between_vectors([1.0, 1.0], [1.0, 2.0]))
println(zero_cor_between_vectors([1.0, 2.0], [1.0, 2.0]))

# output

0.0
1.0
```
"""
function zero_cor_between_vectors(
    left_vector::AbstractVector{<:Real},
    right_vector::AbstractVector{<:Real},
)::AbstractFloat
    return flame_timed("zero_cor_between_vectors") do
        n_values = length(left_vector)
        @assert length(right_vector) == n_values
        T = correlation_eltype(promote_type(eltype(left_vector), eltype(right_vector)))

        if minimum(left_vector) == maximum(left_vector) || minimum(right_vector) == maximum(right_vector)
            return T(0)
        end

        # Accumulated in Float64 since Float32 sums lose precision over many values.
        mean_left = sum(Float64, left_vector) / n_values
        mean_right = sum(Float64, right_vector) / n_values
        sum_squared_left = 0.0
        sum_squared_right = 0.0
        sum_product = 0.0
        for (left_value, right_value) in zip(left_vector, right_vector)
            centered_left = left_value - mean_left
            centered_right = right_value - mean_right
            sum_squared_left += centered_left * centered_left
            sum_squared_right += centered_right * centered_right
            sum_product += centered_left * centered_right
        end

        # Rounding may take the ratio slightly past ±1.
        return T(clamp(sum_product / sqrt(sum_squared_left * sum_squared_right), -1.0, 1.0))
    end
end

"""
    zero_cor_between_vector_and_matrix_columns(
        left_vector::AbstractVector{<:Real},
        right_matrix::AbstractMatrix{<:Real};
        result::Maybe{AbstractVector{<:AbstractFloat}} = nothing,
    )::AbstractVector{<:AbstractFloat}

Similar to `cor`, except that undefined cases return 0.0 instead of NaN, and returns a vector. This does zero
allocations if the `result` is provided. The sums are in `Float64`, in an order that doesn't depend on any number of
threads.

```jldoctest
using StatsBase

println(cor.(Ref([1.0, 1.0]), eachcol([1.0 2.0; 2.0 1.0])))
println(cor.(Ref([1.0, 2.0]), eachcol([1.0 2.0; 2.0 1.0])))

# output

[NaN, NaN]
[1.0, -1.0]
```

```jldoctest
println(zero_cor_between_vector_and_matrix_columns([1.0, 1.0], [1.0 2.0; 2.0 1.0]))
println(zero_cor_between_vector_and_matrix_columns([1.0, 2.0], [1.0 2.0; 2.0 1.0]))

# output

[0.0, 0.0]
[1.0, -1.0]
```
"""
function zero_cor_between_vector_and_matrix_columns(
    left_vector::AbstractVector{<:Real},
    right_matrix::AbstractMatrix{<:Real};
    result::Maybe{AbstractVector{<:AbstractFloat}} = nothing,
)::AbstractVector{<:AbstractFloat}
    return flame_timed("zero_cor_between_vector_and_matrix_columns") do
        n_rows, n_columns = size(right_matrix)
        @assert length(left_vector) == n_rows
        T = correlation_eltype(promote_type(eltype(left_vector), eltype(right_matrix)))

        @assert result === nothing || length(result) == n_columns
        output = result === nothing ? Vector{T}(undef, n_columns) : result

        left_mean, is_left_constant = mean_and_is_constant(left_vector)
        if is_left_constant
            output .= 0
            return output
        end
        left_squared_norm, _ = centered_product_and_squared_norm(left_vector, left_mean, left_vector, left_mean)

        # Each column is read twice: once for its mean, then for its centered product with the vector and its norm.
        for column_index in 1:n_columns
            @views right_column = right_matrix[:, column_index]
            right_mean, is_right_constant = mean_and_is_constant(right_column)
            if is_right_constant
                output[column_index] = 0
            else
                product, right_squared_norm =
                    centered_product_and_squared_norm(left_vector, left_mean, right_column, right_mean)
                output[column_index] = T(clamp(product / sqrt(left_squared_norm * right_squared_norm), -1.0, 1.0))
            end
        end

        return output
    end
end

end
