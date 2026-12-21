"""
Dense matrices with their rows in strips, so that a strip of a matrix-vector product stays in registers.
"""
module StripMajorMatrices

export StripMajorMatrix
export n_strips
export squared_norm_per_row
export strip_of_product

"""
    struct StripMajorMatrix{T <: Real, N} ... end

    StripMajorMatrix(
        transform::Function,
        matrix::AbstractMatrix{<:Real};
        strip_rows::Integer = 32,
    )::StripMajorMatrix

A copy of the `transform` of each value of a dense `matrix`, with its rows in strips of `N = strip_rows` rows, for
[`strip_of_product`](@ref). A strip's values in a column are contiguous in memory. The rows past the last row of the
`matrix` are zero, so the last strip is full. The values have the type `T` of the `transform` of a zero.

```jldoctest
strips = StripMajorMatrix(value -> 2 * value, [1 2; 3 4; 5 6]; strip_rows = 2)
(strips.n_rows, n_strips(strips))

# output

(3, 2)
```
"""
struct StripMajorMatrix{T <: Real, N}
    value_per_strip_row_per_column_per_strip::Array{T, 3}
    n_rows::Int
end

function StripMajorMatrix(
    transform::Function,
    matrix::AbstractMatrix{<:Real};
    strip_rows::Integer = 32,
)::StripMajorMatrix
    @assert strip_rows > 0
    n_rows, n_columns = size(matrix)
    value_type = typeof(transform(zero(eltype(matrix))))
    @assert value_type <: Real
    value_per_strip_row_per_column_per_strip = zeros(value_type, strip_rows, n_columns, cld(n_rows, strip_rows))
    for strip_index in axes(value_per_strip_row_per_column_per_strip, 3)
        first_row_index = (strip_index - 1) * strip_rows + 1
        last_row_index = min(strip_index * strip_rows, n_rows)
        for column_index in 1:n_columns
            for row_index in first_row_index:last_row_index
                value_per_strip_row_per_column_per_strip[row_index - first_row_index + 1, column_index, strip_index] =
                    transform(matrix[row_index, column_index])
            end
        end
    end
    return StripMajorMatrix{value_type, Int(strip_rows)}(value_per_strip_row_per_column_per_strip, n_rows)
end

"""
    n_strips(matrix::StripMajorMatrix)::Int

The number of strips of rows of the `matrix`.
"""
function n_strips(matrix::StripMajorMatrix)::Int
    return size(matrix.value_per_strip_row_per_column_per_strip, 3)
end

"""
    squared_norm_per_row(matrix::StripMajorMatrix)::Vector{Float64}

The sum of the squares of the values of each row of the `matrix`, summed in `Float64` in the order of the columns.

```jldoctest
squared_norm_per_row(StripMajorMatrix(identity, [1 2; 3 4; 5 6]; strip_rows = 2))

# output

3-element Vector{Float64}:
  5.0
 25.0
 61.0
```
"""
function squared_norm_per_row(matrix::StripMajorMatrix{T, N})::Vector{Float64} where {T <: Real, N}
    value_per_strip_row_per_column_per_strip = matrix.value_per_strip_row_per_column_per_strip
    n_columns = size(value_per_strip_row_per_column_per_strip, 2)
    squared_norm_per_padded_row = zeros(Float64, N * n_strips(matrix))
    for strip_index in 1:n_strips(matrix)
        row_offset = (strip_index - 1) * N
        for column_index in 1:n_columns
            for strip_row_index in 1:N
                value = Float64(value_per_strip_row_per_column_per_strip[strip_row_index, column_index, strip_index])
                squared_norm_per_padded_row[row_offset + strip_row_index] += value * value
            end
        end
    end
    return resize!(squared_norm_per_padded_row, matrix.n_rows)
end

"""
    strip_of_product(
        matrix::StripMajorMatrix{T, N},
        strip_index::Integer,
        initial_per_strip_row::NTuple{N, Float64},
        column_indices::AbstractVector{<:Integer},
        weight_per_column::AbstractVector{<:Real},
    )::NTuple{N, Float64} where {T <: Real, N}

The `N` rows of a strip of a product of the `matrix` and a sparse vector, added to the `initial_per_strip_row`. The
sparse vector has the `weight_per_column` in the `column_indices`, and is zero elsewhere. Each row adds the products of
the columns, using `fma` in `Float64`, in the order of the `column_indices`. So the result doesn't depend on `N`. The
results of rows past the last row of the `matrix` are their initial values.

The `N` sums are kept in registers, and each column loads its `N` values of the strip together.

```jldoctest
strips = StripMajorMatrix(identity, [1 2; 3 4; 5 6]; strip_rows = 2)
(strip_of_product(strips, 1, (0.0, 0.0), [2], [10]), strip_of_product(strips, 2, (1.0, 1.0), [1, 2], [1, 1]))

# output

((20.0, 40.0), (12.0, 1.0))
```
"""
@generated function strip_of_product(
    matrix::StripMajorMatrix{T, N},
    strip_index::Integer,
    initial_per_strip_row::NTuple{N, Float64},
    column_indices::AbstractVector{<:Integer},
    weight_per_column::AbstractVector{<:Real},
)::NTuple{N, Float64} where {T <: Real, N}
    return quote
        value_per_strip_row_per_column_per_strip = matrix.value_per_strip_row_per_column_per_strip
        n_columns = size(value_per_strip_row_per_column_per_strip, 2)
        @assert 1 <= strip_index <= size(value_per_strip_row_per_column_per_strip, 3)
        @assert length(column_indices) == length(weight_per_column)
        Base.Cartesian.@nexprs $N strip_row_index -> sum_strip_row_index = initial_per_strip_row[strip_row_index]
        for position in eachindex(column_indices, weight_per_column)
            column_index = column_indices[position]
            @assert 1 <= column_index <= n_columns
            weight = Float64(weight_per_column[position])
            Base.Cartesian.@nexprs $N strip_row_index ->
                sum_strip_row_index = fma(
                    weight,
                    Float64(
                        @inbounds value_per_strip_row_per_column_per_strip[strip_row_index, column_index, strip_index]
                    ),
                    sum_strip_row_index,
                )
        end
        return Base.Cartesian.@ntuple $N strip_row_index -> sum_strip_row_index
    end
end

end  # module
