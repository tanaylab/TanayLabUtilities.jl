"""
Deal with (some) of the matrix formats. This obviously can't be compherensive but it should cover the matrix types
we have encountered so far and hopefully falls back to reasonable defaults for more exotic matrix types.

In Julia, many array types are wrappers around "parent" arrays. The specific wrappers we deal with in most cases are
`NamedArray` which adds names to the rows and/or columns, `PermutedDimsArray` which flips the order of the axes,
`Transpose` and `Adjoint` which likewise flip the axes (`Adjoint` also transforms complex values), and `ReadOnlyArray`
which prevents mutating the array. And then there are more transformative wrappers such as `SubArray`, `SparseVector`
and `SparseMatrixCSC`, `PyArray`, etc.

This makes life difficult. Specifically, you can't rely (much) on the type system to separate code dealing with
different array types. For example, not all `issparse` arrays derive from `AbstractSparseArray` (because you might have
a sparse array wrapped in something). It would have been great if there were `isdense` and `isstrided` functions to
match and libraries actually used them to trigger optimized code but "that would have been too easy".

The code here tries to put this under some control so we can write robust code which "does the right thing", in most
cases, at least when it comes to converting between formats. This means we are forced to provide alternatives to some
built-in functions (for example, copying arrays). Sigh.

## Which function to use

Pick the function by what you will do with the array:

  - To inspect it (element type, sparsity, number of non-zeros, `brief`), use [`canonical_array`](@ref). It removes the
    read-only and named wrappers, and moves any flip outside the views. It never copies and never reads the data.
  - To read all of its values, use [`plain_array`](@ref). It returns plain storage, a strided view of it, or a transpose
    of either. A lazy array (which reads its data on demand) is read as a whole. The result may share the storage of
    the array, so don't modify it. Code that needs contiguous memory (e.g. HDF5 writers) passes `contiguous = true`.
  - To write into it, get your own copy using [`copy_array`](@ref), or [`densify`](@ref) or [`sparsify`](@ref) with
    `copy = true`.
  - To change its representation, use [`densify`](@ref), [`sparsify`](@ref) or [`bestify`](@ref).
"""
module MatrixFormats

export bestify
export colptr
export copy_array
export dense_mask_vector
export densify
export embed_dense_matrix_in_sparse_matrix
export embed_sparse_matrix_in_sparse_matrix
export indtype_for_size
export nzind
export nzval
export reinterpreted_array
export rowval
export similar_array
export sparse_mask_vector
export sparse_matrix_csc
export sparse_vector
export sparsify

using ..Brief
using ..Documentation
using ..FlameTime
using ..MatrixLayouts
using ..ParallelLoops
using ..ReadOnlyArrays
using ..Types

using Base.Threads
using LinearAlgebra
using NamedArrays
using SparseArrays

import ..MatrixLayouts.is_flipped_matrix
import ..MatrixLayouts.n_stored_values
import ..ParallelLoops.copy_stored_columns!
import ..ParallelLoops.stored_colptr

function Brief.brief(array::AbstractArray)::String
    return brief_array(array, String[]; transposed = false)
end

function brief_array(array::ReadOnlyArray, prefixes::Vector{String}; transposed::Bool)::String
    push!(prefixes, "ReadOnly")
    return brief_array(parent(array), prefixes; transposed)
end

function brief_array(array::NamedArray, prefixes::Vector{String}; transposed::Bool)::String
    push!(prefixes, "Named")
    return brief_array(parent(array), prefixes; transposed)
end

function brief_array(
    array::PermutedDimsArray{T, 2, P, IP, A},
    prefixes::Vector{String};
    transposed::Bool,
)::String where {T, P, IP, A}
    if P == (1, 2)
        push!(prefixes, "!Permute")
    elseif P == (2, 1)
        push!(prefixes, "Permute")
        transposed = !transposed
    else
        @assert false
    end
    return brief_array(parent(array), prefixes; transposed)
end

function brief_array(array::Transpose, prefixes::Vector{String}; transposed::Bool)::String
    push!(prefixes, "Transpose")
    return brief_array(parent(array), prefixes; transposed = !transposed)
end

function brief_array(array::Adjoint, prefixes::Vector{String}; transposed::Bool)::String
    push!(prefixes, "Adjoint")
    return brief_array(parent(array), prefixes; transposed = !transposed)
end

# A view of a flip is described as the flip of a view.
function brief_array(array::SubArray, prefixes::Vector{String}; transposed::Bool)::String
    canonical = canonical_array(array)
    if is_flipped_matrix(canonical)
        return brief_array(canonical, prefixes; transposed)
    else
        return invoke(brief_array, Tuple{AbstractArray, Vector{String}}, array, prefixes; transposed)
    end
end

function brief_array(array::DenseArray, prefixes::Vector{String}; transposed::Bool)::String
    push!(prefixes, "Dense")
    return format_brief_array(array, prefixes; transposed)
end

function brief_array(array::AbstractArray, prefixes::Vector{String}; transposed::Bool)::String
    if issparse(array)
        n_stored = n_stored_values(array)
        if n_stored === nothing
            stored = "?"
        else
            stored = "$(delimited_number(n_stored)) ($(percent(n_stored, length(array))))"
        end
        push!(prefixes, "Sparse $(stored) [$(SparseArrays.indtype(array))]")
        return format_brief_array(array, prefixes; transposed)
    else
        push!(prefixes, string(nameof(typeof(array))))
        return format_brief_array(array, prefixes; transposed)
    end
end

function format_brief_array(vector::AbstractVector, prefixes::Vector{String}; transposed::Bool)::String  # NOLINT
    suffix = ""

    vector_strides = maybe_strides(vector)
    if vector_strides !== nothing
        if vector_strides != (1,)
            suffix = "; Strided"  # UNTESTED
        elseif !("Dense" in prefixes)
            suffix = "; Dense"  # UNTESTED
        end
    end

    type = eltype(vector)
    if type <: AbstractString
        type = "Str"
    end

    return "$(delimited_number(length(vector))) x $(type) ($(join(prefixes, ", "))$(suffix)$(mask_suffix(vector)))"
end

function format_brief_array(matrix::AbstractMatrix, prefixes::Vector{String}; transposed::Bool)::String
    suffix = ""

    matrix_strides = maybe_strides(matrix)
    if matrix_strides !== nothing
        matrix_sizes = size(matrix)
        if matrix_strides != (1, matrix_sizes[1]) && matrix_strides != (matrix_sizes[2], 1)
            suffix = "; Strided"  # UNTESTED
        elseif !("Dense" in prefixes)
            suffix = "; Dense"
        end
    end

    layout = major_axis(matrix)
    if transposed
        layout = other_axis(layout)
    end

    if layout === nothing
        layout_suffix = "w/o major axis"
    else
        layout_suffix = "in $(axis_name(layout))"
    end

    n_rows, n_columns = size(matrix)
    if transposed
        n_rows, n_columns = n_columns, n_rows
    end
    return "$(delimited_number(n_rows)) x $(delimited_number(n_columns)) x $(eltype(matrix)) $(layout_suffix) " *
           "($(join(prefixes, ", "))$(suffix)$(mask_suffix(matrix)))"
end

# The strides of an array, or `nothing` if it has none.
function maybe_strides(array::AbstractArray)::Maybe{Tuple}
    try
        return strides(array)
    catch
        return nothing
    end
end

function maybe_strides(::BitArray)::Nothing
    return nothing
end

function mask_suffix(::AbstractArray)::AbstractString
    return ""
end

function mask_suffix(array::AbstractArray{Bool})::AbstractString
    if is_costly_to_read(array)
        return "; ? true"
    end
    n_true = sum(array)
    if issparse(array) && n_true == n_stored_values(array)
        return ""
    else
        return "; $(n_true) ($(percent(n_true, length(array)))) true"
    end
end

"""
    copy_array(array::AbstractArray; eltype::Maybe{Type} = nothing, indtype::Maybe{Type} = nothing)::AbstractArray

Create a copy of an array, which the caller may modify. See [`MatrixFormats`](@ref TanayLabUtilities.MatrixFormats) for
when to use which function. This differs from `Base.copy` in the following:

  - Copying a read-only array returns a mutable array. In contrast, both `Base.copy` and `Base.deepcopy` of a
    [`ReadOnlyArray`](@ref) array will return a [`ReadOnlyArray`](@ref) array, which is technically correct, but is
    rather pointless.

  - Copying a `NamedArray` returns a `NamedArray` that shares the names (but not the data storage).

  - Copying will preserve the layout of the data; for example, copying a `Transpose` array is still a `Transpose` array.
    In contrast, while `Base.deepcopy` will preserve the layout, `Base.copy` will silently [`relayout`](@ref
    TanayLabUtilities.MatrixLayouts.relayout) the matrix, which is both expensive and unexpected.

  - Copying a sparse vector or matrix gives a sparse result. Copying anything else gives a simple dense array regardless
    of the original type. This is done because a `deepcopy` of `PyArray` will still share the underlying buffer, which
    removes the whole point of doing a copy. Sigh.

  - Copying a vector of anything derived from `AbstractString` returns a vector of `AbstractString`.

  - You can override the `eltype` of the array (and/or the `indtype`, if it is sparse).

```jldoctest
base = [0 1 2; 3 4 0]

# Dense

@assert brief(base) == "2 x 3 x Int64 in Columns (Dense)"
@assert brief(copy_array(base)) == "2 x 3 x Int64 in Columns (Dense)"
@assert copy_array(base) == base
@assert copy_array(base) !== base

@assert copy_array(base; eltype = Int32) == base
@assert brief(copy_array(base; eltype = Int32)) == "2 x 3 x Int32 in Columns (Dense)"

# Sparse

using SparseArrays

sparse = SparseMatrixCSC(base)
@assert copy_array(sparse) == sparse
@assert copy_array(sparse) !== sparse
@assert brief(sparse) == "2 x 3 x Int64 in Columns (Sparse 4 (67%) [Int64])"
@assert brief(copy_array(sparse)) == "2 x 3 x Int64 in Columns (Sparse 4 (67%) [Int64])"

@assert copy_array(sparse; eltype = Int32) == sparse
@assert brief(copy_array(sparse; eltype = Int32)) == "2 x 3 x Int32 in Columns (Sparse 4 (67%) [Int64])"

@assert copy_array(sparse; indtype = Int8) == sparse
@assert brief(copy_array(sparse; indtype = Int8)) == "2 x 3 x Int64 in Columns (Sparse 4 (67%) [Int8])"

# ReadOnly

read_only = read_only_array(base)
@assert brief(read_only) == "2 x 3 x Int64 in Columns (ReadOnly, Dense)"
@assert brief(copy_array(read_only)) == "2 x 3 x Int64 in Columns (Dense)"
@assert copy_array(read_only) == read_only
@assert copy_array(read_only) !== base

# Named

using NamedArrays

named = NamedArray(base)
@assert brief(named) == "2 x 3 x Int64 in Columns (Named, Dense)"
@assert brief(copy_array(named)) == "2 x 3 x Int64 in Columns (Named, Dense)"
@assert copy_array(named) == named
@assert parent(copy_array(named)) !== base

# Permuted

permuted = PermutedDimsArray(base, (2, 1))
@assert brief(permuted) == "3 x 2 x Int64 in Rows (Permute, Dense)"
@assert brief(copy_array(permuted)) == "3 x 2 x Int64 in Rows (Permute, Dense)"
@assert copy_array(permuted) == permuted
@assert parent(copy_array(permuted)) !== base

unpermuted = PermutedDimsArray(base, (1, 2))
@assert brief(unpermuted) == "2 x 3 x Int64 in Columns (!Permute, Dense)"
@assert brief(copy_array(unpermuted)) == "2 x 3 x Int64 in Columns (!Permute, Dense)"
@assert copy_array(unpermuted) == unpermuted
@assert parent(copy_array(unpermuted)) !== base

# LinearAlgebra

using LinearAlgebra

transposed = transpose(base)
@assert brief(transposed) == "3 x 2 x Int64 in Rows (Transpose, Dense)"
@assert brief(copy_array(transposed)) == "3 x 2 x Int64 in Rows (Transpose, Dense)"
@assert copy_array(transposed) == transposed
@assert parent(copy_array(transposed)) !== base

adjointed = adjoint(base)
@assert brief(adjointed) == "3 x 2 x Int64 in Rows (Adjoint, Dense)"
@assert brief(copy_array(adjointed)) == "3 x 2 x Int64 in Rows (Adjoint, Dense)"
@assert copy_array(adjointed) == adjointed
@assert parent(copy_array(adjointed)) !== base

# output

```

```jldoctest
# Dense

base = [0, 1, 2]

@assert brief(base) == "3 x Int64 (Dense)"
@assert brief(copy_array(base)) == "3 x Int64 (Dense)"
@assert copy_array(base) == base
@assert copy_array(base) !== base

# Sparse

using SparseArrays

sparse = SparseVector(base)
@assert brief(sparse) == "3 x Int64 (Sparse 2 (67%) [Int64])"
@assert brief(copy_array(sparse)) == "3 x Int64 (Sparse 2 (67%) [Int64])"
@assert copy_array(sparse) == sparse
@assert copy_array(sparse) !== sparse

# ReadOnly

read_only = read_only_array(base)
@assert brief(read_only) == "3 x Int64 (ReadOnly, Dense)"
@assert brief(copy_array(read_only)) == "3 x Int64 (Dense)"
@assert copy_array(read_only) == read_only
@assert copy_array(read_only) !== base

# Named

using NamedArrays

named = NamedArray(base)
@assert brief(named) == "3 x Int64 (Named, Dense)"
@assert brief(copy_array(named)) == "3 x Int64 (Named, Dense)"
@assert copy_array(named) == named
@assert parent(copy_array(named)) !== base

# LinearAlgebra

using LinearAlgebra

transposed = transpose(base)
@assert brief(transposed) == "3 x Int64 (Transpose, Dense)"
@assert brief(copy_array(transposed)) == "3 x Int64 (Transpose, Dense)"
@assert copy_array(transposed) == transposed
@assert parent(copy_array(transposed)) !== base

adjointed = adjoint(base)
@assert brief(adjointed) == "3 x Int64 (Adjoint, Dense)"
@assert brief(copy_array(adjointed)) == "3 x Int64 (Adjoint, Dense)"
@assert copy_array(adjointed) == adjointed
@assert parent(copy_array(adjointed)) !== base

# String

base = split("abc", "")

@assert brief(base) == "3 x Str (Dense)"
@assert brief(copy_array(base)) == "3 x Str (Dense)"
@assert eltype(base) != AbstractString
@assert eltype(copy_array(base)) == AbstractString
@assert copy_array(base) == base

# output

```
"""
Base.@constprop :aggressive function copy_array(
    array::AbstractArray;
    eltype::Maybe{Type} = nothing,
    indtype::Maybe{Type} = nothing,
)::AbstractArray
    return copied_array(array, something(eltype, copy_eltype(array)), indtype)
end

# The element type of a copy of the `array`, unless the caller gives one.
function copy_eltype(array::AbstractArray)::Type
    return Base.eltype(array)
end

function copy_eltype(::AbstractVector{<:AbstractString})::Type
    return AbstractString
end

# A copy of the `array` with the `eltype` (see `copy_array`). The `eltype` is a type parameter, so the result type is
# known when the `eltype` is. `copy_array` propagates a constant `eltype` given by its caller, so it is known then too.
function copied_array(matrix::AbstractMatrix, eltype::Type{E}, indtype::Maybe{Type})::AbstractMatrix{E} where {E}
    if issparse(matrix)
        canonical_matrix = canonical_array(matrix)
        if major_axis(matrix) == Rows && canonical_matrix !== matrix
            # A view of a flip is copied as the flip of a copy of a view.
            return copied_array(canonical_matrix, eltype, indtype)
        end
        @assert major_axis(matrix) == Columns
        return sparse_matrix_csc(matrix; eltype, indtype)
    else
        return dense_copy(matrix, eltype)
    end
end

# A dense copy of the `matrix` with the `eltype`, in the layout of the `matrix`. It is filled in parallel by
# `copy_columns!`, so a lazy `matrix` is read by columns. A matrix with no layout isn't lazy (a lazy matrix is
# column-major), so it is copied element by element.
function dense_copy(matrix::AbstractMatrix, eltype::Type)::AbstractMatrix
    axis = major_axis(matrix)
    if axis === nothing
        return Matrix{eltype}(matrix)
    elseif axis == Rows
        copied = flip(Matrix{eltype}(undef, reverse(size(matrix))))
    else
        copied = Matrix{eltype}(undef, size(matrix))
    end
    copy_columns!(copied, matrix)
    return copied
end

function copied_array(vector::AbstractVector, eltype::Type{E}, indtype::Maybe{Type})::AbstractVector{E} where {E}
    if issparse(vector)
        return sparse_vector(vector; eltype, indtype)
    else
        return Vector{E}(vector)
    end
end

function copied_array(
    array::ReadOnlyArray{<:Any, N},
    eltype::Type{E},
    indtype::Maybe{Type},
)::AbstractArray{E, N} where {E, N}
    return copied_array(parent(array), eltype, indtype)
end

function copied_array(array::NamedArray{<:Any, N}, eltype::Type{E}, indtype::Maybe{Type})::NamedArray{E, N} where {E, N}
    return NamedArray(copied_array(parent(array), eltype, indtype), array.dicts, array.dimnames)
end

function copied_array(
    matrix::PermutedDimsArray{<:Any, 2, P},
    eltype::Type{E},
    indtype::Maybe{Type},
)::PermutedDimsArray{E, 2} where {E, P}
    return PermutedDimsArray(copied_array(parent(matrix), eltype, indtype), P)  # NOJET
end

function copied_array(matrix::Transpose, eltype::Type{E}, indtype::Maybe{Type})::Transpose{E} where {E}
    return transpose(copied_array(parent(matrix), eltype, indtype))
end

function copied_array(matrix::Adjoint, eltype::Type{E}, indtype::Maybe{Type})::Adjoint{E} where {E}
    return adjoint(copied_array(parent(matrix), eltype, indtype))
end

"""
    similar_array(
        array::AbstractArray;
        [value::Any = undef,
        eltype::Maybe{Type} = nothing,
        default_major_axis::Maybe{Integer} = Columns]
    )::AbstractArray
    end

Return an `array` (vector or a matrix) similar to the given one. By default the data has the same `eltype` as the
original, and is uninitialized unless you specify a `value`. The returned data is always dense (`Vector` or `Matrix`).

This is different from `similar` in that it will preserve the layout of a matrix (for example, `similar_array` of a
`transpose` will also be a `transpose`). Also, `similar_array` of a `NamedArray` will be another `NamedArray` sharing
the axes with the original, and `ReadOnlyArray` wrappers are stripped from the result. If the `array` is a matrix with
no clear [`major_axis`](@ref), such as a `@views` slice of a matrix, then the result will have the `default_major_axis`.

```jldoctest
base = rand(3, 4)

@assert brief(base) == "3 x 4 x Float64 in Columns (Dense)"
@assert similar_array(base) !== base
@assert brief(similar_array(base)) == "3 x 4 x Float64 in Columns (Dense)"

@assert brief(similar_array(base; eltype = Int32)) == "3 x 4 x Int32 in Columns (Dense)"
@assert brief(similar_array(base; value = 0.0)) == "3 x 4 x Float64 in Columns (Dense)"
@assert all(similar_array(base; value = 0.0) .== 0)

# ReadOnly

read_only = read_only_array(base)
@assert brief(read_only) == "3 x 4 x Float64 in Columns (ReadOnly, Dense)"
@assert brief(similar_array(read_only)) == "3 x 4 x Float64 in Columns (Dense)"

# Named

using NamedArrays

named = NamedArray(base)
@assert brief(named) == "3 x 4 x Float64 in Columns (Named, Dense)"
@assert similar_array(named) !== named
@assert brief(similar_array(named)) == "3 x 4 x Float64 in Columns (Named, Dense)"

# Permuted

permuted = PermutedDimsArray(base, (2, 1))
@assert brief(permuted) == "4 x 3 x Float64 in Rows (Permute, Dense)"
@assert similar_array(permuted) !== permuted
@assert brief(similar_array(permuted)) == "4 x 3 x Float64 in Rows (Permute, Dense)"

# LinearAlgebra

transposed = transpose(base)
@assert brief(transposed) == "4 x 3 x Float64 in Rows (Transpose, Dense)"
@assert similar_array(transposed) !== transposed
@assert brief(similar_array(transposed)) == "4 x 3 x Float64 in Rows (Transpose, Dense)"

adjointed = adjoint(base)
@assert brief(adjointed) == "4 x 3 x Float64 in Rows (Adjoint, Dense)"
@assert similar_array(adjointed) !== adjointed
@assert brief(similar_array(adjointed)) == "4 x 3 x Float64 in Rows (Adjoint, Dense)"

# output

```
"""
function similar_array(
    array::AbstractArray;
    value::Any = undef,
    eltype::Maybe{Type} = nothing,
    default_major_axis::Integer = Columns,
)::AbstractArray
    @assert 1 <= default_major_axis <= 2
    if eltype === nothing
        eltype = Base.eltype(array)
    end

    if array isa AbstractMatrix && default_major_axis == Rows && major_axis(array) === nothing
        n_rows, n_columns = size(array)  # UNTESTED
        similar = flip(Array{eltype}(undef, n_columns, n_rows))  # UNTESTED
    else
        similar = Array{eltype}(undef, size(array)...)
    end

    if value != undef
        similar .= value
    end

    return similar
end

function similar_array(
    array::ReadOnlyArray;
    value::Any = undef,
    eltype::Maybe{Type} = nothing,
    default_major_axis::Integer = Columns,
)::AbstractArray
    return similar_array(parent(array); value, eltype, default_major_axis)
end

function similar_array(
    array::NamedArray;
    value::Any = undef,
    eltype::Maybe{Type} = nothing,
    default_major_axis::Integer = Columns,
)::AbstractArray
    return NamedArray(similar_array(parent(array); value, eltype, default_major_axis), array.dicts, array.dimnames)
end

function similar_array(
    matrix::PermutedDimsArray{T, 2, P, IP, A};
    value::Any = undef,
    eltype::Maybe{Type} = nothing,
    default_major_axis::Integer = Columns,
)::AbstractArray where {T, P, IP, A}
    if P == (2, 1)
        default_major_axis = other_axis(default_major_axis)
    end
    return PermutedDimsArray(similar_array(parent(matrix); value, eltype, default_major_axis), P)
end

function similar_array(
    array::Transpose;
    value::Any = undef,
    eltype::Maybe{Type} = nothing,
    default_major_axis::Integer = Columns,
)::AbstractArray
    return transpose(similar_array(parent(array); value, eltype, default_major_axis = other_axis(default_major_axis)))
end

function similar_array(
    array::Adjoint;
    value::Any = undef,
    eltype::Maybe{Type} = nothing,
    default_major_axis::Integer = Columns,
)::AbstractArray
    return adjoint(similar_array(parent(array); value, eltype, default_major_axis = other_axis(default_major_axis)))
end

"""
    sparsify(
        matrix::AbstractMatrix;
        copy::Bool = false,
        eltype::Maybe{Type} = nothing,
        indtype::Maybe{Type} = nothing
    )::AbstractMatrix

    sparsify(
        vector::AbstractVector;
        copy::Bool = false,
        eltype::Maybe{Type} = nothing,
        indtype::Maybe{Type} = nothing
    )::AbstractVector

Return a sparse version of an array, possibly forcing a different `eltype` and/or `indtype`. If given a dense matrix,
the default `indtype` will be [`indtype_for_size`](@ref) for the matrix. This will preserve the matrix layout (for
example, `sparsify` of a transposed matrix will be a transposed matrix). If `copy`, this will create a copy even if it
is already sparse and has the correct `eltype` and `indtype`. The copy is never read-only. See
[`MatrixFormats`](@ref TanayLabUtilities.MatrixFormats) for when to use which function.

```jldoctest
using SparseArrays

# Dense

dense = rand(3, 4)
@assert sparsify(dense) == dense
@assert brief(dense) == "3 x 4 x Float64 in Columns (Dense)"
@assert brief(sparsify(dense)) == "3 x 4 x Float64 in Columns (Sparse 12 (100%) [UInt16])"

# Sparse

sparse = SparseMatrixCSC([0 1 2; 3 4 0])
@assert sparsify(sparse) === sparse
@assert brief(sparse) == "2 x 3 x Int64 in Columns (Sparse 4 (67%) [Int64])"

@assert sparsify(sparse; copy = true) == sparse
@assert sparsify(sparse; copy = true) !== sparse
@assert brief(sparsify(sparse)) == "2 x 3 x Int64 in Columns (Sparse 4 (67%) [Int64])"

@assert sparsify(sparse; eltype = Int8) == sparse
@assert brief(sparsify(sparse; eltype = Int8)) == "2 x 3 x Int8 in Columns (Sparse 4 (67%) [Int64])"

@assert sparsify(sparse; indtype = Int8) == sparse
@assert brief(sparsify(sparse; indtype = Int8)) == "2 x 3 x Int64 in Columns (Sparse 4 (67%) [Int8])"

# ReadOnly

read_only = read_only_array(sparse)
@assert sparsify(read_only) === read_only
@assert brief(read_only) == "2 x 3 x Int64 in Columns (ReadOnly, Sparse 4 (67%) [Int64])"
@assert brief(sparsify(read_only; copy = true)) == "2 x 3 x Int64 in Columns (Sparse 4 (67%) [Int64])"

read_only = read_only_array(dense)
@assert sparsify(read_only) == read_only
@assert brief(sparsify(read_only)) == "3 x 4 x Float64 in Columns (ReadOnly, Sparse 12 (100%) [UInt16])"
@assert brief(sparsify(read_only; copy = true)) == "3 x 4 x Float64 in Columns (Sparse 12 (100%) [UInt16])"

# Named

using NamedArrays

named = NamedArray(sparse)
@assert sparsify(named) === named
@assert brief(named) == "2 x 3 x Int64 in Columns (Named, Sparse 4 (67%) [Int64])"

named = NamedArray(dense)
@assert sparsify(named) == named
@assert brief(sparsify(named)) == "3 x 4 x Float64 in Columns (Named, Sparse 12 (100%) [UInt16])"

# Permuted

permuted = PermutedDimsArray(sparse, (2, 1))
@assert sparsify(permuted) === permuted
@assert brief(permuted) == "3 x 2 x Int64 in Rows (Permute, Sparse 4 (67%) [Int64])"

unpermuted = PermutedDimsArray(sparse, (1, 2))
@assert sparsify(unpermuted) === unpermuted
@assert brief(unpermuted) == "2 x 3 x Int64 in Columns (!Permute, Sparse 4 (67%) [Int64])"

permuted = PermutedDimsArray(dense, (2, 1))
@assert sparsify(permuted) == permuted
@assert brief(permuted) == "4 x 3 x Float64 in Rows (Permute, Dense)"
@assert brief(sparsify(permuted)) == "4 x 3 x Float64 in Rows (Permute, Sparse 12 (100%) [UInt16])"

unpermuted = PermutedDimsArray(dense, (1, 2))
@assert sparsify(unpermuted) == unpermuted
@assert brief(unpermuted) == "3 x 4 x Float64 in Columns (!Permute, Dense)"
@assert brief(sparsify(unpermuted)) == "3 x 4 x Float64 in Columns (!Permute, Sparse 12 (100%) [UInt16])"

# LinearAlgebra

transposed = transpose(sparse)
@assert sparsify(transposed) === transposed
@assert brief(transposed) == "3 x 2 x Int64 in Rows (Transpose, Sparse 4 (67%) [Int64])"

adjointed = adjoint(sparse)
@assert sparsify(adjointed) === adjointed
@assert brief(adjointed) == "3 x 2 x Int64 in Rows (Adjoint, Sparse 4 (67%) [Int64])"

transposed = transpose(dense)
@assert sparsify(transposed) == transposed
@assert brief(transposed) == "4 x 3 x Float64 in Rows (Transpose, Dense)"
@assert brief(sparsify(transposed)) == "4 x 3 x Float64 in Rows (Transpose, Sparse 12 (100%) [UInt16])"

adjointed = adjoint(dense)
@assert sparsify(adjointed) == adjointed
@assert brief(adjointed) == "4 x 3 x Float64 in Rows (Adjoint, Dense)"
@assert brief(sparsify(adjointed)) == "4 x 3 x Float64 in Rows (Adjoint, Sparse 12 (100%) [UInt16])"

# output

```

```jldoctest
using SparseArrays

# Dense

dense = rand(4)
@assert sparsify(dense) == dense
@assert brief(dense) == "4 x Float64 (Dense)"
@assert brief(sparsify(dense)) == "4 x Float64 (Sparse 4 (100%) [UInt16])"

# Sparse

sparse = SparseVector([0, 1, 2, 0])
@assert sparsify(sparse) === sparse
@assert brief(sparse) == "4 x Int64 (Sparse 2 (50%) [Int64])"

@assert sparsify(sparse; copy = true) == sparse
@assert sparsify(sparse; copy = true) !== sparse
@assert brief(sparsify(sparse)) == "4 x Int64 (Sparse 2 (50%) [Int64])"

@assert sparsify(sparse; eltype = Int8) == sparse
@assert brief(sparsify(sparse; eltype = Int8)) == "4 x Int8 (Sparse 2 (50%) [Int64])"

@assert sparsify(sparse; indtype = Int8) == sparse
@assert brief(sparsify(sparse; indtype = Int8)) == "4 x Int64 (Sparse 2 (50%) [Int8])"

# output

```
"""
function sparsify(
    matrix::AbstractMatrix;
    copy::Bool = false,
    eltype::Maybe{Type} = nothing,
    indtype::Maybe{Type} = nothing,
)::AbstractMatrix
    eltype = something(eltype, Base.eltype(matrix))
    indtype = resolved_indtype(matrix, indtype)

    if !issparse(matrix) || copy || eltype != Base.eltype(matrix) || indtype != SparseArrays.indtype(matrix)
        matrix = sparse_matrix_csc(matrix; eltype, indtype)
    end

    return matrix
end

function sparsify(
    vector::AbstractVector;
    copy::Bool = false,
    eltype::Maybe{Type} = nothing,
    indtype::Maybe{Type} = nothing,
)::AbstractVector
    eltype = something(eltype, Base.eltype(vector))
    indtype = resolved_indtype(vector, indtype)

    if !issparse(vector) || copy || eltype != Base.eltype(vector) || indtype != SparseArrays.indtype(vector)
        vector = sparse_vector(vector; eltype, indtype)
    end

    return vector
end

function sparsify(
    array::ReadOnlyArray;
    copy::Bool = false,
    eltype::Maybe{Type} = nothing,
    indtype::Maybe{Type} = nothing,
)::AbstractArray
    parent_array = sparsify(parent(array); copy, eltype, indtype)
    if copy
        return parent_array
    elseif parent_array === parent(array)
        return array
    else
        return ReadOnlyArray(parent_array)
    end
end

function sparsify(
    array::PermutedDimsArray{T, 2, P, IP, A};
    copy::Bool = false,
    eltype::Maybe{Type} = nothing,
    indtype::Maybe{Type} = nothing,
)::AbstractMatrix where {T, P, IP, A}
    parent_array = sparsify(parent(array); copy, eltype, indtype)
    if parent_array === parent(array)
        return array
    else
        return PermutedDimsArray(parent_array, P)
    end
end

function sparsify(
    array::Transpose;
    copy::Bool = false,
    eltype::Maybe{Type} = nothing,
    indtype::Maybe{Type} = nothing,
)::AbstractArray
    parent_array = sparsify(parent(array); copy, eltype, indtype)
    if parent_array === parent(array)
        return array
    else
        return transpose(parent_array)
    end
end

function sparsify(
    array::Adjoint;
    copy::Bool = false,
    eltype::Maybe{Type} = nothing,
    indtype::Maybe{Type} = nothing,
)::AbstractArray
    parent_array = sparsify(parent(array); copy, eltype, indtype)
    if parent_array === parent(array)
        return array
    else
        return adjoint(parent_array)
    end
end

function sparsify(
    array::NamedArray;
    copy::Bool = false,
    eltype::Maybe{Type} = nothing,
    indtype::Maybe{Type} = nothing,
)::NamedArray
    parent_array = sparsify(parent(array); copy, eltype, indtype)
    if parent_array === parent(array)
        return array
    else
        return NamedArray(parent_array, array.dicts, array.dimnames)
    end
end

"""
    densify(matrix::AbstractMatrix; copy::Bool = false, eltype::Maybe{Type} = nothing)::AbstractMatrix
    densify(vector::AbstractVector; copy::Bool = false, eltype::Maybe{Type} = nothing)::AbstractVector

Return a dense version of an array, possibly forcing a different `eltype`. This will preserve the matrix layout (for
example, `densify` of a transposed matrix will be a transposed matrix). If `copy`, this will create a copy even if it is
already dense and has the correct `eltype`. The copy is never read-only. See
[`MatrixFormats`](@ref TanayLabUtilities.MatrixFormats) for when to use which function.

```jldoctest
using SparseArrays

# Dense

dense = rand(3, 4)
@assert densify(dense) === dense
@assert brief(dense) == "3 x 4 x Float64 in Columns (Dense)"

@assert densify(dense; copy = true) !== dense
@assert densify(dense; copy = true) == dense
@assert brief(densify(dense; copy = true)) == "3 x 4 x Float64 in Columns (Dense)"

@assert isapprox(densify(dense; eltype = Float32), dense)
@assert brief(densify(dense; eltype = Float32)) == "3 x 4 x Float32 in Columns (Dense)"

# No major axis

reshaped = reshape(1:12, 3, 4)
@assert brief(reshaped) == "3 x 4 x Int64 w/o major axis (ReshapedArray)"
@assert densify(reshaped) == reshaped
@assert brief(densify(reshaped)) == "3 x 4 x Int64 in Columns (Dense)"

# Sparse

sparse = SparseMatrixCSC([0 1 2; 3 4 0])

@assert densify(sparse) == sparse
@assert brief(densify(sparse)) == "2 x 3 x Int64 in Columns (Dense)"
@assert brief(densify(sparse; eltype = Int8)) == "2 x 3 x Int8 in Columns (Dense)"

# ReadOnly

read_only = read_only_array(sparse)
@assert densify(read_only) == read_only
@assert brief(read_only) == "2 x 3 x Int64 in Columns (ReadOnly, Sparse 4 (67%) [Int64])"
@assert brief(densify(read_only)) == "2 x 3 x Int64 in Columns (ReadOnly, Dense)"
@assert brief(densify(read_only; copy = true)) == "2 x 3 x Int64 in Columns (Dense)"

read_only = read_only_array(dense)
@assert densify(read_only) === read_only
@assert brief(densify(read_only; copy = true)) == "3 x 4 x Float64 in Columns (Dense)"

# Named

using NamedArrays

named = NamedArray(sparse)
@assert densify(named) == named
@assert brief(named) == "2 x 3 x Int64 in Columns (Named, Sparse 4 (67%) [Int64])"
@assert brief(densify(named)) == "2 x 3 x Int64 in Columns (Named, Dense)"

named = NamedArray(dense)
@assert densify(named) == dense

# Permuted

permuted = PermutedDimsArray(dense, (2, 1))
@assert densify(permuted) === permuted
@assert brief(permuted) == "4 x 3 x Float64 in Rows (Permute, Dense)"

unpermuted = PermutedDimsArray(dense, (1, 2))
@assert densify(unpermuted) === unpermuted
@assert brief(unpermuted) == "3 x 4 x Float64 in Columns (!Permute, Dense)"

permuted = PermutedDimsArray(sparse, (2, 1))
@assert densify(permuted) == permuted
@assert brief(permuted) == "3 x 2 x Int64 in Rows (Permute, Sparse 4 (67%) [Int64])"
@assert brief(densify(permuted)) == "3 x 2 x Int64 in Rows (Permute, Dense)"

unpermuted = PermutedDimsArray(sparse, (1, 2))
@assert densify(unpermuted) == unpermuted
@assert brief(unpermuted) == "2 x 3 x Int64 in Columns (!Permute, Sparse 4 (67%) [Int64])"
@assert brief(densify(unpermuted)) == "2 x 3 x Int64 in Columns (!Permute, Dense)"

# LinearAlgebra

transposed = transpose(dense)
@assert densify(transposed) === transposed
@assert brief(transposed) == "4 x 3 x Float64 in Rows (Transpose, Dense)"

adjointed = adjoint(dense)
@assert densify(adjointed) === adjointed
@assert brief(adjointed) == "4 x 3 x Float64 in Rows (Adjoint, Dense)"

transposed = transpose(sparse)
@assert densify(transposed) == transposed
@assert brief(transposed) == "3 x 2 x Int64 in Rows (Transpose, Sparse 4 (67%) [Int64])"
@assert brief(densify(transposed)) == "3 x 2 x Int64 in Rows (Transpose, Dense)"

adjointed = adjoint(sparse)
@assert densify(adjointed) == adjointed
@assert brief(adjointed) == "3 x 2 x Int64 in Rows (Adjoint, Sparse 4 (67%) [Int64])"
@assert brief(densify(adjointed)) == "3 x 2 x Int64 in Rows (Adjoint, Dense)"

# output

```

```jldoctest
using SparseArrays

# Sparse

sparse = SparseVector([0, 1, 2, 0])

@assert densify(sparse) == sparse
@assert brief(densify(sparse)) == "4 x Int64 (Dense)"

# Dense

dense = rand(4)
@assert densify(dense) === dense
@assert brief(dense) == "4 x Float64 (Dense)"

@assert densify(dense; copy = true) !== dense
@assert densify(dense; copy = true) == dense
@assert brief(densify(dense; copy = true)) == "4 x Float64 (Dense)"

@assert isapprox(densify(dense; eltype = Float32), dense)
@assert brief(densify(dense; eltype = Float32)) == "4 x Float32 (Dense)"

# output

```
"""
function densify(matrix::AbstractMatrix; copy::Bool = false, eltype::Maybe{Type} = nothing)::AbstractMatrix
    eltype = something(eltype, Base.eltype(matrix))

    if issparse(matrix) || copy || major_axis(matrix) === nothing || eltype != Base.eltype(matrix)
        matrix = dense_copy(matrix, eltype)
    end

    return matrix
end

function densify(vector::AbstractVector; copy::Bool = false, eltype::Maybe{Type} = nothing)::AbstractVector
    eltype = something(eltype, Base.eltype(vector))

    if issparse(vector) || copy || eltype != Base.eltype(vector)
        vector = Vector{eltype}(vector)
    end

    return vector
end

function densify(array::ReadOnlyArray; copy::Bool = false, eltype::Maybe{Type} = nothing)::AbstractArray
    parent_array = densify(parent(array); copy, eltype)
    if copy
        return parent_array
    elseif parent_array === parent(array)
        return array
    else
        return ReadOnlyArray(parent_array)
    end
end

function densify(
    array::PermutedDimsArray{T, 2, P, IP, A};
    copy::Bool = false,
    eltype::Maybe{Type} = nothing,
)::AbstractMatrix where {T, P, IP, A}
    parent_array = densify(parent(array); copy, eltype)
    if parent_array === parent(array)
        return array
    else
        return PermutedDimsArray(parent_array, P)
    end
end

function densify(array::Transpose; copy::Bool = false, eltype::Maybe = nothing)::AbstractArray
    parent_array = densify(parent(array); copy, eltype)
    if parent_array === parent(array)
        return array
    else
        return transpose(parent_array)
    end
end

function densify(array::Adjoint; copy::Bool = false, eltype::Maybe{Type} = nothing)::AbstractArray
    parent_array = densify(parent(array); copy, eltype)
    if parent_array === parent(array)
        return array
    else
        return adjoint(parent_array)
    end
end

function densify(array::NamedArray; copy::Bool = false, eltype::Maybe{Type} = nothing)::AbstractArray
    parent_array = densify(parent(array); copy, eltype)
    if parent_array === parent(array)
        return array
    else
        return NamedArray(parent_array, array.dicts, array.dimnames)
    end
end

# The index type of a sparse copy of the `array`: the given `indtype`, or the index type of a sparse `array`, or the
# smallest one that fits the length of a dense `array`.
function resolved_indtype(array::AbstractArray, indtype::Maybe{Type})::Type
    if indtype !== nothing
        return indtype
    elseif issparse(array)
        return SparseArrays.indtype(array)
    else
        return indtype_for_size(length(array))
    end
end

"""
    sparse_matrix_csc(
        matrix::AbstractMatrix;
        eltype::Maybe{Type} = nothing,
        indtype::Maybe{Type} = nothing
    )::SparseMatrixCSC

    sparse_matrix_csc(
        colptr::AbstractVector,
        rowval::AbstractVector,
        nzval::AbstractVector
    )::Union{ReadOnlyArray, SparseMatrixCSC}

Create a sparse column-major matrix. This differs from the simple `SparseMatrixCSC` in the following ways:

  - The integer index type is the smallest unsigned type that fits the data (`UInt16`, `UInt32`, or `UInt64`). This
    greatly reduces the size of large matrices.

  - If constructing the matrix from three vectors, then if any of them are `ReadOnlyArray`, this will return a
    `ReadOnlyArray` wrapper for the result (which will internally refer to the mutable arrays).

  - If `eltype` is specified, this will be the element type of the result.

```jldoctest
# Matrix

@assert brief(sparse_matrix_csc([0 1 2; 3 4 0])) == "2 x 3 x Int64 in Columns (Sparse 4 (67%) [UInt16])"
@assert brief(sparse_matrix_csc([0 1 2; 3 4 0]; eltype = Float32)) ==
        "2 x 3 x Float32 in Columns (Sparse 4 (67%) [UInt16])"
@assert brief(sparse_matrix_csc([0 1 2; 3 4 0]; indtype = UInt8)) == "2 x 3 x Int64 in Columns (Sparse 4 (67%) [UInt8])"

# Vectors

sparse = sparse_matrix_csc([0 1 2; 3 4 0])

@assert brief(sparse_matrix_csc(2, 3, sparse.colptr, sparse.rowval, sparse.nzval)) ==
        "2 x 3 x Int64 in Columns (Sparse 4 (67%) [UInt16])"
@assert brief(
    sparse_matrix_csc(
        2,
        3,
        read_only_array(sparse.colptr),
        read_only_array(sparse.rowval),
        read_only_array(sparse.nzval),
    ),
) == "2 x 3 x Int64 in Columns (ReadOnly, Sparse 4 (67%) [UInt16])";

# output

```
"""
function sparse_matrix_csc(
    matrix::AbstractMatrix;
    eltype::Maybe{Type} = nothing,
    indtype::Maybe{Type} = nothing,
)::SparseMatrixCSC
    eltype = something(eltype, Base.eltype(matrix))
    indtype = resolved_indtype(matrix, indtype)

    if issparse(matrix)
        if major_axis(matrix) == Rows
            matrix = relayout(matrix)
        end
        source_colptr = stored_colptr(matrix)
        n_stored = source_colptr[end] - 1
        colptr = Vector{indtype}(undef, size(matrix, 2) + 1)
        rowval = Vector{indtype}(undef, n_stored)
        nzval = Vector{eltype}(undef, n_stored)
        copy_stored_columns!(colptr, rowval, nzval, matrix, source_colptr)
        return SparseMatrixCSC(size(matrix)..., colptr, rowval, nzval)
    end

    if major_axis(matrix) === nothing
        # Reading the columns of a matrix without a layout would copy it anyway, and report that.
        matrix = plain_array(matrix)
    end
    n_nonzeros_per_column = dense_n_nonzeros_per_column(matrix)
    @assert n_nonzeros_per_column !== nothing
    return dense_sparse_matrix_csc(matrix, eltype, indtype, n_nonzeros_per_column)
end

function sparse_matrix_csc(
    n_columns::Integer,
    n_rows::Integer,
    colptr::AbstractVector,
    rowval::AbstractVector,
    nzval::AbstractVector,
)::Union{ReadOnlyArray, SparseMatrixCSC}
    if is_read_only_array(colptr) || is_read_only_array(rowval) || is_read_only_array(nzval)
        return ReadOnlyArray(
            SparseMatrixCSC(n_columns, n_rows, plain_array(colptr), plain_array(rowval), plain_array(nzval)),
        )
    else
        return SparseMatrixCSC(n_columns, n_rows, colptr, rowval, nzval)
    end
end

# The number of non-zero values in each column of a dense `matrix`, or in each row if it is row-major, counted in
# parallel. This is `nothing` for a sparse array, a vector, or a matrix without a layout.
function dense_n_nonzeros_per_column(array::AbstractArray)::Maybe{Vector{Int}}
    if !(array isa AbstractMatrix) || issparse(array) || major_axis(array) === nothing
        return nothing
    end
    columns_matrix = major_axis(array) == Rows ? flip(array) : array
    n_nonzeros_per_column = Vector{Int}(undef, size(columns_matrix, 2))
    parallel_foreach_column_wo_rng(columns_matrix; name = "n_nonzeros_per_column") do _, column_index, column
        n_nonzeros_per_column[column_index] = count(!iszero, column)
        return nothing
    end
    return n_nonzeros_per_column
end

# A `SparseMatrixCSC` of a dense `matrix`, given the `dense_n_nonzeros_per_column`. Its columns are filled in parallel,
# converting the values to the `eltype` as they are written. A row-major `matrix` is built from its flip, which is read
# by columns, and is then relayouted.
function dense_sparse_matrix_csc(
    matrix::AbstractMatrix,
    eltype::Type{E},
    indtype::Type{I},
    n_nonzeros_per_column::AbstractVector{<:Integer},
)::SparseMatrixCSC{E, I} where {E, I}
    if major_axis(matrix) == Rows
        return flipped(dense_sparse_matrix_csc(flip(matrix), eltype, indtype, n_nonzeros_per_column))
    end

    n_rows, n_columns = size(matrix)
    colptr = Vector{indtype}(undef, n_columns + 1)
    colptr[1] = 1
    copyto!(colptr, 2, n_nonzeros_per_column, 1, n_columns)
    cumsum!(colptr, colptr)
    rowval = Vector{indtype}(undef, colptr[end] - 1)
    nzval = Vector{eltype}(undef, colptr[end] - 1)

    parallel_foreach_column_wo_rng(matrix; name = "sparse_matrix_csc") do _, column_index, column
        position = colptr[column_index]
        @inbounds for row_index in eachindex(column)
            value = column[row_index]
            if !iszero(value)
                rowval[position] = row_index
                nzval[position] = value
                position += 1
            end
        end
        return nothing
    end

    return SparseMatrixCSC(n_rows, n_columns, colptr, rowval, nzval)
end

"""
    sparse_vector(
        vector::AbstractMatrix;
        eltype::Maybe{Type} = nothing,
        indtype::Maybe{Type} = nothing,
    )::SparseVector

    sparse_vector(
        size::Integer,
        inzind::AbstractVector,
        nzval::AbstractVector
    )::Union{ReadOnlyArray, SparseVector}

Create a sparse vector. This differs from the simple `SparseVector` in the following ways:

  - The integer index type is the smallest unsigned type that fits the data (`UInt16`, `UInt32`, or `UInt64`). This
    greatly reduces the size of large matrices.

  - If constructing the vector from two vectors, then if any of them are `ReadOnlyArray`, this will return a
    `ReadOnlyArray` wrapper for the result (which will internally refer to the mutable arrays).

  - If `eltype` is specified, this will be the element type of the result.

```jldoctest
# Vector

@assert brief(sparse_vector([0, 1, 2])) == "3 x Int64 (Sparse 2 (67%) [UInt16])"
@assert brief(sparse_vector([0, 1, 2]; eltype = Float32)) == "3 x Float32 (Sparse 2 (67%) [UInt16])"

# Vectors

@assert brief(sparse_vector(3, [1, 3], [1.0, 2.0])) == "3 x Float64 (Sparse 2 (67%) [Int64])"
@assert brief(sparse_vector(3, read_only_array([1, 3]), read_only_array([1.0, 2.0]))) ==
        "3 x Float64 (ReadOnly, Sparse 2 (67%) [Int64])"

# output

```
"""
function sparse_vector(
    vector::AbstractVector;
    eltype::Maybe{Type} = nothing,
    indtype::Maybe{Type} = nothing,
)::SparseVector
    eltype = something(eltype, Base.eltype(vector))
    indtype = resolved_indtype(vector, indtype)

    # The constructor reads a wrapped or lazy vector element by element, so it gets plain storage.
    vector = plain_array(vector)
    if eltype != Base.eltype(vector)
        if vector isa SparseVector
            nzind = Vector{indtype}(vector.nzind)
        else
            vector = SparseVector{Base.eltype(vector), indtype}(vector)
            nzind = vector.nzind
        end
        return SparseVector{eltype, indtype}(length(vector), nzind, Vector{eltype}(vector.nzval))
    else
        return SparseVector{eltype, indtype}(vector)
    end
end

function sparse_vector(size::Integer, nzind::AbstractVector, nzval::AbstractVector)::Union{ReadOnlyArray, SparseVector}
    if is_read_only_array(nzind) || is_read_only_array(nzval)
        return read_only_array(SparseVector(size, plain_array(nzind), plain_array(nzval)))
    else
        return SparseVector(size, nzind, nzval)
    end
end

"""
    sparse_mask_vector(
        size::Integer,
        inzind::AbstractVector
    )::Union{ReadOnlyArray, SparseVector{Bool}}

Create a sparse mask vector using only the indices of the `true` entries. Alas, this still needs to allocate
a vector of `Bool` for the data.

```jldoctest
@assert brief(sparse_mask_vector(3, [1, 3])) == "3 x Bool (Sparse 2 (67%) [Int64])"
@assert brief(sparse_mask_vector(3, read_only_array([1, 3]))) == "3 x Bool (ReadOnly, Sparse 2 (67%) [Int64])"

# output

```
"""
function sparse_mask_vector(size::Integer, indptr::AbstractVector)::Union{ReadOnlyArray, SparseVector{Bool}}
    if is_read_only_array(indptr)
        return read_only_array(SparseVector(size, plain_array(indptr), fill(true, length(indptr))))
    else
        return SparseVector(size, indptr, fill(true, length(indptr)))
    end
end

"""
    dense_mask_vector(
        size::Integer,
        inzind::AbstractVector
    )::Vector{Bool}

Create a dense mask vector using only the indices of the `true` entries.

```jldoctest
println(brief(dense_mask_vector(4, [1, 3])))

# output

4 x Bool (Dense; 2 (50%) true)
```
"""
function dense_mask_vector(size::Integer, indptr::AbstractVector)::Vector{Bool}
    vector = zeros(Bool, size)
    vector[indptr] .= true
    return vector
end

"""
    indtype_for_size(size::Integer; preferred_indtype::Maybe{Type} = nothing)::Type

Return the smallest unsigned integer data type which is large enough to hold indices and offsets for a `SparseMatrixCSC`
matrix of some `size` (total number of elements). We use `UInt16` for small data, `UInt32` for medium data, and `UInt64`
only for very large data, because smaller index types drastically reduce the amount of space used.

If a `preferred_indtype` is given, and it is large enough, it is returned instead.

```jldoctest
println(1000 => indtype_for_size(1000))
println(10000000 => indtype_for_size(10000000))
println(10000000000 => indtype_for_size(10000000000))
println(1000 => indtype_for_size(1000; preferred_indtype = Int32))
println(100000 => indtype_for_size(100000; preferred_indtype = Int16))

# output

1000 => UInt16
10000000 => UInt32
10000000000 => UInt64
1000 => Int32
100000 => UInt32
```
"""
function indtype_for_size(size::Integer; preferred_indtype::Maybe{Type} = nothing)::Type
    # A `colptr` holds offsets up to `size + 1`.
    if preferred_indtype !== nothing && size < typemax(preferred_indtype)
        return preferred_indtype
    elseif size < typemax(UInt16)
        return UInt16
    elseif size < typemax(UInt32)
        return UInt32
    else
        return UInt64
    end
end

# The flip of a matrix. This is a method of the `flipped` of `MatrixLayouts`, which comes before the parallel loops and
# the index types it uses. A sparse result keeps the index type of the `matrix` unless it is too small for it (e.g., a
# view that repeats columns).
function MatrixLayouts.flipped(matrix::AbstractMatrix)::AbstractMatrix
    return flame_timed("flipped") do
        axis = require_major_axis(matrix)
        if axis == Rows
            return flip(flipped(flip(matrix)))
        end
        @assert axis == Columns

        n_rows, n_columns = size(matrix)
        if issparse(matrix)
            n_stored = stored_colptr(matrix)[end] - 1
            canonical_matrix = canonical_array(matrix)
            index_type = indtype_for_size(
                max(n_columns, n_stored);
                preferred_indtype = SparseArrays.indtype(
                    canonical_matrix isa SubArray ? parent(canonical_matrix) : canonical_matrix,
                ),
            )
            result = flipped_sparse(matrix, n_stored, index_type)
        else
            result = Matrix{eltype(matrix)}(undef, n_columns, n_rows)
            relayout!(flip(result), matrix)
        end

        @assert major_axis(result) == Columns
        @assert size(result, Rows) == size(matrix, Columns)
        @assert size(result, Columns) == size(matrix, Rows)

        return result
    end
end

# The flip of a column-major sparse `matrix` with `n_stored` stored values, with indices of the type `I`.
function flipped_sparse(
    matrix::AbstractMatrix{T},
    n_stored::Integer,
    ::Type{I},
)::SparseMatrixCSC{T, I} where {T, I <: Integer}
    n_rows, n_columns = size(matrix)
    colptr = fill(I(n_stored + 1), n_rows + 1)
    colptr[1] = 1
    result = SparseMatrixCSC(n_columns, n_rows, colptr, Vector{I}(undef, n_stored), Vector{T}(undef, n_stored))
    relayout!(flip(result), matrix)
    return result
end

"""
    bestify(
        matrix::AbstractMatrix;
        min_sparse_saving_fraction::AbstractFloat = $(DEFAULT.min_sparse_saving_fraction),
        min_sparse_saving_kb::Real = $(DEFAULT.min_sparse_saving_kb),
        copy::Bool = false,
        eltype::Maybe{Type} = nothing,
        indtype::Maybe{Type} = nothing,
    )::AbstractMatrix

    bestify(
        matrix::AbstractVector;
        min_sparse_saving_fraction::AbstractFloat = $(DEFAULT.min_sparse_saving_fraction),
        min_sparse_saving_kb::Real = $(DEFAULT.min_sparse_saving_kb),
        copy::Bool = false,
        eltype::Maybe{Type} = nothing,
        indtype::Maybe{Type} = nothing,
    )::AbstractVector

Return a "best" (dense or sparse) version of an array, which takes the least storage. A change of format must save
enough to matter: at least `min_sparse_saving_fraction` of the current storage, and at least `min_sparse_saving_kb`
kilobytes (binary, 1 KB = 1024 bytes; the default is one memory page). The sparse format is chosen if it saves that much
relative to the dense format. If `copy`, this will create a copy even if it is already in the best format. The copy is
never read-only. See [`MatrixFormats`](@ref TanayLabUtilities.MatrixFormats) for when to use which function.

If `eltype` is specified, computes the savings (and creates the "best" version) using this element type. If `indtype`
is specified, a sparse result uses it. Otherwise, a sparse result uses the smallest index type that fits it (see
[`indtype_for_size`](@ref)). A sparse array switches to that smaller index type only if this saves enough relative to
its current storage, or if it is copied anyway.

```jldoctest
using LinearAlgebra

# Dense

dense = zeros(Int32, 100, 100)
dense[:, 1:30] .= 1

@assert bestify(dense) == dense
@assert brief(bestify(dense)) == "100 x 100 x Int32 in Columns (Sparse 3,000 (30%) [UInt16])"

@assert bestify(dense; min_sparse_saving_fraction = 0.6) === dense

# Sparse

sparse = sparse_matrix_csc(dense)
@assert bestify(sparse) === sparse
@assert brief(sparse) == "100 x 100 x Int32 in Columns (Sparse 3,000 (30%) [UInt16])"

# ReadOnly

read_only = read_only_array(dense)
@assert bestify(read_only; min_sparse_saving_fraction = 0.6) === read_only
@assert brief(read_only) == "100 x 100 x Int32 in Columns (ReadOnly, Dense)"

@assert bestify(read_only) == read_only
@assert brief(bestify(read_only)) == "100 x 100 x Int32 in Columns (ReadOnly, Sparse 3,000 (30%) [UInt16])"
@assert brief(bestify(read_only; copy = true)) == "100 x 100 x Int32 in Columns (Sparse 3,000 (30%) [UInt16])"

read_only = read_only_array(sparse)
@assert bestify(read_only) === read_only
@assert brief(read_only) == "100 x 100 x Int32 in Columns (ReadOnly, Sparse 3,000 (30%) [UInt16])"
@assert brief(bestify(read_only; copy = true)) == "100 x 100 x Int32 in Columns (Sparse 3,000 (30%) [UInt16])"

@assert bestify(read_only; min_sparse_saving_fraction = 0.6) == read_only
@assert brief(bestify(read_only; min_sparse_saving_fraction = 0.6)) == "100 x 100 x Int32 in Columns (ReadOnly, Dense)"

# Named

using NamedArrays

named = NamedArray(dense)
@assert bestify(named; min_sparse_saving_fraction = 0.6) === named
@assert brief(named) == "100 x 100 x Int32 in Columns (Named, Dense)"

@assert bestify(named) == named
@assert brief(bestify(named)) == "100 x 100 x Int32 in Columns (Named, Sparse 3,000 (30%) [UInt16])"

named = NamedArray(sparse)
@assert bestify(named) === named
@assert brief(named) == "100 x 100 x Int32 in Columns (Named, Sparse 3,000 (30%) [UInt16])"

@assert bestify(named; min_sparse_saving_fraction = 0.6) == named
@assert brief(bestify(named; min_sparse_saving_fraction = 0.6)) == "100 x 100 x Int32 in Columns (Named, Dense)"

# Permuted

permuted = PermutedDimsArray(dense, (2, 1))
@assert bestify(permuted; min_sparse_saving_fraction = 0.6) === permuted
@assert brief(permuted) == "100 x 100 x Int32 in Rows (Permute, Dense)"

@assert bestify(permuted) == permuted
@assert brief(bestify(permuted)) == "100 x 100 x Int32 in Rows (Permute, Sparse 3,000 (30%) [UInt16])"

permuted = PermutedDimsArray(sparse, (1, 2))
@assert bestify(permuted) === permuted
@assert brief(permuted) == "100 x 100 x Int32 in Columns (!Permute, Sparse 3,000 (30%) [UInt16])"

@assert bestify(permuted; min_sparse_saving_fraction = 0.6) == permuted
@assert brief(bestify(permuted; min_sparse_saving_fraction = 0.6)) == "100 x 100 x Int32 in Columns (!Permute, Dense)"

# LinearAlgebra

transposed = transpose(dense)
@assert bestify(transposed; min_sparse_saving_fraction = 0.6) === transposed
@assert brief(transposed) == "100 x 100 x Int32 in Rows (Transpose, Dense)"

@assert bestify(transposed) == transposed
@assert brief(bestify(transposed)) == "100 x 100 x Int32 in Rows (Transpose, Sparse 3,000 (30%) [UInt16])"

adjointed = adjoint(sparse)
@assert bestify(adjointed) === adjointed
@assert brief(adjointed) == "100 x 100 x Int32 in Rows (Adjoint, Sparse 3,000 (30%) [UInt16])"

@assert bestify(adjointed; min_sparse_saving_fraction = 0.6) == adjointed
@assert brief(bestify(adjointed; min_sparse_saving_fraction = 0.6)) == "100 x 100 x Int32 in Rows (Adjoint, Dense)"

# output

```

```jldoctest
using LinearAlgebra

# Dense

dense = zeros(Int32, 3000)
dense[1:1000] .= 1

@assert bestify(dense) == dense
@assert brief(bestify(dense)) == "3,000 x Int32 (Sparse 1,000 (33%) [UInt16])"

@assert bestify(dense; min_sparse_saving_fraction = 0.6) === dense

# Sparse

sparse = sparse_vector(dense)
@assert bestify(sparse) === sparse
@assert brief(sparse) == "3,000 x Int32 (Sparse 1,000 (33%) [UInt16])"

# output

```
"""
@documented function bestify(
    array::AbstractArray;
    min_sparse_saving_fraction::AbstractFloat = 0.25,
    min_sparse_saving_kb::Real = 4,
    copy::Bool = false,
    eltype::Maybe{Type} = nothing,
    indtype::Maybe{Type} = nothing,
)::AbstractArray
    eltype = something(eltype, Base.eltype(array))

    if issparse(array) && n_stored_values(array) === nothing
        # Counting the stored values of a view of some of the rows would scan them, so the view is copied once instead,
        # and the copy is the one compared.
        return bestify(
            sparsify(array; eltype, indtype, copy = true);
            min_sparse_saving_fraction,
            min_sparse_saving_kb,
            indtype,
        )
    end

    requested_indtype = indtype
    indtype = something(requested_indtype, smallest_indtype(array))
    n_nonzeros_per_column = dense_n_nonzeros_per_column(array)

    dense_storage = dense_array_storage(array; eltype)
    sparse_storage = sparse_array_storage(array; eltype, indtype, n_nonzeros_per_column)

    if !is_saving_enough(dense_storage, sparse_storage; min_sparse_saving_fraction, min_sparse_saving_kb)
        return densify(array; eltype, copy)
    end

    if issparse(array) && requested_indtype === nothing && !copy && eltype == Base.eltype(array)
        current_indtype = SparseArrays.indtype(array)
        current_storage = sparse_array_storage(array; eltype, indtype = current_indtype)
        if !is_saving_enough(current_storage, sparse_storage; min_sparse_saving_fraction, min_sparse_saving_kb)
            indtype = current_indtype
        end
    end

    if n_nonzeros_per_column !== nothing
        @assert array isa AbstractMatrix
        return dense_sparse_matrix_csc(array, eltype, indtype, n_nonzeros_per_column)
    end

    return sparsify(array; eltype, indtype, copy)
end

function bestify(
    array::ReadOnlyArray;
    min_sparse_saving_fraction::AbstractFloat = 0.25,
    min_sparse_saving_kb::Real = 4,
    copy::Bool = false,
    eltype::Maybe{Type} = nothing,
    indtype::Maybe{Type} = nothing,
)::AbstractArray
    parent_array = bestify(parent(array); min_sparse_saving_fraction, min_sparse_saving_kb, copy, eltype, indtype)
    if copy
        return parent_array
    elseif parent_array === parent(array)
        return array
    else
        return read_only_array(parent_array)
    end
end

function bestify(
    matrix::PermutedDimsArray{T, 2, P, IP, A};
    min_sparse_saving_fraction::AbstractFloat = 0.25,
    min_sparse_saving_kb::Real = 4,
    copy::Bool = false,
    eltype::Maybe{Type} = nothing,
    indtype::Maybe{Type} = nothing,
)::AbstractMatrix where {T, P, IP, A}
    parent_matrix = bestify(parent(matrix); min_sparse_saving_fraction, min_sparse_saving_kb, copy, eltype, indtype)
    if parent_matrix === parent(matrix)
        return matrix
    else
        return PermutedDimsArray(parent_matrix, P)
    end
end

function bestify(
    array::Transpose;
    min_sparse_saving_fraction::AbstractFloat = 0.25,
    min_sparse_saving_kb::Real = 4,
    copy::Bool = false,
    eltype::Maybe{Type} = nothing,
    indtype::Maybe{Type} = nothing,
)::AbstractArray
    parent_array = bestify(parent(array); min_sparse_saving_fraction, min_sparse_saving_kb, copy, eltype, indtype)
    if parent_array === parent(array)
        return array
    else
        return transpose(parent_array)
    end
end

function bestify(
    array::Adjoint;
    min_sparse_saving_fraction::AbstractFloat = 0.25,
    min_sparse_saving_kb::Real = 4,
    copy::Bool = false,
    eltype::Maybe{Type} = nothing,
    indtype::Maybe{Type} = nothing,
)::AbstractArray
    parent_array = bestify(parent(array); min_sparse_saving_fraction, min_sparse_saving_kb, copy, eltype, indtype)
    if parent_array === parent(array)
        return array
    else
        return adjoint(parent_array)
    end
end

function bestify(
    array::NamedArray;
    min_sparse_saving_fraction::AbstractFloat = 0.25,
    min_sparse_saving_kb::Real = 4,
    copy::Bool = false,
    eltype::Maybe{Type} = nothing,
    indtype::Maybe{Type} = nothing,
)::AbstractArray
    parent_array = bestify(parent(array); min_sparse_saving_fraction, min_sparse_saving_kb, copy, eltype, indtype)
    if parent_array === parent(array)
        return array
    else
        return NamedArray(parent_array, array.dicts, array.dimnames)
    end
end

# The smallest index type of a sparse version of the `array`. A sparse matrix needs it to hold its row indices and its
# column offsets, and a sparse vector its indices. A dense array may be as full as its length.
function smallest_indtype(array::AbstractArray)::Type
    if issparse(array) && array isa AbstractMatrix
        return indtype_for_size(max(size(array, 1), n_stored_values(array)))
    else
        return indtype_for_size(length(array))
    end
end

# Whether storing an array in `new_storage` bytes instead of `old_storage` bytes saves enough to matter.
function is_saving_enough(
    old_storage::Integer,
    new_storage::Integer;
    min_sparse_saving_fraction::AbstractFloat,
    min_sparse_saving_kb::Real,
)::Bool
    saving = old_storage - new_storage
    return saving >= old_storage * min_sparse_saving_fraction && saving >= min_sparse_saving_kb * 1024
end

# The storage of the `matrix` if it were sparse. A dense one has its `dense_n_nonzeros_per_column`, unless it has no
# layout.
function sparse_array_storage(
    matrix::AbstractMatrix;
    eltype::Type,
    indtype::Type,
    n_nonzeros_per_column::Maybe{AbstractVector{<:Integer}} = nothing,
)::Int64
    if issparse(matrix)
        n_nz = nnz(matrix)
    elseif n_nonzeros_per_column !== nothing
        n_nz = sum(n_nonzeros_per_column)
    else
        n_nz = count(!iszero, matrix)
    end

    return n_nz * (sizeof(eltype) + sizeof(indtype)) + (size(matrix, Columns) + 1) * sizeof(indtype)
end

function sparse_array_storage(
    vector::AbstractVector;
    eltype::Type,
    indtype::Type,
    n_nonzeros_per_column::Nothing = nothing,  # NOLINT
)::Int64
    if issparse(vector)
        n_nz = nnz(vector)
    else
        n_nz = count(!iszero, vector)
    end

    return n_nz * (sizeof(eltype) + sizeof(indtype))
end

function dense_array_storage(array::AbstractArray; eltype::Type)::Int64
    return length(array) * sizeof(eltype)
end

# Some arrays which wrap a sparse array have no `indtype` or `nnz`. Each method below is defined only while it is
# missing, because overwriting an existing method fails precompilation.

# SparseArrays 1.12.0 has no `indtype` of its `ReadOnly`.
@static if !hasmethod(SparseArrays.indtype, Tuple{ReadOnlyArray})
    function SparseArrays.indtype(read_only::ReadOnlyArray)::Type
        return SparseArrays.indtype(parent(read_only))
    end
end

# SparseArrays 1.12.0 has an `indtype` only of a `SubArray` of a column of a sparse matrix, or of a range of a sparse
# vector.
@static if !hasmethod(SparseArrays.indtype, Tuple{SubArray})
    function SparseArrays.indtype(sub_array::SubArray)::Type
        return SparseArrays.indtype(parent(sub_array))
    end
end

# SparseArrays 1.12.0 has no `indtype` of a `Transpose`.
@static if !hasmethod(SparseArrays.indtype, Tuple{Transpose})
    function SparseArrays.indtype(transposed::Transpose)::Type
        return SparseArrays.indtype(parent(transposed))
    end
end

# SparseArrays 1.12.0 has no `indtype` of an `Adjoint`.
@static if !hasmethod(SparseArrays.indtype, Tuple{Adjoint})
    function SparseArrays.indtype(adjointed::Adjoint)::Type
        return SparseArrays.indtype(parent(adjointed))
    end
end

# SparseArrays 1.12.0 has no `indtype` of a `PermutedDimsArray`.
@static if !hasmethod(SparseArrays.indtype, Tuple{PermutedDimsArray})
    function SparseArrays.indtype(permuted::PermutedDimsArray)::Type
        return SparseArrays.indtype(parent(permuted))
    end
end

# SparseArrays 1.12.0 has no `nnz` of its `ReadOnly`.
@static if !hasmethod(SparseArrays.nnz, Tuple{ReadOnlyArray})
    function SparseArrays.nnz(read_only::ReadOnlyArray)::Integer
        return SparseArrays.nnz(parent(read_only))
    end
end

# SparseArrays 1.12.0 has no `nnz` of a `SubArray` of its `ReadOnly`.
@static if !hasmethod(SparseArrays.nnz, Tuple{SubArray{T, N, ReadOnlyArray{T, N, R}, I, L} where {T, N, R, I, L}})
    function SparseArrays.nnz(
        sub_read_only::SubArray{T, N, ReadOnlyArray{T, N, R}, I, L},
    )::Integer where {T, N, R, I, L}
        return nnz(
            SubArray{T, N, R, I, L}(
                parent(parent(sub_read_only)),
                sub_read_only.indices,
                sub_read_only.offset1,
                sub_read_only.stride1,
            ),
        )
    end
end

# NamedArrays 0.10.5 has no `indtype` of a `NamedArray`.
@static if !hasmethod(SparseArrays.indtype, Tuple{NamedArray})
    function SparseArrays.indtype(named::NamedArray)::Type
        return SparseArrays.indtype(named.array)
    end
end

# NamedArrays 0.10.5 has no `nnz` of a `NamedArray`.
@static if !hasmethod(SparseArrays.nnz, Tuple{NamedArray})
    function SparseArrays.nnz(named::NamedArray)::Integer
        return SparseArrays.nnz(named.array)
    end
end

"""
    colptr(sparse::AbstractMatrix)::AbstractVector{<:Integer}

Return the `colptr` of a `sparse` matrix.

```jldoctest
using NamedArrays
using SparseArrays

sparse_matrix = SparseMatrixCSC([0 1 2; 3 4 0])
@assert colptr(sparse_matrix) === sparse_matrix.colptr;
@assert colptr(read_only_array(sparse_matrix)) === sparse_matrix.colptr;
@assert colptr(NamedArray(sparse_matrix)) === sparse_matrix.colptr;

# output

```
"""
function colptr(read_only::SparseArrays.ReadOnly)::AbstractVector
    return colptr(parent(read_only))
end

function colptr(matrix::SparseMatrixCSC)::AbstractVector
    return matrix.colptr
end

function colptr(named::NamedArray)::AbstractVector
    @assert issparse(parent(named))
    return colptr(parent(named))
end

"""
    nzind(sparse::AbstractVector)::AbstractVector{<:Integer}

Return the `nzind` of a `sparse` vector. For a view of a column of a sparse matrix, these are the rows of its stored
values.

```jldoctest
using NamedArrays
using SparseArrays

sparse_vector = SparseVector([0, 1, 2])
@assert nzind(sparse_vector) === sparse_vector.nzind;
@assert nzind(read_only_array(sparse_vector)) === sparse_vector.nzind;
@assert nzind(NamedArray(sparse_vector)) === sparse_vector.nzind;
@assert nzind(view(SparseMatrixCSC([0 1; 2 3]), :, 2)) == [1, 2];

# output

```
"""
function nzind(read_only::SparseArrays.ReadOnly)::AbstractVector
    return nzind(parent(read_only))
end

function nzind(vector::SparseVector)::AbstractVector
    return vector.nzind
end

function nzind(column::SparseArrays.SparseColumnView)::AbstractVector
    return SparseArrays.nonzeroinds(column)
end

function nzind(named::NamedArray)::AbstractVector
    @assert issparse(parent(named))
    return nzind(parent(named))
end

"""
    nzval(sparse::AbstractArray)::AbstractVector

Return the `nzval` of a `sparse` array. For a view of a column of a sparse matrix, these are its stored values.

```jldoctest
using NamedArrays
using SparseArrays

sparse_matrix = SparseMatrixCSC([0 1 2; 3 4 0])
@assert nzval(sparse_matrix) === sparse_matrix.nzval;
@assert nzval(read_only_array(sparse_matrix)) === sparse_matrix.nzval;
@assert nzval(NamedArray(sparse_matrix)) === sparse_matrix.nzval;
@assert nzval(view(sparse_matrix, :, 2)) == [1, 4];

sparse_vector = SparseVector([0, 1, 2])
@assert nzval(sparse_vector) === sparse_vector.nzval;
@assert nzval(read_only_array(sparse_vector)) === sparse_vector.nzval;
@assert nzval(NamedArray(sparse_vector)) === sparse_vector.nzval;

# output

```
"""
function nzval(vector::SparseVector)::AbstractVector
    return vector.nzval
end

function nzval(column::SparseArrays.SparseColumnView)::AbstractVector
    return nonzeros(column)
end

function nzval(matrix::SparseMatrixCSC)::AbstractVector
    return matrix.nzval
end

function nzval(read_only::SparseArrays.ReadOnly)::AbstractVector
    return nzval(parent(read_only))
end

function nzval(named::NamedArray)::AbstractVector
    @assert issparse(parent(named))
    return nzval(parent(named))
end

"""
    rowval(sparse::AbstractArray)::AbstractVector{<Integer}

Return the `rowval` of a `sparse` array.

```jldoctest
using NamedArrays
using SparseArrays

sparse_matrix = SparseMatrixCSC([0 1 2; 3 4 0])
@assert rowval(sparse_matrix) === sparse_matrix.rowval;
@assert rowval(read_only_array(sparse_matrix)) === sparse_matrix.rowval;
@assert rowval(NamedArray(sparse_matrix)) === sparse_matrix.rowval;

# output

```
"""
function rowval(matrix::SparseMatrixCSC)::AbstractVector
    return matrix.rowval
end

function rowval(read_only::SparseArrays.ReadOnly)::AbstractVector
    return rowval(parent(read_only))
end

function rowval(named::NamedArray)::AbstractVector
    @assert issparse(parent(named))
    return rowval(parent(named))
end

"""
    embed_dense_matrix_in_sparse_matrix(
        matrix::AbstractMatrix{T};
        rows_indices::AbstractVector{<:Integer},
        n_rows::Integer,
        columns_indices::AbstractVector{<:Integer},
        n_columns::Integer,
    )::SparseMatrixCSC{T} where {T}

Embed a dense `matrix` into a sparse matrix of size `n_rows` x `n_columns`. The dense matrix values are placed at the
positions given by `rows_indices` (which must be sorted) and `columns_indices` (which must be sorted). All entries of
the dense matrix are assumed to be non-zero.

!!! note

    If the `matrix` is a plain `Matrix` (possibly wrapped), the returned sparse matrix uses its storage. It just wraps
    it with appropriate indices to appear as a larger sparse matrix. Otherwise (e.g., a transpose or a view), the
    returned sparse matrix uses a column-major copy of it.

```jldoctest
using SparseArrays

dense = rand(Float32, 3, 4)
sparse = embed_dense_matrix_in_sparse_matrix(
    dense;
    rows_indices = [1, 3, 5],
    n_rows = 5,
    columns_indices = [2, 3, 4, 6],
    n_columns = 6,
)

@assert all(sparse[[1, 3, 5], [2, 3, 4, 6]] .== dense)
@assert all(sparse[[2, 4], :] .== 0)
@assert all(sparse[:, [1, 5]] .== 0)

# output

```
"""
function embed_dense_matrix_in_sparse_matrix(
    matrix::AbstractMatrix{T};
    rows_indices::AbstractVector{<:Integer},
    n_rows::Integer,
    columns_indices::AbstractVector{<:Integer},
    n_columns::Integer,
)::SparseMatrixCSC{T} where {T}
    n_dense_rows = length(rows_indices)
    n_dense_cols = length(columns_indices)
    @assert size(matrix) == (n_dense_rows, n_dense_cols)

    index_type = indtype_for_size(n_rows * n_columns)

    colptr = zeros(index_type, n_columns + 1)
    colptr[1] = 1
    @views colptr[2:end][columns_indices] .= n_dense_rows
    cumsum!(colptr, colptr)

    nnz = n_dense_rows * n_dense_cols
    rowval_vector = Vector{index_type}(undef, nnz)
    parallel_loop_wo_rng(1:n_dense_cols; name = "embed_dense_matrix_in_sparse_matrix") do dense_column_index
        offset = (dense_column_index - 1) * n_dense_rows
        @view(rowval_vector[(offset + 1):(offset + n_dense_rows)]) .= rows_indices
        return nothing
    end

    dense_matrix = plain_array(matrix)
    if !(dense_matrix isa Matrix)
        dense_matrix = Matrix{T}(dense_matrix)
    end

    return SparseMatrixCSC(n_rows, n_columns, colptr, rowval_vector, vec(dense_matrix))
end

"""
    embed_sparse_matrix_in_sparse_matrix(
        matrix::SparseMatrixCSC{T};
        rows_indices::AbstractVector{<:Integer},
        n_rows::Integer,
        columns_indices::AbstractVector{<:Integer},
        n_columns::Integer,
    )::SparseMatrixCSC{T} where {T}

Embed a sparse `matrix` into a larger sparse matrix of size `n_rows` x `n_columns`. The sparse matrix non-zero values
are placed at the positions given by `rows_indices` (which must be sorted) and `columns_indices` (which must be sorted),
which remap the row and column indices of the input matrix.

!!! note

    The returned sparse matrix uses the same `nzval` storage as the provided sparse matrix. Only the `colptr` and
    `rowval` arrays are newly allocated with remapped indices.

```jldoctest
using SparseArrays

input = sparse([1, 2, 1], [1, 2, 3], Float32[10, 20, 30], 2, 3)
result = embed_sparse_matrix_in_sparse_matrix(
    input;
    rows_indices = [2, 4],
    n_rows = 5,
    columns_indices = [1, 3, 5],
    n_columns = 6,
)

@assert result[2, 1] == 10
@assert result[4, 3] == 20
@assert result[2, 5] == 30
@assert nnz(result) == 3
@assert size(result) == (5, 6)

# output

```
"""
function embed_sparse_matrix_in_sparse_matrix(
    matrix::SparseMatrixCSC{T};
    rows_indices::AbstractVector{<:Integer},
    n_rows::Integer,
    columns_indices::AbstractVector{<:Integer},
    n_columns::Integer,
)::SparseMatrixCSC{T} where {T}
    @assert size(matrix, 1) == length(rows_indices)
    @assert size(matrix, 2) == length(columns_indices)

    index_type = indtype_for_size(n_rows * n_columns)

    old_colptr = matrix.colptr
    old_rowval = matrix.rowval

    new_colptr = zeros(index_type, n_columns + 1)
    new_colptr[1] = 1
    @views new_colptr[2:end][columns_indices] .= diff(old_colptr)
    cumsum!(new_colptr, new_colptr)

    new_rowval = Vector{index_type}(undef, nnz(matrix))
    parallel_loop_wo_rng(1:length(columns_indices); name = "embed_sparse_matrix_in_sparse_matrix") do column_index
        @inbounds for position in old_colptr[column_index]:(old_colptr[column_index + 1] - 1)
            new_rowval[position] = rows_indices[old_rowval[position]]
        end
        return nothing
    end

    return SparseMatrixCSC(n_rows, n_columns, new_colptr, new_rowval, matrix.nzval)
end

# The owners of the memory wrapped by `reinterpreted_array`, by the `objectid` of the wrapping `Memory`. Every array
# sharing the memory references that same `Memory` (even a `reshape`, which is another `Array`). A finalizer can't keep
# an owner alive, since the GC doesn't trace a finalizer's closure. So this table holds the owner, and the `Memory`'s
# finalizer removes it. An `objectid` is reused only after its object is freed, which is after the finalizer ran.
const PINNED_OWNERS = Dict{UInt, Any}()

# Finalizers can't wait on a `ReentrantLock`. A `SpinLock` disables finalizers on the thread holding it, so a GC inside
# the critical section can't run `unpin_owner` on that thread.
const PINNED_OWNERS_LOCK = Threads.SpinLock()

function pin_owner!(memory::Memory, owner::Any)::Nothing
    lock(PINNED_OWNERS_LOCK) do
        PINNED_OWNERS[objectid(memory)] = owner
        return nothing
    end
    finalizer(unpin_owner, memory)
    return nothing
end

function unpin_owner(memory::Memory)::Nothing
    lock(PINNED_OWNERS_LOCK) do
        delete!(PINNED_OWNERS, objectid(memory))
        return nothing
    end
    return nothing
end

"""
    reinterpreted_array(
        ::Type{T},
        bytes::AbstractVector{UInt8},
        dims::Union{Integer, Tuple{Vararg{Integer}}};
        offset::Integer = 0,
    )::Array{T} where {T}

Return an `Array{T}` of shape `dims` that shares the memory of the `bytes`, starting at byte `offset`. Unlike
`reinterpret`, the result is a plain `Array`. The `bytes` may be a `Vector{UInt8}`, or a contiguous view of one.

The `bytes` stay alive as long as any array sharing the result's memory does. This includes a `reshape` or a `view` of
the result. A global table holds the `bytes` until the shared memory is collected.

The `T` must be a bits type. The data must fit in the `bytes`, and its start must be aligned for `T`.

```jldoctest
bytes = Vector{UInt8}(reinterpret(UInt8, Float64[1, 2]))
reinterpreted_array(Float64, bytes, 2)

# output

2-element Vector{Float64}:
 1.0
 2.0
```
"""
function reinterpreted_array(
    ::Type{T},
    bytes::Vector{UInt8},
    dims::Union{Integer, Tuple{Vararg{Integer}}};
    offset::Integer = 0,
)::Array{T} where {T}
    @assert isbitstype(T)
    element_count = dims isa Integer ? Int(dims) : Int(prod(dims))
    @assert 0 <= offset && offset + element_count * sizeof(T) <= length(bytes)
    if element_count == 0
        return Array{T}(undef, dims)
    end
    data_pointer = Ptr{T}(pointer(bytes, Int(offset) + 1))
    @assert UInt(data_pointer) % Base.datatype_alignment(T) == 0
    array = unsafe_wrap(Array, data_pointer, dims; own = false)
    pin_owner!(array.ref.mem, bytes)
    return array
end

function reinterpreted_array(
    ::Type{T},
    bytes::SubArray{UInt8, 1, Vector{UInt8}, Tuple{UnitRange{Int}}, true},
    dims::Union{Integer, Tuple{Vararg{Integer}}};
    offset::Integer = 0,
)::Array{T} where {T}
    @assert isbitstype(T)
    element_count = dims isa Integer ? Int(dims) : Int(prod(dims))
    @assert 0 <= offset && offset + element_count * sizeof(T) <= length(bytes)
    return reinterpreted_array(T, parent(bytes), dims; offset = first(parentindices(bytes)[1]) - 1 + offset)
end

end  # module
