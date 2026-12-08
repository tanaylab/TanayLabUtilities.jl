"""
Read-only vectors and matrices, by ab/using `SparseArrays.ReadOnly`. We need this because we want access to shared data
to be copy-free for efficiency (in particular, matrices can be several GBs). However, it would be very easy for the user
code to access vector or matrix data and accidentally modify it in-place, thereby corrupting it and causing all sort of
hard-to-debug hilarity. Julia in its infinite wisdom takes the view that "everything is mutable" so has no builtin
notion of "read-only view of an array", probably due to the general weakness of its type system (which might be a price
paid for efficient multiple dispatch?). Luckily `SparseArrays.ReadOnly` happens to implement something along these
lines, which we shamelessly ab/use for our purposes and re-export as `ReadOnlyArray`.

!!! note

    The read-only array functions below are restricted to dealing with normal (dense) arrays, `SparseArrays`,
    `NamedArrays`, `PermutedDimsArray`, `LinearAlgebra` arrays (specifically, `Transpose` and `Adjoint`), and views
    (`SubArray`), as these are the types we actually use. YMMV if using more exotic matrix types. In theory you could
    extend the implementation to cover such types as well.

When using "wrapper" array types, we try to push the "read-only-ness" as far down the stack of wrappers as possible.
Thus applying this to a `NamedArray`, `PermutedDimsArray`, `Transpose`, `Adjoint` or a view will wrap the `parent` of
the array rather than the array itself. However `SparseArrays` have chosen to implement `ReadOnly` as a wrapper around
`SparseArray` rather than as a wrapper for the internal data, presumably because it would have required them to
separately wrap each of the internal arrays. IMVHO it would have been better if they went that way anyway and in general
would have allowed for a wider range of array types for the internal arrays, as that would have allowed all sort of
interesting features (e.g., a sparse array whose structure is fixed but only the non-zero values are mutable, a
zero-copy sparse array whose data is a slice of a larger array, etc.). In general Julia's type hierarchy for arrays has
some rough spots we need to deal with, partially because of the type system limitations, and partially because of some
debatable decisions made when defining the core array types and conventions.
"""
module ReadOnlyArrays

export is_read_only_array
export read_only_array
export ReadOnlyArray

using LinearAlgebra
using NamedArrays
using SparseArrays

"""
A rename (and re-export) of `SparseArrays.ReadOnly`, an immutable wrapper of an array.
"""
const ReadOnlyArray = SparseArrays.ReadOnly

"""
    read_only_array(array::AbstractArray)::AbstractArray

An immutable view of an `array`, using `SparseArrays.ReadOnly`. If the array is already immutable, it is returned as-is.

```jldoctest
# Base

base = [0 1 2; 3 4 0]
@assert !is_read_only_array(base);

read_only = read_only_array(base)
@assert is_read_only_array(read_only);
@assert read_only_array(read_only) === read_only;

# Named

using NamedArrays

named = NamedArray(base)
@assert !is_read_only_array(named);

named_read_only = read_only_array(named)
@assert named_read_only isa NamedArray;
@assert is_read_only_array(named_read_only);
@assert read_only_array(named_read_only) === named_read_only;

# Permuted

permuted = PermutedDimsArray(base, (2, 1))
@assert !is_read_only_array(permuted);

permuted_read_only = read_only_array(permuted)
@assert permuted_read_only isa PermutedDimsArray;
@assert is_read_only_array(permuted_read_only);
@assert read_only_array(permuted_read_only) === permuted_read_only;

unpermuted = PermutedDimsArray(base, (1, 2))
@assert !is_read_only_array(unpermuted);

unpermuted_read_only = read_only_array(unpermuted)
@assert unpermuted_read_only isa PermutedDimsArray;
@assert is_read_only_array(unpermuted_read_only);
@assert read_only_array(unpermuted_read_only) === unpermuted_read_only;

# LinearAlgebra

using LinearAlgebra

transposed = transpose(base)
@assert !is_read_only_array(transposed);

transposed_read_only = read_only_array(transposed)
@assert transposed_read_only isa Transpose;
@assert is_read_only_array(transposed_read_only);
@assert read_only_array(transposed_read_only) === transposed_read_only;

adjointed = adjoint(base)
@assert !is_read_only_array(adjointed);

adjointed_read_only = read_only_array(adjointed)
@assert adjointed_read_only isa Adjoint;
@assert is_read_only_array(adjointed_read_only);
@assert read_only_array(adjointed_read_only) === adjointed_read_only;

# View

viewed = view(base, :, 2:3)
@assert !is_read_only_array(viewed);

viewed_read_only = read_only_array(viewed)
@assert viewed_read_only isa SubArray;
@assert is_read_only_array(viewed_read_only);
@assert read_only_array(viewed_read_only) === viewed_read_only;

# Sparse

using SparseArrays

sparse = SparseMatrixCSC(base)
@assert !is_read_only_array(sparse);

sparse_read_only = read_only_array(sparse)
@assert issparse(sparse_read_only);
@assert is_read_only_array(sparse_read_only);
@assert is_read_only_array(sparse_read_only);
@assert read_only_array(sparse_read_only) === sparse_read_only;

# output

```
"""
function read_only_array(array::AbstractArray)::AbstractArray
    return SparseArrays.ReadOnly(array)
end

function read_only_array(array::ReadOnlyArray)::AbstractArray
    return array
end

function read_only_array(array::PermutedDimsArray{T, 2, P, IP, A})::PermutedDimsArray where {T, P, IP, A}
    parent_array = parent(array)
    read_only_parent_array = read_only_array(parent_array)
    if read_only_parent_array === parent_array
        return array
    else
        return PermutedDimsArray(read_only_parent_array, P)  # NOJET
    end
end

function read_only_array(array::Transpose)::Transpose
    parent_array = parent(array)
    read_only_parent_array = read_only_array(parent_array)
    if read_only_parent_array === parent_array
        return array
    else
        return Transpose(read_only_parent_array)
    end
end

function read_only_array(array::Adjoint)::Adjoint
    parent_array = parent(array)
    read_only_parent_array = read_only_array(parent_array)
    if read_only_parent_array === parent_array
        return array
    else
        return Adjoint(read_only_parent_array)
    end
end

function read_only_array(array::SubArray)::SubArray
    parent_array = parent(array)
    read_only_parent_array = read_only_array(parent_array)
    if read_only_parent_array === parent_array
        return array
    else
        return view(read_only_parent_array, parentindices(array)...)
    end
end

function read_only_array(array::NamedArray)::NamedArray
    parent_array = array.array
    read_only_parent_array = read_only_array(parent_array)
    if read_only_parent_array === parent_array
        return array
    else
        return NamedArray(read_only_parent_array, array.dicts, array.dimnames)
    end
end

"""
    is_read_only_array(array::AbstractArray)::Bool

Return whether an `array` is immutable. See [`ReadOnlyArray`](@ref). A wrapper (`NamedArray`, `PermutedDimsArray`,
`Transpose`, `Adjoint`, or a view) is read-only if the array it wraps is. An array type that rejects writes by itself
should add a method returning `true`. This never reads the data of the `array`.
"""
function is_read_only_array(::AbstractArray)::Bool
    return false
end

function is_read_only_array(::SparseArrays.ReadOnly)::Bool
    return true
end

function is_read_only_array(array::Union{NamedArray, PermutedDimsArray, Transpose, Adjoint, SubArray})::Bool
    return is_read_only_array(parent(array))
end

end # module
