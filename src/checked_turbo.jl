"""
A `@turbo` loop that checks its arrays, and doesn't silently truncate 64-bit integers.

`LoopVectorization` picks one vector width for the whole loop. It uses the `promote_type` of the element types of the
loop's arrays and of its reductions. When this type is 4 bytes wide, `VectorizationBase` truncates every load of `Int64`
or `UInt64` values to their low 32 bits. This happens, for example, when the loop reads an `Int64` array and writes a
`Float32` array. The results are silently wrong from 2^31 on (reported as
[VectorizationBase.jl issue 133](https://github.com/JuliaSIMD/VectorizationBase.jl/issues/133)).
[`@checked_turbo`](@ref) runs such a loop without `@turbo` instead.
"""
module CheckedTurbo

export @checked_turbo

using ..Brief
using ..Handlers
using ..MatrixLayouts

using LoopVectorization

"""
    @checked_turbo [turbo_option = value...] for ... end

Run a loop with `LoopVectorization`'s `@turbo`, after checking each array the loop indexes. Each must be an
`AbstractVector` or an `AbstractMatrix` that `@turbo` can use (a strided array of a supported element type), or this
fails with a friendly error message. Any options are passed to `@turbo`.

If `@turbo` would truncate 64-bit integers, the loop runs as a plain `@inbounds` loop instead, and this invokes the
[`GLOBAL_INEFFICIENT_ACTION_HANDLER`](@ref). That happens when the loop reads or writes the values of an `Int64` or
`UInt64` array, and the `promote_type` of the element types of all its arrays and reductions is 4 bytes wide (e.g.
`Float32`). An array used only inside the index of another array doesn't count as read. The choice depends only on the
types, so the compiler keeps only one of the two loops, and the choice costs nothing when the loop runs.

```jldoctest
values = Float32[1, 2, 3]
doubled = Vector{Float32}(undef, 3)

@checked_turbo for index in 1:3
    doubled[index] = values[index] * 2
end

doubled

# output

3-element Vector{Float32}:
 2.0
 4.0
 6.0
```

```jldoctest
counts = Int64[2 ^ 33, 2 ^ 34]
fractions = Vector{Float32}(undef, 2)

TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = IgnoreHandler

@checked_turbo for index in 1:2
    fractions[index] = counts[index] / 2^34
end

println(fractions)

TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = ErrorHandler

@checked_turbo for index in 1:2
    fractions[index] = counts[index] / 2^34
end

# output

Float32[0.5, 1.0]
ERROR: not vectorized, since @turbo would truncate 64-bit integers
for the element types: Float32, Int64
in: none:2
```
"""
macro checked_turbo(arguments...)
    loop = arguments[end]
    turbo_options = arguments[1:(end - 1)]
    @assert loop isa Expr && loop.head === :for "@checked_turbo needs a for loop: $(loop)"

    value_arrays = Any[]
    index_arrays = Any[]
    collect_arrays!(value_arrays, index_arrays, loop, false)
    unique!(value_arrays)
    index_arrays = setdiff(unique(index_arrays), value_arrays)
    all_arrays = vcat(value_arrays, index_arrays)

    loop_set = LoopVectorization.LoopSet(deepcopy(loop), __module__)  # NOJET
    reductions = Symbol[LoopVectorization.name(loop_set.operations[index]) for index in loop_set.outer_reductions]

    source_file = string(__source__.file)
    source_line = __source__.line
    checks = Expr[
        :($(@__MODULE__).check_turbo_array($source_file, $source_line, $(string(array)), $array)) for
        array in all_arrays
    ]
    value_arrays_tuple = Expr(:tuple, value_arrays...)
    all_arrays_tuple = Expr(:tuple, all_arrays...)
    reductions_tuple = Expr(:tuple, reductions...)
    turbo_loop = Expr(:macrocall, GlobalRef(LoopVectorization, Symbol("@turbo")), __source__, turbo_options..., loop)
    plain_loop = Expr(:macrocall, Symbol("@inbounds"), __source__, loop)

    return esc(
        quote
            $(checks...)
            if $(@__MODULE__).is_turbo_safe($value_arrays_tuple, $all_arrays_tuple, $reductions_tuple)
                $turbo_loop
            else
                $(@__MODULE__).report_truncating_loop($source_file, $source_line, $all_arrays_tuple, $reductions_tuple)
                $plain_loop
            end
        end,
    )
end

# Collect the arrays the `expression` indexes. The `value_arrays` are read or written for their values. The
# `index_arrays` appear inside the index of another array.
function collect_arrays!(
    value_arrays::Vector{Any},
    index_arrays::Vector{Any},
    expression::Any,
    is_in_index::Bool,
)::Nothing
    if expression isa Expr
        if expression.head === :ref
            array = expression.args[1]
            push!(is_in_index ? index_arrays : value_arrays, array)
            collect_arrays!(value_arrays, index_arrays, array, is_in_index)
            for index in expression.args[2:end]
                collect_arrays!(value_arrays, index_arrays, index, true)
            end
        else
            for argument in expression.args
                collect_arrays!(value_arrays, index_arrays, argument, is_in_index)
            end
        end
    end
    return nothing
end

# Fail with a friendly error message unless the `array` can be used in a `@turbo` loop.
function check_turbo_array(
    source_file::AbstractString,
    source_line::Integer,
    array_name::AbstractString,
    array::Any,
)::Nothing
    if !(array isa AbstractVecOrMat)
        error("not a vector or a matrix: $(array_name): $(brief(array))\nin: $(source_file):$(source_line)")
    end
    if !LoopVectorization.check_args(array)
        error("not @turbo compatible: $(array_name): $(brief(array))\nin: $(source_file):$(source_line)")
    end
    return nothing
end

@inline is_wide_integer(::Type{T}) where {T} = T === Int64 || T === UInt64

# Whether `@turbo` gives the right results for a loop with these `all_arrays` and `reductions`, of which it reads or
# writes the values of the `value_arrays`. This depends only on their types, so it is computed when compiling, even
# when the compiler doesn't optimize.
@generated function is_turbo_safe(value_arrays::Tuple, all_arrays::Tuple, reductions::Tuple)::Bool
    all_types = (map(eltype, fieldtypes(all_arrays))..., fieldtypes(reductions)...)  # NOLINT
    value_types = map(eltype, fieldtypes(value_arrays))  # NOLINT
    return !(any(is_wide_integer, value_types) && sizeof(promote_type(all_types...)) == 4)
end

# Invoke the `GLOBAL_INEFFICIENT_ACTION_HANDLER` for a loop that runs without `@turbo`.
@noinline function report_truncating_loop(
    source_file::AbstractString,
    source_line::Integer,
    all_arrays::Tuple,
    reductions::Tuple,
)::Nothing
    all_types = (map(eltype, all_arrays)..., map(typeof, reductions)...)
    handle_abnormal(MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER) do
        return """
            not vectorized, since @turbo would truncate 64-bit integers
            for the element types: $(join(sort!(unique(string.(all_types))), ", "))
            in: $(source_file):$(source_line)
            """
    end
    return nothing
end

end  # module
