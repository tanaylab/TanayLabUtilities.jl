"""
Function barriers in place, without writing a function for each of them.

Code that gets its data from a source whose types aren't known when it is compiled (e.g., the arrays of a `Daf` data
set) calls each function on that data by a dynamic dispatch. Such a call is slow when it is repeated, and its target is
compiled at run time when it isn't cached, even if the package was precompiled. The usual fix is a function barrier: a
separate function, which takes the data as arguments, so it is compiled for their actual types. [`@barrier`](@ref) turns
a block of code into such a function, and calls it.
"""
module Barriers

export @barrier

"""
    @barrier begin
        ...
    end

Run the block as a function barrier: a function of the variables it reads, called with their values. The function is
compiled for their actual types, so the code inside it calls functions statically, and its compiled code is cached by
the package it is in (e.g., by its precompile workload). The value is that of the block (its last expression).

The function is called through `Core.invokelatest`. Inference doesn't look into such a call, so a package loaded later
doesn't invalidate the code around the barrier. The call costs about 200 ns, so a barrier belongs around the work of a
whole function, not inside a loop.

The variables passed are the ones the block reads and doesn't assign, other than the names of functions it calls and
the names bound in the module (functions, types and global variables). Each of them must be defined before the block. A
local variable with the name of something bound in the module isn't passed, so name the data differently. A variable the
block assigns is always the block's own. The block doesn't read or change a local variable of the same name around it.
As in Julia, the parameters of a function in the block, and the variables of a loop or a generator in it, are their
own. So they don't hide a variable of the same name that the rest of the block reads.
The names are those of the block with its macros expanded. The block may not `return`, since that would only return
from the barrier function.

A type passed as a variable (e.g., an element type) has the type `Type` in the function, not `Type{Float32}`. So code
that needs the actual type to be compiled (e.g., `Vector{T}(undef, n)`) still makes a dynamic call. Such code goes in a
function that takes the type as a `::Type{T}` parameter.

    @barrier (name::Type, ...) begin
        ...
    end

The variables listed before the block are passed as `@nospecialize` parameters of the given types, and the function is
`@nospecializeinfer`. The function is compiled once for all the types of these variables, rather than once for each.
Code in the block calls functions on them as if they had the given types. This is for the variables of a type that no
code computes with directly (see [`is_unspecialized_type`](@ref TanayLabUtilities.Types.is_unspecialized_type)), such
as a `Daf` data set. A single variable may be listed without the parentheses. Each listed variable must be one that the
block reads and doesn't assign.

```jldoctest
function sum_of_numbers(source::Dict{String, Any})::Float64
    numbers = source["numbers"]  # Its type is only known at run time.
    return @barrier begin
        total = 0.0
        for number in numbers  # Inside the barrier, `numbers` has its actual type.
            total += number
        end
        total
    end
end

sum_of_numbers(Dict{String, Any}("numbers" => [1.0, 2.0]))

# output

3.0
```
"""
macro barrier(block)
    return barrier_expression(__module__, __source__, Expr(:tuple), block)
end

macro barrier(unspecialized, block)
    return barrier_expression(__module__, __source__, unspecialized, block)
end

# The expansion of a `@barrier` in the `caller_module` at the `source` line. The `unspecialized` is a `name::Type`, or a
# tuple of these, of the variables that are passed as `@nospecialize` parameters.
function barrier_expression(caller_module::Module, source::LineNumberNode, unspecialized::Any, block::Any)::Expr
    type_per_unspecialized_name = Dict{Symbol, Any}()
    unspecialized_entries =
        unspecialized isa Expr && unspecialized.head == :tuple ? unspecialized.args : [unspecialized]
    for entry in unspecialized_entries
        if !(entry isa Expr && entry.head == :(::) && length(entry.args) == 2 && entry.args[1] isa Symbol)
            error("@barrier unspecialized variable is not name::Type: $(entry)")
        end
        type_per_unspecialized_name[entry.args[1]] = entry.args[2]
    end

    # The names are collected from the block with its macros expanded, so each macro's assignments and keywords are
    # what Julia makes of them (e.g., `@views` keeps an assignment, and `@.` turns it into an update in place).
    expanded_block = macroexpand(caller_module, block; recursive = true)
    assert_no_return(expanded_block)
    read_names = Set{Symbol}()
    assigned_names = Set{Symbol}()
    collect_names!(read_names, assigned_names, expanded_block)
    passed_names = sort!(
        Symbol[
            name for name in read_names if !(name in assigned_names) &&
                !isdefined(caller_module, name) &&
                !(name in (:end, :begin)) &&
                !is_generated_name(name)
        ],
    )
    # The names the block assigns are local to the function, even those of local variables of the code around it.
    # Otherwise the function would capture such a variable, in a box, which defeats the barrier.
    local_names = sort!(Symbol[name for name in assigned_names if !is_generated_name(name)])
    local_declaration = isempty(local_names) ? nothing : Expr(:local, local_names...)
    for name in keys(type_per_unspecialized_name)
        if !(name in passed_names)
            error("@barrier unspecialized variable is not passed: $(name)")
        end
    end
    parameters = Any[
        if haskey(type_per_unspecialized_name, name)
            Expr(
                :macrocall,
                GlobalRef(Base, Symbol("@nospecialize")),
                source,
                Expr(:(::), name, type_per_unspecialized_name[name]),
            )
        else
            name
        end for name in passed_names
    ]
    function_name = gensym("barrier")
    # The function is defined at the line of the barrier, so its method, and the coverage of its lines, are in the file
    # of the code around it rather than in this one.
    function_definition =
        Expr(:function, Expr(:call, function_name, parameters...), Expr(:block, source, local_declaration, block))
    if !isempty(type_per_unspecialized_name)
        function_definition =
            Expr(:macrocall, GlobalRef(Base, Symbol("@nospecializeinfer")), source, function_definition)
    end
    call = :(Core.invokelatest($(function_name), $(passed_names...)))
    return esc(Expr(:let, Expr(:block), Expr(:block, source, function_definition, call)))
end

# Whether a name was generated by the expansion of a macro (for its hygiene), rather than written in the block.
function is_generated_name(name::Symbol)::Bool
    return startswith(String(name), "#")
end

# Fail if the `expression` returns, outside the functions it defines.
function assert_no_return(expression::Any)::Nothing
    if expression isa Expr
        if expression.head == :return
            error("@barrier block contains a return statement")
        end
        if !(expression.head in (:function, :->))
            for argument in expression.args
                assert_no_return(argument)
            end
        end
    end
    return nothing
end

# Collect the names that the `expression` reads into `read_names`, and the names it assigns into `assigned_names`. The
# functions, generators and loops in it have names of their own (their parameters and iteration variables, and the
# names a function or a generator assigns). These are in neither set, and don't hide the same names outside them.
function collect_names!(read_names::Set{Symbol}, assigned_names::Set{Symbol}, expression::Any)::Nothing
    if expression isa Symbol
        push!(read_names, expression)
    elseif expression isa Expr
        if expression.head in (:inbounds, :meta, :loopinfo)
            # The arguments of these special forms (e.g., of `@inbounds`, `@inline` and `@simd`) are flags, not code.
            return nothing
        elseif expression.head == :function && length(expression.args) == 1
            # A function without methods (`function name end`).
            collect_assigned_names!(assigned_names, expression.args[1])
        elseif is_function_definition(expression)
            collect_function_names!(read_names, assigned_names, expression)
        elseif expression.head == :for
            # The other names a loop's body assigns are of the code around it.
            iterations = expression.args[1].head == :block ? expression.args[1].args : [expression.args[1]]
            collect_iteration_names!(read_names, assigned_names, iterations, expression.args[2:end]; is_scope = false)
        elseif expression.head == :generator
            # A generator is a function of its iteration variables, which may have a filter condition.
            body_expressions = Any[expression.args[1]]
            iterations = expression.args[2:end]
            if length(iterations) == 1 && iterations[1] isa Expr && iterations[1].head == :filter
                push!(body_expressions, iterations[1].args[1])
                iterations = iterations[1].args[2:end]
            end
            collect_iteration_names!(read_names, assigned_names, iterations, body_expressions; is_scope = true)
        elseif expression.head in (:tuple, :parameters)
            for argument in expression.args
                collect_key_value_names!(read_names, assigned_names, argument)
            end
        elseif expression.head == :kw
            collect_names!(read_names, assigned_names, expression.args[2])
        elseif expression.head == :.
            if expression.args[2] isa QuoteNode
                # A field access reads the object.
                collect_names!(read_names, assigned_names, expression.args[1])
            else
                # A broadcast call (e.g. `f.(x)`) reads its arguments, but not the name of the function it calls.
                if !(expression.args[1] isa Symbol)
                    collect_names!(read_names, assigned_names, expression.args[1])
                end
                collect_names!(read_names, assigned_names, expression.args[2])
            end
        elseif expression.head == :(=) || (expression.head isa Symbol && endswith(string(expression.head), "="))
            target = expression.args[1]
            # A broadcast update (e.g. `.=`, `.+=`) writes into its target, so it doesn't assign it.
            if !startswith(string(expression.head), ".")
                collect_assigned_names!(assigned_names, target)
            end
            # An update (e.g. `+=`) also reads its target, and an assignment into an element or a field reads the
            # array or the object, and the indices.
            if expression.head != :(=) || (target isa Expr && target.head in (:ref, :.))
                collect_names!(read_names, assigned_names, target)
            end
            collect_names!(read_names, assigned_names, expression.args[2])
        elseif expression.head == :call
            # A function called by its name isn't passed (e.g., one defined later in the module).
            if !(expression.args[1] isa Symbol)
                collect_names!(read_names, assigned_names, expression.args[1])
            end
            for argument in expression.args[2:end]
                collect_names!(read_names, assigned_names, argument)
            end
        elseif expression.head == :local
            for argument in expression.args
                if argument isa Expr && argument.head == :(=)
                    # A declaration with a value (e.g., `local total = 0`) also reads the names of the value.
                    collect_names!(read_names, assigned_names, argument)
                else
                    collect_assigned_names!(assigned_names, argument)
                end
            end
        elseif expression.head == :try && length(expression.args) >= 2 && expression.args[2] isa Symbol
            push!(assigned_names, expression.args[2])
            for argument in expression.args[[1; 3:end]]
                collect_names!(read_names, assigned_names, argument)
            end
        else
            for argument in expression.args
                collect_names!(read_names, assigned_names, argument)
            end
        end
    end
    return nothing
end

# Collect the names an element of a tuple reads. In `name = value`, the `name` is a key (e.g., of a named tuple), so
# only the `value` is read.
function collect_key_value_names!(read_names::Set{Symbol}, assigned_names::Set{Symbol}, expression::Any)::Nothing
    if expression isa Expr && expression.head in (:(=), :kw)
        collect_names!(read_names, assigned_names, expression.args[2])
    else
        collect_names!(read_names, assigned_names, expression)
    end
    return nothing
end

# Whether the `expression` defines a function: `function name(...) ... end`, `(...) -> ...`, or `name(...) = ...`.
function is_function_definition(expression::Expr)::Bool
    if expression.head in (:function, :->)
        return true
    elseif expression.head == :(=)
        signature = expression.args[1]
        while signature isa Expr && signature.head in (:(::), :where)
            signature = signature.args[1]
        end
        return signature isa Expr && signature.head == :call
    else
        return false
    end
end

# Collect the names of a function `definition`. Its parameters, and the names its body assigns, are its own. The other
# names it reads, including in the default values of its parameters, are read from the code around it. A named function
# also assigns its name there.
function collect_function_names!(read_names::Set{Symbol}, assigned_names::Set{Symbol}, definition::Expr)::Nothing
    signature = definition.args[1]
    if definition.head != :->
        function_name = defined_function_name(signature)
        if function_name !== nothing
            push!(assigned_names, function_name)
        end
    end
    function_read_names = Set{Symbol}()
    function_assigned_names = Set{Symbol}()
    collect_assigned_names!(function_assigned_names, signature)
    collect_default_names!(function_read_names, function_assigned_names, signature)
    collect_names!(function_read_names, function_assigned_names, definition.args[2])
    union!(read_names, setdiff(function_read_names, function_assigned_names))
    return nothing
end

# The name that a function's `signature` defines, or `nothing` if it defines a method of something else (e.g.,
# `Base.show(...)`).
function defined_function_name(signature::Any)::Union{Symbol, Nothing}
    while signature isa Expr && signature.head in (:(::), :where)
        signature = signature.args[1]
    end
    if signature isa Expr && signature.head == :call && signature.args[1] isa Symbol
        return signature.args[1]
    else
        return nothing
    end
end

# Collect the names that the default values of the parameters in a function's `signature` read.
function collect_default_names!(read_names::Set{Symbol}, assigned_names::Set{Symbol}, signature::Any)::Nothing
    if signature isa Expr
        if signature.head in (:kw, :(=))
            collect_names!(read_names, assigned_names, signature.args[2])
        elseif signature.head in (:(::), :where)
            collect_default_names!(read_names, assigned_names, signature.args[1])
        elseif signature.head in (:call, :tuple, :parameters)
            for argument in signature.args
                collect_default_names!(read_names, assigned_names, argument)
            end
        end
    end
    return nothing
end

# Collect the names of a loop or a generator. Its iteration variables (the names in each `name = values` of the
# `iterations`) are its own. Each `values` is read from the code around it, except for the variables of the iterations
# before it (e.g., `for row in 1:n, column in 1:row`). The other names that the `body_expressions` assign are its own if
# `is_scope`, and of the code around it otherwise.
function collect_iteration_names!(
    read_names::Set{Symbol},
    assigned_names::Set{Symbol},
    iterations::AbstractVector,
    body_expressions::AbstractVector;
    is_scope::Bool,
)::Nothing
    iteration_names = Set{Symbol}()
    for iteration in iterations
        if iteration isa Expr && iteration.head == :(=)
            values_read_names = Set{Symbol}()
            collect_names!(values_read_names, assigned_names, iteration.args[2])
            union!(read_names, setdiff(values_read_names, iteration_names))
            collect_assigned_names!(iteration_names, iteration.args[1])
        end
    end
    body_read_names = Set{Symbol}()
    body_assigned_names = Set{Symbol}()
    for body_expression in body_expressions
        collect_names!(body_read_names, body_assigned_names, body_expression)
    end
    setdiff!(body_read_names, iteration_names)
    setdiff!(body_assigned_names, iteration_names)
    if is_scope
        setdiff!(body_read_names, body_assigned_names)
    else
        union!(assigned_names, body_assigned_names)
    end
    union!(read_names, body_read_names)
    return nothing
end

# Collect the names that the left side `expression` of an assignment (or a function's signature) assigns.
function collect_assigned_names!(assigned_names::Set{Symbol}, expression::Any)::Nothing
    if expression isa Symbol
        push!(assigned_names, expression)
    elseif expression isa Expr
        if expression.head == :(::)
            collect_assigned_names!(assigned_names, expression.args[1])
        elseif expression.head == :where
            collect_assigned_names!(assigned_names, expression.args[1])
            for argument in expression.args[2:end]
                collect_assigned_names!(assigned_names, argument)
            end
        elseif expression.head in (:call, :tuple, :parameters, :...)
            for argument in expression.args
                collect_assigned_names!(assigned_names, argument)
            end
        elseif expression.head in (:kw, :(=))
            # A parameter with a default value assigns the parameter, not the names of its default value.
            collect_assigned_names!(assigned_names, expression.args[1])
        end
    end
    return nothing
end

end  # module
