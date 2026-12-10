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
The block may not `return`, since that would only return from the barrier function.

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
    assert_no_return(block)
    read_names = Set{Symbol}()
    assigned_names = Set{Symbol}()
    collect_names!(read_names, assigned_names, block)
    passed_names = sort!(
        Symbol[
            name for name in read_names if
            !(name in assigned_names) && !isdefined(__module__, name) && !(name in (:end, :begin))
        ],
    )
    # The names the block assigns are local to the function, even those of local variables of the code around it.
    # Otherwise the function would capture such a variable, in a box, which defeats the barrier.
    local_names = sort!(collect(assigned_names))
    local_declaration = isempty(local_names) ? nothing : Expr(:local, local_names...)
    function_name = gensym("barrier")
    return esc(quote
        let
            function $(function_name)($(passed_names...))
                $(local_declaration)
                $(block)
            end
            Core.invokelatest($(function_name), $(passed_names...))
        end
    end)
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

# Collect the names that the `expression` reads into `read_names`, and the names it assigns (including the parameters of
# the functions it defines, the variables of its loops, and the names of keyword arguments) into `assigned_names`.
function collect_names!(read_names::Set{Symbol}, assigned_names::Set{Symbol}, expression::Any)::Nothing
    if expression isa Symbol
        push!(read_names, expression)
    elseif expression isa Expr
        if expression.head == :macrocall
            for argument in expression.args[3:end]
                collect_key_value_names!(read_names, assigned_names, argument)
            end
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
        elseif expression.head in (:function, :->)
            collect_assigned_names!(assigned_names, expression.args[1])
            collect_names!(read_names, assigned_names, expression.args[2])
        elseif expression.head == :local
            for argument in expression.args
                collect_assigned_names!(assigned_names, argument)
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

# Collect the names an argument of a macro call, or an element of a tuple, reads. In `name = value`, the `name` is a key
# (e.g., of a named tuple), so only the `value` is read.
function collect_key_value_names!(read_names::Set{Symbol}, assigned_names::Set{Symbol}, expression::Any)::Nothing
    if expression isa Expr && expression.head in (:(=), :kw)
        collect_names!(read_names, assigned_names, expression.args[2])
    else
        collect_names!(read_names, assigned_names, expression)
    end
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
