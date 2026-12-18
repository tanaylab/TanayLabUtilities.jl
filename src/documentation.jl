"""
Enhanced documentation for functions. This allows using the default values of function parameters as the basis for
default values of other function parameters.
"""
module Documentation

export @documented
export @source_location
export DEFAULT
export function_default

using DocStringExtensions
using ExprTools

using ..Brief

import ..Logger.pass_args
import ..Logger.split_wrapped_definition
import ..Logger.wrapped_definition

struct FunctionMetadata
    contracts::Vector{Any}  # Cheating; placeholder used by Daf contracts.
    defaults::Dict{Symbol, Any}
end

function set_metadata_of_function(
    function_module::Module,
    function_name::Symbol,
    function_metadata::FunctionMetadata,
)::Nothing
    if !isdefined(function_module, :__TLU_FUNCTION_METADATA__)
        @eval function_module const __TLU_FUNCTION_METADATA__ = Dict{Symbol, $(FunctionMetadata)}()  # NOLINT
    end

    Core.invokelatest() do
        return function_module.__TLU_FUNCTION_METADATA__[function_name] = function_metadata
    end

    return nothing
end

"""
    @documented function something(...)
        return ...
    end

Enhance the documentation of a function. This stashes the default value of named arguments. This allows expanding
[`DEFAULT`](@ref) in the documentation string, which is especially useful if these defaults are computed, read from
global constants, copied from other functions via [`function_default`](@ref), etc. A default which refers to other
arguments (e.g., `title = name`) can only be computed when the function is called, so it isn't stashed.

```jldoctest
@doc "Foo, default x: \$(DEFAULT.x), default y: \$(DEFAULT.y)." @documented function foo(
    x::Integer = 1;
    y::Integer = 2,
)::Integer
    return x + y
end

@assert foo() == 3;
@assert foo(2) == 4;
println(repr("text/markdown", @doc foo))

# output

Foo, default x: `1`, default y: `2`.
```

```jldoctest
@doc "Foo, default x: \$(DEFAULT.x)." @documented function foo()::Integer
    return 1
end

println(repr("text/markdown", @doc foo))

# output

ERROR: no parameter (with default): x
exists for the function: foo
```

```jldoctest
@doc "Foo, default x: \$(DEFAULT.x), default y: \$(DEFAULT.y)." function foo(x::Integer = 1; y::Integer = 2)::Integer
    return x + y
end

println(repr("text/markdown", @doc foo))

# output

ERROR: not a @documented function: foo
```
"""
macro documented(definition)
    while definition.head === :macrocall
        definition = macroexpand(__module__, definition)
    end

    prefix_statements, definition = split_wrapped_definition(definition)
    inner_definition = ExprTools.splitdef(definition)
    outer_definition = copy(inner_definition)

    function_name = get(inner_definition, :name, nothing)
    if function_name === nothing
        error("@documented requires a named function")
    end
    @assert function_name isa Symbol
    function_module = __module__

    set_metadata_of_function(
        function_module,
        function_name,
        FunctionMetadata(Any[], collect_defaults(function_module, inner_definition)),
    )

    inner_definition[:name] = Symbol(function_name, :_documented)
    outer_definition[:body] = Expr(
        :call,
        inner_definition[:name],
        pass_args(get(outer_definition, :args, []); is_named = false)...,
        pass_args(get(outer_definition, :kwargs, []); is_named = true)...,
    )

    return esc(
        wrapped_definition(
            prefix_statements,
            ExprTools.combinedef(inner_definition),
            ExprTools.combinedef(outer_definition),
        ),
    )
end

function collect_defaults(function_module::Module, inner_definition)::Dict{Symbol, Any}
    args = vcat(get(inner_definition, :args, []), get(inner_definition, :kwargs, []))
    argument_names = Set{Symbol}(argument_name(arg) for arg in args)
    defaults = Dict{Symbol, Any}()
    for arg in args
        collect_arg_default(function_module, defaults, arg, argument_names)
    end
    return defaults
end

# The name of a declared argument (e.g., `x` of `x::Int = 1`). A `@documented` function has no anonymous arguments
# (e.g., `::Int`), since its wrapper passes each argument by name.
function argument_name(arg::Any)::Symbol
    if arg isa Symbol
        return arg
    end
    @assert arg isa Expr
    @assert arg.head in (:kw, :..., :(::))
    @assert arg.head != :(::) || length(arg.args) == 2
    return argument_name(arg.args[1])
end

function collect_arg_default(::Module, ::Dict{Symbol, Any}, ::Symbol, ::AbstractSet{Symbol})::Nothing
    return nothing
end

function collect_arg_default(
    function_module::Module,
    defaults::Dict{Symbol, Any},
    arg::Expr,
    argument_names::AbstractSet{Symbol},
)::Nothing
    if arg.head == :kw
        @assert length(arg.args) == 2
        name = argument_name(arg)
        value = arg.args[2]
        # A default which refers to other arguments (e.g., `title = name`) can only be computed when the function is
        # called, so it isn't recorded. Evaluating it in the module would be wrong, since there such a name means a
        # global (if any) instead of the argument.
        if !is_mentioning_any(value, argument_names)
            defaults[name] = function_module.eval(value)
        end
    end
    return nothing
end

# Whether an `expression` mentions any of the `names` as a variable. This errs towards `true` (e.g., for a keyword name
# in a call), which merely leaves a default unrecorded.
function is_mentioning_any(expression::Any, names::AbstractSet{Symbol})::Bool
    if expression isa Symbol
        return expression in names
    elseif expression isa Expr
        return any(is_mentioning_any(sub_expression, names) for sub_expression in expression.args)
    else
        return false
    end
end

"""
    function_default(func::Function, parameter::Symbol)::Contract

Access the default of a parameter of a function annotated by [`@documented`](@ref).

```jldoctest
@documented function foo(x::Integer = 1)::Nothing
    return nothing
end

println(function_default(foo, :x))
println(function_default(foo, :y))

# output

1
ERROR: no parameter (with default): y
exists for the function: foo
```

```jldoctest
function foo(x::Integer = 1)::Nothing
    return nothing
end

function_default(foo, :x)

# output

ERROR: not a @documented function: foo
```
"""
function function_default(func::Function, parameter::Symbol)::Any
    function_module, function_name, metadata = function_metadata(func)
    default = get(metadata.defaults, parameter, missing)
    if default === missing
        error("""
            no parameter (with default): $(parameter)
            exists for the function: $(function_module).$(function_name)
            """)
    end
    return default
end

function function_metadata(func::Function)::Tuple{Module, Symbol, FunctionMetadata}
    method = methods(func)[1]
    try
        metadata_of_functions = method.module.__TLU_FUNCTION_METADATA__::Dict{Symbol, FunctionMetadata}
        return method.module, method.name, metadata_of_functions[method.name]
    catch
        error("not a @documented function: $(method.module).$(method.name)")
    end
end

struct DefaultContainer end

struct DefaultValue <: DocStringExtensions.Abbreviation
    name::Symbol
end

function Base.getproperty(::DefaultContainer, parameter::Symbol)::DefaultValue
    return DefaultValue(parameter)
end

"""
When using [`@documented`](@ref), then `\$(DEFAULT.x)` will be expanded with the default value of the parameter `x`. It
is good practice to contain a description of the effects of each parameter somewhere in the documentation, and it is
polite to also provide its default value. This can be done in either the signature line or in the text, or both. Using
`DEFAULT` ensures that the correct value is used in the documentation.
"""
const DEFAULT = DefaultContainer()

function get_metadata(doc_str::Base.Docs.DocStr)::Tuple{AbstractString, FunctionMetadata}
    binding = doc_str.data[:binding]
    object = Docs.resolve(binding)
    object_module = nothing
    for method in methods(object)
        try
            object_module = method.module
            if isdefined(object_module, :__TLU_FUNCTION_METADATA__)
                break
            end
        catch  # UNTESTED
        end
    end
    if object_module === nothing
        error("not a @documented function: $(object)")  # UNTESTED
    end
    metadata = nothing
    try
        metadata = get(object_module.__TLU_FUNCTION_METADATA__, Symbol(object), nothing)
    catch
    end
    if metadata === nothing
        error("not a @documented function: $(object_module).$(object)")
    end
    return "$(object_module).$(object)", metadata
end

function DocStringExtensions.format(what::DefaultValue, buffer::IOBuffer, doc_str::Base.Docs.DocStr)::Nothing
    full_name, metadata = get_metadata(doc_str)
    default = get(metadata.defaults, what.name, missing)
    if default === missing
        error("""
            no parameter (with default): $(what.name)
            exists for the function: $(full_name)
            """)
    end

    print(buffer, "```")
    print(buffer, brief(default))
    print(buffer, "```")

    return nothing
end

"""
    path, line = @source_location()

Return the path to the current source file and the current source line number.
"""
macro source_location()
    return :((string($(QuoteNode(__source__.file))), $(__source__.line)))
end

end # module
