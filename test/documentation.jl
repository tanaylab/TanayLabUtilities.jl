@documented function documented_untyped(x; y = 1)
    return x + y
end

@documented function documented_dependent(x; y::Int = 1, z::Int = x + y)::Int
    return z
end

@documented function documented_unspecialized(@nospecialize(x::Real = 1); @nospecialize(y::Real = 2))::Real
    return x + y
end

# The `percent` argument has the name of a global function, which its default mustn't be evaluated with.
@documented function documented_shadowing(;
    percent::Bool = true,
    title::String = percent ? "percent" : "fraction",
)::String
    return title
end

nested_test("documentation") do
    @test documented_untyped(1) == 2
    @test function_default(documented_untyped, :y) == 1

    # A `@nospecialize` argument still has its default stashed.
    @test documented_unspecialized() == 3
    @test function_default(documented_unspecialized, :x) == 1
    @test function_default(documented_unspecialized, :y) == 2

    # A default which refers to other arguments isn't stashed, but still applies when the function is called.
    @test documented_dependent(1) == 2
    @test function_default(documented_dependent, :y) == 1
    @test_throws "no parameter (with default): z" function_default(documented_dependent, :z)

    # So is a default which refers to an argument named like a global.
    @test documented_shadowing() == "percent"
    @test documented_shadowing(; percent = false) == "fraction"
    @test function_default(documented_shadowing, :percent) == true
    @test_throws "no parameter (with default): title" function_default(documented_shadowing, :title)

    # A default which fails for another reason still fails the definition.
    @test_throws "bad default" @eval @documented function documented_failing(; x::Int = error("bad default"))::Int
        return x
    end
end
