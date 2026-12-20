@logged function logged_sum(x::Int; y::Int = 1)::Int
    return x + y
end

@logged function logged_count(first::Int, rest::Int...)::Int
    return first + length(rest)
end

"""
A logged and documented sum.
"""
@logged @documented function logged_documented_sum(x::Int; y::Int = 2)::Int
    return x + y
end

nested_test("logger") do
    nested_test("logged") do
        @test logged_sum(1; y = 2) == 3
        @test logged_count(1, 2, 3) == 3
    end

    # Each wrapping macro defines its inner function at module level, and the docstring documents the outer one.
    nested_test("wrapped") do
        @test logged_documented_sum(1) == 3
        @test function_default(logged_documented_sum, :y) == 2
        @test occursin("A logged and documented sum.", string(@doc logged_documented_sum))
        @test logged_documented_sum_logged(1; y = 3) == 4
        @test logged_documented_sum_documented(1; y = 4) == 5
    end

    # The tests run under the test framework's own logger, so the format is checked by logging to a buffer directly.
    nested_test("setup_logger") do
        previous_logger = global_logger()
        try
            buffer = IOBuffer()
            setup_logger(buffer; show_location = true)
            logger = global_logger()
            with_logger(logger) do
                @info "with a line"
                return nothing
            end
            Logging.handle_message(logger, Info, "without a line", @__MODULE__, :group, :id, "some_file.jl", nothing)
            text = String(take!(buffer))
            @test occursin("Info", text)
            @test occursin("with a line", text)
            @test occursin("logger.jl:", text)
            @test occursin("without a line", text)
            @test occursin("some_file.jl", text)
        finally
            global_logger(previous_logger)
        end
    end
end
