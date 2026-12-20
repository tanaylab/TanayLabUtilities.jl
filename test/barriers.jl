# The parameters of the function of a `@barrier` expansion, in order. A `@nospecialize` parameter is given as its
# `name::Type`.
function barrier_parameters(expansion::Expr)::Vector{Any}
    if expansion.head == :function
        return Any[
            parameter isa Expr && parameter.head == :meta ? parameter.args[2] : parameter for
            parameter in expansion.args[1].args[2:end]
        ]
    end
    for argument in expansion.args
        if argument isa Expr
            parameters = barrier_parameters(argument)
            if !isempty(parameters) || (argument.head == :function)
                return parameters
            end
        end
    end
    return Any[]
end

nested_test("barriers") do
    nested_test("value") do
        source = Dict{String, Any}("numbers" => [1.0, 2.0])
        numbers = source["numbers"]
        sum_of_numbers = @barrier begin
            total = 0.0
            for number in numbers
                total += number
            end
            total
        end
        @test sum_of_numbers == 3.0
    end

    nested_test("parameters") do
        expansion = @macroexpand @barrier begin
            total = 0
            for item in items
                total += item
            end
            buffer[index] = total
            report(; name = "total", items)
            @assert total < limit "too large: $(total)"
            total
        end
        @test barrier_parameters(expansion) == [:buffer, :index, :items, :limit]
    end

    nested_test("syntax") do
        expansion = @macroexpand @barrier begin
            local scratch_value
            local declared_value = declared_source
            scratch_value = total_of(input_data, limit = limit_value)
            shifted_values = values_of.(offset_values)
            processed_values = the_processor.transform.(more_values)
            method_result = the_handler.method(the_argument)
            typed_value::Float32 = scale_factor
            try
                risky_call(risky_item)
            catch caught_error
                rethrow(caught_error)
            end
            helper_function(helper_value::T) where {T} = helper_value
            defaulted_function(first_value, second_value = fallback_value) = first_value
            function declared_function end
            Base.show(output_stream::IO, shown_value::Int) = print(output_stream, shown_value)
            target_buffer .= 0
            scratch_value
        end
        @test barrier_parameters(expansion) == [
            :declared_source,
            :fallback_value,
            :input_data,
            :limit_value,
            :more_values,
            :offset_values,
            :risky_item,
            :scale_factor,
            :target_buffer,
            :the_argument,
            :the_handler,
            :the_processor,
        ]
    end

    nested_test("fill") do
        target_buffer = zeros(3)
        @barrier begin
            target_buffer .= 1
        end
        @test target_buffer == [1.0, 1.0, 1.0]
    end

    nested_test("own") do
        value = 1
        inner_value = @barrier begin
            value = 2
            value
        end
        @test inner_value == 2
        @test value == 1
    end

    nested_test("keyword") do
        name = "total"
        named = @barrier begin
            (; name = name)
        end
        @test named == (; name = "total")
        @test barrier_parameters(@macroexpand @barrier begin
            identity(; name = name)
        end) == [:name]
    end

    nested_test("closure") do
        factor = 2
        doubled = @barrier begin
            map(1:3) do number
                return number * factor
            end
        end
        @test doubled == [2, 4, 6]
        @test barrier_parameters(@macroexpand @barrier begin
            map(1:3) do number
                return number * factor
            end
        end) == [:factor]
    end

    nested_test("scopes") do
        nested_test("closure") do
            step = 10
            totals = @barrier begin
                steps = map(1:2) do step
                    return step
                end
                steps .+ step
            end
            @test totals == [11, 12]
        end

        nested_test("loop") do
            item = 5
            total = @barrier begin
                count = 0
                for item in 1:3
                    count += item
                end
                count + item
            end
            @test total == 11
        end

        nested_test("generator") do
            number = 100
            total = @barrier begin
                sum(number for number in 1:3) + number
            end
            @test total == 106
        end

        nested_test("parameters") do
            @test barrier_parameters(
                @macroexpand @barrier begin
                    incremented_values = map(value -> value + increment, input_values)
                    scaled_values = [entry * scale for entry in entries if entry > limit]
                    for row_index in 1:n_rows, column_index in 1:row_index
                        total_buffer[column_index] += row_index
                    end
                    padded(first_value, second_value = fallback_value) = first_value + second_value
                end
            ) == [:entries, :fallback_value, :increment, :input_values, :limit, :n_rows, :scale, :total_buffer]
        end
    end

    nested_test("macros") do
        matrix = [1.0 2.0; 3.0 4.0]
        doubled_column = @barrier begin
            @views first_column = matrix[:, 1]
            totals = zeros(2)
            @. totals = first_column * 2
            @debug "doubled: $(totals)" _group = :barrier_test
            totals
        end
        @test doubled_column == [2.0, 6.0]
        @test barrier_parameters(@macroexpand @barrier begin
            @views first_column = matrix[:, 1]
            @. totals = first_column * 2
            @debug "doubled: $(totals)" _group = :barrier_test
        end) == [:matrix, :totals]
    end

    nested_test("inbounds") do
        numbers = [1.0, 2.0]
        total_of_numbers = @barrier begin
            total = 0.0
            @inbounds for index in eachindex(numbers)
                total += numbers[index]
            end
            total
        end
        @test total_of_numbers == 3.0
        @test barrier_parameters(@macroexpand @barrier begin
            @inbounds numbers[1]
        end) == [:numbers]
    end

    nested_test("local") do
        @barrier begin
            inner = 5
        end
        @test !@isdefined(inner)
    end

    nested_test("unspecialized") do
        nested_test("value") do
            numbers = [1.0, 2.0]
            scale = 2.0
            total = @barrier numbers::AbstractVector{Float64} begin
                sum(numbers) * scale
            end
            @test total == 6.0
        end

        nested_test("parameters") do
            expansion = @macroexpand @barrier (numbers::AbstractVector, factor::Real) begin
                sum(numbers) * factor * scale
            end
            @test barrier_parameters(expansion) == [:(factor::Real), :(numbers::AbstractVector), :scale]
            @test contains(string(expansion), "nospecializeinfer")
        end

        nested_test("!typed") do
            @test_throws "@barrier unspecialized variable is not name::Type: items" @macroexpand @barrier items begin
                sum(items)
            end
        end

        nested_test("!passed") do
            @test_throws "@barrier unspecialized variable is not passed: other" @macroexpand @barrier other::Any begin
                sum(numbers)
            end
        end
    end

    nested_test("!return") do
        @test_throws "@barrier block contains a return statement" @macroexpand @barrier begin
            return 1
        end
    end
end
