nested_test("checked_turbo") do
    large = Int64(2)^33
    n_values = 32

    # Run `compute` with the `IgnoreHandler`, so a loop that truncates runs without `@turbo` and isn't reported.
    function ignoring_inefficiency(compute::Function)::Any
        TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = IgnoreHandler
        try
            return compute()
        finally
            TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = ErrorHandler
        end
    end

    nested_test("truncating") do
        nested_test("Int64 to Float32") do
            values = fill(large, n_values)
            converted = zeros(Float32, n_values)
            convert_values!() = @checked_turbo for index in 1:n_values
                converted[index] = values[index]
            end
            @test_throws "@turbo would truncate 64-bit integers" convert_values!()
            ignoring_inefficiency(convert_values!)
            @test all(converted .== Float32(large))
        end

        nested_test("UInt64 next to Float32") do
            values = fill(UInt64(large), n_values)
            incremented = zeros(UInt64, n_values)
            ones_vector = zeros(Float32, n_values)
            increment_values!() = @checked_turbo for index in 1:n_values
                incremented[index] = values[index] + 1
                ones_vector[index] = 1
            end
            @test_throws "@turbo would truncate 64-bit integers" increment_values!()
            ignoring_inefficiency(increment_values!)
            @test all(incremented .== UInt64(large) + 1)
            @test all(ones_vector .== 1)
        end

        nested_test("Float32 reduction") do
            values = fill(large, n_values)
            function sum_values()::Float32
                total = 0.0f0
                @checked_turbo for index in 1:n_values
                    total += values[index]
                end
                return total
            end
            @test_throws "@turbo would truncate 64-bit integers" sum_values()
            @test ignoring_inefficiency(sum_values) == Float32(n_values * large)
        end
    end

    nested_test("safe") do
        nested_test("next to Float64") do
            values = fill(large, n_values)
            weights = ones(Float64, n_values)
            weighted = zeros(Float32, n_values)
            @checked_turbo for index in 1:n_values
                weighted[index] = values[index] * weights[index]
            end
            @test all(weighted .== Float32(large))
        end

        nested_test("Int64 indices") do
            data = Float32.(1:n_values)
            indices = collect(Int64, n_values:-1:1)
            gathered = zeros(Float32, n_values)
            @checked_turbo for index in 1:n_values
                gathered[index] = data[indices[index]]
            end
            @test gathered == Float32.(n_values:-1:1)
        end

        nested_test("matrix") do
            values = fill(large, n_values, 3)
            converted = zeros(Float64, n_values, 3)
            @checked_turbo for column in 1:3, row in 1:n_values
                converted[row, column] = values[row, column]
            end
            @test all(converted .== Float64(large))
        end

        nested_test("options") do
            values = ones(Float32, n_values)
            incremented = zeros(Float32, n_values)
            @checked_turbo warn_check_args = false for index in 1:n_values
                incremented[index] = values[index] + 1
            end
            @test all(incremented .== 2)
        end
    end

    nested_test("invalid") do
        nested_test("strings") do
            names = ["a", "b"]
            @test_throws "not @turbo compatible: names" @checked_turbo for index in 1:2
                names[index] = names[index]
            end
        end

        nested_test("scalar") do
            scalar = 42
            values = zeros(1)
            @test_throws "not a vector or a matrix: scalar" @checked_turbo for index in 1:1
                values[index] = scalar[index]
            end
        end
    end
end
