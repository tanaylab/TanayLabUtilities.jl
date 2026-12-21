nested_test("flame_time") do
    # The self value of each line of a flameview file.
    function self_values(flameview_path::AbstractString)::Vector{Int}
        return [parse(Int, split(line)[2]) for line in eachline(flameview_path)]
    end

    nested_test("a nested loop fits within its enclosing loop") do
        mktempdir() do directory
            measurements_path = joinpath(directory, "measurements.txt")
            flameview_path = joinpath(directory, "flameview.txt")
            # Flame timing is switched on when the module is loaded, so it is measured in a separate process.
            script = """
                using TanayLabUtilities
                function busy_wait(n_ns::Integer)::Nothing
                    start_ns = time_ns()
                    while time_ns() - start_ns < n_ns
                    end
                    return nothing
                end
                @logged function logged_step()::Nothing
                    return nothing
                end
                flame_timed("program") do
                    logged_step()
                    parallel_loop_wo_rng(1:8; name = "outer", nesting = true) do outer_index
                        flame_timed("step") do
                            if outer_index == 1
                                parallel_loop_wo_rng(1:40; name = "inner", nested = true) do _
                                    busy_wait(1_000_000)
                                    return nothing
                                end
                            end
                            return nothing
                        end
                        return nothing
                    end
                    parallel_loop_wo_rng(1:8; name = "after") do _
                        return nothing
                    end
                    parallel_loop_wo_rng(UInt64(1):UInt64(8); name = "wide") do _
                        return nothing
                    end
                    return nothing
                end
                """
            command = `$(Base.julia_cmd()) --project=$(Base.active_project()) --threads=4 --eval $(script)`
            run(
                addenv(
                    command,
                    "TLU_FLAME_MEASUREMENTS_FILE" => measurements_path,
                    "METACELLS_TRACE_COMPILE" => nothing,
                ),
            )
            @test any(line -> split(line)[2] == "nested", eachline(measurements_path))
            @test any(line -> endswith(split(line)[1], "logged_step"), eachline(measurements_path))
            # A threaded loop counts its iterations as negative, even with a `UInt64` length.
            @test any(line -> endswith(split(line)[1], "wide") && split(line)[4] == "-8", eachline(measurements_path))
            for reversed in (false, true)
                finalize_flameview(; measurements_path, flameview_path, reversed)
                @test any(line -> contains(line, "inner"), eachline(flameview_path))
                @test all(>=(0), self_values(flameview_path))
            end
        end
    end

    nested_test("the measurements of all threads are merged per path") do
        mktempdir() do directory
            measurements_path = joinpath(directory, "measurements.txt")
            script = """
                using TanayLabUtilities
                function busy_wait(n_ns::Integer)::Nothing
                    start_ns = time_ns()
                    while time_ns() - start_ns < n_ns
                    end
                    return nothing
                end
                @logged function logged_step()::Nothing
                    busy_wait(10_000)
                    return nothing
                end
                flame_timed("program") do
                    parallel_loop_wo_rng(1:1000; name = ".loop") do _
                        flame_timed("step") do
                            busy_wait(100_000)
                            return nothing
                        end
                        logged_step()
                        warn_about_expensive_operation_in_parallel("probe")
                        return nothing
                    end
                    return nothing
                end
                """
            command = `$(Base.julia_cmd()) --project=$(Base.active_project()) --threads=4 --eval $(script)`
            run(
                addenv(
                    command,
                    "TLU_FLAME_MEASUREMENTS_FILE" => measurements_path,
                    "METACELLS_TRACE_COMPILE" => nothing,
                ),
            )
            fields_per_line = [split(line) for line in eachline(measurements_path)]
            for suffix in (";program;program.loop", ";program;program.loop;step", ";program;program.loop;logged_step")
                suffix_fields_per_line =
                    [fields for fields in fields_per_line if endswith(fields[1], suffix) && fields[2] == "true"]
                @test length(suffix_fields_per_line) == 1
                @test suffix_fields_per_line[1][3] == "1000"
            end
        end
    end

    nested_test("an expensive operation in a parallel loop warns once") do
        @test_logs (:warn, r"^Expensive operation: probe called by: ") parallel_loop_wo_rng(1:4; name = "loop") do _
            warn_about_expensive_operation_in_parallel("probe")
            return nothing
        end
    end

    nested_test("a file without nested measurements finalizes") do
        mktempdir() do directory
            measurements_path = joinpath(directory, "measurements.txt")
            flameview_path = joinpath(directory, "flameview.txt")
            write(
                measurements_path,
                """
                Main false 1 0 5000000 0 0 0 0 0 0 0 0 0 0 0
                Main;loop false 1 -4 1000000 0 0 0 0 0 0 0 0 0 0 0
                Main;loop true 4 0 3000000
                Main;loop;step true 2 0 1000000
                Main;loop;step true 2 0 1000000
                Main;loop;step;part true 4 0 500000
                Main;part false 1 0 1000000 0 0 0 0 0 0 0 0 0 0 0
                """,
            )
            finalize_flameview(; measurements_path, flameview_path)
            @test all(>=(0), self_values(flameview_path))
            # The step is scaled by the loop's 1/3, and its part (also scaled) is subtracted from it.
            @test any(line -> startswith(line, "Main;loop;step;step.self_[1] 500000 "), eachline(flameview_path))
            # Reversed, both parts meet at the same name.
            finalize_flameview(; measurements_path, flameview_path, reversed = true)
            @test all(>=(0), self_values(flameview_path))
            @test any(line -> startswith(line, "part;"), eachline(flameview_path))
        end
    end

    nested_test("a loop whose tasks took no measurable time keeps the enclosing scale") do
        mktempdir() do directory
            measurements_path = joinpath(directory, "measurements.txt")
            flameview_path = joinpath(directory, "flameview.txt")
            write(
                measurements_path,
                """
                Main false 1 0 5000000 0 0 0 0 0 0 0 0 0 0 0
                Main;loop false 1 -4 1000000 0 0 0 0 0 0 0 0 0 0 0
                Main;loop true 4 0 3000000
                Main;loop;step true 4 0 3000000
                Main;loop;step;idle nested 1 -2 900000
                Main;loop;step;idle true 2 0 0
                Main;loop;step;idle;work true 2 0 600000
                """,
            )
            finalize_flameview(; measurements_path, flameview_path)
            @test all(>=(0), self_values(flameview_path))
            # The work is scaled by the outer loop's 1/3.
            @test any(line -> startswith(line, "Main;loop;step;idle;work_[1] 200000 "), eachline(flameview_path))
        end
    end
end
