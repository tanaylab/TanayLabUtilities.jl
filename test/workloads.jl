# The compile cases which still compile, until the workload covers them; it shrinks to empty. A compile shows under the
# first case which needs it, so covering one may move a gap to a later case. The test fails if a case here stops
# compiling, so it must then be removed.
const KNOWN_COMPILE_GAPS = Set{String}()

nested_test("workloads") do
    nested_test("run_workload") do
        @test TanayLabUtilities.Workloads.run_workload() === nothing
    end

    # Every case runs on each of its workload variants, and a test-only case (with none) on plain sparse `Float32`
    # inputs.
    nested_test("cases") do
        test_only_variant =
            TanayLabUtilities.Workloads.WorkloadVariant(Float32, Int64, TanayLabUtilities.Workloads.PlainWrapper)
        for workload_case in TanayLabUtilities.Workloads.WORKLOAD_CASES
            variants = workload_case.workload_variants
            if isempty(variants)
                variants = [test_only_variant]
            end
            for variant in variants
                nested_test("$(workload_case.name).$(TanayLabUtilities.Workloads.variant_name(variant))") do
                    inputs = TanayLabUtilities.Workloads.workload_inputs(variant)
                    workload_case.call(inputs)
                    @test true
                end
            end
        end
    end

    # Only the canary compiles in a fresh process, which loads the package as a user does (and the known gaps, until
    # the workload covers them).
    nested_test("compiles") do
        mktempdir() do directory
            trace = joinpath(directory, "trace.jl")
            julia = Base.julia_cmd().exec[1]
            package = dirname(@__DIR__)
            executor = joinpath(@__DIR__, "compile_executor.jl")
            # Debug logging compiles code (e.g. progress bars) a user's session doesn't, so it is off, as for a user.
            flags = `--project=$(package) --startup-file=no --threads=4 --trace-compile=$(trace)`
            output = read(addenv(`$(julia) $(flags) $(executor) $(trace)`, "JULIA_DEBUG" => ""), String)
            raised = Set{String}(split(line)[2] for line in split(output, "\n") if startswith(line, "RAISED "))
            new_gaps = sort!(collect(setdiff(raised, KNOWN_COMPILE_GAPS, ["canary.Float32.Int64.plain"])))
            covered_gaps = sort!(collect(setdiff(KNOWN_COMPILE_GAPS, raised)))
            if !("canary.Float32.Int64.plain" in raised) || !isempty(new_gaps)
                print(output)
            end
            @test "canary.Float32.Int64.plain" in raised
            @test new_gaps == String[]
            @test covered_gaps == String[]
            return nothing
        end
    end
end
