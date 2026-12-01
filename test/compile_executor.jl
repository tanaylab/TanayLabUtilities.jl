# Run the compile test's cases (the workload's cases on their workload variants, then the canary) in a fresh process,
# as `julia --project=<package> --trace-compile=<trace> test/compile_executor.jl <trace>`. When anything compiles during
# a case (the `trace` grows), this prints `RAISED <case>`, then the new lines of the trace. It first prints
# `CACHE <path>`, the compiled cache of the package it loaded.

using TanayLabUtilities

import TanayLabUtilities.Workloads.PlainWrapper
import TanayLabUtilities.Workloads.WORKLOAD_CASES
import TanayLabUtilities.Workloads.WorkloadCase
import TanayLabUtilities.Workloads.WorkloadInputs
import TanayLabUtilities.Workloads.WorkloadVariant
import TanayLabUtilities.Workloads.variant_name
import TanayLabUtilities.Workloads.workload_inputs

# A vector type which only this test defines, so no workload can cover it.
struct CanaryVector <: AbstractVector{Float32}
    vector::Vector{Float32}
end

function Base.size(canary::CanaryVector)::Tuple{Int}
    return size(canary.vector)
end

function Base.getindex(canary::CanaryVector, index::Int)::Float32
    return canary.vector[index]
end

# The case which must always compile: a public function given a `CanaryVector`.
const CANARY = WorkloadCase(
    "canary",
    _ -> copy_array(CanaryVector(Float32[1, 2, 3, 4])),
    [WorkloadVariant(Float32, Int64, PlainWrapper)],
)

# Apply the `call` to the `arguments`, and print what it compiled, if anything, as the case named `case_name`. This
# isn't specialized on the `call` and the `arguments`. Otherwise, everything the call reaches without a dynamic dispatch
# would compile with this function, before the trace is measured.
function report_compiles(
    @nospecialize(call::Function),
    @nospecialize(arguments::Tuple),
    trace::AbstractString,
    case_name::AbstractString,
)::Any
    size_before = filesize(trace)
    result = call(arguments...)
    size_after = filesize(trace)
    if size_after > size_before
        println("RAISED $(case_name)")
        open(trace) do file
            seek(file, size_before)
            print(read(file, String))
            return nothing
        end
    end
    return result
end

function main(trace::AbstractString)::Nothing
    # The compiled cache of the package which this process loaded, since what compiles depends on it.
    println("CACHE $(Base.pkgorigins[Base.PkgId(TanayLabUtilities)].cachepath)")

    # Compile `report_compiles` itself before the first case.
    report_compiles(identity, (nothing,), trace, "warmup")

    inputs_per_variant = Dict{WorkloadVariant, WorkloadInputs}()
    for workload_case in [WORKLOAD_CASES; CANARY]
        for variant in workload_case.workload_variants
            case_name = "$(workload_case.name).$(variant_name(variant))"
            println("CASE $(case_name)")
            # Making the inputs isn't what a user does here, so what it compiles is ignored.
            inputs = get!(() -> workload_inputs(variant), inputs_per_variant, variant)
            report_compiles(workload_case.call, (inputs,), trace, case_name)
        end
    end
    return nothing
end

main(ARGS[1])
