"""
Generate a coarse-grained flameview. If the environment variable `TLU_FLAME_MEASUREMENTS_FILE` is set, it should
contain the path of a file to append measurements into. Every call to [`flame_timed`](@ref) will collect measurements,
and on normal program exit, the total ("folded") measurements are written into this file. The file can't be directly
viewed using `flameview.py`; it needs to be converted to a proper flameview file using [`finalize_flameview`](@ref).

!!! note

    Measurements are appended into the file, so that running multiple programs automatically creates a unified file for
    a whole computational pipeline. Measurement stacks are prefixed by the program name (`basename(source_path())` or
    `Main`). If you want to separately measure each program execution, use a different measurements file for each. Also,
    there's no locking done, so running programs in parallel with the same measurements file will not end well.

This serves as a very lightweight mechanism for visualizing program performance. Every `@logged` function and every
`parallel_loop` is automatically a measured step, so one gets a pretty decent level of detail "for free". It is possible
to supplement this with occasional calls to `flame_timed` to increase the level of detail. Of course one can ignore all
of this and use more detailed tools such as `Profile` when profiling for performance in anger.
"""
module FlameTime

using Base.Threads
using DictTools

export flame_timed
export finalize_flameview
export warn_about_expensive_operation_in_parallel

using ..Brief
using ..Types

mutable struct RUsage
    ru_utime::Tuple{Int64, Int64}  # User CPU time (sec, usec)  # NOJET
    ru_stime::Tuple{Int64, Int64}  # System CPU time (sec, usec)
    ru_maxrss::Int64               # Maximum resident set size
    ru_ixrss::Int64                # Integral shared memory size
    ru_idrss::Int64                # Integral unshared data size
    ru_isrss::Int64                # Integral unshared stack size
    ru_minflt::Int64               # Page reclaims (soft page faults)
    ru_majflt::Int64               # Page faults (hard page faults)
    ru_nswap::Int64                # Swaps
    ru_inblock::Int64              # Block input operations
    ru_oublock::Int64              # Block output operations
    ru_msgsnd::Int64               # IPC messages sent
    ru_msgrcv::Int64               # IPC messages received
    ru_nsignals::Int64             # Signals received
    ru_nvcsw::Int64                # Voluntary context switches
    ru_nivcsw::Int64               # Involuntary context switches
end

mutable struct SerialMeasurement
    invocations::Int64
    iterations::Int64
    elapsed_ns::Int64
    gc_ns::Int64
    gc_full_sweeps::Int64
    gc_pauses::Int64
    user_cpu_us::Int64
    system_cpu_us::Int64
    soft_page_faults::Int64
    hard_page_faults::Int64
    read_blocks::Int64
    write_blocks::Int64
    voluntary_context_switches::Int64
    involuntary_context_switches::Int64
end

mutable struct ParallelMeasurement
    invocations::Int64
    iterations::Int64
    elapsed_ns::Int64
    scaled_elapsed_ns::Int64
end

# A measurement is keyed by its stack and its kind. A `:serial` measurement is taken outside any parallel loop. A
# `:parallel` measurement is taken inside an iteration of a parallel loop. A `:nested` measurement is the whole of a
# parallel loop that runs inside an iteration of another parallel loop, taken by its caller.
FLAME_MEASUREMENTS_FILE::Maybe{AbstractString} = nothing
FLAME_MEASUREMENTS_DICT::Maybe{Dict{Tuple{AbstractString, Symbol}, Union{SerialMeasurement, ParallelMeasurement}}} =
    nothing

# How each kind is written in the measurements file. The serial and parallel kinds are written as the Booleans `false`
# and `true`, so a file without nested measurements is just a file of Booleans.
const TEXT_PER_KIND = Dict(:serial => "false", :parallel => "true", :nested => "nested")
const KIND_PER_TEXT = Dict(text => kind for (kind, text) in TEXT_PER_KIND)
FLAME_PREFIX::String = "Main"
const FLAME_MEASUREMENTS_LOCK = SpinLock()

function __init__()::Nothing
    path = get(ENV, "TLU_FLAME_MEASUREMENTS_FILE", nothing)
    global FLAME_MEASUREMENTS_DICT
    global FLAME_MEASUREMENTS_FILE
    global FLAME_PREFIX
    if path === nothing
        FLAME_MEASUREMENTS_DICT = nothing
    else
        FLAME_MEASUREMENTS_DICT = Dict{Tuple{AbstractString, Symbol}, Union{SerialMeasurement, ParallelMeasurement}}()
        FLAME_MEASUREMENTS_FILE = path
        source_path = Base.source_path()
        if source_path === nothing
            FLAME_PREFIX = "Main"  # UNTESTED
        else
            FLAME_PREFIX = Base.basename(source_path)
        end
        @info "Will append flameview measurements into: $(path) under: $(FLAME_PREFIX)" _group = :tlu_env
        atexit(__end__)
    end
    return nothing
end

function __end__()::Nothing
    measurements_dict = FLAME_MEASUREMENTS_DICT
    measurements_file = FLAME_MEASUREMENTS_FILE
    @assert measurements_dict !== nothing
    @assert measurements_file !== nothing
    open(measurements_file, "a") do file
        for ((stack, kind), measurement) in measurements_dict
            print(file, "$(stack) $(TEXT_PER_KIND[kind])")
            if kind != :serial
                @assert measurement isa ParallelMeasurement
                print(file, " $(measurement.invocations)")
                print(file, " $(measurement.iterations)")
                println(file, " $(measurement.elapsed_ns)")
            else
                @assert measurement isa SerialMeasurement
                print(file, " $(measurement.invocations)")
                print(file, " $(measurement.iterations)")
                print(file, " $(measurement.elapsed_ns)")
                print(file, " $(measurement.gc_ns)")
                print(file, " $(measurement.gc_full_sweeps)")
                print(file, " $(measurement.gc_pauses)")
                print(file, " $(measurement.user_cpu_us)")
                print(file, " $(measurement.system_cpu_us)")
                print(file, " $(measurement.soft_page_faults)")
                print(file, " $(measurement.hard_page_faults)")
                print(file, " $(measurement.read_blocks)")
                print(file, " $(measurement.write_blocks)")
                print(file, " $(measurement.voluntary_context_switches)")
                println(file, " $(measurement.involuntary_context_switches)")
            end
        end
    end
    return nothing
end

# The flame stack of the task whose `private_storage` is given, or `nothing` if flame timing is off.
@inline function get_flame_stack(private_storage::AbstractDict)::Maybe{Vector{String}}  # UNTESTED
    if FLAME_MEASUREMENTS_DICT === nothing
        return nothing
    else
        flame_stack = get(private_storage, :flame_stack, nothing)::Maybe{Vector{String}}
        if flame_stack === nothing
            flame_stack = String[FLAME_PREFIX]
            private_storage[:flame_stack] = flame_stack
        end
        return flame_stack
    end
end

function get_rusage()  # UNTESTED
    rusage = Ref{RUsage}(RUsage((0, 0), (0, 0), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0))
    status = ccall(:getrusage, Cint, (Cint, Ptr{RUsage}), 0, rusage)
    @assert status == 0
    return rusage[]
end

# The total microseconds of a `(sec, usec)` time of an `RUsage`.
function microseconds(time::Tuple{Int64, Int64})::Int64  # UNTESTED
    return time[1] * 1000000 + time[2]
end

function Base.copy(measurement::SerialMeasurement)::SerialMeasurement  # UNTESTED
    return SerialMeasurement(
        measurement.invocations,
        measurement.iterations,
        measurement.elapsed_ns,
        measurement.gc_ns,
        measurement.gc_full_sweeps,
        measurement.gc_pauses,
        measurement.user_cpu_us,
        measurement.system_cpu_us,
        measurement.soft_page_faults,
        measurement.hard_page_faults,
        measurement.read_blocks,
        measurement.write_blocks,
        measurement.voluntary_context_switches,
        measurement.involuntary_context_switches,
    )
end

function combine_measurements(  # UNTESTED
    left_measurement::SerialMeasurement,
    right_measurement::SerialMeasurement,
)::SerialMeasurement
    return SerialMeasurement(
        left_measurement.invocations + right_measurement.invocations,
        left_measurement.iterations + right_measurement.iterations,
        left_measurement.elapsed_ns + right_measurement.elapsed_ns,
        left_measurement.gc_ns + right_measurement.gc_ns,
        left_measurement.gc_full_sweeps + right_measurement.gc_full_sweeps,
        left_measurement.gc_pauses + right_measurement.gc_pauses,
        left_measurement.user_cpu_us + right_measurement.user_cpu_us,
        left_measurement.system_cpu_us + right_measurement.system_cpu_us,
        left_measurement.soft_page_faults + right_measurement.soft_page_faults,
        left_measurement.hard_page_faults + right_measurement.hard_page_faults,
        left_measurement.read_blocks + right_measurement.read_blocks,
        left_measurement.write_blocks + right_measurement.write_blocks,
        left_measurement.voluntary_context_switches + right_measurement.voluntary_context_switches,
        left_measurement.involuntary_context_switches + right_measurement.involuntary_context_switches,
    )
end

function sort_weight(measurement::SerialMeasurement)::Int64  # NOT COMPILED
    return measurement.elapsed_ns
end

function Base.copy(measurement::ParallelMeasurement)::ParallelMeasurement  # UNTESTED
    return ParallelMeasurement(
        measurement.invocations,
        measurement.iterations,
        measurement.elapsed_ns,
        measurement.scaled_elapsed_ns,
    )
end

function combine_measurements(  # UNTESTED
    left_measurement::ParallelMeasurement,
    right_measurement::ParallelMeasurement,
)::ParallelMeasurement
    return ParallelMeasurement(
        left_measurement.invocations + right_measurement.invocations,
        left_measurement.iterations + right_measurement.iterations,
        left_measurement.elapsed_ns + right_measurement.elapsed_ns,
        left_measurement.scaled_elapsed_ns + right_measurement.scaled_elapsed_ns,
    )
end

function combine_measurements(  # UNTESTED
    left_measurement::SerialMeasurement,
    right_measurement::ParallelMeasurement,
)::ParallelMeasurement
    return combine_measurements(right_measurement, left_measurement)
end

function combine_measurements(  # UNTESTED
    left_measurement::ParallelMeasurement,
    right_measurement::SerialMeasurement,
)::ParallelMeasurement
    return ParallelMeasurement(
        left_measurement.invocations + right_measurement.invocations,
        left_measurement.iterations + right_measurement.iterations,
        left_measurement.elapsed_ns + right_measurement.elapsed_ns,
        left_measurement.scaled_elapsed_ns + right_measurement.elapsed_ns,
    )
end

function sort_weight(measurement::ParallelMeasurement)::Int64  # NOT COMPILED
    return measurement.scaled_elapsed_ns
end

"""
    flame_timed(body::Function, name::AbstractString)::Any

Add a measurement to the flameview file for the execution of the `body` under the specified `name`. We distinguish
between "serial" measurements (in the top-level main thread) and "parallel" measurements (inside tasks invoked from
within a `parallel_loop`). For parallel code we can only meaningfully measure elapsed time. For serial code (including
complete `parallel_loop`), we measure much more - GC overhead, CPU time, page faults, IO, and context switches.

If `name` starts with `.`, then we take the name of the surrounding `flame_timed` context (which must exist) and append
the `name` to it. This allows easily marking sections inside logged functions (e.g. `flame_timed(".loop")`) in a way
that still makes sense when generating a reversed flame graph.

If `TLU_FLAME_MEASUREMENTS_FILE` was not specified, this just invokes the `body` without (almost) any overhead.

!!! note

    This is automatically invoked for every `@logged` function, which greatly reduces the need to manually annotate code
    sections with an explicit `flame_timed` call, though this is still useful when sections of a function need to be
    measured, or for wrapping calls to expensive standard library functions of interest.
"""
function flame_timed(body::Function, name::AbstractString; iterations::Integer = 0)::Any
    if FLAME_MEASUREMENTS_DICT === nothing
        return body()
    end

    start_state = enter_flame_timed(name, iterations)
    try
        return body()
    finally
        exit_flame_timed(start_state)
    end
end

# Call `callee(args...; kwargs...)` as the body of a `flame_timed` with the `name`. This is compiled once for all
# callees and argument types, where a closure would be compiled for each.
Base.@nospecializeinfer function flame_timed_call(
    name::AbstractString,
    @nospecialize(callee::Function),
    @nospecialize(args::Tuple),
    @nospecialize(kwargs::NamedTuple),
)::Any
    if FLAME_MEASUREMENTS_DICT === nothing
        return callee(args...; kwargs...)
    end

    start_state = enter_flame_timed(name, 0)
    try
        return callee(args...; kwargs...)
    finally
        exit_flame_timed(start_state)
    end
end

# What `enter_flame_timed` measured at the start of a `flame_timed` call, for `exit_flame_timed`.
struct FlameTimedState
    name::String
    iterations::Int64
    is_in_parallel::Bool
    flame_stack::Vector{String}
    flame_path::String
    kind::Symbol
    start_elapsed_ns::UInt64
    start_gc_num::Maybe{Base.GC_Num}
    start_rusage::Maybe{RUsage}
end

# The start of a measured `flame_timed` call. It is compiled once, not for each `body` of `flame_timed`.
@noinline function enter_flame_timed(name::AbstractString, iterations::Integer)::FlameTimedState
    start_private_storage = task_local_storage()
    start_is_in_parallel = get(start_private_storage, :is_in_parallel_loop, false)
    start_flame_stack = get_flame_stack(start_private_storage)
    @assert start_flame_stack !== nothing

    flame_name = String(name)
    if startswith(flame_name, ".")
        @assert length(start_flame_stack) > 0  # UNTESTED
        flame_name = start_flame_stack[end] * flame_name  # UNTESTED
    end

    start_elapsed_ns = time_ns()
    start_gc_num = start_is_in_parallel ? nothing : Base.gc_num()
    start_rusage = start_is_in_parallel ? nothing : get_rusage()

    # A negative count of iterations marks a whole parallel loop. Inside another parallel loop, it is a nested loop.
    kind = if !start_is_in_parallel
        :serial
    elseif iterations < 0
        :nested
    else
        :parallel
    end
    push!(start_flame_stack, flame_name)
    flame_path = join(start_flame_stack, ";")

    return FlameTimedState(
        flame_name,
        iterations,
        start_is_in_parallel,
        start_flame_stack,
        flame_path,
        kind,
        start_elapsed_ns,
        start_gc_num,
        start_rusage,
    )
end

# The end of a measured `flame_timed` call. It is compiled once, not for each `body` of `flame_timed`.
@noinline function exit_flame_timed(start_state::FlameTimedState)::Nothing
    iterations = start_state.iterations
    start_gc_num = start_state.start_gc_num
    start_rusage = start_state.start_rusage

    elapsed_ns = time_ns() - start_state.start_elapsed_ns
    new_measurement = if start_state.is_in_parallel
        ParallelMeasurement(1, iterations, elapsed_ns, 0)
    else
        @assert start_gc_num !== nothing
        @assert start_rusage !== nothing
        end_gc_num = Base.gc_num()
        end_rusage = get_rusage()
        gc_ns = end_gc_num.total_time - start_gc_num.total_time
        gc_full_sweeps = end_gc_num.full_sweep - start_gc_num.full_sweep
        gc_pauses = end_gc_num.pause - start_gc_num.pause
        system_cpu_us = microseconds(end_rusage.ru_stime) - microseconds(start_rusage.ru_stime)
        user_cpu_us = microseconds(end_rusage.ru_utime) - microseconds(start_rusage.ru_utime)
        soft_page_faults = end_rusage.ru_minflt - start_rusage.ru_minflt
        hard_page_faults = end_rusage.ru_majflt - start_rusage.ru_majflt
        read_blocks = end_rusage.ru_inblock - start_rusage.ru_inblock
        write_blocks = end_rusage.ru_oublock - start_rusage.ru_oublock
        voluntary_context_switches = end_rusage.ru_nvcsw - start_rusage.ru_nvcsw
        involuntary_context_switches = end_rusage.ru_nivcsw - start_rusage.ru_nivcsw
        SerialMeasurement(
            1,
            iterations,
            elapsed_ns,
            gc_ns,
            gc_full_sweeps,
            gc_pauses,
            user_cpu_us,
            system_cpu_us,
            soft_page_faults,
            hard_page_faults,
            read_blocks,
            write_blocks,
            voluntary_context_switches,
            involuntary_context_switches,
        )
    end

    measurements_dict = FLAME_MEASUREMENTS_DICT
    @assert measurements_dict !== nothing
    lock(FLAME_MEASUREMENTS_LOCK) do
        update!(
            measurements_dict,
            (start_state.flame_path, start_state.kind),
            old_measurement -> combine_measurements(old_measurement, new_measurement),
            new_measurement,
        )
        return nothing
    end
    @assert pop!(start_state.flame_stack) == start_state.name
    return nothing
end

"""
    finalize_flameview(;
        measurements_path::AbstractString,
        flameview_path::AbstractString,
        reversed::Bool = false,
    )::Nothing

Convert the collected measurements in the `measurement_path` into a proper `flameview` file, suitable for use with This
is needed for several reasons:

  - The measurements are inclusive (that is, the elapsed time of a step includes the elapsed time of all nested steps).
  - Measurements of serial steps (which should add to the total execution time) are mixed with the measurements of
    parallel steps (which would add up to much more).
  - We collect much more than (elapsed) time, so we need to generate a nive HTML annotation for each line to show the
    extra data.

In addition, a reversed flamegraph (showing callers instead of callees) doesn't work well when just reversing the stacks
of the flameview file, because the annotations won't be properly computed. Specify `reversed` to generate a proper
reversed flameview file.

Each `parallel_loop` is therefore measured twice, once as a serial step and once as a parallel step. We scale the
parallel time (and everything nested in it) so it adds up to the serial time. A `parallel_loop` nested in another one is
measured the same way, one level down. Its caller measures its whole, and its iterations are scaled to fit that, within
the scale of the enclosing loop. This holds even when other threads helped run its iterations. We then convert all the
inclusive measurements to exclusive ones. The result is a flameview that shows the contribution of everything (serial
and parallel steps) to the total execution time, under the assumption that the number of iterations in the parallel
loops is large enough that it is the sum of parallel steps that matters.

!!! note

    This will not work if you call [`flame_timed`](@ref) inside an explicit `@threads` loops. You must use a
    `parallel_loop` instead.

Parallel names are suffixed with `_[1]` to allow using different colors for serial and parallel code. This only works
with `flameview`; in general the generated file only works with `flameview.py`. If you want to feed it into a
`flamegraph` tool, you will need to pass it through `sed 's/ #.*//;s/_\\[1\\]/_[j]/'` - that is, get rid of the (very
useful) annotations attached to each node, and switch to a `_[j]` suffix (or any other suffix you choose that works with
`flamegraph.pl`, or even completely get rid of the suffix.)
"""
function finalize_flameview(;
    measurements_path::AbstractString,
    flameview_path::AbstractString,
    reversed::Bool = false,
)::Nothing
    raw_measurements_dict = Dict{Tuple{AbstractString, Symbol}, Union{SerialMeasurement, ParallelMeasurement}}()
    for line in eachline(measurements_path)
        fields = split(line)
        stack = fields[1]
        kind = KIND_PER_TEXT[fields[2]]
        new_measurement = if kind != :serial
            @assert length(fields) == 5
            invocations = parse(Int64, fields[3])
            iterations = parse(Int64, fields[4])
            elapsed_ns = parse(Int64, fields[5])
            ParallelMeasurement(invocations, iterations, elapsed_ns, 0)
        else
            @assert length(fields) == 16
            invocations = parse(Int64, fields[3])
            iterations = parse(Int64, fields[4])
            elapsed_ns = parse(Int64, fields[5])
            gc_ns = parse(Int64, fields[6])
            gc_full_sweeps = parse(Int64, fields[7])
            gc_pauses = parse(Int64, fields[8])
            user_cpu_us = parse(Int64, fields[9])
            system_cpu_us = parse(Int64, fields[10])
            soft_page_faults = parse(Int64, fields[11])
            hard_page_faults = parse(Int64, fields[12])
            read_blocks = parse(Int64, fields[13])
            write_blocks = parse(Int64, fields[14])
            voluntary_context_switches = parse(Int64, fields[15])
            involuntary_context_switches = parse(Int64, fields[16])
            SerialMeasurement(
                invocations,
                iterations,
                elapsed_ns,
                gc_ns,
                gc_full_sweeps,
                gc_pauses,
                user_cpu_us,
                system_cpu_us,
                soft_page_faults,
                hard_page_faults,
                read_blocks,
                write_blocks,
                voluntary_context_switches,
                involuntary_context_switches,
            )
        end
        update!(
            raw_measurements_dict,
            (stack, kind),
            old_measurement -> combine_measurements(old_measurement, new_measurement),
            new_measurement,
        )
    end

    folded_measurements_dict = Dict{AbstractString, Union{SerialMeasurement, ParallelMeasurement}}()
    self_measurements_dict = Dict{AbstractString, Union{SerialMeasurement, ParallelMeasurement}}()

    # The scale of the parallel measurements under each loop being visited: the loop's whole elapsed time divided by the
    # sum of the elapsed times of its iterations. The scale of a nested loop includes the scale of its enclosing loop.
    scale_per_loop = Tuple{AbstractString, Float64}[]

    # The whole of a loop, until the measurement of its iterations follows it.
    whole_loop_stack = nothing
    whole_loop_measurement = nothing

    # Sort the whole of each loop just before its iterations, which share its stack.
    order_per_kind = Dict(:serial => 1, :nested => 1, :parallel => 2)
    sorted = sort!(collect(raw_measurements_dict); by = pair -> (pair[1][1], order_per_kind[pair[1][2]]))
    for ((stack, kind), measurement) in sorted
        while !isempty(scale_per_loop) &&
              stack != scale_per_loop[end][1] &&
              !startswith(stack, scale_per_loop[end][1] * ";")
            pop!(scale_per_loop)
        end
        enclosing_scale = isempty(scale_per_loop) ? 1.0 : scale_per_loop[end][2]

        if kind == :parallel && stack == whole_loop_stack
            whole_measurement = whole_loop_measurement
            @assert whole_measurement !== nothing
            @assert measurement isa ParallelMeasurement
            @assert whole_measurement.iterations == -measurement.invocations
            # A loop whose tasks took no measurable time keeps the enclosing scale.
            loop_scale = if measurement.elapsed_ns == 0
                enclosing_scale
            else
                enclosing_scale * min(whole_measurement.elapsed_ns / measurement.elapsed_ns, 1.0)
            end
            push!(scale_per_loop, (stack, loop_scale))
            whole_loop_stack = nothing
            whole_loop_measurement = nothing
        else
            if kind == :serial
                @assert measurement isa SerialMeasurement
            else
                @assert measurement isa ParallelMeasurement
                @assert !isempty(scale_per_loop)
                measurement.scaled_elapsed_ns = Int64(round(measurement.elapsed_ns * enclosing_scale))
            end
            if kind != :parallel && measurement.iterations < 0
                whole_loop_stack = stack
                whole_loop_measurement = measurement
            end
            folded_measurements_dict[stack] = measurement
            self_measurements_dict[stack] = copy(measurement)
        end
    end

    saved = Tuple{AbstractString, Union{SerialMeasurement, ParallelMeasurement}}[
        (stack, copy(measurement)) for (stack, measurement) in self_measurements_dict
    ]
    for (stack, measurement) in saved
        semicolon_index = findlast(';', stack)
        if semicolon_index !== nothing
            parent_stack = stack[1:(semicolon_index - 1)]
            parent_measurement = get(self_measurements_dict, parent_stack, nothing)
            if parent_measurement isa ParallelMeasurement
                @assert measurement isa ParallelMeasurement
                parent_measurement.elapsed_ns -= measurement.elapsed_ns
                parent_measurement.scaled_elapsed_ns -= measurement.scaled_elapsed_ns
            elseif parent_measurement isa SerialMeasurement
                if measurement isa ParallelMeasurement
                    parent_measurement.elapsed_ns -= measurement.scaled_elapsed_ns
                else
                    @assert measurement isa SerialMeasurement
                    parent_measurement.elapsed_ns -= measurement.elapsed_ns
                    parent_measurement.gc_ns -= measurement.gc_ns
                    parent_measurement.gc_full_sweeps -= measurement.gc_full_sweeps
                    parent_measurement.gc_pauses -= measurement.gc_pauses
                    parent_measurement.user_cpu_us -= measurement.user_cpu_us
                    parent_measurement.system_cpu_us -= measurement.system_cpu_us
                    parent_measurement.soft_page_faults -= measurement.soft_page_faults
                    parent_measurement.hard_page_faults -= measurement.hard_page_faults
                    parent_measurement.read_blocks -= measurement.read_blocks
                    parent_measurement.write_blocks -= measurement.write_blocks
                    parent_measurement.voluntary_context_switches -= measurement.voluntary_context_switches
                    parent_measurement.involuntary_context_switches -= measurement.involuntary_context_switches
                end
            end
        end
    end

    if reversed
        reversed_self_measurements_dict = Dict{AbstractString, Union{SerialMeasurement, ParallelMeasurement}}()
        for (stack, self_measurement) in self_measurements_dict
            folded_measurement = folded_measurements_dict[stack]  # NOLINT
            reversed_names = reverse!(split(stack, ";"))
            reversed_stack = join(reversed_names, ";")
            reversed_self_measurements_dict[reversed_stack] = self_measurement
        end

        reversed_folded_measurements_dict = Dict{AbstractString, Union{SerialMeasurement, ParallelMeasurement}}()
        reversed_sorted_reversed_stacks = sort!(collect(keys(reversed_self_measurements_dict)); rev = true)
        for reversed_stack in reversed_sorted_reversed_stacks
            self_measurement = reversed_self_measurements_dict[reversed_stack]
            empty_measurement = if self_measurement isa SerialMeasurement
                SerialMeasurement(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
            else
                ParallelMeasurement(0, 0, 0, 0)
            end
            while true
                update!(
                    reversed_folded_measurements_dict,
                    reversed_stack,
                    old_measurement -> combine_measurements(old_measurement, self_measurement),
                    self_measurement,
                )
                semicolon_index = findlast(';', reversed_stack)
                if semicolon_index === nothing
                    break
                end
                reversed_stack = reversed_stack[1:(semicolon_index - 1)]
                update!(
                    reversed_self_measurements_dict,
                    reversed_stack,
                    old_measurement -> combine_measurements(old_measurement, empty_measurement),
                    empty_measurement,
                )
            end
        end

        self_measurements_dict = reversed_self_measurements_dict
        folded_measurements_dict = reversed_folded_measurements_dict
    end

    for (stack, folded_measurement) in folded_measurements_dict
        self_measurement = self_measurements_dict[stack]
        if self_measurement.elapsed_ns != folded_measurement.elapsed_ns
            semicolon_index = findlast(';', stack)
            if semicolon_index === nothing
                semicolon_index = 0
            end
            self_stack = stack * ";" * stack[(semicolon_index + 1):end] * ".self"
            self_measurements_dict[self_stack] = folded_measurements_dict[self_stack] = copy(self_measurement)
            self_measurement.elapsed_ns = 0
            if self_measurement isa ParallelMeasurement
                self_measurement.scaled_elapsed_ns = 0
            end
        end
    end

    write_flameview(flameview_path, self_measurements_dict, folded_measurements_dict)
    return nothing
end

# Write a line per stack to the `flameview_path`, with its self time and the text describing its folded measurement.
function write_flameview(  # UNTESTED
    flameview_path::AbstractString,
    self_measurements_dict::AbstractDict{<:AbstractString, <:Union{SerialMeasurement, ParallelMeasurement}},
    folded_measurements_dict::AbstractDict{<:AbstractString, <:Union{SerialMeasurement, ParallelMeasurement}},
)::Nothing
    open(flameview_path, "w") do file
        for (stack, self_measurement) in self_measurements_dict
            folded_measurement = folded_measurements_dict[stack]
            if self_measurement isa SerialMeasurement
                @assert folded_measurement isa SerialMeasurement
                text = measurement_text("Calls"; samples = folded_measurement.invocations, units = "executions")
                if self_measurement.iterations != 0
                    text *=
                        "&#10;" *
                        measurement_text("Loops"; samples = abs(folded_measurement.iterations), units = "iterations")
                end
                text *=
                    "&#10;" *
                    measurement_text(
                        "Elapsed (serial)";
                        samples = folded_measurement.elapsed_ns,
                        scale = 1e9,
                        units = "seconds",
                        base = folded_measurement.elapsed_ns,
                    ) *
                    "&#10;" *
                    measurement_text(
                        "- User";
                        samples = folded_measurement.user_cpu_us * 1000,
                        scale = 1e9,
                        units = "seconds",
                        base = folded_measurement.elapsed_ns,
                    ) *
                    "&#10;" *
                    measurement_text(
                        "- System";
                        samples = folded_measurement.system_cpu_us * 1000,
                        scale = 1e9,
                        units = "seconds",
                        base = folded_measurement.elapsed_ns,
                    ) *
                    "&#10;Garbage collection:&#10;" *
                    "&#10;" *
                    measurement_text(
                        "- GC time";
                        samples = folded_measurement.gc_ns,
                        scale = 1e9,
                        units = "seconds",
                        base = folded_measurement.elapsed_ns,
                    ) *
                    "&#10;" *
                    measurement_text(
                        "- GC sweeps";
                        samples = folded_measurement.gc_full_sweeps,
                        units = "full sweeps",
                    ) *
                    "&#10;" *
                    measurement_text("- GC pauses"; samples = folded_measurement.gc_pauses, units = "pauses") *
                    "&#10;CPU:&#10;" *
                    measurement_text(
                        "- Total";
                        samples = (folded_measurement.user_cpu_us + folded_measurement.system_cpu_us) * 1000,
                        scale = 1e9,
                        units = "seconds",
                        base = folded_measurement.elapsed_ns,
                    ) *
                    "&#10;Page faults:&#10;" *
                    measurement_text("- Hard"; samples = folded_measurement.hard_page_faults, units = "blocks") *
                    "&#10;" *
                    measurement_text("- Soft"; samples = folded_measurement.soft_page_faults, units = "blocks") *
                    "&#10;Context switched:&#10;" *
                    measurement_text(
                        "- Involuntary";
                        samples = folded_measurement.involuntary_context_switches,
                        units = "switches",
                    ) *
                    "&#10;" *
                    measurement_text(
                        "- Voluntary";
                        samples = folded_measurement.voluntary_context_switches,
                        units = "switches",
                    )
                elapsed_ns = self_measurement.elapsed_ns
                if self_measurement.iterations < 0
                    if !endswith(stack, ".self")
                        elapsed_ns = 0
                    end
                    stack = stack * "_[1]"
                end
                println(file, "$(stack) $(elapsed_ns) # $(text)")
            else
                @assert self_measurement isa ParallelMeasurement
                @assert folded_measurement isa ParallelMeasurement
                text = measurement_text("Calls"; samples = folded_measurement.invocations, units = "executions")
                if self_measurement.iterations != 0
                    text *=
                        "&#10;" *
                        measurement_text("Loops"; samples = abs(folded_measurement.iterations), units = "iterations")
                end
                text *=
                    "&#10;" * measurement_text(
                        "Elapsed (scaled serial):";
                        samples = folded_measurement.scaled_elapsed_ns,
                        scale = 1e9,
                        units = "seconds",
                    )
                println(file, "$(stack)_[1] $(self_measurement.scaled_elapsed_ns) # $(text)")
            end
        end
    end

    return nothing
end

function measurement_text(
    name::AbstractString;
    samples::Int64,
    scale::Maybe{Real} = nothing,
    units::AbstractString,
    base::Maybe{Int64} = nothing,
)::AbstractString
    texts = [name, ": "]
    if scale === nothing
        push!(texts, delimited_number(samples))
    else
        push!(texts, delimited_number(samples / scale))
    end
    push!(texts, " ", units)
    if base !== nothing
        push!(texts, " (", replace(percent(samples, base), "<" => "&lt;", ">" => "&gt;"), ")")
    end
    return join(texts)
end

const DID_WARN_ABOUT_EXPENSIVE_OPERATIONS_IN_PARALLEL = Set{Tuple{AbstractString, AbstractString}}()

"""
    warn_about_expensive_operation_in_parallel(name::AbstractString)::Nothing

Warn that the expensive operation `name` runs inside a parallel loop (see
[`TanayLabUtilities.ParallelLoops`](@ref)). This does nothing outside a parallel loop. It warns only once for each
operation and flame stack.
"""
function warn_about_expensive_operation_in_parallel(name::AbstractString)::Nothing
    private_storage = task_local_storage()
    is_in_parallel = get(private_storage, :is_in_parallel_loop, false)
    if is_in_parallel
        stack_names = get(private_storage, :flame_stack, nothing)::Maybe{Vector{String}}
        flame_stack = stack_names === nothing ? "Main" : join(stack_names, ";")

        key = (flame_stack, name)
        lock(FLAME_MEASUREMENTS_LOCK) do
            if !(key in DID_WARN_ABOUT_EXPENSIVE_OPERATIONS_IN_PARALLEL)
                push!(DID_WARN_ABOUT_EXPENSIVE_OPERATIONS_IN_PARALLEL, key)
                @warn "Expensive operation: $(name) called by: $(flame_stack)"
            end
        end
    end
    return nothing
end

end
