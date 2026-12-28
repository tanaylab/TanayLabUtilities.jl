"""
Parallel loops.
"""
module ParallelLoops

export ColumnReader
export DebugProgress
export DebugProgressUnknown
export N_TASK_THREADS
export WriteTurns
export advance_turns!
export column_scratch
export copy_columns!
export current_worker_id
export dense_n_nonzeros_per_column
export fill_column!
export filled_vectors_per_worker
export global_rng_state
export is_global_rng
export is_in_parallel_loop
export max_concurrent_workers
export max_worker_id
export new_column_reader_per_worker
export new_loop_seed
export parallel_foreach_column_with_rng
export parallel_foreach_column_wo_rng
export parallel_loop_with_rng
export parallel_loop_wo_rng
export parallel_reduce_columns
export read_column
export read_column!
export read_stored_entries!
export start_hang_watchdog
export stored_entries_alignment
export stored_entries_scratch
export undef_vectors_per_worker
export with_column_reader_per_worker
export with_global_rng
export write_in_turn

using ..Barriers
using ..Brief
using ..Types
using ..FlameTime
using ..Handlers
using ..MatrixLayouts
using ..MemoryMappings

using Base.Threads
using LinearAlgebra
using Logging
using ProgressMeter
using SparseArrays

import ..MatrixLayouts.is_flipped_matrix
import ..MatrixLayouts.is_plain_array
import ..MatrixLayouts.n_stored_values
import ..MemoryMappings.StoredEntriesPrefetch
import ..MemoryMappings.MEMORY_PIECE_BYTES
import ..MemoryMappings.last_stored_entry_of_column
import ..MemoryMappings.stored_entries_bytes
import ProgressMeter.AbstractProgress
using Random

import Random.default_rng
import SparseArrays.AbstractSparseMatrixCSC

"""
The number of threads that run tasks: those of the interactive and of the default thread pools, whose ids are
`1:N_TASK_THREADS`. An array of per-thread data, indexed by `threadid()`, has this length. Julia also has threads that
never run tasks (those of the garbage collector), so `maxthreadid()` is about twice as large. This is set when the
package is loaded. While precompiling it is at least 2, so the workloads run the code that merges the workers' results.
"""
N_TASK_THREADS::Int = ccall(:jl_generating_output, Cint, ()) == 1 ? 2 : 1

function __init__()::Nothing
    global N_TASK_THREADS
    n_task_threads = nthreads(:interactive) + nthreads(:default)
    @assert sort!(vcat(Threads.threadpooltids(:interactive), Threads.threadpooltids(:default))) == 1:n_task_threads
    N_TASK_THREADS = max(n_task_threads, ccall(:jl_generating_output, Cint, ()) == 1 ? 2 : 1)
    set_blas_threads_from_environment(ENV)
    return nothing
end

# The environment variables that set the number of BLAS threads. The first three are those of OpenBLAS, which
# `LinearAlgebra` reads. The last is that of MKL.
const BLAS_THREADS_VARIABLES = ("OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")

# Set BLAS to a single thread, unless the `environment` sets the number of BLAS threads. A number other than one is
# warned about, since BLAS results depend on the number of its threads.
function set_blas_threads_from_environment(environment::AbstractDict)::Nothing
    is_set_by_environment = false
    for variable in BLAS_THREADS_VARIABLES
        value = get(environment, variable, nothing)
        if value !== nothing
            is_set_by_environment = true
            if tryparse(Int, strip(value)) != 1
                @warn "Results are not reproducible because the environment variable: $(variable) is set to: $(value)"
            end
        end
    end
    if !is_set_by_environment
        BLAS.set_num_threads(1)
    end
    return nothing
end

# Guards switching BLAS to a single thread while top-level parallel loops run.
const BLAS_SWITCH_LOCK = SpinLock()

# The number of running top-level parallel loops.
N_RUNNING_TOP_LEVEL_LOOPS::Int = 0

# The number of BLAS threads to restore when the last running top-level parallel loop ends.
SAVED_BLAS_THREADS::Int = 1

# Start a top-level parallel loop. The first running loop sets BLAS to a single thread, so the workers don't each start
# BLAS threads.
function enter_top_level_loop()::Nothing
    lock(BLAS_SWITCH_LOCK) do
        global N_RUNNING_TOP_LEVEL_LOOPS
        global SAVED_BLAS_THREADS
        N_RUNNING_TOP_LEVEL_LOOPS += 1
        if N_RUNNING_TOP_LEVEL_LOOPS == 1
            SAVED_BLAS_THREADS = BLAS.get_num_threads()
            if SAVED_BLAS_THREADS != 1
                BLAS.set_num_threads(1)
            end
        end
        return nothing
    end
    return nothing
end

# End a top-level parallel loop. The last running loop restores the number of BLAS threads.
function exit_top_level_loop()::Nothing
    lock(BLAS_SWITCH_LOCK) do
        global N_RUNNING_TOP_LEVEL_LOOPS
        @assert N_RUNNING_TOP_LEVEL_LOOPS > 0
        N_RUNNING_TOP_LEVEL_LOOPS -= 1
        if N_RUNNING_TOP_LEVEL_LOOPS == 0 && SAVED_BLAS_THREADS != 1
            BLAS.set_num_threads(SAVED_BLAS_THREADS)
        end
        return nothing
    end
    return nothing
end

"""
    max_worker_id(n_positions::Integer)::Int

The number of per-worker buffers to allocate before a parallel loop of `n_positions`, for use with
[`current_worker_id`](@ref). This is the number of positions if there are no more than [`N_TASK_THREADS`](@ref), and
[`N_TASK_THREADS`](@ref) otherwise.

```jldoctest
@assert max_worker_id(1) == 1
@assert max_worker_id(1_000_000) == N_TASK_THREADS

# output

```
"""
@inline function max_worker_id(n_positions::Integer)::Int
    return min(n_positions, N_TASK_THREADS)
end

"""
    max_concurrent_workers()::Int

The number of positions of a parallel loop that are certain to run at the same time, each in its own task. This is
`nthreads()` at the top level, including inside a loop that runs serially there. It is 1 inside a parallel loop, where a
loop runs serially, and inside a threaded loop of the caller (e.g. its own `@threads`), where the positions may run one
after another.

A loop whose positions wait for each other (e.g. through a
[`HandoffRing`](@ref TanayLabUtilities.HandoffRings.HandoffRing)) must have no more positions than
this. Otherwise a position may wait forever for one that hasn't started.

```jldoctest
@assert max_concurrent_workers() == Threads.nthreads()
parallel_loop_wo_rng(1:2) do _
    @assert max_concurrent_workers() == 1
end

# output

```
"""
function max_concurrent_workers()::Int
    return is_serial_loop(:static) || is_in_threaded_region() ? 1 : nthreads()
end

"""
    undef_vectors_per_worker(::Type{T}, n_elements::Integer, n_workers::Integer)::Vector{Vector{T}} where {T}

A vector of `n_elements` undefined values of type `T` for each of the `n_workers` (see [`max_worker_id`](@ref)).

```jldoctest
vectors = undef_vectors_per_worker(Float32, 3, 2)
@assert length(vectors) == 2
@assert all(vector -> vector isa Vector{Float32} && length(vector) == 3, vectors)
@assert vectors[1] !== vectors[2]

# output

```
"""
function undef_vectors_per_worker(::Type{T}, n_elements::Integer, n_workers::Integer)::Vector{Vector{T}} where {T}
    return Vector{T}[Vector{T}(undef, n_elements) for _ in 1:n_workers]
end

"""
    filled_vectors_per_worker(value::T, n_elements::Integer, n_workers::Integer)::Vector{Vector{T}} where {T}

A vector of `n_elements` copies of the `value` for each of the `n_workers` (see [`max_worker_id`](@ref)).

```jldoctest
vectors = filled_vectors_per_worker(UInt32(0), 3, 2)
@assert vectors == [UInt32[0, 0, 0], UInt32[0, 0, 0]]
@assert vectors[1] !== vectors[2]

# output

```
"""
function filled_vectors_per_worker(value::T, n_elements::Integer, n_workers::Integer)::Vector{Vector{T}} where {T}
    return Vector{T}[fill!(Vector{T}(undef, n_elements), value) for _ in 1:n_workers]
end

"""
    current_worker_id(position::Integer, n_positions::Integer)::Int

The index of the per-worker buffer (allocated for [`max_worker_id`](@ref) workers) to use in a parallel loop of
`n_positions`, in the iteration at the `position`. This is the position in `1:n_positions`, not the value of the
iteration's index. If there are no more positions than [`N_TASK_THREADS`](@ref), each position has its own buffer.
Otherwise, each worker task of the top-level loop has its own buffer, under any policy. A loop nested in a parallel
loop uses the buffer of the worker task which runs the position. In any other task (e.g., a serial loop at the top
level), this is the first buffer.

Inside a parallel loop, the task holds the worker id until the end of its iteration. It is asserted that no other task
holds the same worker id of the same loop at the same time.

```jldoctest
@assert current_worker_id(1, 1) == 1
@assert 1 <= current_worker_id(2, 3) <= max_worker_id(3)

# output

```
"""
@inline function current_worker_id(position::Integer, n_positions::Integer)::Int
    @assert 1 <= position <= n_positions
    if n_positions <= N_TASK_THREADS
        worker_id = position
    else
        worker_id = get(task_local_storage(), :worker_index, 1)::Int
        @assert worker_id <= N_TASK_THREADS
    end
    claim_worker_id(worker_id)
    return worker_id
end

# The task holding a worker id of a parallel loop (by its address), or zero. The padding puts the worker ids on
# different cache lines, so the workers don't contend for them.
mutable struct WorkerIdOwner
    @atomic task_address::UInt
    padding::NTuple{7, UInt}
end

function WorkerIdOwner()::WorkerIdOwner
    return WorkerIdOwner(UInt(0), ntuple(_ -> UInt(0), 7))
end

# The owners of the worker ids of a new parallel loop.
function new_owner_per_worker_id()::Vector{WorkerIdOwner}
    return WorkerIdOwner[WorkerIdOwner() for _ in 1:N_TASK_THREADS]
end

# Mark the current task as holding the `worker_id` of the current parallel loop, and assert that no other task holds it.
# Outside a parallel loop, or in a serial one, only one task uses the worker ids, so this does nothing.
function claim_worker_id(worker_id::Integer)::Nothing
    private_storage = task_local_storage()
    owner_per_worker_id = get(private_storage, :owner_per_worker_id, nothing)
    if owner_per_worker_id !== nothing
        owner = (owner_per_worker_id::Vector{WorkerIdOwner})[worker_id]
        task_address = UInt(pointer_from_objref(current_task()))
        previous_task_address, is_claimed = @atomicreplace owner.task_address UInt(0) => task_address
        if is_claimed
            push!(private_storage[:claimed_worker_id_owners]::Vector{WorkerIdOwner}, owner)
        else
            @assert previous_task_address == task_address "worker id: $(worker_id) is used by two tasks at once"
        end
    end
    return nothing
end

# Run the `body` of an iteration of a parallel loop whose worker ids are in `owner_per_worker_id` (`nothing` for a
# serial loop), then release the worker ids it claimed. The task may be in the middle of an iteration of another loop
# (e.g., it is the caller of a nested loop), so the worker ids of that loop are kept, and are current again after the
# `body`.
function with_worker_ids(
    body::Function,
    private_storage::IdDict,
    owner_per_worker_id::Maybe{Vector{WorkerIdOwner}},
)::Nothing
    saved_owner_per_worker_id = get(private_storage, :owner_per_worker_id, nothing)
    claimed_owners = get!(() -> WorkerIdOwner[], private_storage, :claimed_worker_id_owners)::Vector{WorkerIdOwner}
    n_saved_claims = length(claimed_owners)
    private_storage[:owner_per_worker_id] = owner_per_worker_id
    try
        body()
    finally
        task_address = UInt(pointer_from_objref(current_task()))
        while length(claimed_owners) > n_saved_claims
            owner = pop!(claimed_owners)
            previous_task_address = @atomicswap owner.task_address = UInt(0)
            @assert previous_task_address == task_address
        end
        private_storage[:owner_per_worker_id] = saved_owner_per_worker_id
    end
    return nothing
end

"""
    is_in_parallel_loop()::Bool

Return whether we are inside a [`parallel_loop_wo_rng`](@ref) or [`parallel_loop_with_rng`](@ref). This is also true
with a single thread, where every loop is serial. In a session with more threads, a loop of several positions with the
`:serial` policy doesn't count, so the loops inside it still run on threads.
"""
function is_in_parallel_loop()::Bool
    base_private_storage = task_local_storage()
    return haskey(base_private_storage, :is_in_parallel_loop)
end

# Whether we are inside a threaded loop of the caller (e.g. its own `@threads`), where Julia doesn't allow a `:static`
# loop.
function is_in_threaded_region()::Bool
    return ccall(:jl_in_threaded_region, Cint, ()) != 0
end

# In-place round-robin distribute `order` for `n_threads` static contiguous chunks: chunk `t` ends up holding every
# `n_threads`-th element of the original `order` starting from position `t`. Matches the chunking convention of
# `@threads :static`: the first `n_full_threads = n_threads - n_overflow` threads get the full `chunk_size =
# cld(n, n_threads)` items, the remaining `n_overflow = chunk_size * n_threads - n` threads get one fewer. Uses
# cycle-following with negation as the visited marker - assumes all entries of `order` are positive.
function round_robin_for_static_chunks!(order::AbstractVector{<:Integer}, n_threads::Integer)::Nothing
    n = length(order)
    if n_threads <= 1 || n <= 1
        return nothing  # FLAKY TESTED
    end
    chunk_size = cld(n, n_threads)
    n_overflow = chunk_size * n_threads - n
    n_full_threads = n_threads - n_overflow
    full_threads_total_items = n_full_threads * chunk_size

    @inbounds for cycle_start in 1:n
        if order[cycle_start] < 0
            continue
        end
        saved_value = order[cycle_start]
        pos = cycle_start
        while true
            # Map output `pos` back to the input position whose original value should land at `pos`.
            if pos <= full_threads_total_items
                thread_index = cld(pos, chunk_size)
                position_in_chunk = pos - (thread_index - 1) * chunk_size
            else
                leftover = pos - full_threads_total_items
                partial_chunk_size = chunk_size - 1
                thread_offset = cld(leftover, partial_chunk_size)
                thread_index = n_full_threads + thread_offset
                position_in_chunk = leftover - (thread_offset - 1) * partial_chunk_size
            end
            source = (position_in_chunk - 1) * n_threads + thread_index
            if source == cycle_start
                order[pos] = -saved_value
                break
            end
            order[pos] = -order[source]
            pos = source
        end
    end
    @inbounds for index in 1:n
        order[index] = -order[index]
    end
    return nothing
end

# The positions of a parallel loop, claimed by the threads that run them, `n_positions_per_claim` consecutive positions
# at a time. A nested loop is listed in `OPEN_LOOPS` while it runs, so that the idle workers of the top-level loop can
# help it. The `run_position` is what a helping worker runs for each position. The `n_active` counts the tasks that may
# still run positions of the loop.
mutable struct ClaimedLoop
    run_position::Function
    n_positions::Int
    n_positions_per_claim::Int
    next_position::Atomic{Int}
    n_active::Atomic{Int}
    is_idle_event::Event
    failure::Maybe{CapturedException}
end

function ClaimedLoop(
    run_position::Function,
    n_positions::Integer,
    n_active::Integer,
    n_positions_per_claim::Integer,
)::ClaimedLoop
    @assert n_positions_per_claim >= 1
    return ClaimedLoop(
        run_position,
        n_positions,
        n_positions_per_claim,
        Atomic{Int}(1),
        Atomic{Int}(n_active),
        Event(),
        nothing,
    )
end

const OPEN_LOOPS = ClaimedLoop[]
const OPEN_LOOPS_CONDITION = Threads.Condition()
const OPEN_LOOPS_VERSION = Atomic{Int}(0)

# About the cost of blocking a task and waking it up again, which is how long a wait spins before it blocks.
const SPIN_LIMIT_NS = 5_000

# Claim the next consecutive positions of the `loop`, or return `nothing` if none are left. A fetch-and-add never
# retries, so a claim costs one atomic operation.
function claim_positions!(loop::ClaimedLoop)::Maybe{UnitRange{Int}}
    first_position = atomic_add!(loop.next_position, loop.n_positions_per_claim)
    if first_position > loop.n_positions
        return nothing
    end
    return first_position:min(first_position + loop.n_positions_per_claim - 1, loop.n_positions)
end

# Run claimed positions of the `loop`, in order, until none are left. A failure stops the claims of all the tasks.
function run_claimed_positions!(run_position::Function, loop::ClaimedLoop)::Nothing
    try
        while true
            positions = claim_positions!(loop)
            if positions === nothing
                return nothing
            end
            for position in positions
                run_position(position)
            end
        end
    catch
        loop.next_position[] = loop.n_positions + 1
        rethrow()
    end
end

# Spin until `is_done()`, for at most `SPIN_LIMIT_NS`. Return whether it is done.
function spin_until(is_done::Function)::Bool
    start_ns = time_ns()
    while !is_done()
        if time_ns() - start_ns > SPIN_LIMIT_NS
            return false
        end
        GC.safepoint()
    end
    return true
end

# Help the nested `loop` as an idle worker. A failure is kept for the caller of the loop to throw.
function help_loop!(loop::ClaimedLoop)::Nothing
    try
        run_claimed_positions!(loop.run_position, loop)
    catch exception
        failure = CapturedException(exception, catch_backtrace())
        lock(OPEN_LOOPS_CONDITION) do
            if loop.failure === nothing
                loop.failure = failure
            end
            return nothing
        end
    finally
        # The caller of the loop holds one count until it stops claiming positions. So the last helper wakes it up. The
        # event stays set, so this works even if the caller only waits later.
        if atomic_sub!(loop.n_active, 1) == 1
            notify(loop.is_idle_event)
        end
    end
    return nothing
end

# Help the open nested loops as an idle worker, until the top-level loop `is_done`. Waiting for a loop to open spins,
# then blocks.
function help_open_loops!(is_done::Atomic{Bool})::Nothing
    while true
        version = OPEN_LOOPS_VERSION[]
        loop = lock(OPEN_LOOPS_CONDITION) do
            for open_loop in OPEN_LOOPS
                if open_loop.next_position[] <= open_loop.n_positions
                    atomic_add!(open_loop.n_active, 1)
                    return open_loop
                end
            end
            return nothing
        end
        if loop !== nothing
            help_loop!(loop)
        elseif is_done[]
            return nothing
        elseif !spin_until(() -> OPEN_LOOPS_VERSION[] != version || is_done[])
            lock(OPEN_LOOPS_CONDITION) do
                while OPEN_LOOPS_VERSION[] == version && !is_done[]
                    wait(OPEN_LOOPS_CONDITION)
                end
                return nothing
            end
        end
    end
end

# Wake up the idle workers, because a loop opened or a top-level loop is done.
function wake_idle_workers()::Nothing
    lock(OPEN_LOOPS_CONDITION) do
        atomic_add!(OPEN_LOOPS_VERSION, 1)
        notify(OPEN_LOOPS_CONDITION)
        return nothing
    end
    return nothing
end

# Run a nested loop. Its caller runs its positions using `run_position`, while idle workers of the top-level loop help
# using `help_position`. The caller returns only after the helpers are done, and throws the failure of any of them. The
# loop stays in `OPEN_LOOPS` until then, so a report of a hang shows a caller waiting for its helpers. Helpers skip it
# once it has no positions left.
function run_nested_loop(
    run_position::Function,
    help_position::Function,
    n_positions::Integer,
    n_positions_per_claim::Integer,
)::Nothing
    loop = ClaimedLoop(help_position, n_positions, 1, n_positions_per_claim)
    lock(OPEN_LOOPS_CONDITION) do
        push!(OPEN_LOOPS, loop)
        return nothing
    end
    wake_idle_workers()

    try
        if ccall(:jl_generating_output, Cint, ()) == 1
            # Precompiling has a single thread, so no idle worker helps. A task helps instead, as one would, so the code
            # of the helpers is cached.
            atomic_add!(loop.n_active, 1)  # UNTESTED
            wait(Threads.@spawn help_loop!(loop))  # UNTESTED
        end
        run_claimed_positions!(run_position, loop)
    finally
        if atomic_sub!(loop.n_active, 1) != 1 && !spin_until(() -> loop.n_active[] == 0)
            wait(loop.is_idle_event)
        end
        lock(OPEN_LOOPS_CONDITION) do
            loop_index = findfirst(open_loop -> open_loop === loop, OPEN_LOOPS)
            @assert loop_index !== nothing
            deleteat!(OPEN_LOOPS, loop_index)
            return nothing
        end
    end

    failure = loop.failure
    if failure !== nothing
        throw(failure)
    end
    return nothing
end

# The positions of the `worker_index` of the `n_workers` under `:static`, using the same split as `@threads :static`.
function static_positions(n_positions::Integer, worker_index::Integer, n_workers::Integer)::UnitRange{Int}
    chunk_size, n_larger_chunks = divrem(n_positions, n_workers)
    first_position = 1 + (worker_index - 1) * chunk_size + min(worker_index - 1, n_larger_chunks)
    last_position = first_position + chunk_size - 1 + (worker_index <= n_larger_chunks ? 1 : 0)
    return first_position:last_position
end

# The number of workers of a top-level loop of `n_positions`: one per thread if it is `nesting`, otherwise no more than
# the positions.
function n_top_level_workers(n_positions::Integer; nesting::Bool)::Int
    return nesting ? nthreads() : min(nthreads(), n_positions)
end

# Run a top-level loop. A worker runs its own positions. In a `nesting` loop, it then helps the open nested loops until
# all the positions of the top-level loop are done.
function run_top_level_loop(
    run_position::Function,
    n_positions::Integer,
    policy::Symbol;
    nesting::Bool,
    n_positions_per_claim::Integer,
)::Nothing
    n_workers = n_top_level_workers(n_positions; nesting)
    is_static = policy == :static
    loop = ClaimedLoop(run_position, n_positions, is_static ? n_workers : 0, n_positions_per_claim)
    is_done = Atomic{Bool}(false)

    function run_worker(worker_index::Integer)::Nothing
        task_local_storage()[:worker_index] = Int(worker_index)
        if !is_static
            atomic_add!(loop.n_active, 1)
        end
        try
            if is_static
                for position in static_positions(n_positions, worker_index, n_workers)
                    run_position(position)
                end
            else
                run_claimed_positions!(run_position, loop)
            end
        finally
            if atomic_sub!(loop.n_active, 1) == 1 && (is_static || loop.next_position[] > n_positions)
                is_done[] = true
                if nesting
                    wake_idle_workers()
                end
            end
        end
        if nesting
            help_open_loops!(is_done)
        end
        return nothing
    end

    if policy == :greedy
        @threads :greedy for worker_index in 1:n_workers
            run_worker(worker_index)
        end
    elseif policy == :dynamic
        @threads :dynamic for worker_index in 1:n_workers
            run_worker(worker_index)
        end
    else
        @assert policy in (:static, :greedy_sticky)
        @threads :static for worker_index in 1:n_workers
            run_worker(worker_index)
        end
    end
    return nothing
end

# Show the progress `meter` at zero. ProgressMeter is called through a barrier, so the compiled code of a loop has no
# edges into it. A method that another package adds then can't invalidate every loop.
function show_meter!(meter::AbstractProgress)::Nothing
    @barrier begin
        update!(meter, 0; force = true)
    end
    return nothing
end

# Advance the progress `meter` by `n_steps`, through a barrier as in `show_meter!`.
function advance_meter!(meter::AbstractProgress, n_steps::Integer)::Nothing
    @barrier begin
        next!(meter; step = Int(n_steps))
    end
    return nothing
end

"""
    start_hang_watchdog(; idle_seconds::Real = 60, check_seconds::Real = 5)::Timer

Start a watchdog for hangs, e.g. of a task waiting for a wake-up that never comes. Every `check_seconds`, it samples
the CPU time of the process. If this grows by less than 1% of the elapsed time for `idle_seconds`, the process looks
hung. The watchdog then prints to `stderr` the state of the open nested parallel loops, and the backtraces of all the
tasks. It prints once per stall, and again only after the process works and then stalls again. Close the returned
`Timer` to stop it.

This is for tests and long runs. A process that waits on purpose (e.g. an interactive session) looks hung too.
"""
function start_hang_watchdog(; idle_seconds::Real = 60, check_seconds::Real = 5)::Timer
    stall_seconds = Ref(time())
    stall_cpu_seconds = Ref(process_cpu_seconds())
    is_reported = Ref(false)
    return Timer(check_seconds; interval = check_seconds) do _
        now_seconds = time()
        now_cpu_seconds = process_cpu_seconds()
        if now_cpu_seconds - stall_cpu_seconds[] > 0.01 * (now_seconds - stall_seconds[])
            stall_seconds[] = now_seconds
            stall_cpu_seconds[] = now_cpu_seconds
            is_reported[] = false
        elseif !is_reported[] && now_seconds - stall_seconds[] >= idle_seconds
            is_reported[] = true
            report_hang(now_seconds - stall_seconds[])
            # The report itself uses CPU, which isn't work of the process.
            stall_seconds[] = time()
            stall_cpu_seconds[] = process_cpu_seconds()
        end
        return nothing
    end
end

# The user and system CPU time of the process, in seconds.
function process_cpu_seconds()::Float64
    # The `uv_rusage_t` starts with the user and the system `uv_timeval_t`, each of seconds and microseconds.
    rusage = zeros(Int64, 32)
    @assert ccall(:uv_getrusage, Cint, (Ptr{Int64},), rusage) == 0
    return rusage[1] + rusage[2] / 1e6 + rusage[3] + rusage[4] / 1e6
end

# Print the state of the open nested loops, and the backtraces of all the tasks, after `stalled_seconds` without work.
# This doesn't lock `OPEN_LOOPS_CONDITION`, since a hung task may hold it.
function report_hang(stalled_seconds::Real)::Nothing
    open_loops = copy(OPEN_LOOPS)
    println(
        stderr,
        "The process used almost no CPU for $(round(Int, stalled_seconds)) seconds. It may be hung. ",
        "Open nested loops: $(length(open_loops)), version: $(OPEN_LOOPS_VERSION[]).",
    )
    for (loop_index, loop) in enumerate(open_loops)
        println(
            stderr,
            "Open nested loop $(loop_index): next position: $(loop.next_position[]) of $(loop.n_positions), ",
            "active: $(loop.n_active[]).",
        )
    end
    flush(stderr)
    ccall(:jl_print_task_backtraces, Cvoid, (Cint,), 0)
    return nothing
end

# About how many times a parallel loop advances its progress meter. Each advance takes the meter's lock, so the workers
# would wait for each other if they advanced it for every iteration.
const PROGRESS_ADVANCES = 1000

"""
    parallel_loop_wo_rng(
        body::Function,
        indices::AbstractVector{<:Integer};
        name::AbstractString = ".loop",
        policy::Symbol = :greedy_sticky,
        order::Maybe{AbstractVector{<:Integer}} = nothing,
        weights::Maybe{AbstractVector{<:Integer}} = nothing,
        nesting::Bool = false,
        nested::Bool = false,
        progress::Maybe{AbstractProgress} = nothing,
        progress_chunk::Maybe{Integer} = nothing,
        n_positions_per_claim::Integer = 1,
    )::Nothing

Run the `body` in parallel, passing it the iteration `index`. A parallel loop runs a worker task per thread, up to one
per position, started by `@threads` with the `policy`. A loop of a single position (or none) runs it in the caller's
task. The `policy` is one of:

  - `:greedy_sticky` - sticky workers, started by `@threads :static`, which claim the next index positions from a
    shared atomic counter. Combines the dynamic load balancing of `:greedy` with the sticky workers of `:static`, which
    never migrate between threads. Pair with a heaviest-first `order` (or `weights`) to attack the tail-latency
    problem - heavy items dispatch first, light items fill the tail.
  - `:static` - sticky workers, each running a fixed contiguous chunk of the positions, split as `@threads :static`
    does.
  - `:greedy`, `:dynamic` - workers which claim positions like `:greedy_sticky`, but are *non-sticky* tasks that may
    migrate across threads at yield points.
  - `:serial` - run the loop on the calling thread (useful for debugging).

Each claim takes `n_positions_per_claim` consecutive positions (by default, a single one), which its task runs in order,
so the positions are claimed in their order. Claiming several at a time keeps the neighboring data of short iterations
in one thread (e.g. the columns of a memory-mapped matrix, whose pages the threads would otherwise fault together).
Per-worker scratch indexed by [`current_worker_id`](@ref) is safe under every policy.

If `order` is specified, it must be a permutation of the *positions* of `indices` - that is, a length-`length(indices)`
vector whose values are a permutation of `1:length(indices)`. The body still receives the corresponding
`indices[order[k]]` value at each step k; only the visit order is altered. Typical usage is heaviest-work-first (so the
longest items dispatch as early as possible): pass `sortperm(weight_per_index; rev = true)`. Under `:greedy`,
`:dynamic`, `:greedy_sticky`, or `:serial`, the iteration visits the positions in `order` as given. Under `:static`,
`order` is reshuffled in place in a round-robin fashion each contiguous chunk gets one item from each weight quantile,
balancing the static partition. Mutates the caller's `order` array.

If `weights` is specified, it must be a length-`length(indices)` vector of non-negative integers giving the estimated
work for each position in `indices`. When `order` is not given, `weights` computes it to be
`sortperm(weights; rev = true)` so the heaviest items dispatch first. When `progress` is also given, each iteration
advances the bar by the visited position's `weights` entry instead of by 1; the caller is responsible for sizing the
progress total to `sum(weights)` so the percentage reflects work done rather than items done. `weights` and `order` are
independent and may be combined: pass both to keep an explicit visit order while reporting work-weighted progress.
Mutually exclusive with `progress_chunk` (the unweighted-throttling alternative).

If this is invoked from inside another parallel loop and `nested` is `false` (the default), `policy` is ignored and the
loop is executed serially. This makes functions safe to compose: parallel at the top level, serial when called from
inside another parallel loop. Pass `nested = true` to opt out of the safety demotion. The caller then runs the positions
of the loop itself, claiming them as above, and the workers of the top-level loop that have no positions of their own
left help it. This starts no new tasks, and `policy` is ignored. This balances the work of an outer loop whose
iterations differ a lot in size: the last, heavy iterations get the help of the threads that are done with the rest.

Only a loop that declares `nesting = true` keeps such idle workers: it starts a worker for each thread (even for a
single position), and a worker with no positions of its own left helps the open nested loops until the loop is done.
Any other loop starts no more workers than positions, and its workers exit when they run out of positions. So a
`nested` loop must be inside a loop that declares `nesting` (this is asserted). A loop can't be both.

The caller is responsible for the scratch contract. The caller runs some of the positions in its own task, in the middle
of its own outer iteration, so the scratch of the nested loop must not be the scratch of the outer iteration. The caller
keeps its own flame stack across the positions it runs.

The `name` is used for [`flame_timed`](@ref) for the whole loop. If the loop is parallel, the whole loop is a line in
the serial flame file, and each iteration is a line in the parallel flame file. The serial file therefore gives a view
of the elapsed time of the top-level loops, to identify what actually matters, and the parallel file shows the internal
breakdown of the computations in each loop. It is sadly impossible to include threaded tasks in the same flamegraph in a
meaningful way (at least not without extending the flamegraph format and visualization).

If `progress` is specified, it is advanced by the iterations done, in about a thousand steps, so the workers rarely wait
for its lock. If `progress_chunk` is specified, then `indices` must be a range `1:n`, `order` must be `nothing`, and the
progress is advanced instead once every `progress_chunk` positions.

!!! note

    The loop body must not use random number generation. This is asserted for each iteration, and for the caller at the
    end of the loop. Use [`parallel_loop_with_rng`](@ref) if random number generation is needed.

```jldoctest
using Random

size = 10

for policy in (:serial, :greedy, :dynamic, :static, :greedy_sticky)
    results = zeros(Int, size)
    parallel_loop_wo_rng(1:size; policy) do index
        results[index] = index
        return nothing
    end
    @assert results == collect(1:size)
end

# output

```
"""
function parallel_loop_wo_rng(
    body::Function,
    indices::AbstractVector{<:Integer};
    name::AbstractString = ".loop",
    policy::Symbol = :greedy_sticky,
    order::Maybe{AbstractVector{<:Integer}} = nothing,
    weights::Maybe{AbstractVector{<:Integer}} = nothing,
    nesting::Bool = false,
    nested::Bool = false,
    progress::Maybe{AbstractProgress} = nothing,
    progress_chunk::Maybe{Integer} = nothing,
    n_positions_per_claim::Integer = 1,
)::Nothing
    @assert policy in (:greedy, :static, :dynamic, :greedy_sticky, :serial)
    @assert !(nesting && nested)
    @assert n_positions_per_claim >= 1

    if weights !== nothing
        @assert length(weights) == length(indices)
        @assert progress_chunk === nothing
        if order === nothing
            order = sortperm!(Vector{Int}(undef, length(weights)), weights; rev = true)
        end
    end

    if order !== nothing
        @assert length(order) == length(indices)
        @assert progress_chunk === nothing
    end

    if progress_chunk !== nothing
        @assert indices[1] == 1
        @assert indices[end] == length(indices)
    end

    base_private_storage = task_local_storage()
    base_flame_stack = FlameTime.get_flame_stack(base_private_storage)
    name_string = String(name)
    loop_name, base_flame_path_id = if base_flame_stack === nothing
        (startswith(name_string, ".") ? name_string[2:end] : name_string, nothing)
    elseif startswith(name_string, ".")
        (FlameTime.flame_name_of(base_flame_stack[end]) * name_string, base_flame_stack[end])
    else
        (name_string, base_flame_stack[end])
    end

    caller_rng_state = global_rng_state()

    # A body must not draw from its task's random generator. Its draws would depend on which positions the task runs,
    # and so on the threads.
    @inline function checked_body(index::Integer)::Nothing
        rng_state = global_rng_state()
        body(index)
        @assert global_rng_state() == rng_state "the body of the loop: $(loop_name) used the random generator"
        return nothing
    end

    # A loop nested in another parallel loop runs serially, without its own progress. With `nested`, its caller runs it
    # with the help of the idle workers of the top-level loop.
    is_in_outer_parallel_loop = are_loops_threaded() && haskey(base_private_storage, :is_in_parallel_loop)
    is_nested_in_parallel_loop = is_in_outer_parallel_loop && !nested
    is_helped_nested_loop = is_in_outer_parallel_loop && nested
    @assert !is_helped_nested_loop || get(base_private_storage, :is_nesting_loop, false) (
        "a nested loop: $(name) is inside a loop without nesting"
    )
    loop_progress = is_nested_in_parallel_loop ? nothing : progress

    # A top-level loop of a single position (or none) runs it in the caller's task, unless it keeps workers to help its
    # nested loops. The loops inside it still run as inside a parallel loop. While precompiling, a single position runs
    # in its worker's task instead. A loop of `max_concurrent_workers()` positions has a single one there (with one
    # thread), and in a session with more threads it starts its workers' tasks, so their code must be cached.
    is_run_in_caller =
        are_loops_threaded() &&
        !is_in_outer_parallel_loop &&
        !nesting &&
        length(indices) <= 1 &&
        (isempty(indices) || ccall(:jl_generating_output, Cint, ()) != 1)

    # A serial loop in the caller's task marks the code inside it as inside a parallel loop, unless an outer loop did.
    # It does so when it runs in the caller, and whenever loops aren't threaded (with one thread), where every loop is
    # serial.
    is_marked_here = (is_run_in_caller || !are_loops_threaded()) && !haskey(base_private_storage, :is_in_parallel_loop)

    # When `:greedy_sticky` would have at most one iteration per thread, the atomic counter buys nothing - degrade to
    # `:static` (which gives each iteration its own thread directly).
    # Inside a threaded loop of the caller (e.g. its own `@threads`), Julia doesn't allow a `:static` loop, and the
    # sticky policy runs on one.
    loop_policy = if !are_loops_threaded() || is_nested_in_parallel_loop || is_run_in_caller
        :serial
    elseif is_in_threaded_region() && policy in (:static, :greedy_sticky)
        :dynamic
    elseif policy == :greedy_sticky && length(indices) <= nthreads()
        :static
    else
        policy
    end

    # Resolve the iteration order once: under `:static`, round-robin-shuffle `order` in place so each contiguous chunk
    # gets one item from each weight quantile. Under any other policy, and in a helped nested loop, the positions are
    # claimed in the order they appear, so an already-sorted (heaviest-first) `order` directly dispatches the heaviest
    # items earliest. The body always receives `indices[order[k]]` - `view(indices, order)` projects positions to values
    # without allocating.
    if order !== nothing && loop_policy == :static && !is_helped_nested_loop
        round_robin_for_static_chunks!(order, nthreads())
    end
    iteration_indices = order === nothing ? indices : view(indices, order)
    n_index_positions = length(iteration_indices)

    # Per-position progress step. Built after the `:static` round-robin shuffle so `step_per_position[k]` matches the
    # `iteration_indices[k]` actually visited at step `k`. `nothing` when no `weights` were given, in which case the
    # iteration body falls back to `+1` per step (or to `progress_chunk` throttling).
    step_per_position = weights === nothing ? nothing : (order === nothing ? weights : weights[order])

    # The progress of the iterations done since the meter was last advanced. The meter is advanced only once this
    # reaches about `1 / PROGRESS_ADVANCES` of the total, by the worker whose iteration reached it.
    pending_progress = Atomic{Int}(0)
    total_progress = step_per_position === nothing ? n_index_positions : Int(sum(step_per_position; init = 0))
    min_progress_step = max(1, cld(total_progress, PROGRESS_ADVANCES))

    # The closures below see the progress through a `Ref` of a single type. So their types, and the threaded code
    # compiled for them, are the same with or without a progress.
    progress_ref = Ref{Maybe{AbstractProgress}}(loop_progress)
    n_indices = Int(length(indices))

    # A negative count marks the whole of a parallel loop, top-level or nested, so flame timing scales its iterations.
    flame_timed(loop_name; iterations = loop_policy == :serial ? n_indices : -n_indices) do
        try
            started_progress = progress_ref[]
            if started_progress !== nothing
                disable_logging(Logging.Debug)
                if started_progress.counter == 0
                    show_meter!(started_progress)
                end
            end

            # Add the visited position's contribution (its weight if `weights` were given, one otherwise) to the pending
            # progress, and advance the meter by all of it once it is large enough. With `progress_chunk`, advance the
            # meter by `progress_chunk` every `progress_chunk` positions instead.
            @inline function advance_progress(position::Integer)::Nothing
                advanced_progress = progress_ref[]
                if advanced_progress === nothing
                    return nothing
                end
                if progress_chunk !== nothing
                    if position % progress_chunk == 0
                        advance_meter!(advanced_progress, progress_chunk)
                    end
                    return nothing
                end
                step = step_per_position === nothing ? 1 : Int(step_per_position[position])
                if atomic_add!(pending_progress, step) + step >= min_progress_step
                    taken_progress = atomic_xchg!(pending_progress, 0)
                    if taken_progress > 0
                        advance_meter!(advanced_progress, taken_progress)
                    end
                end
                return nothing
            end

            if loop_policy == :serial
                if is_marked_here
                    base_private_storage[:is_in_parallel_loop] = true
                end
                try
                    with_worker_ids(base_private_storage, nothing) do
                        for position in 1:n_index_positions
                            checked_body(iteration_indices[position])
                            advance_progress(position)
                        end
                    end
                finally
                    if is_marked_here
                        delete!(base_private_storage, :is_in_parallel_loop)
                    end
                end
            else
                owner_per_worker_id = new_owner_per_worker_id()

                @inline function iteration_body(position::Integer)::Nothing
                    index_private_storage = task_local_storage()
                    @assert index_private_storage !== base_private_storage
                    index_private_storage[:is_in_parallel_loop] = true
                    index_private_storage[:is_nesting_loop] = nesting
                    # The task keeps its flame stack between positions, since `flame_timed` pops what it pushes.
                    if base_flame_path_id !== nothing
                        index_flame_stack = get(index_private_storage, :flame_stack, nothing)
                        if !(
                            index_flame_stack isa Vector{Int} &&
                            length(index_flame_stack) == 1 &&
                            index_flame_stack[1] == base_flame_path_id
                        )
                            index_private_storage[:flame_stack] = Int[base_flame_path_id]
                        end
                    end

                    with_worker_ids(index_private_storage, owner_per_worker_id) do
                        flame_timed(loop_name) do
                            checked_body(iteration_indices[position])
                            advance_progress(position)
                            return nothing
                        end
                    end

                    return nothing
                end

                if is_helped_nested_loop
                    # The caller runs positions in its own task. It keeps its own flame stack.
                    @inline function caller_iteration_body(position::Integer)::Nothing
                        saved_flame_stack = get(base_private_storage, :flame_stack, nothing)
                        try
                            if base_flame_path_id !== nothing
                                base_private_storage[:flame_stack] = Int[base_flame_path_id]
                            end
                            with_worker_ids(base_private_storage, owner_per_worker_id) do
                                flame_timed(loop_name) do
                                    checked_body(iteration_indices[position])
                                    advance_progress(position)
                                    return nothing
                                end
                            end
                        finally
                            if saved_flame_stack !== nothing
                                base_private_storage[:flame_stack] = saved_flame_stack
                            end
                        end
                        return nothing
                    end

                    run_nested_loop(caller_iteration_body, iteration_body, n_index_positions, n_positions_per_claim)

                else
                    enter_top_level_loop()
                    try
                        run_top_level_loop(
                            iteration_body,
                            n_index_positions,
                            loop_policy;
                            nesting,
                            n_positions_per_claim,
                        )
                    finally
                        exit_top_level_loop()
                    end
                end
            end

        finally
            if progress_ref[] !== nothing
                disable_logging(Logging.BelowMinLevel)
            end
        end
    end

    if loop_progress !== nothing
        if progress_chunk !== nothing
            if n_indices % progress_chunk > 0
                advance_meter!(loop_progress, n_indices % progress_chunk)
            end
        else
            remaining_progress = atomic_xchg!(pending_progress, 0)
            if remaining_progress > 0
                advance_meter!(loop_progress, remaining_progress)
            end
        end
    end

    @assert global_rng_state() == caller_rng_state "the loop: $(loop_name) changed the caller's random generator"
    return nothing
end

"""
    global_rng_state()::NTuple{4, UInt64}

The state of the current task's `default_rng()` which its draws come from, read without allocating. Comparing it
before and after some code tells whether the code drew from the global random generator. It doesn't change when the
task spawns another task (which updates a separate part of the state, to seed the spawned task).
"""
function global_rng_state()::NTuple{4, UInt64}
    task = current_task()
    return (task.rngState0, task.rngState1, task.rngState2, task.rngState3)
end

"""
    is_global_rng(value::Any)::Bool

Whether the `value` is the global random generator, that is, the current task's `default_rng()`. Code given it draws
from the global generator.
"""
function is_global_rng(value::Any)::Bool
    return value isa TaskLocalRNG
end

"""
    parallel_loop_with_rng(
        body::Function,
        indices::AbstractVector{<:Integer};
        name::AbstractString = ".loop",
        policy::Symbol = :greedy_sticky,
        order::Maybe{AbstractVector{<:Integer}} = nothing,
        weights::Maybe{AbstractVector{<:Integer}} = nothing,
        nesting::Bool = false,
        nested::Bool = false,
        progress::Maybe{AbstractProgress} = nothing,
        seed::Maybe{Integer} = nothing,
        rng::Maybe{AbstractRNG} = nothing
    )::Nothing

Run the `body` in parallel, passing it the iteration `index` and a separate `rng` that is seeded to a reproducible
state regardless of the allocation of tasks to threads. Each iteration gets a copy of the given `rng` (or a new
`Xoshiro` if none is given), seeded to `seed + index`. If no `seed` is specified, it is sampled from the `rng` before
the loop starts, which advances it, so consecutive loops given the same `rng` draw differently. If the `rng` is the
`default_rng()` or isn't given, the seed is sampled from a copy of the `default_rng()`, which is left as it was. The
body must draw only from the `rng` it is given; as in
[`parallel_loop_wo_rng`](@ref), it is asserted that the loop doesn't change the `default_rng()` of any task.

The `policy` is one of those of [`parallel_loop_wo_rng`](@ref). If it is `:serial`, then the loop is not run in parallel
(useful for debugging).

If `order` and/or `weights` are specified, they are forwarded to [`parallel_loop_wo_rng`](@ref) - see there for the
position-permutation semantics, the in-place round-robin shuffle under `:static`, and the work-weighted progress
accounting. The body still receives the same `indices[order[k]]` value at each step k, and the seed is
`seed + indices[order[k]]` so reproducibility is independent of the visit order.

If this is invoked from inside another parallel loop and `nested` is `false` (the default), `policy` is ignored and
the loop is executed serially. This makes functions safe to compose: parallel at the top level, serial when called
from inside another parallel loop. Pass `nested = true` to have the caller run the loop with the help of the idle
workers of the top-level loop - see [`parallel_loop_wo_rng`](@ref) for how, and for the scratch contract. A loop that
contains `nested` loops declares `nesting = true`, as in [`parallel_loop_wo_rng`](@ref).

The `name` is used for [`flame_timed`](@ref) for the whole loop. If the loop is parallel, the whole loop is a line in
the serial flame file, and each iteration is a line in the parallel flame file. The serial file therefore gives a view
of the elapsed time of the top-level loops, to identify what actually matters, and the parallel file shows the internal
breakdown of the computations in each loop. It is sadly impossible to include threaded tasks in the same flamegraph in a
meaningful way (at least not without extending the flamegraph format and visualization).

If `progress` is specified, it is updated for each iteration.

!!! note

    Yes, the `TaskLocalRNG` is supposed to do this, but, it actually depends on the way tasks are allocated to threads.
    The implementation here will give the same results regardless of the thread scheduling policy. Sigh.

```jldoctest
using Random

size = 10

function collect_rng(rng::AbstractRNG)::Vector{Float64}
    results = zeros(Float64, size)
    parallel_loop_with_rng(1:size; rng) do index, rng
        return results[index] = rand(rng)
    end
    @assert results[1] != results[2]
    return results
end

@assert collect_rng(MersenneTwister(1)) == collect_rng(MersenneTwister(1))

function collect_default_rng()::Vector{Float64}
    results = zeros(Float64, size)
    parallel_loop_with_rng(1:size; seed = 123456, policy = :dynamic) do index, rng
        return results[index] = rand(rng)
    end
    @assert results[1] != results[2]
    return results
end

@assert collect_default_rng() == collect_default_rng()

# output

```
"""
function parallel_loop_with_rng(
    body::Function,
    indices::AbstractVector{<:Integer};
    name::AbstractString = ".loop",
    policy::Symbol = :greedy_sticky,
    order::Maybe{AbstractVector{<:Integer}} = nothing,
    weights::Maybe{AbstractVector{<:Integer}} = nothing,
    nesting::Bool = false,
    nested::Bool = false,
    progress::Maybe{AbstractProgress} = nothing,
    seed::Maybe{Integer} = nothing,
    rng::Maybe{AbstractRNG} = nothing,
)::Nothing
    @assert policy in (:greedy, :static, :dynamic, :greedy_sticky, :serial)

    loop_seed = new_loop_seed(seed, rng)

    parallel_loop_wo_rng(indices; name, policy, order, weights, nesting, nested, progress) do index
        body(index, new_iteration_rng(rng, loop_seed, index))
        return nothing
    end

    return nothing
end

"""
    new_loop_seed(seed::Maybe{Integer}, rng::Maybe{AbstractRNG})::Integer

The seed of a [`parallel_loop_with_rng`](@ref) given these `seed` and `rng`: the `seed`, or one sampled from the `rng`,
which advances it. The global generator (if the `rng` is it or is `nothing`) is sampled through a copy, so it is left as
it was. The iteration of an index gets the same generator in any loop given this seed. So several loops over parts of
the indices, each given this seed, draw what one loop over all of them would.
"""
function new_loop_seed(seed::Maybe{Integer}, rng::Maybe{AbstractRNG})::Integer
    if seed !== nothing
        return seed
    elseif rng === nothing || is_global_rng(rng)
        # The caller asked for the global generator. A copy of it is sampled, so it doesn't change.
        return rand(copy(default_rng()), Int64)  # NOFLOSS
    else
        return rand(rng, Int64)
    end
end

# The generator of the iteration of the `index` of a loop: a copy of the `rng` (or a new `Xoshiro`), seeded to
# `loop_seed + index`. The `index` is an `Int` in the sum, so any index type draws the same.
function new_iteration_rng(rng::Maybe{AbstractRNG}, loop_seed::Integer, index::Integer)::AbstractRNG
    iteration_seed = loop_seed + Int(index)
    if rng === nothing
        return Xoshiro(iteration_seed)
    else
        iteration_rng = copy(rng)
        Random.seed!(iteration_rng, iteration_seed)
        return iteration_rng
    end
end

"""
    with_global_rng(action::Function, rng::AbstractRNG)::Any

Invoke the `action` with the current task's `default_rng()` seeded from the `rng`, and return its result. Afterwards,
the `default_rng()` is restored to its state before the call, even if the `action` failed. This makes reproducible a
library function which draws from the global generator instead of taking one as a parameter.

This may be used in the body of [`parallel_loop_with_rng`](@ref), giving it the iteration's `rng`. Each task has its own
`default_rng()`, and the body leaves it as it found it.

```jldoctest
using Random

first_draw = with_global_rng(() -> rand(), MersenneTwister(1))
second_draw = with_global_rng(() -> rand(), MersenneTwister(1))
@assert first_draw == second_draw

# output

```
"""
function with_global_rng(action::Function, rng::AbstractRNG)::Any
    # This function sets the global generator for the `action`, and restores it after.
    global_rng = default_rng()  # NOFLOSS
    global_rng_state = copy(global_rng)
    try
        Random.seed!(global_rng, rand(rng, UInt64))
        return action()
    finally
        copy!(global_rng, global_rng_state)
    end
end

"""
    abstract type ColumnReader end

Reads the columns of a matrix one at a time, for a loop that visits some of its columns. Each worker of the loop needs
its own reader, from [`with_column_reader_per_worker`](@ref). The columns are read by [`read_column`](@ref).
"""
abstract type ColumnReader end

# Each reader holds the `matrix` it reads, so a loop given readers can check they are its own.

# Reads the columns of plain storage as views.
struct PlainColumnReader{A <: AbstractMatrix, M <: AbstractMatrix} <: ColumnReader
    matrix::A
    storage::M
end

# Reads the columns of plain storage, which have gaps, by copying them into a contiguous buffer.
struct CopiedColumnReader{A <: AbstractMatrix, M <: AbstractMatrix, T} <: ColumnReader
    matrix::A
    storage::M
    buffer::Vector{T}
end

# Reads the columns of a lazy matrix through its column scratch.
struct LazyColumnReader{A <: AbstractMatrix, M <: AbstractMatrix, S} <: ColumnReader
    matrix::A
    lazy_matrix::M
    scratch::S
end

# Reads the columns of a view of a matrix through a reader of its parent. The `buffer` holds the column of a view of
# some of the rows: a `Vector` for a contiguous dense column, a `SparseVector` for a sparse column, or `nothing`
# otherwise. For sparse rows that were sorted, it is a `NamedTuple` of the `column`, the `order` that sorted the rows,
# and the `renumbered` buffer.
struct ViewColumnReader{
    A <: AbstractMatrix,
    R <: ColumnReader,
    I <: AbstractVector{<:Integer},
    C <: AbstractVector{<:Integer},
    B <: Union{Nothing, Vector, SparseVector, NamedTuple},
} <: ColumnReader
    matrix::A
    parent_reader::R
    parent_row_indices::I
    parent_column_indices::C
    buffer::B
end

"""
    new_column_reader_per_worker(
        matrix::AbstractMatrix;
        contiguous::Bool = false,
        policy::Symbol = :greedy_sticky,
        nested::Bool = false,
        n_positions::Integer,
    )::AbstractVector{<:ColumnReader}

A [`ColumnReader`](@ref) of the `matrix` for each worker of a parallel loop of `n_positions` with the `policy`:
there are [`max_worker_id`](@ref)`(n_positions)` of them, indexed by [`current_worker_id`](@ref). This is useful when
each iteration of the loop reads several columns, e.g. the columns of one group. The `matrix` and the `contiguous` flag
are handled as in [`parallel_foreach_column_wo_rng`](@ref), which reads its columns through these readers.

The readers are created before the loop. If the loop runs serially, all workers share one reader. A loop inside another
parallel loop runs serially, unless it is `nested` (see [`parallel_loop_wo_rng`](@ref)). Set `nested` for the readers of
such a loop. If this is invoked from inside another parallel loop and the readers need buffers, it invokes the
[`GLOBAL_INEFFICIENT_ACTION_HANDLER`](@ref). To avoid this, create them before the other loop.

```jldoctest
using SparseArrays

matrix = sparse([0 1 2; 3 0 4])
columns_per_group = [[1, 3], [2]]
n_stored_per_group = zeros(Int, 2)
column_reader_per_worker = new_column_reader_per_worker(matrix; n_positions = 2)
parallel_loop_wo_rng(1:2) do group_index
    column_reader = column_reader_per_worker[current_worker_id(group_index, 2)]
    for column_index in columns_per_group[group_index]
        n_stored_per_group[group_index] += length(nonzeros(read_column(column_reader, column_index)))
    end
    return nothing
end
@assert n_stored_per_group == [3, 1]

# output

```
"""
function new_column_reader_per_worker(
    matrix::AbstractMatrix;
    contiguous::Bool = false,
    policy::Symbol = :greedy_sticky,
    nested::Bool = false,
    n_positions::Integer,
)::AbstractVector{<:ColumnReader}
    @assert policy in (:greedy, :static, :dynamic, :greedy_sticky, :serial)
    is_serial = is_serial_loop(policy; nested)
    n_workers = max_worker_id(n_positions)

    canonical_matrix = canonical_array(matrix)
    if canonical_matrix isa SubArray && is_read_by_parent_columns(canonical_matrix)
        parent_reader_per_worker =
            new_parent_column_reader_per_worker(canonical_matrix, policy, n_positions; contiguous, nested, is_serial)
        if parent_reader_per_worker !== nothing
            return new_view_column_reader_per_worker(
                matrix,
                canonical_matrix,
                parent_reader_per_worker,
                n_workers;
                contiguous,
                is_serial,
            )
        end
    end

    scratch = column_scratch(canonical_matrix)
    if scratch !== nothing
        # A lazy matrix is read through its columns, so it is column-major.
        @assert major_axis(canonical_matrix) == Columns
        lazy_reader_per_worker =
            new_lazy_column_reader_per_worker(canonical_matrix, scratch, matrix, n_workers; is_serial)
        if lazy_reader_per_worker !== nothing
            return lazy_reader_per_worker
        end
    end

    if major_axis(canonical_matrix) === nothing
        handle_abnormal(GLOBAL_INEFFICIENT_ACTION_HANDLER) do
            return """
                copying a matrix without a layout
                for matrix: $(brief(matrix))
                """
        end
    end

    if canonical_matrix isa BitMatrix
        # A `BitMatrix` is read through views of its columns. Its `plain_array` would copy all of it.
        plain_storage = canonical_matrix
    elseif is_flipped_matrix(canonical_matrix) && !is_plain_array(parent(canonical_matrix))
        # A flip of a lazy matrix (or of a view) is relayouted through its columns. Its `plain_array` would hold all of
        # it in memory. Its name wrappers are not kept, so its columns are plain.
        @assert_matrix(matrix, Columns)
        plain_storage = relayout(canonical_matrix)
    else
        plain_storage = plain_array(matrix)
    end
    @assert_matrix(plain_storage, Columns)
    storage = issparse(plain_storage) && major_axis(plain_storage) != Columns ? relayout(plain_storage) : plain_storage
    if contiguous && !issparse(storage) && size(storage, 2) > 0 && !is_contiguous_array(view(storage, :, 1))
        create_copied_reader =
            () -> CopiedColumnReader(matrix, storage, Vector{eltype(storage)}(undef, size(storage, 1)))
        return new_scratch_per_worker(create_copied_reader(), create_copied_reader, matrix, n_workers; is_serial)
    end
    return fill(PlainColumnReader(matrix, storage), n_workers)
end

"""
    read_column(reader::ColumnReader, column_index::Integer)::AbstractVector

Return the values of the column `column_index` through the `reader`. The result is valid until the next call with the
same `reader`, and must not be modified. See [`parallel_foreach_column_wo_rng`](@ref) for the kinds of columns it may
return.
"""
function read_column end

function read_column(reader::PlainColumnReader, column_index::Integer)::AbstractVector
    return view(reader.storage, :, column_index)
end

function read_column(reader::CopiedColumnReader, column_index::Integer)::AbstractVector
    return copyto!(reader.buffer, view(reader.storage, :, column_index))
end

function read_column(reader::LazyColumnReader, column_index::Integer)::AbstractVector
    return read_column!(reader.scratch, reader.lazy_matrix, column_index)  # NOJET
end

function read_column(reader::ViewColumnReader, column_index::Integer)::AbstractVector
    parent_column = read_column(reader.parent_reader, reader.parent_column_indices[column_index])
    return gathered_view_rows(parent_column, reader.parent_row_indices, reader.buffer)
end

"""
    with_column_reader_per_worker(
        action::Function,
        matrix::AbstractMatrix;
        contiguous::Bool = false,
        policy::Symbol = :greedy_sticky,
        nested::Bool = false,
        columns::Maybe{AbstractVector{<:Integer}} = nothing,
        n_positions::Integer,
    )::Any

Call the `action` with a [`ColumnReader`](@ref) of the `matrix` for each worker of a parallel loop of `n_positions`
with the `policy`, and return its result. There are [`max_worker_id`](@ref)`(n_positions)` readers, indexed by
[`current_worker_id`](@ref). This is useful when each iteration of the loop reads several columns, e.g. the columns of
one group. The `matrix` and the `contiguous` flag are handled as in [`parallel_foreach_column_wo_rng`](@ref), which
reads its columns through these readers. The readers are valid only while the `action` runs.

While the `action` runs, the stored entries of the `columns` of the matrix (by default, all of them) are prefetched in
storage order (see [`with_stored_entries_prefetch`](@ref)), and each [`read_column`](@ref) waits for the entries of its
column. A view of a matrix prefetches only the entries of its columns of the parent. Reading
the columns in their order overlaps the reads from a file with the work on the columns. Reading them in another order
(e.g., the columns of each group in turn) waits for the prefetch to reach each column.

The readers are created before the loop. If the loop runs serially, all workers share one reader. A loop inside another
parallel loop runs serially, unless it is `nested` (see [`parallel_loop_wo_rng`](@ref)). Set `nested` for the readers of
such a loop. If this is invoked from inside another parallel loop and the readers need buffers, it invokes the
[`GLOBAL_INEFFICIENT_ACTION_HANDLER`](@ref). To avoid this, create them before the other loop.

```jldoctest
using SparseArrays

matrix = sparse([0 1 2; 3 0 4])
columns_per_group = [[1, 3], [2]]
n_stored_per_group = zeros(Int, 2)
with_column_reader_per_worker(matrix; n_positions = 2) do column_reader_per_worker
    parallel_loop_wo_rng(1:2) do group_index
        column_reader = column_reader_per_worker[current_worker_id(group_index, 2)]
        for column_index in columns_per_group[group_index]
            n_stored_per_group[group_index] += length(nonzeros(read_column(column_reader, column_index)))
        end
        return nothing
    end
    return nothing
end
@assert n_stored_per_group == [3, 1]

# output

```
"""
function with_column_reader_per_worker(
    action::Function,
    matrix::AbstractMatrix;
    contiguous::Bool = false,
    policy::Symbol = :greedy_sticky,
    nested::Bool = false,
    columns::Maybe{AbstractVector{<:Integer}} = nothing,
    n_positions::Integer,
)::Any
    column_reader_per_worker = new_column_reader_per_worker(matrix; contiguous, policy, nested, n_positions)
    first_reader = column_reader_per_worker[1]
    return with_stored_entries_prefetch(
        read_storage(first_reader);
        columns = read_storage_columns(first_reader, columns),
    ) do prefetch
        if prefetch === nothing
            return action(column_reader_per_worker)
        else
            return action(prefetching_reader_per_worker(column_reader_per_worker, prefetch))
        end
    end
end

# Reads the columns through another `reader` of the `storage`, after waiting for the `prefetch` of the storage to reach
# the last stored entry of each column.
struct PrefetchingColumnReader{A <: AbstractMatrix, R <: ColumnReader, M <: AbstractMatrix} <: ColumnReader
    matrix::A
    reader::R
    storage::M
    prefetch::StoredEntriesPrefetch
end

function read_column(reader::PrefetchingColumnReader, column_index::Integer)::AbstractVector
    wait_for_stored_entries(reader.prefetch, last_stored_entry_of_column(reader.storage, column_index))
    return read_column(reader.reader, column_index)
end

# The matrix whose storage a `reader` reads its columns from.
function read_storage(reader::Union{PlainColumnReader, CopiedColumnReader})::AbstractMatrix
    return reader.storage
end

function read_storage(reader::LazyColumnReader)::AbstractMatrix
    return reader.lazy_matrix
end

function read_storage(reader::ViewColumnReader)::AbstractMatrix
    return read_storage(reader.parent_reader)
end

function read_storage(reader::PrefetchingColumnReader)::AbstractMatrix
    return reader.storage
end

# The columns of the storage of a `reader` which it reads for its `columns`, or `nothing` for all of them. A view reads
# its columns of its parent.
function read_storage_columns(
    ::ColumnReader,
    columns::Maybe{AbstractVector{<:Integer}},
)::Maybe{AbstractVector{<:Integer}}
    return columns
end

function read_storage_columns(
    reader::ViewColumnReader,
    columns::Maybe{AbstractVector{<:Integer}},
)::Maybe{AbstractVector{<:Integer}}
    parent_columns = columns === nothing ? reader.parent_column_indices : reader.parent_column_indices[columns]
    return read_storage_columns(reader.parent_reader, parent_columns)
end

# The reader of each worker, reading its columns after waiting for the `prefetch` of its storage. The readers of the
# workers have one type, and the vector has it, so reading a column and visiting it are static calls.
function prefetching_reader_per_worker(
    column_reader_per_worker::AbstractVector{<:ColumnReader},
    prefetch::StoredEntriesPrefetch,
)::AbstractVector{<:ColumnReader}
    first_reader = prefetching_reader(column_reader_per_worker[1], prefetch)
    return prefetching_reader_per_worker(first_reader, column_reader_per_worker, prefetch)
end

function prefetching_reader_per_worker(
    first_reader::R,
    column_reader_per_worker::AbstractVector{<:ColumnReader},
    prefetch::StoredEntriesPrefetch,
)::Vector{R} where {R <: ColumnReader}
    return R[
        worker_id == 1 ? first_reader : prefetching_reader(column_reader_per_worker[worker_id], prefetch) for
        worker_id in eachindex(column_reader_per_worker)
    ]
end

# The `reader`, reading its columns after waiting for the `prefetch` of its storage. A view is read through its parent's
# columns, so its parent reader waits.
function prefetching_reader(reader::ColumnReader, prefetch::StoredEntriesPrefetch)::ColumnReader
    return PrefetchingColumnReader(reader.matrix, reader, read_storage(reader), prefetch)
end

function prefetching_reader(reader::ViewColumnReader, prefetch::StoredEntriesPrefetch)::ColumnReader
    return ViewColumnReader(
        reader.matrix,
        prefetching_reader(reader.parent_reader, prefetch),
        reader.parent_row_indices,
        reader.parent_column_indices,
        reader.buffer,
    )
end

# Whether the columns of a `matrix_view` are read through the columns of its parent, instead of through `plain_array`. A
# strided view of an `Array` is plain storage by itself. A sparse view of some of the rows needs them to have no
# repetitions. Rows in any other order are sorted once, and the stored values of each column are reordered.
function is_read_by_parent_columns(matrix_view::SubArray)::Bool
    if ndims(matrix_view) != 2 || (parent(matrix_view) isa Array && matrix_view isa StridedArray)
        return false
    end
    row_indices, column_indices = parentindices(matrix_view)
    if !(row_indices isa AbstractVector{<:Integer} && column_indices isa AbstractVector{<:Integer})
        return false
    end
    return !issparse(parent(matrix_view)) ||
           row_indices isa Base.Slice ||
           issorted(row_indices; lt = <=) ||
           allunique(row_indices)
end

# The readers of the columns of the parent of a `matrix_view`, if the parent is plain storage or a lazy matrix. Reading
# the columns of any other parent would copy all of it. Such a view is read through `plain_array` instead, which copies
# only its entries.
function new_parent_column_reader_per_worker(
    matrix_view::SubArray,
    policy::Symbol,
    n_positions::Integer;
    contiguous::Bool,
    nested::Bool,
    is_serial::Bool,
)::Maybe{AbstractVector{<:ColumnReader}}
    parent_matrix = parent(matrix_view)
    if parent_matrix isa Union{Array, BitMatrix, SparseMatrixCSC}
        is_all_rows = parentindices(matrix_view)[1] isa Base.Slice
        return new_column_reader_per_worker(
            parent_matrix;
            contiguous = contiguous && is_all_rows,
            policy,
            nested,
            n_positions,
        )
    end
    scratch = column_scratch(parent_matrix)
    if scratch === nothing
        return nothing
    end
    return new_lazy_column_reader_per_worker(
        parent_matrix,
        scratch,
        parent_matrix,
        max_worker_id(n_positions);
        is_serial,
    )
end

# The `n_workers` readers of the columns of the `matrix`, whose lazy `canonical_matrix` is read, the first of them using
# the `scratch`. The `matrix` is reported if the scratch is allocated inside another parallel loop. Returns `nothing` if
# the `canonical_matrix` was materialized meanwhile (by another task), so it has no more column scratches.
function new_lazy_column_reader_per_worker(
    canonical_matrix::AbstractMatrix,
    scratch::Any,
    matrix::AbstractMatrix,
    n_workers::Integer;
    is_serial::Bool,
)::Maybe{AbstractVector{<:ColumnReader}}
    report_scratch_in_parallel_loop(matrix)
    first_reader = LazyColumnReader(matrix, canonical_matrix, scratch)
    if is_serial || n_workers == 0
        return fill(first_reader, n_workers)
    end
    reader_per_worker = Vector{typeof(first_reader)}(undef, n_workers)
    reader_per_worker[1] = first_reader
    for worker_id in 2:n_workers
        worker_scratch = column_scratch(canonical_matrix)
        if worker_scratch === nothing
            return nothing
        end
        reader_per_worker[worker_id] = LazyColumnReader(matrix, canonical_matrix, worker_scratch)
    end
    return reader_per_worker
end

# The `n_workers` readers of the columns of the `matrix`, whose canonical `matrix_view` is read through the readers of
# its parent.
function new_view_column_reader_per_worker(
    matrix::AbstractMatrix,
    matrix_view::SubArray,
    parent_reader_per_worker::AbstractVector{<:ColumnReader},
    n_workers::Integer;
    contiguous::Bool,
    is_serial::Bool,
)::AbstractVector{<:ColumnReader}
    view_row_indices, column_indices = parentindices(matrix_view)
    row_indices = view_row_indices isa Base.LogicalIndex ? collect(view_row_indices) : view_row_indices
    is_all_rows = row_indices isa Base.Slice
    parent_matrix = parent(matrix_view)

    # Sparse rows in any other order are gathered in increasing order, then renumbered by the `order` that sorted them.
    order = is_all_rows || !issparse(parent_matrix) || issorted(row_indices; lt = <=) ? nothing : sortperm(row_indices)
    reader_row_indices = order === nothing ? row_indices : row_indices[order]

    create_buffer = nothing
    if !is_all_rows && issparse(parent_matrix)
        index_type = SparseArrays.indtype(parent_matrix)
        value_type = eltype(parent_matrix)
        n_rows = length(row_indices)
        create_column = () -> SparseVector(n_rows, Vector{index_type}(), Vector{value_type}())
        if order === nothing
            create_buffer = create_column
        else
            create_buffer =
                () -> (column = create_column(), order = order, renumbered = Tuple{index_type, value_type}[])
        end
    elseif !is_all_rows && contiguous
        create_buffer = () -> Vector{eltype(parent_matrix)}(undef, length(row_indices))
    end

    buffer_per_worker = if create_buffer === nothing
        fill(nothing, n_workers)
    else
        new_scratch_per_worker(create_buffer(), create_buffer, matrix_view, n_workers; is_serial)
    end

    return new_view_column_readers(
        matrix,
        parent_reader_per_worker,
        reader_row_indices,
        column_indices,
        buffer_per_worker,
        n_workers,
    )
end

# The view column reader of each of the `n_workers`, given the parent reader and the buffer of each worker.
function new_view_column_readers(
    matrix::M,
    parent_reader_per_worker::AbstractVector{P},
    reader_row_indices::R,
    column_indices::C,
    buffer_per_worker::AbstractVector{B},
    n_workers::Integer,
)::Vector{ViewColumnReader{M, P, R, C, B}} where {M, P, R, C, B}
    return ViewColumnReader{M, P, R, C, B}[
        ViewColumnReader(
            matrix,
            parent_reader_per_worker[worker_id],
            reader_row_indices,
            column_indices,
            buffer_per_worker[worker_id],
        ) for worker_id in 1:n_workers
    ]
end

# The values of a `parent_column` in the rows of a view, given by the `row_indices` of the parent.
function gathered_view_rows(parent_column::AbstractVector, ::Base.Slice, ::Nothing)::AbstractVector
    return parent_column
end

function gathered_view_rows(
    parent_column::AbstractVector,
    row_indices::AbstractVector{<:Integer},
    ::Nothing,
)::AbstractVector
    return view(parent_column, row_indices)
end

function gathered_view_rows(
    parent_column::AbstractVector,
    row_indices::AbstractVector{<:Integer},
    buffer::Vector,
)::AbstractVector
    return copyto!(buffer, view(parent_column, row_indices))
end

# The method for a sparse column, whose `buffer` is a `SparseVector`, is in `SparseColumns`.

"""
    parallel_foreach_column_wo_rng(
        visit::Function,
        matrix::AbstractMatrix;
        columns::AbstractVector{<:Integer} = 1:size(matrix, 2),
        contiguous::Bool = false,
        name::AbstractString = ".columns",
        policy::Symbol = :greedy_sticky,
        progress::Maybe{AbstractProgress} = nothing,
        progress_chunk::Maybe{Integer} = nothing,
        nesting::Bool = false,
        nested::Bool = false,
        column_reader_per_worker::Maybe{AbstractVector{<:ColumnReader}} = nothing,
    )::Nothing

Run `visit(position, column_index, column)` in parallel for each of the `columns` of the `matrix`. The `position` is the
index of the `column_index` in `columns`, so `visit` can write its results by position. This is [`plain_array`](@ref)
one column at a time: the `column` holds the values of the column in plain storage, so `visit` needs no `plain_array` of
its own. The `column` is valid only during the call to `visit`, and must not be modified.

A dense `column` is a view of a column of plain storage, or a buffer holding the column. A sparse `column` is read
through `nonzeroinds` and `nonzeros`. It is a view of a column of a `SparseMatrixCSC`, or a `SparseVector` holding the
column.

A lazy matrix (which reads its data on demand) is read one column at a time through [`column_scratch`](@ref) and
[`read_column!`](@ref), so all of it is never held in memory.

A view of some of the rows and columns of plain storage or of a lazy matrix (e.g., by a mask) is read through the
columns of its parent. Only the parent's columns in the view are read, and a view of a lazy matrix is never held in
memory either. A dense column of a view of some of the rows is a view of the parent's column. A sparse one is a
`SparseVector` holding the parent's stored values in these rows. The rows may be in any order, but a sparse view of
repeated rows is read through `plain_array`. So is a view of any other matrix (e.g. a transpose), which copies only the
entries of the view.

A `BitMatrix` is read through views of its columns. Any other matrix is read once through `plain_array`, which copies
nothing for plain storage, read-only and named wrappers, and strided views. A matrix stored in rows (e.g. a transpose)
is read against the grain, which invokes the [`GLOBAL_INEFFICIENT_ACTION_HANDLER`](@ref). A sparse one is relayouted to
columns first. So is a flip of a lazy matrix (or of a view), which is relayouted through its columns, so all of it is
never held in memory twice. A matrix without a layout (one that isn't strided) is copied, which also invokes the
handler.

Set `contiguous` to copy each column with gaps (of a strided view or of a transpose) into a buffer, for code that needs
contiguous memory.

Buffers are allocated before the loop, one per worker (see [`max_worker_id`](@ref)), and dropped after it. If this is
invoked from inside another parallel loop, it runs serially (see [`parallel_loop_wo_rng`](@ref)) and allocates a single
buffer. If it is `nested`, the idle threads help it, and it allocates a buffer per worker. Either way, this allocates
inside the other loop, so it invokes the [`GLOBAL_INEFFICIENT_ACTION_HANDLER`](@ref).

A loop that runs this many times over the same `matrix` (e.g. once per group of columns) can create the readers once
with [`new_column_reader_per_worker`](@ref), and pass them as `column_reader_per_worker`. These must be readers of this
`matrix`, created for the same `policy` and `nested`, and for at least as many positions as there are `columns`, and
`contiguous` is then ignored. A `nested` loop given readers created before the other loop allocates nothing. The caller
runs some of its columns in its own task, so these readers must not be the ones the iteration of the other loop uses.

The columns are claimed in order, a chunk of consecutive columns at a time, whose stored entries take about
[`MEMORY_PIECE_BYTES`](@ref), so the threads don't fault the same pages of memory-mapped data together. A column at
least that large, a column of a lazy matrix, or one of a loop too small to keep 8 claims per thread, is claimed alone.
So lazy or memory-mapped data is read from start to end. A column is read before `visit` is called. A loop that reads
each column inside [`write_in_turn`](@ref) uses its own parallel loop and the readers of
[`new_column_reader_per_worker`](@ref) instead, as [`copy_columns!`](@ref) does. The `name`, the `policy`, the `nesting`
and `nested` flags, the `progress` and the `progress_chunk` are passed to [`parallel_loop_wo_rng`](@ref).

```jldoctest
using SparseArrays

matrix = sparse([0 1 2; 3 0 4])
n_stored_per_column = zeros(Int, 2)
parallel_foreach_column_wo_rng(matrix; columns = [3, 1]) do position, column_index, column
    n_stored_per_column[position] = length(nonzeros(column))
    return nothing
end
@assert n_stored_per_column == [2, 1]

# output

```
"""
function parallel_foreach_column_wo_rng(
    visit::Function,
    matrix::AbstractMatrix;
    columns::AbstractVector{<:Integer} = 1:size(matrix, 2),
    contiguous::Bool = false,
    name::AbstractString = ".columns",
    policy::Symbol = :greedy_sticky,
    progress::Maybe{AbstractProgress} = nothing,
    progress_chunk::Maybe{Integer} = nothing,
    nesting::Bool = false,
    nested::Bool = false,
    column_reader_per_worker::Maybe{AbstractVector{<:ColumnReader}} = nothing,
)::Nothing
    @assert policy in (:greedy, :static, :dynamic, :greedy_sticky, :serial)
    @assert column_reader_per_worker === nothing || column_reader_per_worker[1].matrix === matrix
    @assert column_reader_per_worker === nothing || length(column_reader_per_worker) >= max_worker_id(length(columns))
    if isempty(columns)
        return nothing
    end

    visit_columns =
        reader_per_worker -> foreach_column_through_readers(
            visit,
            reader_per_worker,
            columns;
            name,
            policy,
            nesting,
            nested,
            progress,
            progress_chunk,
        )
    if column_reader_per_worker === nothing
        with_column_reader_per_worker(
            visit_columns,
            matrix;
            contiguous,
            policy,
            nested,
            columns,
            n_positions = length(columns),
        )
    else
        visit_columns(column_reader_per_worker)
    end
    return nothing
end

"""
    parallel_foreach_column_with_rng(
        visit::Function,
        matrix::AbstractMatrix;
        columns::AbstractVector{<:Integer} = 1:size(matrix, 2),
        contiguous::Bool = false,
        name::AbstractString = ".columns",
        policy::Symbol = :greedy_sticky,
        progress::Maybe{AbstractProgress} = nothing,
        progress_chunk::Maybe{Integer} = nothing,
        nesting::Bool = false,
        nested::Bool = false,
        column_reader_per_worker::Maybe{AbstractVector{<:ColumnReader}} = nothing,
        seed::Maybe{Integer} = nothing,
        rng::Maybe{AbstractRNG} = nothing,
    )::Nothing

Run `visit(position, column_index, column, rng)` in parallel for each of the `columns` of the `matrix`. This is
[`parallel_foreach_column_wo_rng`](@ref), which also passes a separate `rng` per column, as in
[`parallel_loop_with_rng`](@ref). The `rng` of a column is seeded to `seed + column_index`, so the results don't depend
on the allocation of columns to threads, or on which other `columns` are visited.

```jldoctest
using Random

matrix = [1 2 3; 4 5 6]
random_per_column = zeros(3)
parallel_foreach_column_with_rng(matrix; columns = [3, 1], rng = Xoshiro(1)) do _, column_index, _, rng
    random_per_column[column_index] = rand(rng)
    return nothing
end
@assert random_per_column[2] == 0

only_third = zeros(3)
parallel_foreach_column_with_rng(matrix; columns = [3], rng = Xoshiro(1)) do _, column_index, _, rng
    only_third[column_index] = rand(rng)
    return nothing
end
@assert only_third[3] == random_per_column[3]

# output

```
"""
function parallel_foreach_column_with_rng(
    visit::Function,
    matrix::AbstractMatrix;
    columns::AbstractVector{<:Integer} = 1:size(matrix, 2),
    contiguous::Bool = false,
    name::AbstractString = ".columns",
    policy::Symbol = :greedy_sticky,
    progress::Maybe{AbstractProgress} = nothing,
    progress_chunk::Maybe{Integer} = nothing,
    nesting::Bool = false,
    nested::Bool = false,
    column_reader_per_worker::Maybe{AbstractVector{<:ColumnReader}} = nothing,
    seed::Maybe{Integer} = nothing,
    rng::Maybe{AbstractRNG} = nothing,
)::Nothing
    loop_seed = new_loop_seed(seed, rng)

    parallel_foreach_column_wo_rng(
        matrix;
        columns,
        contiguous,
        name,
        policy,
        progress,
        progress_chunk,
        nesting,
        nested,
        column_reader_per_worker,
    ) do position, column_index, column
        visit(position, column_index, column, new_iteration_rng(rng, loop_seed, column_index))
        return nothing
    end

    return nothing
end

"""
    parallel_reduce_columns(
        update_state::Function,
        merge_states::Function,
        matrix::AbstractMatrix;
        new_state::Function,
        reset_state::Maybe{Function} = nothing,
        state_length::Maybe{Integer} = nothing,
        columns::AbstractVector{<:Integer} = 1:size(matrix, 2),
        name::AbstractString = ".reduce_columns",
        progress::Maybe{AbstractProgress} = nothing,
    )::Any

Reduce the `columns` of the `matrix` into a single state, in parallel, and return it. The result doesn't depend on the
number of threads, so a floating point reduction gives the same bits on any machine.

The `columns` are split into leaves of consecutive columns. The number of leaves depends only on the `matrix`, the
number of `columns`, and the `state_length`, which is the number of values in a state (e.g., the number of rows, for a
state per row). A scalar state has no `state_length`, and counts as one value. The number of leaves is about the square
root of the entries of the `columns` (stored values of a sparse matrix, or values of a dense one) divided by the
`state_length`. This balances reading the columns of a leaf against merging the states of all the leaves.

Each leaf starts from an empty state made by `new_state()`. Its columns are added to the state in their order by
`update_state(state, column_index, column)`, which returns the updated state. The `column` is read as in
[`parallel_foreach_column_wo_rng`](@ref). The states of the leaves are merged in their order, by
`merge_states(state, other_state, positions)`, which merges the `positions` (a range in `1:state_length`) of the
`other_state` into the `state`, and returns it. With a `state_length` above one, it updates the `state` in place, and
the `positions` of a merge are disjoint parts of the state, which are merged in parallel.

The leaves are reduced in batches, a batch at a time. A batch has as many leaves as threads, or all of them if there are
fewer. It has more if their states hold no more values than the matrix has columns. All the states of a batch are kept
in memory. A state is reused for a leaf of a later batch after `reset_state(state)` returns it empty. This is required
with a `state_length`. It is forbidden for a scalar state, since then all the leaves fit in one batch.

The `name` is passed to [`parallel_loop_wo_rng`](@ref). The `progress` advances by the number of columns of each leaf.

```jldoctest
matrix = Float64[1 2 3; 4 5 6]
sums = parallel_reduce_columns(
    (sums, _, column) -> (sums .+= column),
    (sums, other_sums, positions) -> (view(sums, positions) .+= view(other_sums, positions); sums),
    matrix;
    new_state = () -> zeros(2),
    reset_state = sums -> fill!(sums, 0),
    state_length = 2,
)
@assert sums == [6, 15]

# output

```
"""
function parallel_reduce_columns(
    update_state::Function,
    merge_states::Function,
    matrix::AbstractMatrix;
    new_state::Function,
    reset_state::Maybe{Function} = nothing,
    state_length::Maybe{Integer} = nothing,
    columns::AbstractVector{<:Integer} = 1:size(matrix, 2),
    name::AbstractString = ".reduce_columns",
    progress::Maybe{AbstractProgress} = nothing,
)::Any
    @assert (reset_state === nothing) == (state_length === nothing)
    n_state_values = something(state_length, 1)
    @assert n_state_values >= 1
    n_columns = Int(length(columns))
    n_leaf_columns = n_columns_per_leaf(matrix, n_columns, n_state_values)
    n_leaves = cld(n_columns, n_leaf_columns)
    if n_leaves == 0
        return new_state()
    end

    n_batch_leaves = min(n_leaves, max(max_concurrent_workers(), fld(n_columns, n_state_values)))
    return with_column_reader_per_worker(matrix; columns, n_positions = n_batch_leaves) do column_reader_per_worker
        return reduced_batches(
            update_state,
            merge_states,
            new_state,
            reset_state,
            new_state(),
            n_batch_leaves,
            column_reader_per_worker,
            columns,
            n_leaf_columns,
            n_leaves,
            n_state_values,
            name,
            progress,
        )
    end
end

# Reduce the leaves of `parallel_reduce_columns` in batches of `n_batch_leaves`, each into its own state, starting with
# the `first_leaf_state`. Merge them in their order into the state of the first leaf, and return it.
function reduced_batches(
    update_state::Function,
    merge_states::Function,
    new_state::Function,
    reset_state::Maybe{Function},
    first_leaf_state::S,
    n_batch_leaves::Integer,
    column_reader_per_worker::AbstractVector{<:ColumnReader},
    columns::AbstractVector{<:Integer},
    n_leaf_columns::Integer,
    n_leaves::Integer,
    state_length::Integer,
    name::AbstractString,
    progress::Maybe{AbstractProgress},
)::S where {S}
    leaf_states = S[batch_position == 1 ? first_leaf_state : new_state() for batch_position in 1:n_batch_leaves]
    reduce_leaves!(
        update_state,
        identity,
        leaf_states,
        column_reader_per_worker,
        columns,
        n_leaf_columns,
        1:n_batch_leaves,
        name,
        progress,
    )
    state = merged_states(merge_states, leaf_states[1], view(leaf_states, 2:n_batch_leaves), state_length, name)

    if n_leaves > n_batch_leaves
        @assert reset_state !== nothing
        leaf_states[1] = new_state()
        for first_leaf_index in (n_batch_leaves + 1):n_batch_leaves:n_leaves
            leaf_indices = first_leaf_index:min(first_leaf_index + n_batch_leaves - 1, n_leaves)
            reduce_leaves!(
                update_state,
                reset_state,
                leaf_states,
                column_reader_per_worker,
                columns,
                n_leaf_columns,
                leaf_indices,
                name,
                progress,
            )
            state = merged_states(merge_states, state, view(leaf_states, 1:length(leaf_indices)), state_length, name)
        end
    end

    return state
end

# Reduce the leaves of `parallel_reduce_columns` at the `leaf_indices` in parallel, each into its state in the
# `leaf_states`, which `reset_state` returns empty first.
function reduce_leaves!(
    update_state::Function,
    reset_state::Function,
    leaf_states::Vector{S},
    column_reader_per_worker::AbstractVector{<:ColumnReader},
    columns::AbstractVector{<:Integer},
    n_leaf_columns::Integer,
    leaf_indices::UnitRange{Int},
    name::AbstractString,
    progress::Maybe{AbstractProgress},
)::Nothing where {S}
    n_columns = Int(length(columns))
    n_batch_leaves = length(leaf_indices)
    parallel_loop_wo_rng(1:n_batch_leaves; name) do batch_position
        leaf_index = leaf_indices[batch_position]
        first_position = (leaf_index - 1) * n_leaf_columns + 1
        last_position = min(leaf_index * n_leaf_columns, n_columns)
        state = reset_state(leaf_states[batch_position])
        column_reader = column_reader_per_worker[current_worker_id(batch_position, n_batch_leaves)]
        for position in first_position:last_position
            column_index = columns[position]
            state = update_state(state, column_index, read_column(column_reader, column_index))
        end
        leaf_states[batch_position] = state
        if progress !== nothing
            advance_meter!(progress, last_position - first_position + 1)
        end
        return nothing
    end
    return nothing
end

# Merge the `other_states` of `parallel_reduce_columns` in their order into the `state`, and return it. Unless loops are
# serial, a state of more than one value is merged in parts, in parallel. This includes precompiling, so the workloads
# cache the parallel merge.
function merged_states(
    merge_states::Function,
    state::S,
    other_states::AbstractVector{S},
    state_length::Integer,
    name::AbstractString,
)::S where {S}
    n_parts = min(state_length, max_concurrent_workers())
    if isempty(other_states)
        return state
    elseif is_serial_loop(:static) || state_length <= 1
        for other_state in other_states
            state = merge_states(state, other_state, 1:state_length)
        end
        return state
    else
        merge_states_in_parts!(merge_states, state, other_states, state_length, n_parts, name)
        return state
    end
end

# Merge the `other_states` of `parallel_reduce_columns` in their order into the `state` in place, in `n_parts` disjoint
# parts of its positions, in parallel.
function merge_states_in_parts!(
    merge_states::Function,
    state::S,
    other_states::AbstractVector{S},
    state_length::Integer,
    n_parts::Integer,
    name::AbstractString,
)::Nothing where {S}
    parallel_loop_wo_rng(1:n_parts; name) do part_index
        positions = (div((part_index - 1) * state_length, n_parts) + 1):div(part_index * state_length, n_parts)
        for other_state in other_states
            merged_state = merge_states(state, other_state, positions)
            @assert merged_state === state
        end
        return nothing
    end
    return nothing
end

# The most entries `parallel_reduce_columns` reads per value of the states it merges.
const READ_ENTRIES_PER_MERGED_VALUE = 16

# The number of columns in each leaf of `parallel_reduce_columns`, for reducing `n_columns` of the `matrix`. Reading the
# leaves costs the entries. Merging their states costs their number times the `state_length`. The leaves are as many as
# keep the merges at most `1 / READ_ENTRIES_PER_MERGED_VALUE` of the reads. Small leaves keep the columns the workers
# read at the same time close together, so the workers read a file almost as one stream. With few entries per state
# value, there are as many leaves as the square root of the entries over the `state_length`, which balances reading one
# leaf against merging all of them. This uses the mean entries of a column of the `matrix`: its stored values if it is
# sparse, its rows otherwise.
function n_columns_per_leaf(matrix::AbstractMatrix, n_columns::Integer, state_length::Integer)::Int
    n_matrix_rows, n_matrix_columns = size(matrix)
    n_matrix_entries = something(n_stored_values(matrix), n_matrix_rows * n_matrix_columns)
    n_column_entries = n_matrix_entries / max(1, n_matrix_columns)
    entries_per_state_value = n_column_entries * n_columns / state_length
    n_leaves = clamp(
        round(Int, max(sqrt(entries_per_state_value), entries_per_state_value / READ_ENTRIES_PER_MERGED_VALUE)),
        1,
        max(1, n_columns),
    )
    return max(1, cld(n_columns, n_leaves))
end

# Whether parallel loops run on threads: with more than one thread, and while precompiling (which runs with one thread),
# so the workloads cache the threaded code that sessions run.
function are_loops_threaded()::Bool
    return nthreads() > 1 || ccall(:jl_generating_output, Cint, ()) == 1
end

# Whether a parallel loop with the `policy` runs serially, which is also the case inside another parallel loop, unless
# it is `nested`.
function is_serial_loop(policy::Symbol; nested::Bool = false)::Bool
    return policy == :serial || !are_loops_threaded() || (is_in_parallel_loop() && !nested)
end

# The scratch of each of the `n_workers`, starting with the `first_scratch`, the rest made by `create_scratch`. A serial
# loop shares the `first_scratch` between all workers. Inside another parallel loop, this allocation is inside that
# loop, which invokes the `GLOBAL_INEFFICIENT_ACTION_HANDLER`.
function new_scratch_per_worker(
    first_scratch::S,
    create_scratch::Function,
    matrix::AbstractMatrix,
    n_workers::Integer;
    is_serial::Bool,
)::Vector{S} where {S}
    report_scratch_in_parallel_loop(matrix)
    if is_serial
        return fill(first_scratch, n_workers)
    else
        return S[worker_id == 1 ? first_scratch : create_scratch() for worker_id in 1:n_workers]
    end
end

# Report the `matrix` to the `GLOBAL_INEFFICIENT_ACTION_HANDLER` if its column scratches are allocated inside a parallel
# loop.
function report_scratch_in_parallel_loop(matrix::AbstractMatrix)::Nothing
    if is_in_parallel_loop()
        handle_abnormal(GLOBAL_INEFFICIENT_ACTION_HANDLER) do
            return """
                allocating column scratch inside a parallel loop
                for matrix: $(brief(matrix))
                """
        end
    end
    return nothing
end

# Run `visit(position, column_index, column)` for each of the `columns`, reading the column through the reader of the
# current worker.
function foreach_column_through_readers(
    visit::Function,
    column_reader_per_worker::AbstractVector{<:ColumnReader},
    columns::AbstractVector{<:Integer};
    name::AbstractString,
    policy::Symbol,
    nesting::Bool,
    nested::Bool,
    progress::Maybe{AbstractProgress},
    progress_chunk::Maybe{Integer},
)::Nothing
    n_columns = Int(length(columns))
    n_positions_per_claim = n_columns_per_claim(read_storage(column_reader_per_worker[1]), n_columns)
    parallel_loop_wo_rng(
        1:n_columns;
        name,
        policy,
        nesting,
        nested,
        progress,
        progress_chunk,
        n_positions_per_claim,
    ) do position
        column_index = columns[position]
        column_reader = column_reader_per_worker[current_worker_id(position, n_columns)]
        visit(position, column_index, read_column(column_reader, column_index))
        return nothing
    end
    return nothing
end

# The bytes of a claim of a column loop, for the tests; `nothing` uses `MEMORY_PIECE_BYTES`.
const COLUMN_CLAIM_BYTES_OVERRIDE = Ref{Maybe{Int}}(nothing)

# The claims of a column loop that each thread keeps at least, so the threads balance the load.
const MIN_COLUMN_CLAIMS_PER_THREAD = 8

# The number of consecutive columns that a loop over `n_columns` of the `storage` claims at a time: those whose stored
# entries take about `MEMORY_PIECE_BYTES`, by the mean bytes of a column of the storage. A column at least that large,
# or of storage with no memory of its stored entries (e.g. a lazy matrix), is claimed alone, as in a loop too small to
# keep `MIN_COLUMN_CLAIMS_PER_THREAD` claims per thread.
function n_columns_per_claim(storage::AbstractMatrix, n_columns::Integer)::Int
    n_storage_columns = size(storage, 2)
    n_entries = something(n_stored_values(storage), length(storage))
    n_bytes = n_storage_columns == 0 || n_entries == 0 ? 0 : stored_entries_bytes(storage, 1:n_entries)
    if n_bytes == 0
        return 1
    end
    claim_bytes = something(COLUMN_CLAIM_BYTES_OVERRIDE[], MEMORY_PIECE_BYTES)
    n_columns_per_claim_bytes = fld(claim_bytes * n_storage_columns, n_bytes)
    n_columns_per_balanced_claim = fld(n_columns, MIN_COLUMN_CLAIMS_PER_THREAD * nthreads())
    return max(1, min(n_columns_per_claim_bytes, n_columns_per_balanced_claim))
end

"""
    column_scratch(matrix::AbstractMatrix)::Any

The scratch [`parallel_foreach_column_wo_rng`](@ref) needs for reading the columns of the `matrix` one at a time through
[`read_column!`](@ref), or `nothing` if it reads the matrix through [`plain_array`](@ref) instead. This is `nothing`
except for a lazy matrix type (which reads its data on demand), which adds a method for both functions. Such a type
returns `nothing` when all its data is already in memory, since `plain_array` then returns it without reading it.
"""
function column_scratch(::AbstractMatrix)::Any
    return nothing
end

"""
    read_column!(scratch::Any, matrix::AbstractMatrix, column_index::Integer)::AbstractVector

Return the values of the column `column_index` of a lazy `matrix`, using the `scratch` from [`column_scratch`](@ref).
The result is valid until the next call with the same `scratch`. See [`parallel_foreach_column_wo_rng`](@ref) for the
kinds of columns it may return.
"""
function read_column! end

"""
    stored_entries_scratch(matrix::AbstractMatrix)::Any

The scratch for reading ranges of the stored entries of a lazy sparse `matrix` through [`read_stored_entries!`](@ref),
or `nothing` if its stored entries are already in memory. In that case, the `rowvals` and `nonzeros` of its
[`plain_array`](@ref) hold them, and taking it copies nothing. This is `nothing` except for a lazy sparse matrix type
(which reads its data on demand), which adds a method for this, [`stored_entries_alignment`](@ref) and
[`read_stored_entries!`](@ref). Such a type returns `nothing` when all its data is already in memory.
"""
function stored_entries_scratch(::AbstractMatrix)::Any
    return nothing
end

"""
    stored_entries_alignment(matrix::AbstractMatrix)::Int

The number of stored entries that [`read_stored_entries!`](@ref) decodes together in a lazy sparse `matrix`. Reading
ranges whose boundaries are multiples of it decodes each group of entries once. A range that cuts a group decodes all
of it. This is 1 except for a lazy sparse matrix type.
"""
function stored_entries_alignment(::AbstractMatrix)::Int
    return 1
end

"""
    read_stored_entries!(
        rowval_buffer::AbstractVector{<:Integer},
        nzval_buffer::AbstractVector,
        scratch::Any,
        matrix::AbstractMatrix,
        entry_range::AbstractUnitRange{<:Integer},
    )::Nothing

Read the row indices and the values of the stored entries `entry_range` of a lazy sparse `matrix` into the
`rowval_buffer` and the `nzval_buffer`, using the `scratch` from [`stored_entries_scratch`](@ref). Each buffer is as
long as the range. The entries are in the order of `rowvals` and `nonzeros`, so the `colptr` of the matrix gives the
entries of each column. This allocates nothing, so it can be called in a loop.
"""
function read_stored_entries! end

"""
    fill_column!(fill::Function, matrix::AbstractMatrix, column_index::Integer)::Nothing

Write the column `column_index` of the `matrix` by calling `fill(column)`, which must set every entry of the `column`
without keeping a reference to it. By default, the `column` is a view of the column of the `matrix`. A matrix type that
can't be written through such a view (e.g., one that encodes each column as it is written) adds a method, which may
pass a buffer instead. This is the write counterpart of [`read_column!`](@ref), used by [`copy_columns!`](@ref).
"""
function fill_column!(fill::Function, matrix::AbstractMatrix, column_index::Integer)::Nothing
    fill(view(matrix, :, column_index))
    return nothing
end

# Whether the `array` is stored in bits: a `BitArray`, or a view or wrapper of one. Parallel tasks can't write different
# entries of such an array, since neighboring entries share a word.
function is_stored_in_bits(array::AbstractArray)::Bool
    storage = array
    while true
        parent_storage = parent(storage)
        if parent_storage === storage
            return storage isa BitArray
        end
        storage = parent_storage
    end
end

"""
    write_in_turn(write::Function, array::AbstractArray, index::Integer)::Nothing

Run `write()`, which reads and writes one part of the `array`. For a matrix, the part is the column `index`. For a
vector, it is the elements starting at `index`. A parallel loop that writes the parts in increasing order calls this
for each part, as soon as it claims the part. Such a loop must start only after all the parts before its first one
were written. By default, this just calls `write()`. An array that holds the parts written before their turn (e.g.,
one that encodes them into a file one after the other) adds a method, which uses [`WriteTurns`](@ref) to hold a bounded
number of them.
"""
function write_in_turn(write::Function, ::AbstractArray, ::Integer)::Nothing
    write()
    return nothing
end

"""
    WriteTurns(next_index::Integer = 1)

The turns of writing the parts of an array that is written in increasing order (e.g., into a file one part after the
other), while several tasks write parts at once. The array holds the parts written before their turn. The array reports
the index of the part whose turn it is by [`advance_turns!`](@ref). Its writers call [`write_in_turn`](@ref) with the
turns, which bounds the number of held parts.
"""
mutable struct WriteTurns
    condition::Threads.Condition
    next_index::Int
    has_failed::Bool
end

function WriteTurns(next_index::Integer = 1)::WriteTurns
    return WriteTurns(Threads.Condition(), next_index, false)
end

"""
    write_in_turn(write::Function, turns::WriteTurns, index::Integer, n_window_indices::Integer)::Nothing

Run `write()`, which writes the part starting at `index` of an array with the `turns`. Wait while the `index` is more
than `n_window_indices` after the index of the part whose turn it is. So the array holds only parts that start in this
window. The parts must be written as described in [`write_in_turn`](@ref). The part whose turn it is was then already
claimed, and its write never waits. A write that fails stops all waiting, so the other writes don't wait forever for
it.
"""
function write_in_turn(write::Function, turns::WriteTurns, index::Integer, n_window_indices::Integer)::Nothing
    lock(turns.condition) do
        while index > turns.next_index + n_window_indices && !turns.has_failed
            wait(turns.condition)
        end
        return nothing
    end

    try
        write()
    catch
        lock(turns.condition) do
            turns.has_failed = true
            notify(turns.condition)
            return nothing
        end
        rethrow()
    end
    return nothing
end

"""
    advance_turns!(turns::WriteTurns, next_index::Integer)::Nothing

Report that the part starting at `next_index` is the one whose turn it is, because all the parts before it were
written.
"""
function advance_turns!(turns::WriteTurns, next_index::Integer)::Nothing
    lock(turns.condition) do
        turns.next_index = next_index
        notify(turns.condition)
        return nothing
    end
    return nothing
end

"""
    copy_columns!(
        destination::AbstractMatrix,
        source::AbstractMatrix;
        column_offset::Integer = 0,
    )::Nothing
    copy_columns!(
        colptr::AbstractVector{<:Integer},
        rowval::AbstractVector{<:Integer},
        nzval::AbstractVector,
        source::AbstractMatrix;
        column_offset::Integer = 0,
        nnz_offset::Integer = 0,
        n_nonzeros_per_column::Maybe{AbstractVector{<:Integer}} = nothing,
    )::Nothing

Copy the columns of the `source` into the columns of the `destination` that follow its first `column_offset` columns.
The columns are copied in parallel, in order, and are read as in [`parallel_foreach_column_wo_rng`](@ref), so a lazy
`source` is never held in memory as a whole. Each column is read and written inside [`write_in_turn`](@ref). So
consecutive parts of the `destination` must be copied one after the other, in order. The values are converted to the
element type of the destination. Since parallel tasks write the `destination`, it can't be stored in bits (e.g. a
`BitMatrix`).

A dense `destination` is written through [`fill_column!`](@ref). A sparse `source` column is written into it together
with its implicit zeros.

A sparse `destination` is given as its `colptr`, `rowval` and `nzval` (or as a `SparseMatrixCSC`, whose own vectors are
used). A sparse `source` may be a view of a sparse matrix, or a row-major one, which is relayouted first. A dense
`source` is written as its non-zero values. Its `n_nonzeros_per_column` are counted by
[`dense_n_nonzeros_per_column`](@ref), unless they are given (e.g. because they were already counted to size the
`destination`). A row-major dense `source` is relayouted first, so its given `n_nonzeros_per_column` are of the columns
of its relayout. Its stored values are written after the first `nnz_offset` stored values of the
`destination`, and its `colptr` is offset to match. This also writes the `colptr` entry after the last column of the
`source`. That entry is where the next part of the `destination` starts, so copying several sources into consecutive
parts of the `destination` fills all of its `colptr`. The `colptr` is written first. Then the stored values of each
column are written by one `copyto!` into the `rowval` and one into the `nzval`, so a destination that streams its
writes gets each column as a whole. The `write_in_turn` of a column is of the `rowval` and of the `nzval`, at the index
of its first stored value.

The `destination` must have the same number of rows as the `source`, and room for its columns (and stored values) after
the offsets.

```jldoctest
using SparseArrays

source = sparse([0 1; 2 0])
destination = zeros(Float32, 2, 3)
copy_columns!(destination, source; column_offset = 1)
@assert destination == Float32[0 0 1; 0 2 0]

colptr = zeros(Int, 3)
rowval = zeros(Int, 2)
nzval = zeros(Int, 2)
copy_columns!(colptr, rowval, nzval, source)
@assert SparseMatrixCSC(2, 2, colptr, rowval, nzval) == source

# output

```
"""
function copy_columns!(destination::AbstractMatrix, source::AbstractMatrix; column_offset::Integer = 0)::Nothing
    @assert !is_stored_in_bits(destination) "parallel tasks can't write a destination stored in bits"
    @assert size(destination, 1) == size(source, 1)
    @assert 0 <= column_offset && column_offset + size(source, 2) <= size(destination, 2)
    columns = (column_offset + 1):(column_offset + size(source, 2))
    destination_axis = major_axis(destination)
    source_axis = major_axis(source)

    if destination_axis == Rows && source_axis == Rows
        # The columns of both are the rows of their flips.
        copy_columns!(view(flip(destination), columns, :), flip(source))
        return nothing
    end

    if !issparse(source) && source_axis !== nothing && destination_axis == other_axis(source_axis)
        relayout_destination = relayout_columns(destination, columns)
        if relayout_destination !== nothing
            relayout!(relayout_destination, source)
            return nothing
        end
    end

    foreach_claimed_column(source) do _, column_index, read_source_column
        write_in_turn(destination, column_offset + column_index) do
            column = read_source_column()
            fill_column!(destination, column_offset + column_index) do destination_column
                copy_column!(destination_column, column)
                return nothing
            end
            return nothing
        end
        return nothing
    end
    return nothing
end

# Run `visit(worker_id, column_index, read_source_column)` in parallel for each of the columns of the `source`, as soon
# as the column is claimed. Calling `read_source_column()` returns the column, as in
# [`parallel_foreach_column_wo_rng`](@ref). So `visit` can read the column inside [`write_in_turn`](@ref). The
# `worker_id` is the [`current_worker_id`](@ref) of the iteration, which indexes scratch made before the loop.
function foreach_claimed_column(visit::Function, source::AbstractMatrix)::Nothing
    n_columns = size(source, 2)
    if n_columns == 0
        return nothing
    end
    with_column_reader_per_worker(source; n_positions = n_columns) do column_reader_per_worker
        parallel_loop_wo_rng(1:n_columns; name = "copy_columns!") do column_index
            worker_id = current_worker_id(column_index, n_columns)
            visit(worker_id, column_index, () -> read_column(column_reader_per_worker[worker_id], column_index))
            return nothing
        end
        return nothing
    end
    return nothing
end

# The `columns` of the `destination` as a matrix [`relayout!`](@ref) can write, or `nothing` if it can't write them.
function relayout_columns(destination::AbstractMatrix, columns::UnitRange{<:Integer})::Maybe{AbstractMatrix}
    if destination isa DenseMatrix
        return columns == axes(destination, 2) ? destination : view(destination, :, columns)
    end

    flipped_destination = flip(destination)
    if flipped_destination isa DenseMatrix
        return columns == axes(destination, 2) ? destination : flip(view(flipped_destination, columns, :))
    end

    return nothing
end

function copy_columns!(
    destination::SparseMatrixCSC,
    source::AbstractMatrix;
    column_offset::Integer = 0,
    nnz_offset::Integer = 0,
    n_nonzeros_per_column::Maybe{AbstractVector{<:Integer}} = nothing,
)::Nothing
    @assert size(destination, 1) == size(source, 1)
    copy_columns!(
        SparseArrays.getcolptr(destination),
        rowvals(destination),
        nonzeros(destination),
        source;
        column_offset,
        nnz_offset,
        n_nonzeros_per_column,
    )
    return nothing
end

function copy_columns!(
    colptr::AbstractVector{<:Integer},
    rowval::AbstractVector{<:Integer},
    nzval::AbstractVector,
    source::AbstractMatrix;
    column_offset::Integer = 0,
    nnz_offset::Integer = 0,
    n_nonzeros_per_column::Maybe{AbstractVector{<:Integer}} = nothing,
)::Nothing
    if major_axis(source) == Rows
        # Copying a row-major source into columns is a relayout.
        copy_columns!(colptr, rowval, nzval, relayout(source); column_offset, nnz_offset, n_nonzeros_per_column)
        return nothing
    end

    if issparse(source)
        @assert n_nonzeros_per_column === nothing "n_nonzeros_per_column is given for a sparse source"
        copy_stored_columns!(colptr, rowval, nzval, source, stored_colptr(source); column_offset, nnz_offset)
    else
        if major_axis(source) === nothing
            # Reading the columns of a matrix without a layout would copy it anyway, and report that.
            source = plain_array(source)
        end
        if n_nonzeros_per_column === nothing
            n_nonzeros_per_column = dense_n_nonzeros_per_column(source)
        end
        @assert length(n_nonzeros_per_column) == size(source, 2) "wrong length of n_nonzeros_per_column"
        source_colptr = Vector{Int}(undef, size(source, 2) + 1)
        source_colptr[1] = 1
        copyto!(source_colptr, 2, n_nonzeros_per_column, 1, size(source, 2))
        cumsum!(source_colptr, source_colptr)
        copy_dense_columns!(colptr, rowval, nzval, source, source_colptr; column_offset, nnz_offset)
    end
    return nothing
end

"""
    dense_n_nonzeros_per_column(array::AbstractArray)::Maybe{Vector{Int}}

The number of non-zero values in each column of a dense `array`, or in each row if it is row-major (that is, in each
column of its storage), counted in parallel. This is `nothing` for a sparse array, a vector, or a matrix without a
layout. This gives the size of a sparse copy, before it is made by [`copy_columns!`](@ref).

```jldoctest
@assert dense_n_nonzeros_per_column([1 0; 2 0; 0 3]) == [2, 1]

# output

```
"""
function dense_n_nonzeros_per_column(array::AbstractArray)::Maybe{Vector{Int}}
    if !(array isa AbstractMatrix) || issparse(array) || major_axis(array) === nothing
        return nothing
    end
    columns_matrix = major_axis(array) == Rows ? flip(array) : array
    n_nonzeros_per_column = Vector{Int}(undef, size(columns_matrix, 2))
    parallel_foreach_column_wo_rng(columns_matrix; name = "n_nonzeros_per_column") do _, column_index, column
        n_nonzeros_per_column[column_index] = count(!iszero, column)
        return nothing
    end
    return n_nonzeros_per_column
end

# Check that the sparse destination of `copy_columns!` has room for a `source` whose `colptr` is `source_colptr`.
function check_sparse_destination(
    colptr::AbstractVector{<:Integer},
    rowval::AbstractVector{<:Integer},
    nzval::AbstractVector,
    source_colptr::AbstractVector{<:Integer},
    column_offset::Integer,
    nnz_offset::Integer,
)::Nothing
    @assert !is_stored_in_bits(rowval) "parallel tasks can't write a destination stored in bits"
    @assert !is_stored_in_bits(nzval) "parallel tasks can't write a destination stored in bits"
    @assert 0 <= column_offset && column_offset + length(source_colptr) <= length(colptr)
    @assert length(rowval) == length(nzval)
    @assert 0 <= nnz_offset && nnz_offset + source_colptr[end] - 1 <= length(rowval)
    return nothing
end

# Copy the non-zero values of a column-major dense `source`, whose `colptr` (of its non-zero values) is `source_colptr`,
# as in `copy_columns!`. Each column's values are gathered into the scratch of its worker, then written in turn.
function copy_dense_columns!(
    colptr::AbstractVector{<:Integer},
    rowval::AbstractVector{<:Integer},
    nzval::AbstractVector,
    source::AbstractMatrix,
    source_colptr::AbstractVector{<:Integer};
    column_offset::Integer = 0,
    nnz_offset::Integer = 0,
)::Nothing
    check_sparse_destination(colptr, rowval, nzval, source_colptr, column_offset, nnz_offset)
    copy_colptr!(colptr, source_colptr, column_offset, nnz_offset)

    n_columns = size(source, 2)
    if n_columns == 0
        return nothing
    end

    max_n_stored = maximum(column_index -> source_colptr[column_index + 1] - source_colptr[column_index], 1:n_columns)
    n_workers = max_worker_id(n_columns)
    rowval_scratch_per_worker = undef_vectors_per_worker(eltype(rowval), max_n_stored, n_workers)
    nzval_scratch_per_worker = undef_vectors_per_worker(eltype(nzval), max_n_stored, n_workers)

    foreach_claimed_column(source) do worker_id, column_index, read_source_column
        first_stored = nnz_offset + source_colptr[column_index]
        n_stored = source_colptr[column_index + 1] - source_colptr[column_index]
        rowval_scratch = rowval_scratch_per_worker[worker_id]
        nzval_scratch = nzval_scratch_per_worker[worker_id]
        n_gathered = 0
        for (row_index, value) in enumerate(read_source_column())
            if !iszero(value)
                n_gathered += 1
                @assert n_gathered <= n_stored "more non-zero values than n_nonzeros_per_column"
                rowval_scratch[n_gathered] = row_index
                nzval_scratch[n_gathered] = value
            end
        end
        @assert n_gathered == n_stored "fewer non-zero values than n_nonzeros_per_column"
        write_in_turn(rowval, first_stored) do
            write_in_turn(nzval, first_stored) do
                copyto!(rowval, first_stored, rowval_scratch, 1, n_stored)
                copyto!(nzval, first_stored, nzval_scratch, 1, n_stored)
                return nothing
            end
            return nothing
        end
        return nothing
    end
    return nothing
end

# Copy the stored values of a column-major sparse `source`, whose `colptr` is `source_colptr`, as in `copy_columns!`.
function copy_stored_columns!(
    colptr::AbstractVector{<:Integer},
    rowval::AbstractVector{<:Integer},
    nzval::AbstractVector,
    source::AbstractMatrix,
    source_colptr::AbstractVector{<:Integer};
    column_offset::Integer = 0,
    nnz_offset::Integer = 0,
)::Nothing
    check_sparse_destination(colptr, rowval, nzval, source_colptr, column_offset, nnz_offset)
    copy_colptr!(colptr, source_colptr, column_offset, nnz_offset)
    foreach_claimed_column(source) do _, column_index, read_source_column
        first_stored = nnz_offset + source_colptr[column_index]
        n_stored = source_colptr[column_index + 1] - source_colptr[column_index]
        write_in_turn(rowval, first_stored) do
            write_in_turn(nzval, first_stored) do
                column = read_source_column()
                copyto!(rowval, first_stored, SparseArrays.nonzeroinds(column), 1, n_stored)
                copyto!(nzval, first_stored, nonzeros(column), 1, n_stored)
                return nothing
            end
            return nothing
        end
        return nothing
    end
    return nothing
end

# The `colptr` of a column-major sparse `source`. A sparse matrix (or a lazy one) has its own. A view of all the rows of
# one takes the number of stored values of each column from its parent. Any other view counts them in a pass over its
# columns.
function stored_colptr(source::AbstractMatrix)::AbstractVector{<:Integer}
    canonical_source = canonical_array(source)
    if canonical_source isa AbstractSparseMatrixCSC
        return SparseArrays.getcolptr(canonical_source)
    end

    @assert canonical_source isa SubArray
    colptr = Vector{Int}(undef, size(source, 2) + 1)
    colptr[1] = 1
    row_indices, column_indices = parentindices(canonical_source)
    parent_matrix = parent(canonical_source)
    if row_indices isa Base.Slice && parent_matrix isa AbstractSparseMatrixCSC
        parent_colptr = SparseArrays.getcolptr(parent_matrix)
        @views colptr[2:end] .= parent_colptr[column_indices .+ 1] .- parent_colptr[column_indices]
    else
        parallel_foreach_column_wo_rng(source; name = "copy_columns!.count") do position, _, column
            colptr[position + 1] = nnz(column)
            return nothing
        end
    end
    return cumsum!(colptr, colptr)
end

# Copy the `source_colptr` into the `colptr`, after its first `column_offset` entries, adding `nnz_offset` to each.
function copy_colptr!(
    colptr::AbstractVector{<:Integer},
    source_colptr::AbstractVector{<:Integer},
    column_offset::Integer,
    nnz_offset::Integer,
)::Nothing
    for (position, source_pointer) in enumerate(source_colptr)
        colptr[column_offset + position] = source_pointer + nnz_offset
    end
    return nothing
end

# Write the values of a `column` of a source into a dense `destination_column`.
function copy_column!(destination_column::AbstractVector, column::AbstractVector)::Nothing
    destination_column .= column
    return nothing
end

function copy_column!(destination_column::AbstractVector, column::SparseArrays.SparseVectorUnion)::Nothing
    destination_column .= zero(eltype(destination_column))
    destination_column[SparseArrays.nonzeroinds(column)] .= nonzeros(column)
    return nothing
end

function is_debug_enabled_for_caller(group::Maybe{Symbol} = nothing)
    if isempty(get(ENV, "JULIA_DEBUG", ""))
        return false
    end
    logger = Logging.current_logger()
    if logger.min_level <= Logging.Debug
        return true
    end
    stack = stacktrace(backtrace())
    if length(stack) < 4
        caller_module = Main  # UNTESTED
    else
        caller_frame = stack[4]
        linfo = caller_frame.linfo
        if linfo === nothing
            caller_module = Main
        elseif linfo isa Module  # UNTESTED
            caller_module = linfo  # UNTESTED
        elseif linfo isa Core.MethodInstance  # UNTESTED
            def = linfo.def  # UNTESTED
            caller_module = def isa Method ? def.module : def isa Module ? def : Main  # UNTESTED
        else
            caller_module = Main  # UNTESTED
        end
    end
    # This is how `@debug` matches `JULIA_DEBUG` against the group and the module. The logger's `shouldlog` does not.
    return Base.CoreLogging.env_override_minlevel(group, caller_module) &&
           Logging.shouldlog(logger, Logging.Debug, caller_module, group, :check)
end

"""
    DebugProgress(n::Integer; kwargs...)::Maybe{Progress}

Same as `Progress` in `ProgressMeter`, but returns `nothing` if debug is not enabled for the modules calling
`DebugProgress`.
"""
function DebugProgress(n::Integer; group::Maybe{Symbol} = nothing, kwargs...)::Maybe{Progress}
    if is_debug_enabled_for_caller(group)
        return Progress(n; kwargs...)
    else
        return nothing
    end
end

"""
    DebugProgressUnknown(; kwargs...)::Maybe{ProgressUnknown}

Same as `ProgressUnknown` in `ProgressMeter`, but returns `nothing` if debug is not enabled for the modules calling
`DebugProgressUnknown`. Use this for progress bars where the total amount of work is not known in advance (for example,
a planning phase that walks a data set to discover the set of properties to act on).
"""
function DebugProgressUnknown(; group::Maybe{Symbol} = nothing, kwargs...)::Maybe{ProgressUnknown}
    if is_debug_enabled_for_caller(group)
        return ProgressUnknown(; kwargs...)
    else
        return nothing
    end
end

# The relayout of plain storage. These are methods of the `unnamed_relayout` of `MatrixLayouts`, which comes before
# the parallel loops they use.

function MatrixLayouts.unnamed_relayout(destination::SparseMatrixCSC, source::AbstractMatrix)::SparseMatrixCSC
    @assert size(destination) == size(source)
    @assert issparse(source)
    flipped_source = flip(source)
    if !sparse_relayout_by_bands!(destination, flipped_source)
        @assert LinearAlgebra.transpose!(destination, canonical_array(flipped_source)) === destination
    end
    return destination
end

function MatrixLayouts.unnamed_relayout(destination::DenseMatrix, source::AbstractMatrix)::DenseMatrix
    @assert size(destination) == size(source)
    @assert !issparse(source)
    flipped_source = flip(source)
    if !dense_relayout_by_bands!(destination, flipped_source)
        transpose_columns!(destination, flipped_source)
    end
    return destination
end

# Relayouting in bands needs a contiguous destination, so a view of a dense matrix is relayouted without them.
function MatrixLayouts.unnamed_relayout(
    destination::SubArray{<:Any, 2, <:DenseMatrix},
    source::AbstractMatrix,
)::SubArray
    @assert size(destination) == size(source)
    @assert !issparse(source)
    transpose_columns!(destination, flip(source))
    return destination
end

# Copy the transpose of the column-major `flipped_source` into the `destination`. Plain storage is copied by
# `transpose!`. Any other matrix (e.g. a lazy one) is read through its columns, each written into a row of the
# `destination`.
function transpose_columns!(destination::AbstractMatrix, flipped_source::AbstractMatrix)::Nothing
    canonical_source = canonical_array(flipped_source)
    @assert canonical_source isa AbstractMatrix
    if is_plain_array(canonical_source)
        @assert transpose_values!(destination, canonical_source) === destination
    else
        parallel_foreach_column_wo_rng(flipped_source; name = "relayout.transpose_columns") do _, column_index, column
            view(destination, column_index, :) .= column
            return nothing
        end
    end
    return nothing
end

# Copy the transpose of the `source` into the `destination`. `transpose!` also transposes each element, which only
# numbers support, so other elements are just moved.
function transpose_values!(destination::AbstractMatrix, source::AbstractMatrix)::AbstractMatrix
    if eltype(source) <: Number
        return transpose!(destination, source)
    else
        return permutedims!(destination, source, (2, 1))
    end
end

# Whether to relayout `data_bytes` of data in bands, rather than using `transpose!`.
function is_relayout_by_bands(data_bytes::Integer)::Bool
    return data_bytes > MatrixLayouts.RELAYOUT_BUDGET_KB * 1024
end

# The number of tasks, and the total scratch memory (in bytes), to relayout `data_bytes` of data in bands. The writes of
# each task are at least `RELAYOUT_MIN_WRITE_KB` if its memory is at least `sqrt(2 * data_bytes * min_write_bytes)`. If
# the budget does not allow even a single such task, then it is exceeded.
function relayout_tasks_and_budget(data_bytes::Integer)::Tuple{Int, Int}
    budget_bytes = MatrixLayouts.RELAYOUT_BUDGET_KB * 1024
    task_bytes = ceil(Int, sqrt(2.0 * data_bytes * MatrixLayouts.RELAYOUT_MIN_WRITE_KB * 1024))
    n_tasks = clamp(div(budget_bytes, task_bytes), 1, nthreads())
    return (n_tasks, max(budget_bytes, n_tasks * task_bytes))
end

# Split the entries `1:(length(cumulative_weights) - 1)` into at most `n_chunks` contiguous ranges with about the same
# total weight. None of the ranges is empty, so there are no more of them than entries. The `cumulative_weights` are
# like a sparse matrix `colptr`.
function relayout_chunks(cumulative_weights::AbstractVector{<:Integer}, n_chunks::Integer)::Vector{UnitRange{Int}}
    n_entries = length(cumulative_weights) - 1
    total_weight = cumulative_weights[end] - cumulative_weights[1]
    chunk_firsts = [1]
    for chunk_index in 1:(n_chunks - 1)
        target_weight = cumulative_weights[1] + total_weight * chunk_index / n_chunks
        chunk_first = searchsortedfirst(cumulative_weights, target_weight)
        push!(chunk_firsts, clamp(chunk_first, chunk_firsts[end], n_entries + 1))
    end
    push!(chunk_firsts, n_entries + 1)
    unique!(chunk_firsts)
    return UnitRange{Int}[
        chunk_firsts[chunk_index]:(chunk_firsts[chunk_index + 1] - 1) for chunk_index in 1:(length(chunk_firsts) - 1)
    ]
end

# The number of bits needed to hold the non-negative `value`.
function n_bits_for(value::Integer)::Int
    return 64 - leading_zeros(UInt64(value))
end

# Relayout the sparse `source` into the `destination` in bands of the `destination` columns, which are the `source`
# rows. The `source` is read through its columns, so a lazy one is never held in memory as a whole. Each pass runs over
# chunks of the `source` columns. Pass 1 counts the entries of each `source` row in each chunk. Pass 2 stores each entry
# with a packed index, which holds both its column in the band and its row. A band is therefore at most as wide as the
# index type allows. Pass 3 sorts each band. Returns whether this was done; a small `SparseMatrixCSC` isn't, so use
# `transpose!` for it instead.
function sparse_relayout_by_bands!(destination::SparseMatrixCSC{Td, Id}, source::AbstractMatrix)::Bool where {Td, Id}
    n_destination_rows, n_destination_columns = size(destination)
    @assert size(source) == (n_destination_columns, n_destination_rows)
    source_colptr = stored_colptr(source)
    n_entries = source_colptr[end] - 1
    entry_bytes = sizeof(Id) + sizeof(Td)
    if canonical_array(source) isa SparseMatrixCSC && !is_relayout_by_bands(n_entries * entry_bytes)
        return false
    elseif n_entries == 0
        destination.colptr .= 1
        return true
    end
    row_bits = n_bits_for(n_destination_rows - 1)
    band_column_bits = 8 * sizeof(Id) - (Id <: Signed ? 1 : 0) - row_bits
    @assert band_column_bits >= 0
    @assert length(destination.rowval) >= n_entries
    @assert length(destination.nzval) >= n_entries

    n_budget_tasks, budget_bytes = relayout_tasks_and_budget(n_entries * entry_bytes)
    # Each task counts the entries of every destination column, so there are no more tasks than entries per column. A
    # task for each chunk, so there are no more tasks than `source` columns.
    chunks = relayout_chunks(source_colptr, min(n_budget_tasks, max(1, div(n_entries, n_destination_columns))))
    n_tasks = length(chunks)
    with_column_reader_per_worker(source; n_positions = n_tasks) do column_reader_per_worker
        n_entries_per_row_per_chunk = zeros(Int, n_destination_columns, n_tasks)
        parallel_loop_wo_rng(1:n_tasks; name = "relayout.count") do chunk_index
            count_sparse_relayout_chunk!(
                view(n_entries_per_row_per_chunk, :, chunk_index),
                column_reader_per_worker[current_worker_id(chunk_index, n_tasks)],
                chunks[chunk_index],
            )
            return nothing
        end
        colptr = Vector{Int}(undef, n_destination_columns + 1)
        colptr[1] = 1
        sum!(view(colptr, 2:(n_destination_columns + 1)), n_entries_per_row_per_chunk)
        cumsum!(colptr, colptr)
        copyto!(destination.colptr, colptr)

        max_band_entries = max(1, div(budget_bytes, 2 * n_tasks * entry_bytes))
        band_first_columns, band_of_column =
            sparse_relayout_bands(colptr, max_band_entries, 1 << min(band_column_bits, 62))
        n_bands = length(band_first_columns) - 1

        positions = Matrix{Int}(undef, n_bands, n_tasks)
        max_band_entries_per_chunk = zeros(Int, n_tasks)
        @inbounds for band_index in 1:n_bands
            band_columns = band_first_columns[band_index]:(band_first_columns[band_index + 1] - 1)
            position = colptr[first(band_columns)]
            for chunk_index in 1:n_tasks
                positions[band_index, chunk_index] = position
                n_band_entries = sum(view(n_entries_per_row_per_chunk, band_columns, chunk_index))
                max_band_entries_per_chunk[chunk_index] = max(max_band_entries_per_chunk[chunk_index], n_band_entries)
                position += n_band_entries
            end
        end

        # A buffer never holds more than the entries of its chunk in its band, so small data allocates by its size.
        budget_buffer_entries = max(1, div(budget_bytes, n_tasks * n_bands * entry_bytes))
        parallel_loop_wo_rng(1:n_tasks; name = "relayout.fill_bands") do chunk_index
            fill_sparse_relayout_bands!(
                destination,
                column_reader_per_worker[current_worker_id(chunk_index, n_tasks)],
                chunks[chunk_index],
                band_first_columns,
                band_of_column,
                view(positions, :, chunk_index),
                row_bits,
                max(1, min(budget_buffer_entries, max_band_entries_per_chunk[chunk_index])),
            )
            return nothing
        end

        max_band_width = maximum(diff(band_first_columns))
        max_entries_in_band = maximum(diff(colptr[band_first_columns]))
        next_band_index = Atomic{Int}(1)
        # Each task allocates the scratch of a band, so there are no more tasks than bands.
        parallel_loop_wo_rng(1:min(n_tasks, n_bands); name = "relayout.sort_bands") do _
            sort_sparse_relayout_bands!(
                destination,
                colptr,
                band_first_columns,
                next_band_index,
                row_bits,
                min(max_entries_in_band, max_band_entries),
                max_band_width,
            )
            return nothing
        end
        return nothing
    end

    return true
end

# Split the relayout destination columns into bands. A band has at most `max_band_entries` entries (unless it is a
# single column), and at most `max_band_columns` columns. Returns the first column of each band (followed by one past
# the last column), and the band of each column.
function sparse_relayout_bands(
    colptr::AbstractVector{Int},
    max_band_entries::Integer,
    max_band_columns::Integer,
)::Tuple{Vector{Int}, Vector{Int32}}
    n_columns = length(colptr) - 1
    band_first_columns = Int[]
    band_of_column = Vector{Int32}(undef, n_columns)
    first_column = 1
    while first_column <= n_columns
        last_column = first_column
        while last_column < n_columns &&
              last_column - first_column + 1 < max_band_columns &&
              colptr[last_column + 2] - colptr[first_column] <= max_band_entries
            last_column += 1
        end
        push!(band_first_columns, first_column)
        band_of_column[first_column:last_column] .= length(band_first_columns)
        first_column = last_column + 1
    end
    push!(band_first_columns, n_columns + 1)
    return (band_first_columns, band_of_column)
end

# Pass 1 of a sparse relayout. Count the entries of each `source` row in the `source_columns`, which are read through
# the `column_reader`.
function count_sparse_relayout_chunk!(
    n_entries_per_row::AbstractVector{Int},
    column_reader::ColumnReader,
    source_columns::UnitRange{Int},
)::Nothing
    for source_column in source_columns
        @inbounds for source_row in SparseArrays.nonzeroinds(read_column(column_reader, source_column))
            n_entries_per_row[source_row] += 1
        end
    end
    return nothing
end

# Pass 2 of a sparse relayout. Append the entries of the `source_columns`, which are read through the `column_reader`,
# to their bands in the `destination`, starting at the `positions` of this chunk in each band. Each entry is buffered
# with a packed index of its column in the band and its row, and the buffers are written when full.
function fill_sparse_relayout_bands!(
    destination::SparseMatrixCSC{Td, Id},
    column_reader::ColumnReader,
    source_columns::UnitRange{Int},
    band_first_columns::Vector{Int},
    band_of_column::Vector{Int32},
    positions::AbstractVector{Int},
    row_bits::Int,
    buffer_entries::Int,
)::Nothing where {Td, Id}
    n_bands = length(band_first_columns) - 1
    indices_buffers = Matrix{Id}(undef, buffer_entries, n_bands)
    values_buffers = Matrix{Td}(undef, buffer_entries, n_bands)
    n_buffered_entries = zeros(Int, n_bands)

    for source_column in source_columns
        column = read_column(column_reader, source_column)
        column_rows = SparseArrays.nonzeroinds(column)
        column_values = nonzeros(column)
        packed_row = Id(source_column - 1)
        @inbounds for entry_index in eachindex(column_rows)
            destination_column = column_rows[entry_index]
            band_index = band_of_column[destination_column]
            n_buffered = n_buffered_entries[band_index] + 1
            packed_column = Id(destination_column - band_first_columns[band_index]) << row_bits
            indices_buffers[n_buffered, band_index] = packed_column | packed_row
            values_buffers[n_buffered, band_index] = column_values[entry_index]
            if n_buffered == buffer_entries
                write_sparse_relayout_buffer!(
                    destination,
                    indices_buffers,
                    values_buffers,
                    band_index,
                    n_buffered,
                    positions,
                )
                n_buffered = 0
            end
            n_buffered_entries[band_index] = n_buffered
        end
    end

    for band_index in 1:n_bands
        write_sparse_relayout_buffer!(
            destination,
            indices_buffers,
            values_buffers,
            band_index,
            n_buffered_entries[band_index],
            positions,
        )
    end
    return nothing
end

# Write the first `n_buffered` entries of a band's buffers to the `destination` at the band's position, and advance it.
@inline function write_sparse_relayout_buffer!(
    destination::SparseMatrixCSC,
    indices_buffers::Matrix,
    values_buffers::Matrix,
    band_index::Integer,
    n_buffered::Integer,
    positions::AbstractVector{Int},
)::Nothing
    if n_buffered > 0
        first_buffered = (band_index - 1) * size(indices_buffers, 1) + 1
        copyto!(destination.rowval, positions[band_index], indices_buffers, first_buffered, n_buffered)
        copyto!(destination.nzval, positions[band_index], values_buffers, first_buffered, n_buffered)
        positions[band_index] += n_buffered
    end
    return nothing
end

# Pass 3 of a sparse relayout. Take the next band until there are none left. Sort the entries of each band by their
# column in the band, keeping the order of the rows in each column, and unpack the rows from the packed indices. A band
# of a single column needs no sorting, so it is unpacked in pieces, and may be larger than `max_band_entries`.
function sort_sparse_relayout_bands!(
    destination::SparseMatrixCSC{Td, Id},
    colptr::Vector{Int},
    band_first_columns::Vector{Int},
    next_band_index::Atomic{Int},
    row_bits::Int,
    max_band_entries::Int,
    max_band_width::Int,
)::Nothing where {Td, Id}
    n_bands = length(band_first_columns) - 1
    destination_rowval = destination.rowval
    destination_nzval = destination.nzval
    row_mask = (one(Id) << row_bits) - one(Id)
    packed_indices = Vector{Id}(undef, max_band_entries)
    band_values = Vector{Td}(undef, max_band_entries)
    sorted_rows = Vector{Id}(undef, max_band_entries)
    sorted_values = Vector{Td}(undef, max_band_entries)
    next_positions = Vector{Int}(undef, max_band_width)

    while true
        band_index = atomic_add!(next_band_index, 1)
        if band_index > n_bands
            return nothing
        end
        first_column = band_first_columns[band_index]
        band_width = band_first_columns[band_index + 1] - first_column
        first_position = colptr[first_column]
        n_band_entries = colptr[first_column + band_width] - first_position

        if band_width == 1
            for first_piece_offset in 0:max_band_entries:(n_band_entries - 1)
                n_piece_entries = min(max_band_entries, n_band_entries - first_piece_offset)
                copyto!(packed_indices, 1, destination_rowval, first_position + first_piece_offset, n_piece_entries)
                @inbounds for entry_index in 1:n_piece_entries
                    packed_indices[entry_index] = (packed_indices[entry_index] & row_mask) + one(Id)
                end
                copyto!(destination_rowval, first_position + first_piece_offset, packed_indices, 1, n_piece_entries)
            end

        elseif n_band_entries > 0
            copyto!(packed_indices, 1, destination_rowval, first_position, n_band_entries)
            copyto!(band_values, 1, destination_nzval, first_position, n_band_entries)
            @inbounds for band_column in 1:band_width
                next_positions[band_column] = colptr[first_column + band_column - 1] - first_position + 1
            end
            @inbounds for entry_index in 1:n_band_entries
                packed_index = packed_indices[entry_index]
                band_column = Int(packed_index >> row_bits) + 1
                sorted_index = next_positions[band_column]
                next_positions[band_column] = sorted_index + 1
                sorted_rows[sorted_index] = (packed_index & row_mask) + one(Id)
                sorted_values[sorted_index] = band_values[entry_index]
            end
            copyto!(destination_rowval, first_position, sorted_rows, 1, n_band_entries)
            copyto!(destination_nzval, first_position, sorted_values, 1, n_band_entries)
        end
    end
end

# Relayout the large dense `source` into the `destination` in bands of the `destination` columns, which are the `source`
# rows. Pass 1 leaves each band's region holding the band's `source` rows, and pass 2 transposes each band in memory.
# Returns whether this was done; if not, use `transpose!` instead.
function dense_relayout_by_bands!(destination::DenseMatrix{Td}, source::AbstractMatrix)::Bool where {Td}
    n_destination_rows, n_destination_columns = size(destination)
    @assert size(source) == (n_destination_columns, n_destination_rows)
    # A reference for an element type that isn't a bits type (e.g. `String`).
    element_bytes = Base.elsize(destination)
    data_bytes = length(destination) * element_bytes
    if !is_relayout_by_bands(data_bytes)
        return false
    end

    n_budget_tasks, budget_bytes = relayout_tasks_and_budget(data_bytes)
    # A task for each chunk, so there are no more tasks than `destination` rows.
    chunks = relayout_chunks(0:n_destination_rows, n_budget_tasks)
    n_tasks = length(chunks)
    column_bytes = n_destination_rows * element_bytes
    band_width = max(1, div(budget_bytes, 2 * n_tasks * column_bytes))
    n_bands = cld(n_destination_columns, band_width)
    buffer_rows = max(1, div(budget_bytes, n_tasks * n_bands * band_width * element_bytes))
    destination_values = vec(destination)

    with_column_reader_per_worker(source; n_positions = n_tasks) do column_reader_per_worker
        parallel_loop_wo_rng(1:n_tasks; name = "relayout.fill_bands") do chunk_index
            fill_dense_relayout_bands!(
                destination_values,
                column_reader_per_worker[current_worker_id(chunk_index, n_tasks)],
                size(source, 1),
                chunks[chunk_index],
                band_width,
                buffer_rows,
            )
            return nothing
        end
        return nothing
    end

    # A band of a single column is already in place. Each task allocates the scratch of a band, so there are no more
    # tasks than bands.
    if band_width > 1
        next_band_index = Atomic{Int}(1)
        parallel_loop_wo_rng(1:min(n_tasks, n_bands); name = "relayout.transpose_bands") do _
            transpose_dense_relayout_bands!(
                destination_values,
                n_destination_rows,
                n_destination_columns,
                band_width,
                next_band_index,
            )
            return nothing
        end
    end

    return true
end

# Pass 1 of a dense relayout. Append the band slices of the `destination_rows` (which are `source` columns, read through
# the `column_reader`) to their bands in the `destination_values`. Each band's region ends up holding the band's
# `source` rows, in column-major order. The slices are buffered, and the buffers are written when they hold
# `buffer_rows` rows.
function fill_dense_relayout_bands!(
    destination_values::AbstractVector{Td},
    column_reader::ColumnReader,
    n_destination_columns::Int,
    destination_rows::UnitRange{Int},
    band_width::Int,
    buffer_rows::Int,
)::Nothing where {Td}
    n_destination_rows = div(length(destination_values), n_destination_columns)
    n_bands = cld(n_destination_columns, band_width)
    buffers = Vector{Td}[Vector{Td}(undef, band_width * buffer_rows) for _ in 1:n_bands]
    n_buffered_rows = 0

    for destination_row in destination_rows
        n_buffered_rows += 1
        source_column = read_column(column_reader, destination_row)
        for band_index in 1:n_bands
            first_column = (band_index - 1) * band_width + 1
            last_column = min(first_column + band_width - 1, n_destination_columns)
            n_band_columns = last_column - first_column + 1
            copyto!(
                buffers[band_index],
                (n_buffered_rows - 1) * n_band_columns + 1,
                view(source_column, first_column:last_column),
                1,
                n_band_columns,
            )
        end

        if n_buffered_rows == buffer_rows || destination_row == last(destination_rows)
            first_buffered_row = destination_row - n_buffered_rows + 1
            for band_index in 1:n_bands
                first_column = (band_index - 1) * band_width + 1
                n_band_columns = min(band_width, n_destination_columns - first_column + 1)
                position = (first_column - 1) * n_destination_rows + (first_buffered_row - 1) * n_band_columns + 1
                copyto!(destination_values, position, buffers[band_index], 1, n_band_columns * n_buffered_rows)
            end
            n_buffered_rows = 0
        end
    end
    return nothing
end

# Pass 2 of a dense relayout. Take the next band until there are none left, and transpose it in memory. A band of a
# single column is already in place.
function transpose_dense_relayout_bands!(
    destination_values::AbstractVector{Td},
    n_destination_rows::Int,
    n_destination_columns::Int,
    band_width::Int,
    next_band_index::Atomic{Int},
)::Nothing where {Td}
    n_bands = cld(n_destination_columns, band_width)
    band_values = Vector{Td}(undef, band_width * n_destination_rows)
    transposed_values = Vector{Td}(undef, band_width * n_destination_rows)

    while true
        band_index = atomic_add!(next_band_index, 1)
        if band_index > n_bands
            return nothing
        end
        first_column = (band_index - 1) * band_width + 1
        n_band_columns = min(band_width, n_destination_columns - first_column + 1)
        if n_band_columns > 1
            n_band_values = n_band_columns * n_destination_rows
            position = (first_column - 1) * n_destination_rows + 1
            copyto!(band_values, 1, destination_values, position, n_band_values)
            transpose_values!(
                reshape(view(transposed_values, 1:n_band_values), n_destination_rows, n_band_columns),
                reshape(view(band_values, 1:n_band_values), n_band_columns, n_destination_rows),
            )
            copyto!(destination_values, position, transposed_values, 1, n_band_values)
        end
    end
end

end
