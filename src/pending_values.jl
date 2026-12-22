"""
Compute the value of a cache entry once, with no lock held. While a task computes the value, the cache holds a
[`PendingValue`](@ref) in the entry. Tasks that want the same entry wait for it. Tasks that want other entries go on.

A cache using this protocol does the following:

 1. Under its lock, it looks the key up. If it finds a [`PendingValue`](@ref), it releases the lock, waits for it using
    [`wait_for_pending_value`](@ref), and then looks the key up again. If the computation failed, it finds no entry, and
    computes the value itself. If it finds no entry, it puts a new [`PendingValue`](@ref) there.
 2. It releases its lock, and computes the value using [`compute_pending_value!`](@ref). This stores the value in the
    entry, or deletes the entry if the computation fails, and then releases the waiting tasks.
"""
module PendingValues

export PendingValue
export compute_pending_value!
export wait_for_pending_value

"""
    PendingValue()

The value of a cache entry while the current task computes it.
"""
struct PendingValue
    computing_task::Task
    is_done::Threads.Atomic{Bool}
    done_event::Threads.Event
end

function PendingValue()::PendingValue
    return PendingValue(current_task(), Threads.Atomic{Bool}(false), Threads.Event())
end

# How many times a waiter checks a pending value before it blocks. This avoids a context switch when the computation is
# about to finish.
const PENDING_VALUE_SPIN_COUNT = 1000

"""
    wait_for_pending_value(pending_value::PendingValue)::Nothing

Wait until the computation of the `pending_value` is done. The current task must not be the one computing it. That would
happen if the computation asked for its own entry, and would wait forever.
"""
function wait_for_pending_value(pending_value::PendingValue)::Nothing
    @assert pending_value.computing_task !== current_task()
    for _ in 1:PENDING_VALUE_SPIN_COUNT
        if pending_value.is_done[]
            return nothing  # FLAKY TESTED
        end
        ccall(:jl_cpu_pause, Cvoid, ())
    end
    wait(pending_value.done_event)
    return nothing
end

"""
    compute_pending_value!(
        compute::Function,
        pending_value::PendingValue;
        store::Function,
        discard::Function,
    )::Any

Compute the value of the entry holding the `pending_value`, and return it. This calls `compute()` to get the value, and
then `store(value)` to put it in the entry. If either fails, it calls `discard()` to delete the entry, and rethrows the
error. Either way, it then releases the tasks waiting for the `pending_value`. The cache's lock must not be held when
calling this. Both `store` and `discard` take it for themselves.
"""
function compute_pending_value!(compute::Function, pending_value::PendingValue; store::Function, discard::Function)::Any
    @assert pending_value.computing_task === current_task()
    try
        value = compute()
        store(value)
        return value
    catch
        discard()
        rethrow()
    finally
        pending_value.is_done[] = true
        notify(pending_value.done_event)
    end
end

end  # module
