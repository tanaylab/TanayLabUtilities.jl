"""
Read-oriented (reentrant) read-write locks.
"""
module MostlyReadWriteLocks

export MostlyReadWriteLock

using Base.Threads
using ConcurrentUtils

import Base.AbstractLock

using ..FlameTime
using ..Types

"""
    mutable struct MostlyReadWriteLock <: AbstractLock ... end

Drop-in replacement for `ConcurrentUtils.ReadWriteLock` which is optimized to be more efficient for many fast readers
and rare slow writers. That is, code assumes that read locks are common and are held for a short time (in particular,
spinning waiting for readers to release their lock is sensible) while write locks are uncommon and held for a long time
(that is, waiting for a writer to release its lock via a proper mutex and a context switch is sensible).
"""
mutable struct MostlyReadWriteLock <: AbstractLock
    readers::Atomic{Int}
    writer_active::Atomic{Bool}
    writers_waiting::Atomic{Int}
    write_mutex::ReentrantLock

    MostlyReadWriteLock() = new(Atomic{Int}(0), Atomic{Bool}(false), Atomic{Int}(0), ReentrantLock())
end

const MAX_SPINS = 100
const PAUSE_CYCLES = 10

@inline function cpu_pause()::Nothing
    # x86 PAUSE instruction equivalent
    ccall(:jl_cpu_pause, Cvoid, ())
    return nothing
end

# Wait until `is_done()` returns `true`. This spins for a while first, which suits a short wait. Between rounds of
# spinning, it yields to other tasks, and then gives the CPU to other threads. The thread that will make `is_done()`
# true may be waiting for this CPU.
function wait_until(is_done::Function)::Nothing
    spins = 0
    while !is_done()
        if spins < MAX_SPINS
            spins += 1
            for _ in 1:PAUSE_CYCLES
                cpu_pause()
            end
            GC.safepoint()
        else
            yield()
            ccall(:sched_yield, Cint, ())
            spins = 0
        end
    end
    return nothing
end

function Base.lock(lock::MostlyReadWriteLock)::Nothing
    atomic_add!(lock.writers_waiting, 1)

    flame_timed("ReentrantLock.lock") do
        return Base.lock(lock.write_mutex)  # NOLINT
    end

    atomic_sub!(lock.writers_waiting, 1)
    lock.writer_active[] = true

    wait_until() do
        return lock.readers[] == 0
    end

    return nothing
end

function Base.unlock(lock::MostlyReadWriteLock)::Nothing
    lock.writer_active[] = false
    flame_timed("ReentrantLock.unlock") do
        return Base.unlock(lock.write_mutex)
    end
    return nothing
end

function Base.trylock(lock::MostlyReadWriteLock)::Bool
    if lock.readers[] > 0
        return false
    end

    if !trylock(lock.write_mutex)
        return false
    end

    # As in `lock`, the writer is active before the readers are checked. A reader that entered after the first check is
    # then either counted here, or sees the active writer and backs off.
    lock.writer_active[] = true
    if lock.readers[] > 0
        lock.writer_active[] = false  # UNTESTED
        Base.unlock(lock.write_mutex)  # UNTESTED
        return false  # UNTESTED
    end

    return true
end

function Base.lock(action::Function, lock::MostlyReadWriteLock)::Any
    Base.lock(lock)  # NOLINT
    try
        return action()
    finally
        Base.unlock(lock)
    end
end

function ConcurrentUtils.lock_read(lock::MostlyReadWriteLock)::Nothing
    while lock.writers_waiting[] > 0 || lock.writer_active[]
        yield()  # UNTESTED
    end

    atomic_add!(lock.readers, 1)

    while lock.writer_active[]
        atomic_sub!(lock.readers, 1)  # UNTESTED

        while lock.writer_active[] || lock.writers_waiting[] > 0  # UNTESTED
            yield()  # UNTESTED
        end

        atomic_add!(lock.readers, 1)  # UNTESTED
    end

    return nothing
end

function ConcurrentUtils.lock_read(action::Function, lock::MostlyReadWriteLock)::Any
    lock_read(lock)
    try
        return action()
    finally
        unlock_read(lock)
    end
end

function ConcurrentUtils.trylock_read(lock::MostlyReadWriteLock)::Bool
    if lock.writer_active[] || lock.writers_waiting[] > 0
        return false
    end

    atomic_add!(lock.readers, 1)

    if lock.writer_active[]
        atomic_sub!(lock.readers, 1)  # UNTESTED
        return false  # UNTESTED
    end

    return true
end

function ConcurrentUtils.trylock_read(action::Function, lock::MostlyReadWriteLock)::Maybe{Some{Any}}
    if trylock_read(lock)
        try
            return Some(action())
        finally
            unlock_read(lock)
        end
    else
        return nothing
    end
end

function ConcurrentUtils.unlock_read(lock::MostlyReadWriteLock)::Nothing
    atomic_sub!(lock.readers, 1)
    return nothing
end

end
