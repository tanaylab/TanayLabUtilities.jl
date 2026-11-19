"""
Hand a sequence of values from one task to another through a bounded ring, without taking a lock.
"""
module HandoffRings

export HandoffRing
export fail!

import ..MostlyReadWriteLocks.wait_until

# One side of a ring: the number of values it handed through the ring, and its last copy of the other side's number.
# Only this side writes them. The padding puts each side on its own cache lines, so the two sides don't contend for
# them.
mutable struct HandoffSide
    @atomic n_handed::UInt64  # NOLINT
    known_n_other_handed::UInt64
    padding::NTuple{6, UInt64}
end

function HandoffSide()::HandoffSide
    return HandoffSide(UInt64(0), UInt64(0), ntuple(_ -> UInt64(0), 6))
end

"""
    HandoffRing{T}(capacity::Integer)

A bounded ring that hands values of type `T` from one producer task to one consumer task, in order. The producer calls
`put!` and the consumer calls `take!`. A `put!` into a full ring waits, and so does a `take!` from an empty ring. The
ring holds at least `capacity` values.

Each side writes only its own number of handed values. It reads the other side's number only when its last copy of it
shows the ring is full (for the producer) or empty (for the consumer). So a consumer that falls behind takes all the
values that are ready after reading the producer's number once.

!!! note

    Only one task may `put!` into a ring, and only one task may `take!` from it.
"""
mutable struct HandoffRing{T}
    const slots::Vector{T}
    const mask::UInt64
    const producer::HandoffSide
    const consumer::HandoffSide
    @atomic has_failed::Bool  # NOLINT
end

function HandoffRing{T}(capacity::Integer) where {T}
    @assert capacity > 0
    n_slots = nextpow(2, Int(capacity))
    return HandoffRing{T}(Vector{T}(undef, n_slots), UInt64(n_slots - 1), HandoffSide(), HandoffSide(), false)
end

# Hand the `value` to the consumer of the `ring`. Wait while the `ring` is full. Throw if the `ring` has failed.
function Base.put!(ring::HandoffRing, value)::Nothing
    producer = ring.producer
    n_put = @atomic :monotonic producer.n_handed  # NOLINT
    n_slots = ring.mask + 1
    if n_put - producer.known_n_other_handed == n_slots
        wait_until() do
            producer.known_n_other_handed = @atomic :acquire ring.consumer.n_handed  # NOLINT
            return n_put - producer.known_n_other_handed < n_slots || @atomic :acquire ring.has_failed  # NOLINT
        end
    end
    check_has_not_failed(ring)
    @inbounds ring.slots[(n_put & ring.mask) + 1] = value
    @atomic :release producer.n_handed = n_put + 1  # NOLINT
    return nothing
end

# Take the next value the producer of the `ring` handed. Wait while the `ring` is empty. Throw if the `ring` has failed.
function Base.take!(ring::HandoffRing{T})::T where {T}
    consumer = ring.consumer
    n_taken = @atomic :monotonic consumer.n_handed  # NOLINT
    if consumer.known_n_other_handed == n_taken
        wait_until() do
            consumer.known_n_other_handed = @atomic :acquire ring.producer.n_handed  # NOLINT
            return consumer.known_n_other_handed != n_taken || @atomic :acquire ring.has_failed  # NOLINT
        end
    end
    check_has_not_failed(ring)
    value = @inbounds ring.slots[(n_taken & ring.mask) + 1]
    @atomic :release consumer.n_handed = n_taken + 1  # NOLINT
    return value
end

"""
    fail!(ring::HandoffRing)::Nothing

Mark the `ring` as failed, e.g., when its producer or its consumer throws. Every waiting and later `put!` and `take!` of
the `ring` then throws, so the other side doesn't wait forever.
"""
function fail!(ring::HandoffRing)::Nothing
    @atomic :release ring.has_failed = true  # NOLINT
    return nothing
end

# Throw if the `ring` has failed.
function check_has_not_failed(ring::HandoffRing)::Nothing
    if @atomic :acquire ring.has_failed  # NOLINT
        error("the handoff ring has failed")
    end
    return nothing
end

end  # module
