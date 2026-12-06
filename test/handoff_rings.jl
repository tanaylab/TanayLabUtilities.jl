# The size in bytes of a Linux `cpu_set_t`, which holds 1024 CPUs.
const CPU_SET_BYTES = 128

# The CPUs the calling thread may run on, as a Linux `cpu_set_t`.
function thread_cpu_set()::Vector{UInt8}
    cpu_set = zeros(UInt8, CPU_SET_BYTES)
    status = ccall(:sched_getaffinity, Cint, (Cint, Csize_t, Ptr{UInt8}), 0, CPU_SET_BYTES, cpu_set)
    systemerror("sched_getaffinity", status != 0)
    return cpu_set
end

# Restrict the calling thread to the CPUs of the `cpu_set`.
function set_thread_cpu_set(cpu_set::Vector{UInt8})::Nothing
    status = ccall(:sched_setaffinity, Cint, (Cint, Csize_t, Ptr{UInt8}), 0, CPU_SET_BYTES, cpu_set)
    systemerror("sched_setaffinity", status != 0)
    return nothing
end

# Apply the `action` on the calling thread and on each thread of the default pool.
function on_every_thread(action::Function)::Nothing
    action()
    Threads.@threads :static for _ in 1:Threads.nthreads(:default)
        action()
    end
    return nothing
end

nested_test("handoff_rings") do
    nested_test("hands values in order around the ring") do
        # A capacity of 3 gives 4 slots, so the later rounds wrap around the ring.
        ring = HandoffRing{Int}(3)
        for round_index in 1:5
            for value_index in 1:3
                put!(ring, 10 * round_index + value_index)
            end
            @test [take!(ring) for _ in 1:3] == [10 * round_index + value_index for value_index in 1:3]
        end
    end

    nested_test("hands values in order between threads") do
        n_values = 1_000_000
        ring = HandoffRing{Int}(16)
        producer = Threads.@spawn begin
            for value in 1:n_values
                put!(ring, value)
            end
        end
        @test [take!(ring) for _ in 1:n_values] == collect(1:n_values)
        return wait(producer)
    end

    nested_test("hands values between threads that share one CPU") do
        # Each waiter must give the CPU to the other thread. Otherwise each handoff waits until the OS preempts it.
        cpu_set = thread_cpu_set()
        byte_index = findfirst(!iszero, cpu_set)
        one_cpu_set = zeros(UInt8, CPU_SET_BYTES)
        one_cpu_set[byte_index] = UInt8(1) << trailing_zeros(cpu_set[byte_index])

        cpu_set_per_thread = Vector{Vector{UInt8}}(undef, Threads.maxthreadid())
        on_every_thread() do
            cpu_set_per_thread[Threads.threadid()] = thread_cpu_set()
            set_thread_cpu_set(one_cpu_set)
            return nothing
        end

        try
            n_round_trips = 100
            ping = HandoffRing{Int}(1)
            pong = HandoffRing{Int}(1)
            partner = Threads.@spawn for _ in 1:n_round_trips
                put!(pong, take!(ping) + 1)
            end
            returned_values = Vector{Int}(undef, n_round_trips)
            elapsed = @elapsed for value in 1:n_round_trips
                put!(ping, value)
                returned_values[value] = take!(pong)
            end
            wait(partner)
            @test returned_values == collect(2:(n_round_trips + 1))
            @test elapsed < 1
        finally
            on_every_thread() do
                set_thread_cpu_set(cpu_set_per_thread[Threads.threadid()])
                return nothing
            end
        end
    end

    nested_test("take! waits for a put!") do
        ring = HandoffRing{Int}(4)
        consumer = Threads.@spawn take!(ring)
        sleep(0.05)
        @test !istaskdone(consumer)
        put!(ring, 7)
        @test fetch(consumer) == 7
    end

    nested_test("put! waits for a take!") do
        ring = HandoffRing{Int}(1)
        put!(ring, 1)
        producer = Threads.@spawn put!(ring, 2)
        sleep(0.05)
        @test !istaskdone(producer)
        @test take!(ring) == 1
        wait(producer)
        @test take!(ring) == 2
    end

    nested_test("fail! releases a waiting take!") do
        ring = HandoffRing{Int}(4)
        consumer = Threads.@spawn take!(ring)
        sleep(0.05)
        fail!(ring)
        @test_throws TaskFailedException fetch(consumer)
        @test_throws "the handoff ring has failed" put!(ring, 1)
    end

    nested_test("fail! releases a waiting put!") do
        ring = HandoffRing{Int}(1)
        put!(ring, 1)
        producer = Threads.@spawn put!(ring, 2)
        sleep(0.05)
        fail!(ring)
        @test_throws TaskFailedException fetch(producer)
        @test_throws "the handoff ring has failed" take!(ring)
    end
end
