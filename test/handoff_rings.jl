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
