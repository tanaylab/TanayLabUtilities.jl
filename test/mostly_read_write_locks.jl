nested_test("mostly_read_write_locks") do
    nested_test("trylock succeeds only when there is no reader") do
        lock = MostlyReadWriteLock()
        @test trylock(lock)
        unlock(lock)

        ConcurrentUtils.lock_read(lock)
        @test !trylock(lock)
        return ConcurrentUtils.unlock_read(lock)
    end

    nested_test("trylock fails while another task holds the lock") do
        lock = MostlyReadWriteLock()
        Base.lock(lock)
        @test !fetch(Threads.@spawn trylock(lock))
        return unlock(lock)
    end

    nested_test("trylock_read succeeds only when there is no writer") do
        lock = MostlyReadWriteLock()
        @test ConcurrentUtils.trylock_read(lock)
        ConcurrentUtils.unlock_read(lock)
        @test ConcurrentUtils.trylock_read(() -> 1, lock) == Some(1)

        Base.lock(lock)
        @test !ConcurrentUtils.trylock_read(lock)
        @test ConcurrentUtils.trylock_read(() -> 1, lock) === nothing
        return unlock(lock)
    end
end
