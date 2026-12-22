nested_test("global_weak_cache") do
    path = joinpath(mktempdir(), "data")
    write(path, "first")
    first = get_through_global_weak_cache(path, :test) do _
        return [1]
    end

    nested_test("same file") do
        @test get_through_global_weak_cache(path, :test) do _
            return [2]
        end === first
    end

    # The new file exists while the old one does, so it has another inode.
    nested_test("replaced file") do
        new_path = path * ".new"
        write(new_path, "second")
        mv(new_path, path; force = true)
        @test get_through_global_weak_cache(path, :test) do _
            return [2]
        end == [2]
    end

    # A getter which creates the file is reused, though the file did not exist before it ran.
    nested_test("created file") do
        created_path = path * ".created"
        created = get_through_global_weak_cache(created_path, :test) do _
            write(created_path, "created")
            return [3]
        end
        @test get_through_global_weak_cache(created_path, :test) do _
            return [4]
        end === created
    end

    # Each getter waits until the other one runs, so they time out unless they run at the same time.
    nested_test("other keys in parallel") do
        is_running_per_key = [Threads.Atomic{Bool}(false), Threads.Atomic{Bool}(false)]
        tasks = [Threads.@spawn get_through_global_weak_cache(path, (:parallel, key_index)) do _
            is_running_per_key[key_index][] = true
            is_other_running = is_running_per_key[3 - key_index]
            return [timedwait(() -> is_other_running[], 10.0)]
        end for key_index in 1:2]
        @test fetch.(tasks) == [[:ok], [:ok]]
    end

    nested_test("same key once") do
        is_released = Threads.Event()
        n_calls = Threads.Atomic{Int}(0)
        first_task = Threads.@spawn get_through_global_weak_cache(path, :once) do _
            Threads.atomic_add!(n_calls, 1)
            wait(is_released)
            return [5]
        end
        @test timedwait(() -> n_calls[] == 1, 10.0) === :ok
        second_task = Threads.@spawn get_through_global_weak_cache(path, :once) do _
            Threads.atomic_add!(n_calls, 1)
            return [6]
        end
        # Give the second task time to wait for the first getter.
        sleep(0.1)
        notify(is_released)
        first = fetch(first_task)
        @test first == [5]
        @test fetch(second_task) === first
        @test n_calls[] == 1
    end

    nested_test("failed getter") do
        is_released = Threads.Event()
        is_running = Threads.Atomic{Bool}(false)
        first_task = Threads.@spawn get_through_global_weak_cache(path, :failed) do _
            is_running[] = true
            wait(is_released)
            return error("failed getter")
        end
        @test timedwait(() -> is_running[], 10.0) === :ok
        second_task = Threads.@spawn get_through_global_weak_cache(path, :failed) do _
            return [7]
        end
        # Give the second task time to wait for the first getter.
        sleep(0.1)
        notify(is_released)
        @test_throws "failed getter" fetch(first_task)
        @test fetch(second_task) == [7]
    end

    nested_test("own key") do
        @test_throws AssertionError get_through_global_weak_cache(path, :own) do _
            return get_through_global_weak_cache(path, :own) do _
                return [8]
            end
        end
    end
end
