# A progress meter that counts how many times it was advanced.
mutable struct CountingProgress <: ProgressMeter.AbstractProgress
    counter::Int
    n_advances::Int
    lock::ReentrantLock
end

CountingProgress() = CountingProgress(0, 0, ReentrantLock())

function ProgressMeter.next!(progress::CountingProgress; step::Integer = 1)::Nothing
    lock(progress.lock) do
        progress.counter += step
        progress.n_advances += 1
        return nothing
    end
    return nothing
end

function ProgressMeter.update!(progress::CountingProgress, counter::Integer; force::Bool = false)::Nothing  # NOLINT
    progress.counter = counter
    return nothing
end

nested_test("parallel_loops") do
    nested_test("weights derives heaviest-first order and validates inputs") do
        weights = [3, 1, 5, 2, 4]
        # `:serial` deterministically iterates in derived order, so we observe the dispatch sequence.
        visits = Int[]
        parallel_loop_wo_rng(1:5; weights, policy = :serial) do index
            return push!(visits, index)
        end
        @test visits == sortperm(weights; rev = true)
        # Length mismatch on weights.
        @test_throws AssertionError parallel_loop_wo_rng(_ -> nothing, 1:5; weights = [1, 2, 3])
    end

    nested_test("explicit order kwarg is validated and respected") do
        explicit_order = [5, 4, 3, 2, 1]
        visits = Int[]
        parallel_loop_wo_rng(1:5; order = copy(explicit_order), policy = :serial) do index
            return push!(visits, index)
        end
        @test visits == explicit_order
        # Length mismatch on order.
        @test_throws AssertionError parallel_loop_wo_rng(_ -> nothing, 1:5; order = [1, 2, 3])
        # A single position has nothing to balance under `:static`.
        single_order = [1]
        parallel_loop_wo_rng(1:1; order = single_order, policy = :static) do _
            return nothing
        end
        @test single_order == [1]
    end

    nested_test(":greedy_sticky degrades to :static when work fits in one chunk") do
        # With fewer items than `nthreads()`, `:greedy_sticky` runs as `:static`.
        n_items = max(1, div(Threads.nthreads(), 2))
        results = zeros(Int, n_items)
        parallel_loop_wo_rng(1:n_items; policy = :greedy_sticky) do index
            results[index] = index
            return nothing
        end
        @test results == collect(1:n_items)
    end

    nested_test("is_in_parallel_loop is true inside a loop") do
        @test !is_in_parallel_loop()
        n_items = 2 * Threads.nthreads()
        is_in_loop_per_item = fill(false, n_items)
        parallel_loop_wo_rng(1:n_items; policy = :static) do index
            is_in_loop_per_item[index] = is_in_parallel_loop()
            return nothing
        end
        @test all(is_in_loop_per_item)
        @test !is_in_parallel_loop()

        # With more threads, a loop with the `:serial` policy leaves the loops inside it on threads.
        is_in_serial_loop_per_item = fill(false, n_items)
        parallel_loop_wo_rng(1:n_items; policy = :serial) do index
            is_in_serial_loop_per_item[index] = is_in_parallel_loop()
            return nothing
        end
        @test is_in_serial_loop_per_item == fill(Threads.nthreads() == 1, n_items)
        @test !is_in_parallel_loop()
    end

    nested_test("max_concurrent_workers is the threads only at the top level") do
        @test max_concurrent_workers() == Threads.nthreads()

        n_items = 2 * Threads.nthreads()
        max_concurrent_workers_per_item = zeros(Int, n_items)
        parallel_loop_wo_rng(1:n_items) do index
            max_concurrent_workers_per_item[index] = max_concurrent_workers()
            return nothing
        end
        @test all(==(1), max_concurrent_workers_per_item)

        parallel_loop_wo_rng(1:n_items; policy = :serial) do index
            max_concurrent_workers_per_item[index] = max_concurrent_workers()
            return nothing
        end
        @test all(==(Threads.nthreads()), max_concurrent_workers_per_item)

        max_concurrent_workers_per_thread = zeros(Int, Threads.nthreads())
        Threads.@threads :static for thread_index in 1:Threads.nthreads()
            max_concurrent_workers_per_thread[thread_index] = max_concurrent_workers()
        end
        @test all(==(1), max_concurrent_workers_per_thread)
    end

    nested_test("worker ids") do
        @test N_TASK_THREADS == Threads.nthreads(:interactive) + Threads.nthreads(:default)
        @test N_TASK_THREADS <= Threads.maxthreadid()

        for n_positions in (1, N_TASK_THREADS, N_TASK_THREADS + 1, 10 * N_TASK_THREADS)
            @test max_worker_id(n_positions) == min(n_positions, N_TASK_THREADS)
            worker_id_per_position = zeros(Int, n_positions)
            parallel_loop_wo_rng(1:n_positions) do position
                worker_id_per_position[position] = current_worker_id(position, n_positions)
                return nothing
            end
            @test all(1 .<= worker_id_per_position .<= max_worker_id(n_positions))
            if n_positions <= N_TASK_THREADS
                @test worker_id_per_position == 1:n_positions
            end
        end

        @test_throws AssertionError current_worker_id(0, 3)
        @test_throws AssertionError current_worker_id(4, 3)
    end

    nested_test("a worker id is used by one task at a time") do
        if Threads.nthreads() > 1
            # The worker of position 1 takes the worker id of position 2 while the worker of position 2 holds it.
            is_held = Base.Event()
            is_taken = Base.Event()
            @test_throws "worker id: 2 is used by two tasks at once" parallel_loop_wo_rng(1:2) do position
                if position == 2
                    current_worker_id(2, 2)
                    notify(is_held)
                    wait(is_taken)
                else
                    wait(is_held)
                    try
                        current_worker_id(2, 2)
                    finally
                        notify(is_taken)
                    end
                end
                return nothing
            end
        end

        # The caller of a nested loop runs some of its positions, and keeps its own worker id across them.
        worker_id_per_position = zeros(Int, 2)
        parallel_loop_wo_rng(1:2; nesting = true) do position
            worker_id = current_worker_id(position, 2)
            parallel_loop_wo_rng(1:(10 * N_TASK_THREADS); nested = true) do nested_position
                current_worker_id(nested_position, 10 * N_TASK_THREADS)
                return nothing
            end
            @test current_worker_id(position, 2) == worker_id
            worker_id_per_position[position] = worker_id
            return nothing
        end
        # A serial loop (with one thread) runs all its positions as the single worker.
        @test worker_id_per_position == (Threads.nthreads() > 1 ? (1:2) : [1, 1])
    end

    nested_test("a worker id is held by one task while its body yields") do
        n_positions = 10 * N_TASK_THREADS
        function yielding_loop(worker_id_per_position::AbstractVector{<:Integer}, policy::Symbol)::Nothing
            parallel_loop_wo_rng(1:n_positions; policy) do position
                worker_id_per_position[position] = current_worker_id(position, n_positions)
                sleep(0.001)
                return nothing
            end
            return nothing
        end

        for policy in (:static, :greedy_sticky, :greedy, :dynamic)
            worker_id_per_position_per_loop = zeros(Int, n_positions, 5)
            yielding_loop(view(worker_id_per_position_per_loop, :, 5), policy)
            Threads.@threads :dynamic for loop_index in 1:4
                yielding_loop(view(worker_id_per_position_per_loop, :, loop_index), policy)
            end
            @test all(1 .<= worker_id_per_position_per_loop .<= max_worker_id(n_positions))
        end
    end

    nested_test("overlapping loops run BLAS at one thread and restore it") do
        if Threads.nthreads() > 1
            saved_blas_threads = BLAS.get_num_threads()
            BLAS.set_num_threads(2)
            try
                # The first loop ends while the second one runs. Only a non-static policy allows overlapping loops.
                is_first_running = Base.Event()
                is_second_running = Base.Event()
                is_first_done = Base.Event()
                blas_threads_in_second = Ref(0)
                first_loop = Threads.@spawn parallel_loop_wo_rng(1:2; policy = :dynamic) do position
                    if position == 1
                        notify(is_first_running)
                        wait(is_second_running)
                    end
                    return nothing
                end
                wait(is_first_running)
                second_loop = Threads.@spawn try
                    parallel_loop_wo_rng(1:2; policy = :dynamic) do position
                        if position == 1
                            notify(is_second_running)
                            wait(is_first_done)
                            blas_threads_in_second[] = BLAS.get_num_threads()
                        end
                        return nothing
                    end
                finally
                    notify(is_second_running)
                end
                wait(first_loop)
                notify(is_first_done)
                wait(second_loop)
                @test blas_threads_in_second[] == 1
                @test BLAS.get_num_threads() == 2
            finally
                BLAS.set_num_threads(saved_blas_threads)
            end
        end
    end

    nested_test("BLAS threads from the environment") do
        set_blas_threads_from_environment = TanayLabUtilities.ParallelLoops.set_blas_threads_from_environment
        saved_blas_threads = BLAS.get_num_threads()
        try
            BLAS.set_num_threads(2)
            @test_logs set_blas_threads_from_environment(Dict{String, String}())
            @test BLAS.get_num_threads() == 1

            BLAS.set_num_threads(2)
            @test_logs set_blas_threads_from_environment(Dict("OMP_NUM_THREADS" => "1"))
            @test BLAS.get_num_threads() == 2

            @test_logs (
                :warn,
                "Results are not reproducible because the environment variable: GOTO_NUM_THREADS is set to: 8",
            ) set_blas_threads_from_environment(Dict("GOTO_NUM_THREADS" => "8"))
            @test BLAS.get_num_threads() == 2
        finally
            BLAS.set_num_threads(saved_blas_threads)
        end
    end

    nested_test("a loop of one position runs in the caller") do
        caller_task = current_task()
        is_in_caller = Ref(false)
        is_in_loop = Ref(false)
        parallel_loop_wo_rng(1:1) do _
            is_in_caller[] = current_task() === caller_task
            is_in_loop[] = is_in_parallel_loop()
            return nothing
        end
        @test is_in_caller[]
        @test is_in_loop[]
        @test !is_in_parallel_loop()
        # It starts no workers.
        do_nothing = _ -> nothing
        parallel_loop_wo_rng(do_nothing, 1:1)
        @test @allocated(parallel_loop_wo_rng(do_nothing, 1:1)) < 1000
    end

    nested_test("a loop inside the caller's threaded loop runs under every policy") do
        for policy in (:static, :greedy_sticky, :greedy, :dynamic)
            product_per_outer_per_inner = zeros(Int, 2, 8)
            Threads.@threads :dynamic for outer_index in 1:2
                parallel_loop_wo_rng(1:8; policy) do inner_index
                    product_per_outer_per_inner[outer_index, inner_index] = outer_index * inner_index
                    return nothing
                end
            end
            @test product_per_outer_per_inner == [1:8 2:2:16]'
        end
    end

    nested_test("a nested loop is only in a loop that declares nesting") do
        @test_throws AssertionError parallel_loop_wo_rng(_ -> nothing, 1:2; nesting = true, nested = true)
        if Threads.nthreads() > 1
            failure = nothing
            try
                parallel_loop_wo_rng(1:2) do _
                    return parallel_loop_wo_rng(_ -> nothing, 1:2; nested = true)
                end
            catch exception
                failure = exception
            end
            @test failure !== nothing && contains(sprint(showerror, failure), "nesting")
        end
    end

    nested_test("debug progress exists only when its group is debugged") do
        withenv("JULIA_DEBUG" => "") do
            @test DebugProgress(3; group = :tlu_test) === nothing
            @test DebugProgressUnknown(; group = :tlu_test) === nothing
        end
        withenv("JULIA_DEBUG" => "tlu_other") do
            @test DebugProgress(3; group = :tlu_test) === nothing
        end
        withenv("JULIA_DEBUG" => "tlu_test") do
            @test DebugProgress(3; group = :tlu_test) isa Progress
            @test DebugProgressUnknown(; group = :tlu_test) isa ProgressUnknown
        end
        withenv("JULIA_DEBUG" => "tlu_other") do
            with_logger(ConsoleLogger(stderr, Logging.Debug)) do
                @test DebugProgress(3; group = :tlu_test) isa Progress
            end
        end
    end

    nested_test(":static with order shuffles via round-robin") do
        # `:static` + `order` triggers `round_robin_for_static_chunks!` on a copy of the user's order.
        weights = collect(10:-1:1)
        results = zeros(Int, length(weights))
        parallel_loop_wo_rng(1:length(weights); policy = :static, order = sortperm(weights; rev = true)) do index
            results[index] = index
            return nothing
        end
        @test results == collect(1:length(weights))
    end

    nested_test("progress counts every iteration when no weights or chunk are given") do
        n_items = 20
        progress = Progress(n_items)
        parallel_loop_wo_rng(1:n_items; policy = :serial, progress) do _
            return nothing
        end
        @test progress.counter == n_items
    end

    nested_test("progress advances about a thousand times") do
        n_items = 100_000
        for weights in (nothing, [1 + index % 3 for index in 1:n_items])
            progress = CountingProgress()
            parallel_loop_wo_rng(1:n_items; policy = :dynamic, weights, progress) do _
                return nothing
            end
            @test progress.counter == (weights === nothing ? n_items : sum(weights))
            # Workers that reach the threshold at the same time may each advance the meter, by smaller steps.
            @test progress.n_advances <= 2 * TanayLabUtilities.ParallelLoops.PROGRESS_ADVANCES
        end
    end

    nested_test("progress weighted step matches sum(weights)") do
        weights = [3, 1, 5, 2, 4]
        progress = Progress(sum(weights))
        parallel_loop_wo_rng(1:length(weights); weights, policy = :serial, progress) do _
            return nothing
        end
        @test progress.counter == sum(weights)
    end

    nested_test("progress_chunk throttles to one update per chunk") do
        n_items = 25
        progress_chunk = 10
        progress = Progress(n_items)
        parallel_loop_wo_rng(1:n_items; policy = :serial, progress, progress_chunk) do _
            return nothing
        end
        @test progress.counter == n_items
    end

    nested_test("progress_chunk of indices with a UInt64 length") do
        n_items = 25
        progress = Progress(n_items)
        parallel_loop_wo_rng(UInt64(1):UInt64(n_items); policy = :serial, progress, progress_chunk = UInt32(10)) do _
            return nothing
        end
        @test progress.counter == n_items
    end

    nested_test("claims of consecutive positions") do
        n_positions = 1_000
        n_positions_per_claim = 7

        # Whether each claim's positions ran in one task.
        function are_claims_in_one_task(task_per_position::Vector{Task})::Bool
            return all(
                task_per_position[position] === task_per_position[first_position] for
                first_position in 1:n_positions_per_claim:n_positions for
                position in first_position:min(first_position + n_positions_per_claim - 1, n_positions)
            )
        end

        for policy in (:greedy_sticky, :greedy, :dynamic)
            task_per_position = Vector{Task}(undef, n_positions)
            parallel_loop_wo_rng(1:n_positions; policy, n_positions_per_claim) do position
                task_per_position[position] = current_task()
                return nothing
            end
            @test are_claims_in_one_task(task_per_position)
        end

        task_per_position = Vector{Task}(undef, n_positions)
        parallel_loop_wo_rng(1:2; nesting = true) do outer_index
            if outer_index == 1
                parallel_loop_wo_rng(1:n_positions; nested = true, n_positions_per_claim) do position
                    task_per_position[position] = current_task()
                    return nothing
                end
            end
            return nothing
        end
        @test are_claims_in_one_task(task_per_position)
    end

    nested_test("random generators") do
        policies = (:serial, :static, :greedy_sticky, :greedy, :dynamic)

        function failure_message(loop::Function)::String
            try
                loop()
            catch exception
                return sprint(showerror, exception)
            end
            return ""  # UNTESTED
        end

        nested_test("a body without a generator can't draw random numbers") do
            for policy in policies
                @test contains(
                    failure_message(() -> parallel_loop_wo_rng(_ -> (rand(); nothing), 1:8; policy)),
                    "used the random generator",
                )
            end
        end

        nested_test("a body with a generator can't draw from the global one") do
            for policy in policies, rng in (nothing, Random.Xoshiro(1))
                @test contains(
                    failure_message(() -> parallel_loop_with_rng((_, _) -> (rand(); nothing), 1:8; policy, rng)),
                    "used the random generator",
                )
            end
        end

        nested_test("the draws don't depend on the policy or the caller's generator") do
            draws_per_policy = Dict{Symbol, Vector{Float64}}()
            for policy in policies
                Random.seed!(policy == :serial ? 1 : 2)
                draws = zeros(Float64, 8)
                parallel_loop_with_rng(1:8; policy, seed = 123) do index, rng
                    draws[index] = rand(rng)
                    return nothing
                end
                draws_per_policy[policy] = draws
            end
            @test allunique(draws_per_policy[:serial])
            @test all(draws == draws_per_policy[:serial] for draws in values(draws_per_policy))
        end

        nested_test("loops over parts of the indices draw as one loop given its seed") do
            for policy in policies
                whole_draws = zeros(Float64, 8)
                parallel_loop_with_rng(1:8; policy, rng = Random.Xoshiro(1)) do index, rng
                    whole_draws[index] = rand(rng)
                    return nothing
                end
                part_draws = zeros(Float64, 8)
                seed = new_loop_seed(nothing, Random.Xoshiro(1))
                for indices in (1:3, 4:8)
                    parallel_loop_with_rng(indices; policy, seed) do index, rng
                        part_draws[index] = rand(rng)
                        return nothing
                    end
                end
                @test part_draws == whole_draws
            end
        end

        nested_test("the draws don't depend on the index type") do
            for rng in (nothing, Random.Xoshiro(1))
                draws_per_index_type = Dict{Type, Vector{Float64}}()
                for index_type in (Int, Int32, UInt32, UInt64)
                    draws = zeros(Float64, 8)
                    parallel_loop_with_rng(index_type(1):index_type(8); seed = -123, rng) do index, iteration_rng
                        draws[index] = rand(iteration_rng)
                        return nothing
                    end
                    draws_per_index_type[index_type] = draws
                end
                @test all(draws == draws_per_index_type[Int] for draws in values(draws_per_index_type))
            end
        end

        nested_test("the caller's generator is left as it was") do
            for policy in policies
                next_draw = rand(copy(Random.default_rng()), UInt64)
                parallel_loop_with_rng(1:8; policy) do _, rng
                    rand(rng)
                    return nothing
                end
                @test rand(copy(Random.default_rng()), UInt64) == next_draw
            end
        end

        nested_test("consecutive loops given the same generator draw differently") do
            for policy in policies
                rng = Random.Xoshiro(1)
                draws_per_loop = [zeros(Float64, 8) for _ in 1:2]
                for draws in draws_per_loop
                    parallel_loop_with_rng(1:8; policy, rng) do index, iteration_rng
                        draws[index] = rand(iteration_rng)
                        return nothing
                    end
                end
                @test all(draws_per_loop[1] .!= draws_per_loop[2])
            end
        end

        nested_test("global draws come from the given generator") do
            next_draw = rand(copy(Random.default_rng()), UInt64)
            first_draw = with_global_rng(() -> rand(UInt64), Random.Xoshiro(1))
            second_draw = with_global_rng(() -> rand(UInt64), Random.Xoshiro(1))
            @test first_draw == second_draw
            @test rand(copy(Random.default_rng()), UInt64) == next_draw
        end

        nested_test("global draws in a loop come from the iteration's generator") do
            draws_per_policy = Dict{Symbol, Vector{UInt64}}()
            for policy in policies
                draws = zeros(UInt64, 8)
                parallel_loop_with_rng(1:8; policy, seed = 123) do index, rng
                    draws[index] = with_global_rng(() -> rand(UInt64), rng)
                    return nothing
                end
                draws_per_policy[policy] = draws
            end
            @test allunique(draws_per_policy[:serial])
            @test all(draws == draws_per_policy[:serial] for draws in values(draws_per_policy))
        end

        nested_test("the global generator state changes only by drawing from it") do
            rng_state = global_rng_state()
            rand(copy(Random.default_rng()))
            @test global_rng_state() == rng_state
            rand()
            @test global_rng_state() != rng_state
        end

        nested_test("only the default generator is the global one") do
            @test is_global_rng(Random.default_rng())
            @test !is_global_rng(Random.Xoshiro(1))
            @test !is_global_rng(nothing)
        end

        nested_test("the global generator is restored after a failure") do
            next_draw = rand(copy(Random.default_rng()), UInt64)
            @test_throws "failed action" with_global_rng(Random.Xoshiro(1)) do
                rand()
                return error("failed action")
            end
            @test rand(copy(Random.default_rng()), UInt64) == next_draw
        end
    end

    nested_test("nested loops") do
        # Busy-wait, so that a position takes long enough for idle workers to join.
        function busy_wait(n_ns::Integer)::Nothing
            start_ns = time_ns()
            while time_ns() - start_ns < n_ns
            end
            return nothing
        end

        n_outer = 3 * Threads.nthreads()
        n_inner = 40

        nested_test("results are right under every policy") do
            for policy in (:static, :greedy_sticky, :greedy, :dynamic)
                results = zeros(Int, n_outer, n_inner)
                parallel_loop_wo_rng(1:n_outer; policy, nesting = true) do outer_index
                    parallel_loop_wo_rng(1:n_inner; nested = true) do inner_index
                        results[outer_index, inner_index] = outer_index * inner_index
                        return nothing
                    end
                    return nothing
                end
                @test results == [outer_index * inner_index for outer_index in 1:n_outer, inner_index in 1:n_inner]
            end
        end

        nested_test("idle workers help the heavy outer iteration, and no task is added") do
            thread_per_inner = zeros(Int, n_inner)
            tasks = Set{UInt}()
            tasks_lock = ReentrantLock()
            parallel_loop_wo_rng(
                1:n_outer;
                weights = [outer_index == 1 ? 100 : 1 for outer_index in 1:n_outer],
                nesting = true,
            ) do outer_index
                lock(tasks_lock) do
                    return push!(tasks, objectid(current_task()))
                end
                if outer_index == 1
                    parallel_loop_wo_rng(1:n_inner; nested = true) do inner_index
                        busy_wait(1_000_000)
                        thread_per_inner[inner_index] = Threads.threadid()
                        lock(tasks_lock) do
                            return push!(tasks, objectid(current_task()))
                        end
                        return nothing
                    end
                end
                return nothing
            end
            @test (length(unique(thread_per_inner)) > 1) == (Threads.nthreads() > 1)
            @test length(tasks) <= Threads.nthreads()
        end

        nested_test("the thread is stable inside a nested position under a sticky policy") do
            for policy in (:static, :greedy_sticky)
                is_stable_per_inner = fill(false, n_outer, n_inner)
                parallel_loop_wo_rng(1:n_outer; policy, nesting = true) do outer_index
                    parallel_loop_wo_rng(1:n_inner; nested = true) do inner_index
                        thread_before = Threads.threadid()
                        yield()
                        is_stable_per_inner[outer_index, inner_index] = Threads.threadid() == thread_before
                        return nothing
                    end
                    return nothing
                end
                @test all(is_stable_per_inner)
            end
        end

        nested_test("a failure in a nested position reaches the top level") do
            # Fail in a position the caller runs, and in a position a helping worker runs.
            for is_failing_in_helper in (false, true)
                failure = nothing
                try
                    parallel_loop_wo_rng(1:n_outer; nesting = true) do outer_index
                        if outer_index == 1
                            caller_thread = Threads.threadid()
                            parallel_loop_wo_rng(1:n_inner; nested = true) do inner_index
                                busy_wait(1_000_000)
                                is_helper = Threads.threadid() != caller_thread
                                if is_helper == is_failing_in_helper
                                    error("nested failure")
                                end
                                return nothing
                            end
                        end
                        return nothing
                    end
                catch exception
                    failure = exception
                end
                if Threads.nthreads() > 1 || !is_failing_in_helper
                    @test failure !== nothing && contains(sprint(showerror, failure), "nested failure")
                end
            end
        end

        nested_test("the caller keeps its random generator") do
            is_kept_per_outer = fill(false, n_outer)
            parallel_loop_wo_rng(1:n_outer; nesting = true) do outer_index
                next_draw = rand(copy(Random.default_rng()), UInt64)
                parallel_loop_with_rng(1:n_inner; nested = true) do _, rng
                    rand(rng)
                    return nothing
                end
                is_kept_per_outer[outer_index] = rand(copy(Random.default_rng()), UInt64) == next_draw
                return nothing
            end
            @test all(is_kept_per_outer)
        end

        nested_test("progress counts every nested position") do
            progress = Progress(n_inner)
            parallel_loop_wo_rng(1:n_outer; nesting = true) do outer_index
                if outer_index == 1
                    parallel_loop_wo_rng(1:n_inner; nested = true, progress) do _
                        busy_wait(100_000)
                        return nothing
                    end
                end
                return nothing
            end
            @test progress.counter == n_inner
        end
    end

    nested_test("parallel_foreach_column_wo_rng") do
        values = Float64[row + column / 10 for row in 1:7, column in 1:5]
        expected_sums = vec(sum(values; dims = 1))
        sparse_values = sparse(Float64[row == column || row == 7 ? row + column / 10 : 0 for row in 1:7, column in 1:5])
        expected_sparse_sums = vec(sum(sparse_values; dims = 1))

        nested_test("dense columns are views of the storage") do
            @test column_sums(values) == expected_sums
            @test column_sums(read_only_array(values)) == expected_sums
            is_view_per_column = fill(false, 5)
            parallel_foreach_column_wo_rng(read_only_array(values)) do _, column_index, column
                is_view_per_column[column_index] = parent(column) === values
                return nothing
            end
            @test all(is_view_per_column)
        end

        nested_test("columns with a UInt64 length") do
            sums = zeros(5)
            progress = Progress(5)
            parallel_foreach_column_wo_rng(values; columns = UInt64(1):UInt64(5), progress) do _, column_index, column
                sums[column_index] = sum(column)
                return nothing
            end
            @test sums == expected_sums
            @test progress.counter == 5
        end

        nested_test("sparse columns are views of the storage") do
            @test column_sums(sparse_values) == expected_sparse_sums
            is_view_per_column = fill(false, 5)
            parallel_foreach_column_wo_rng(sparse_values) do _, column_index, column
                is_view_per_column[column_index] = parent(nonzeros(column)) === nonzeros(sparse_values)
                return nothing
            end
            @test all(is_view_per_column)
        end

        nested_test("sparse columns are visited in order") do
            growing_values = sparse(Float64[row <= column ? 1 : 0 for row in 1:7, column in 1:5])
            visited_columns = Int[]
            parallel_foreach_column_wo_rng(growing_values; policy = :serial) do _, column_index, _
                push!(visited_columns, column_index)
                return nothing
            end
            @test visited_columns == 1:5
        end

        nested_test("small columns are claimed in chunks") do
            n_columns = 20_000
            # 4 stored entries of 16 bytes in each column.
            matrix = sparse(repeat(1:4; outer = n_columns), repeat(1:n_columns; inner = 4), 1.0, 20, n_columns)
            n_matrix_bytes = 16 * nnz(matrix)

            # Each thread keeps 8 claims.
            n_columns_per_claim = TanayLabUtilities.ParallelLoops.n_columns_per_claim(matrix, n_columns)
            @test n_columns_per_claim == fld(n_columns, 8 * Threads.nthreads())
            task_per_column = Vector{Task}(undef, n_columns)
            parallel_foreach_column_wo_rng(matrix) do _, column_index, _
                task_per_column[column_index] = current_task()
                return nothing
            end
            @test all(
                task_per_column[column_index] === task_per_column[first_column_index] for
                first_column_index in 1:n_columns_per_claim:n_columns for
                column_index in first_column_index:min(first_column_index + n_columns_per_claim - 1, n_columns)
            )

            # A claim's columns take about the claim's bytes.
            TanayLabUtilities.ParallelLoops.COLUMN_CLAIM_BYTES_OVERRIDE[] = 1_000
            try
                @test TanayLabUtilities.ParallelLoops.n_columns_per_claim(matrix, n_columns) ==
                      fld(1_000 * n_columns, n_matrix_bytes)
                # A column larger than the claim's bytes is claimed alone.
                @test TanayLabUtilities.ParallelLoops.n_columns_per_claim(sparse(ones(1_000, n_columns)), n_columns) ==
                      1
            finally
                TanayLabUtilities.ParallelLoops.COLUMN_CLAIM_BYTES_OVERRIDE[] = nothing
            end

            # A loop of few columns claims one at a time.
            @test TanayLabUtilities.ParallelLoops.n_columns_per_claim(matrix, 10) == 1
            # So does a matrix with no memory of its stored entries.
            @test TanayLabUtilities.ParallelLoops.n_columns_per_claim(falses(20, n_columns), n_columns) == 1
        end

        nested_test("column subsets are visited by position") do
            @test column_sums(values; columns = [4, 2]) == expected_sums[[4, 2]]
            @test column_sums(sparse_values; columns = [5, 1, 3]) == expected_sparse_sums[[5, 1, 3]]
        end

        nested_test("no columns visit nothing") do
            @test column_sums(values; columns = Int[]) == Float64[]
        end

        nested_test("no rows visit empty columns") do
            @test column_sums(zeros(0, 3)) == zeros(3)
        end

        nested_test("bit matrices are copied only if contiguous") do
            bits = BitMatrix([row % column == 0 for row in 1:7, column in 1:5])
            expected_bit_sums = vec(sum(bits; dims = 1))
            @test column_sums(bits) == expected_bit_sums
            @test column_sums(bits; contiguous = true) == expected_bit_sums
            @test column_sums(view(bits, [1, 3, 6], [5, 2])) == vec(sum(bits[[1, 3, 6], [5, 2]]; dims = 1))
            is_view_per_column = fill(false, 5)
            parallel_foreach_column_wo_rng(bits) do _, column_index, column
                is_view_per_column[column_index] = parent(column) === bits
                return nothing
            end
            @test all(is_view_per_column)
            is_vector_per_column = fill(false, 5)
            parallel_foreach_column_wo_rng(bits; contiguous = true) do _, column_index, column
                is_vector_per_column[column_index] = column isa Vector{Bool}
                return nothing
            end
            @test all(is_vector_per_column)
        end

        nested_test("matrices without a layout are copied") do
            values_3d = reshape(collect(1.0:60.0), 3, 4, 5)
            strided_view = view(values_3d, :, 1, :)
            @test major_axis(strided_view) == Columns
            @test column_sums(strided_view) == vec(sum(Array(strided_view); dims = 1))

            for matrix in (
                reshape(1.0:35.0, 7, 5),
                view(values_3d, [1, 3], 2, :),
                view(CountingMatrix(rand(7, 5), Ref(0)), :, 2:4),
            )
                @test major_axis(matrix) === nothing
                @test_throws "copying a matrix without a layout" column_sums(matrix)
                TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = IgnoreHandler
                try
                    @test column_sums(matrix) == vec(sum(Array(matrix); dims = 1))
                finally
                    TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = ErrorHandler
                end
            end
        end

        nested_test("strided views are kept unless contiguous") do
            strided_values = view(values, 1:2:7, :)
            expected_strided_sums = vec(sum(strided_values; dims = 1))
            @test column_sums(strided_values) == expected_strided_sums
            @test column_sums(strided_values; contiguous = true) == expected_strided_sums
            is_vector_per_column = fill(false, 5)
            parallel_foreach_column_wo_rng(strided_values; contiguous = true) do _, column_index, column
                is_vector_per_column[column_index] = column isa Vector{Float64}
                return nothing
            end
            @test all(is_vector_per_column)
        end

        nested_test("rows are read against the grain") do
            transposed_values = transpose(Matrix(transpose(values)))
            transposed_sparse_values = transpose(SparseMatrixCSC(transpose(sparse_values)))
            @test_throws "inefficient major axis: Rows" column_sums(transposed_values)
            TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = IgnoreHandler
            try
                @test column_sums(transposed_values) == expected_sums
                @test column_sums(transposed_values; contiguous = true) == expected_sums
                @test column_sums(transposed_sparse_values) == expected_sparse_sums
            finally
                TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = ErrorHandler
            end
        end

        nested_test("flips of lazy matrices are relayouted through their columns") do
            flipped_lazy_values = flip(LazyColumnsMatrix(Matrix(transpose(values)), Threads.Atomic{Int}(0)))
            @test_throws "inefficient major axis: Rows" column_sums(flipped_lazy_values)
            TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = IgnoreHandler
            try
                @test column_sums(flipped_lazy_values) == expected_sums
            finally
                TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = ErrorHandler
            end
        end

        nested_test("readers are reused by repeated loops") do
            lazy_values = LazyColumnsMatrix(values, Threads.Atomic{Int}(0))
            column_reader_per_worker = new_column_reader_per_worker(lazy_values; n_positions = 5)
            n_scratches = lazy_values.n_scratches[]
            for columns in (1:5, [4, 2], 3:3)
                @test column_sums(lazy_values; columns, column_reader_per_worker) == expected_sums[columns]
            end
            @test lazy_values.n_scratches[] == n_scratches
            @test_throws "column_reader_per_worker === nothing" column_sums(values; column_reader_per_worker)
        end

        nested_test("lazy matrices are read through one scratch per worker") do
            lazy_values = LazyColumnsMatrix(values, Threads.Atomic{Int}(0))
            @test column_sums(lazy_values) == expected_sums
            @test lazy_values.n_scratches[] == (Threads.nthreads() == 1 ? 1 : max_worker_id(5))
            lazy_values.n_scratches[] = 0
            @test column_sums(lazy_values; policy = :serial) == expected_sums
            @test lazy_values.n_scratches[] == 1
        end

        # A loop over few columns makes a scratch for each of them, not for each thread.
        nested_test("lazy matrices are read through one scratch per column of a small loop") do
            lazy_values = LazyColumnsMatrix(values, Threads.Atomic{Int}(0))
            @test column_sums(lazy_values; columns = [4, 2]) == expected_sums[[4, 2]]
            @test lazy_values.n_scratches[] == (Threads.nthreads() == 1 ? 1 : 2)
        end

        nested_test("views are read through the columns of their parent") do
            lazy_values = LazyColumnsMatrix(values, Threads.Atomic{Int}(0))
            for (rows, columns) in ((:, [4, 2, 5]), ([1, 3, 6], :), ([2, 7], [5, 1]))
                expected_view_sums = vec(sum(values[rows, columns]; dims = 1))
                expected_sparse_view_sums = vec(sum(sparse_values[rows, columns]; dims = 1))
                for matrix in (values, lazy_values)
                    @test isapprox(column_sums(view(matrix, rows, columns)), expected_view_sums)
                    @test isapprox(column_sums(view(matrix, rows, columns); contiguous = true), expected_view_sums)
                end
                @test isapprox(column_sums(view(sparse_values, rows, columns)), expected_sparse_view_sums)
            end

            is_view_per_column = fill(false, 3)
            parallel_foreach_column_wo_rng(view(values, :, [4, 2, 5])) do position, _, column
                is_view_per_column[position] = parent(column) === values
                return nothing
            end
            @test all(is_view_per_column)

            is_view_per_column = fill(false, 3)
            parallel_foreach_column_wo_rng(view(sparse_values, :, [5, 1, 3])) do position, _, column
                is_view_per_column[position] = parent(nonzeros(column)) === nonzeros(sparse_values)
                return nothing
            end
            @test all(is_view_per_column)

            gathered_columns = Vector{SparseVector{Float64, Int}}(undef, 2)
            parallel_foreach_column_wo_rng(
                view(sparse_values, [2, 5, 7], [5, 2]);
                policy = :serial,
            ) do position, _, column
                gathered_columns[position] = copy(column)
                return nothing
            end
            @test gathered_columns == [sparse_values[[2, 5, 7], 5], sparse_values[[2, 5, 7], 2]]

            @test isapprox(column_sums(view(sparse_values, [7, 2], :)), vec(sum(sparse_values[[7, 2], :]; dims = 1)))
        end

        nested_test("sparse views of unsorted rows are read through the columns of their parent") do
            large = sprand(Random.MersenneTwister(4), 2000, 500, 0.1)
            unsorted_rows = Random.shuffle(Random.MersenneTwister(5), collect(1:2:2000))
            gathered_columns = Vector{SparseVector{Float64, Int}}(undef, 500)
            parallel_foreach_column_wo_rng(view(large, unsorted_rows, :); policy = :serial) do position, _, column
                gathered_columns[position] = copy(column)
                return nothing
            end
            @test all(gathered_columns[position] == large[unsorted_rows, position] for position in 1:500)
            @test all(issorted(SparseArrays.nonzeroinds(column)) for column in gathered_columns)
            @test isapprox(column_sums(view(large, [9, 1, 9], [3, 2])), vec(sum(large[[9, 1, 9], [3, 2]]; dims = 1)))

            # A copy of the view would take about 870 KB.
            sums = zeros(500)
            unsorted_view = view(large, unsorted_rows, :)
            sum_columns!(sums, unsorted_view, 1:500)
            @test @allocated(sum_columns!(sums, unsorted_view, 1:500)) < 300_000
        end

        nested_test("views of rows are read against the grain") do
            transposed_values = transpose(Matrix(transpose(values)))
            transposed_sparse_values = transpose(SparseMatrixCSC(transpose(sparse_values)))
            for (rows, columns) in ((:, [4, 2, 5]), ([2, 7], [5, 1]))
                @test_throws "inefficient major axis: Rows" column_sums(view(transposed_values, rows, columns))
                @test_throws "inefficient major axis: Rows" column_sums(view(transposed_sparse_values, rows, columns))
                TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = IgnoreHandler
                try
                    @test isapprox(
                        column_sums(view(transposed_values, rows, columns)),
                        vec(sum(values[rows, columns]; dims = 1)),
                    )
                    @test isapprox(
                        column_sums(view(transposed_sparse_values, rows, columns)),
                        vec(sum(sparse_values[rows, columns]; dims = 1)),
                    )
                finally
                    TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = ErrorHandler
                end
            end
        end

        nested_test("nested loops run serially and report only when they allocate") do
            n_outer = 2 * Threads.nthreads()
            is_reported_per_outer = fill(false, n_outer)
            sums_per_outer = Vector{Vector{Float64}}(undef, n_outer)
            parallel_loop_wo_rng(1:n_outer; policy = :static) do outer_index
                sums_per_outer[outer_index] = column_sums(values)
                try
                    column_sums(LazyColumnsMatrix(values, Threads.Atomic{Int}(0)))
                catch exception
                    is_reported_per_outer[outer_index] = contains(exception.msg, "allocating column scratch")
                end
                return nothing
            end
            @test all(sums == expected_sums for sums in sums_per_outer)
            @test all(is_reported_per_outer)
        end

        nested_test("nested loops reuse readers created before the outer loop") do
            n_outer = 2 * Threads.nthreads()
            lazy_values = LazyColumnsMatrix(values, Threads.Atomic{Int}(0))
            column_reader_per_worker = new_column_reader_per_worker(lazy_values; nested = true, n_positions = 5)
            n_scratches = lazy_values.n_scratches[]
            sums_per_outer = Vector{Vector{Float64}}(undef, n_outer)
            is_reported_per_outer = fill(false, n_outer)
            parallel_loop_wo_rng(1:n_outer; policy = :static, nesting = true) do outer_index
                sums_per_outer[outer_index] = column_sums(lazy_values; nested = true, column_reader_per_worker)
                try
                    column_sums(LazyColumnsMatrix(values, Threads.Atomic{Int}(0)); nested = true)
                catch exception
                    is_reported_per_outer[outer_index] = contains(exception.msg, "allocating column scratch")
                end
                return nothing
            end
            @test all(sums == expected_sums for sums in sums_per_outer)
            @test lazy_values.n_scratches[] == n_scratches
            @test all(is_reported_per_outer)
        end

        nested_test("nothing is allocated per parallel position") do
            function run_loop(n_positions::Integer, policy::Symbol)::Nothing
                parallel_loop_wo_rng(1:n_positions; policy) do _
                    return nothing
                end
                return nothing
            end
            for policy in (:static, :greedy_sticky, :greedy)
                run_loop(100, policy)
                run_loop(10_100, policy)
                n_few_bytes = @allocated run_loop(100, policy)
                n_many_bytes = @allocated run_loop(10_100, policy)
                @test (n_many_bytes - n_few_bytes) / 10_000 < 8
            end
        end

        nested_test("the hang watchdog reports a stall once") do
            report = mktemp() do path, io
                redirect_stderr(io) do
                    watchdog = start_hang_watchdog(; idle_seconds = 0.5, check_seconds = 0.05)
                    sleep(1.5)
                    close(watchdog)
                    return nothing
                end
                close(io)
                return read(path, String)
            end
            @test count("It may be hung", report) == 1
            @test contains(report, "Open nested loops: 0")
            @test contains(report, "==== Thread")
        end

        nested_test("the hang watchdog reports the open nested loops") do
            report = mktemp() do path, io
                redirect_stderr(io) do
                    watchdog = start_hang_watchdog(; idle_seconds = 0.5, check_seconds = 0.05)
                    parallel_loop_wo_rng(1:1; nesting = true) do _
                        parallel_loop_wo_rng(1:2; nested = true) do _
                            sleep(1.5)
                            return nothing
                        end
                        return nothing
                    end
                    close(watchdog)
                    return nothing
                end
                close(io)
                return read(path, String)
            end
            if Threads.nthreads() > 1
                @test contains(report, "Open nested loops: 1")
                @test contains(report, "Open nested loop 1: ")
            else
                # With one thread, the loops run serially, so none is open.
                @test contains(report, "Open nested loops: 0")
            end
        end

        nested_test("nothing is allocated per column") do
            wide_values = rand(7, 200)
            lazy_wide_values = LazyColumnsMatrix(wide_values, Threads.Atomic{Int}(0))
            sparse_wide_values = sparse(wide_values .* (wide_values .> 0.5))
            sums = zeros(200)

            # The bytes allocated for reading 190 more columns of the `matrix`.
            function n_more_columns_bytes(matrix::AbstractMatrix)::Int
                sum_columns!(sums, matrix, 1:10)
                sum_columns!(sums, matrix, 1:200)
                n_few_bytes = @allocated sum_columns!(sums, matrix, 1:10)
                n_many_bytes = @allocated sum_columns!(sums, matrix, 1:200)
                return n_many_bytes - n_few_bytes
            end

            for matrix in (wide_values, lazy_wide_values, view(lazy_wide_values, [1, 3, 6], :))
                @test n_more_columns_bytes(matrix) < 1000
            end

            # The views of a sparse matrix allocate nothing more than the matrix.
            for sparse_view in (view(sparse_wide_values, [1, 3, 6], :), view(sparse_wide_values, [6, 1, 3], :))
                @test n_more_columns_bytes(sparse_view) - n_more_columns_bytes(sparse_wide_values) < 1000
            end
        end

        nested_test("nothing is allocated per column of a parallel loop") do
            wide_values = rand(7, 2_000)
            sparse_wide_values = sparse(wide_values .* (wide_values .> 0.5))
            sums = zeros(2_000)
            total_per_worker = zeros(max_worker_id(2_000))

            # The bytes allocated for reading 1,900 more columns of the `matrix`, in a parallel loop whose visitor
            # captures several values, through the `column_reader_per_worker` if given.
            function n_more_parallel_columns_bytes(
                matrix::AbstractMatrix;
                column_reader_per_worker::Maybe{AbstractVector{<:ColumnReader}} = nothing,
            )::Int
                function parallel_sum_columns!(columns::AbstractVector{<:Integer})::Nothing
                    parallel_foreach_column_wo_rng(
                        matrix;
                        columns,
                        column_reader_per_worker,
                    ) do position, column_index, column
                        column_sum = sum(column)
                        sums[column_index] = column_sum
                        total_per_worker[current_worker_id(position, length(columns))] += column_sum
                        return nothing
                    end
                    return nothing
                end
                parallel_sum_columns!(1:100)
                parallel_sum_columns!(1:2_000)
                n_few_bytes = @allocated parallel_sum_columns!(1:100)
                n_many_bytes = @allocated parallel_sum_columns!(1:2_000)
                return n_many_bytes - n_few_bytes
            end

            for matrix in (wide_values, sparse_wide_values)
                @test n_more_parallel_columns_bytes(matrix) < 1000
            end

            # A prefetch allocates per piece, and a piece of 16 bytes is about a column, so the readers are made, and
            # their prefetch completed, before the measured loops.
            with_prefetch_overrides(false; piece_bytes = 16) do
                for matrix in (wide_values, sparse_wide_values)
                    with_column_reader_per_worker(matrix; n_positions = 2_000) do column_reader_per_worker
                        @test column_reader_per_worker[1] isa TanayLabUtilities.ParallelLoops.PrefetchingColumnReader
                        prefetch = column_reader_per_worker[1].prefetch
                        wait_for_stored_entries(prefetch, prefetch.n_array_entries)
                        @test n_more_parallel_columns_bytes(matrix; column_reader_per_worker) < 1000
                        return nothing
                    end
                end
            end
        end
    end

    nested_test("parallel_reduce_columns") do
        rng = Random.Xoshiro(1)
        dense_values = rand(rng, Float32, 1_000, 2_000)
        sparse_values = sprand(rng, Float32, 1_000, 20_000, 0.05)

        function row_sums(matrix::AbstractMatrix)::Vector{Float32}
            return parallel_reduce_columns(
                (sums, _, column) -> (sums .+= column),
                (sums, other_sums, positions) -> (view(sums, positions) .+= view(other_sums, positions); sums),
                matrix;
                new_state = () -> zeros(Float32, size(matrix, 1)),
                reset_state = sums -> fill!(sums, 0),
                state_length = size(matrix, 1),
            )
        end

        function total_sum(matrix::AbstractMatrix; keywords...)::Float32
            return parallel_reduce_columns(
                (total, _, column) -> total + sum(column),
                (total, other_total, _) -> total + other_total,
                matrix;
                new_state = () -> Float32(0),
                keywords...,
            )
        end

        nested_test("the bits don't depend on the threads") do
            for (matrix, reduce, expected_result) in (
                (dense_values, row_sums, vec(sum(Float64.(dense_values); dims = 2))),
                (sparse_values, row_sums, vec(sum(Float64.(sparse_values); dims = 2))),
                (sparse_values, total_sum, sum(Float64.(sparse_values))),
            )
                parallel_result = reduce(matrix)
                @test isapprox(parallel_result, expected_result; rtol = 1e-4)
                @test all(reduce(matrix) == parallel_result for _ in 1:20)
                serial_results = Vector{typeof(parallel_result)}(undef, 2)
                parallel_loop_wo_rng(1:2) do index
                    serial_results[index] = reduce(matrix)
                    return nothing
                end
                @test all(serial_result == parallel_result for serial_result in serial_results)
            end
        end

        nested_test("the leaves are merged in order") do
            function visited_columns(state_length::Integer)::Vector{Int}
                return parallel_reduce_columns(
                    (column_indices, column_index, _) -> push!(column_indices, column_index),
                    (column_indices, other_column_indices, _) -> append!(column_indices, other_column_indices),
                    dense_values;
                    new_state = () -> sizehint!(Int[], size(dense_values, 2)),
                    reset_state = empty!,
                    state_length,
                    columns = 2:2:size(dense_values, 2),
                )
            end

            expected_columns = collect(2:2:size(dense_values, 2))
            @test visited_columns(1) == expected_columns

            # Serially, a state as long as a column makes batches of a single leaf.
            serial_visited_columns = [Int[], Int[]]
            parallel_loop_wo_rng(1:2) do index
                serial_visited_columns[index] = visited_columns(size(dense_values, 1))
                return nothing
            end
            @test all(serial_columns == expected_columns for serial_columns in serial_visited_columns)
        end

        nested_test("the leaves keep the merges a sixteenth of the reads") do
            # 1,000,000 entries. With a long state there are few entries per state value, so the leaves balance reading
            # one leaf against merging all of them: the square root of 100 is 10 leaves of 1,000 columns. With a short
            # state the merges are 1/16 of the reads: 10,000 / 16 is 625 leaves of 16 columns.
            matrix = zeros(Float32, 100, 10_000)
            @test TanayLabUtilities.ParallelLoops.n_columns_per_leaf(matrix, 10_000, 10_000) == 1_000
            @test TanayLabUtilities.ParallelLoops.n_columns_per_leaf(matrix, 10_000, 100) == 16
        end

        nested_test("reset_state is given exactly with a state_length") do
            @test_throws AssertionError total_sum(dense_values; reset_state = identity)
            @test_throws AssertionError total_sum(dense_values; state_length = 1)
        end

        nested_test("a state per row of a single row") do
            one_row_values = dense_values[1:1, :]
            @test isapprox(row_sums(one_row_values), [sum(Float64.(one_row_values))]; rtol = 1e-4)
        end

        nested_test("no columns") do
            @test total_sum(zeros(Float32, 3, 0)) == 0
        end

        nested_test("progress advances by the columns") do
            n_columns = size(dense_values, 2)
            progress = Progress(n_columns)
            parallel_reduce_columns(
                (total, _, column) -> total + sum(column),
                (total, other_total, _) -> total + other_total,
                dense_values;
                new_state = () -> Float32(0),
                progress,
            )
            @test progress.counter == n_columns
        end

        nested_test("columns with a UInt64 length") do
            n_columns = size(dense_values, 2)
            progress = Progress(n_columns)
            total = parallel_reduce_columns(
                (total, _, column) -> total + sum(column),
                (total, other_total, _) -> total + other_total,
                dense_values;
                new_state = () -> Float32(0),
                columns = UInt64(1):UInt64(n_columns),
                progress,
            )
            @test isapprox(total, sum(Float64.(dense_values)); rtol = 1e-4)
            @test progress.counter == n_columns
        end
    end

    nested_test("with_column_reader_per_worker") do
        values = Float64[row + column / 10 for row in 1:7, column in 1:5]
        sparse_values = sparse(Float64[row == column || row == 7 ? row + column / 10 : 0 for row in 1:7, column in 1:5])
        columns_per_group = [[1, 4], [5, 2, 3]]
        n_groups = length(columns_per_group)

        for is_populated_by_workers in (false, true)
            nested_test(is_populated_by_workers ? "workers" : "task") do
                with_prefetch_overrides(is_populated_by_workers; piece_bytes = 16) do
                    for matrix in (values, sparse_values, view(sparse_values, 1:2:7, :))
                        sums = zeros(n_groups)
                        with_column_reader_per_worker(matrix; n_positions = n_groups) do column_reader_per_worker
                            @test all(column_reader_per_worker) do column_reader
                                if column_reader isa TanayLabUtilities.ParallelLoops.ViewColumnReader
                                    column_reader = column_reader.parent_reader
                                end
                                return column_reader isa TanayLabUtilities.ParallelLoops.PrefetchingColumnReader
                            end
                            parallel_loop_wo_rng(1:n_groups) do group_index
                                column_reader = column_reader_per_worker[current_worker_id(group_index, n_groups)]
                                for column_index in columns_per_group[group_index]
                                    sums[group_index] += sum(read_column(column_reader, column_index))
                                end
                                return nothing
                            end
                            return nothing
                        end
                        @test isapprox(sums, [sum(matrix[:, columns]) for columns in columns_per_group])
                        @test isapprox(column_sums(matrix), vec(sum(matrix; dims = 1)))
                    end
                end
            end
        end

        nested_test("columns") do
            with_prefetch_overrides(false; piece_bytes = 16) do
                for matrix in (values, sparse_values)
                    matrix_view = view(matrix, :, [5, 2])
                    with_column_reader_per_worker(matrix_view; n_positions = 2) do column_reader_per_worker
                        prefetch = column_reader_per_worker[1].parent_reader.prefetch
                        @test prefetch.n_entries == count(!iszero, matrix[:, [2, 5]])
                        @test read_column(column_reader_per_worker[1], 1) == matrix[:, 5]
                        return nothing
                    end
                    with_column_reader_per_worker(
                        matrix_view;
                        columns = [2],
                        n_positions = 1,
                    ) do column_reader_per_worker
                        prefetch = column_reader_per_worker[1].parent_reader.prefetch
                        @test prefetch.n_entries == count(!iszero, matrix[:, [2]])
                        @test read_column(column_reader_per_worker[1], 2) == matrix[:, 2]
                        return nothing
                    end
                    with_column_reader_per_worker(matrix; columns = [4], n_positions = 1) do column_reader_per_worker
                        prefetch = column_reader_per_worker[1].prefetch
                        @test prefetch.n_entries == count(!iszero, matrix[:, [4]])
                        @test read_column(column_reader_per_worker[1], 4) == matrix[:, 4]
                        return nothing
                    end
                end
            end
        end

        nested_test("small") do
            with_column_reader_per_worker(values; n_positions = n_groups) do column_reader_per_worker
                @test !any(
                    column_reader -> column_reader isa TanayLabUtilities.ParallelLoops.PrefetchingColumnReader,
                    column_reader_per_worker,
                )
                return nothing
            end
        end
    end

    nested_test("new_column_reader_per_worker") do
        values = Float64[row + column / 10 for row in 1:7, column in 1:5]
        sparse_values = sparse(Float64[row == column || row == 7 ? row + column / 10 : 0 for row in 1:7, column in 1:5])
        columns_per_group = [[1, 4], [5, 2, 3]]

        # The sum of the columns of each group, read through one reader per worker.
        function group_sums(matrix::AbstractMatrix; kwargs...)::Vector{Float64}
            n_groups = length(columns_per_group)
            sums = zeros(n_groups)
            column_reader_per_worker = new_column_reader_per_worker(matrix; n_positions = n_groups, kwargs...)
            parallel_loop_wo_rng(1:n_groups) do group_index
                column_reader = column_reader_per_worker[current_worker_id(group_index, n_groups)]
                for column_index in columns_per_group[group_index]
                    sums[group_index] += sum(read_column(column_reader, column_index))
                end
                return nothing
            end
            return sums
        end

        nested_test("groups of columns") do
            for matrix in (values, sparse_values, view(values, 1:2:7, :))
                expected_sums = [sum(matrix[:, columns]) for columns in columns_per_group]
                @test isapprox(group_sums(matrix), expected_sums)
                @test isapprox(group_sums(matrix; contiguous = true), expected_sums)
            end
        end

        nested_test("columns with gaps are copied only when contiguous") do
            strided_values = view(values, 1:2:7, :)
            n_columns = size(strided_values, 2)
            @test !(
                read_column(only(unique(new_column_reader_per_worker(strided_values; n_positions = n_columns))), 2) isa
                Vector
            )
            @test read_column(
                new_column_reader_per_worker(strided_values; contiguous = true, n_positions = n_columns)[1],
                2,
            ) == values[1:2:7, 2]
        end

        nested_test("lazy matrices get one scratch per worker") do
            lazy_values = LazyColumnsMatrix(values, Threads.Atomic{Int}(0))
            n_groups = length(columns_per_group)
            @test isapprox(group_sums(lazy_values), [sum(values[:, columns]) for columns in columns_per_group])
            @test lazy_values.n_scratches[] == (Threads.nthreads() == 1 ? 1 : max_worker_id(n_groups))
            lazy_values.n_scratches[] = 0
            column_reader_per_worker =
                new_column_reader_per_worker(lazy_values; policy = :serial, n_positions = n_groups)
            @test lazy_values.n_scratches[] == 1
            @test length(column_reader_per_worker) == max_worker_id(n_groups)
        end

        nested_test("a matrix materialized while its readers are created") do
            materializing_values = MaterializingColumnsMatrix(values, Threads.Atomic{Int}(0))
            column_reader_per_worker = new_column_reader_per_worker(materializing_values; n_positions = 4)
            @test isconcretetype(eltype(column_reader_per_worker))
            for column_reader in column_reader_per_worker
                @test read_column(column_reader, 2) == values[:, 2]
            end
        end

        nested_test("a loop of no positions has no readers") do
            lazy_values = LazyColumnsMatrix(values, Threads.Atomic{Int}(0))
            for matrix in (values, sparse_values, view(values, 1:2:7, :), lazy_values, view(lazy_values, 1:2:7, :))
                for policy in (:greedy_sticky, :serial)
                    @test isempty(new_column_reader_per_worker(matrix; policy, n_positions = 0))
                    @test isempty(new_column_reader_per_worker(matrix; contiguous = true, policy, n_positions = 0))
                end
            end
        end

        # A sparse column with names can't be read by `gathered_rows`.
        nested_test("a flip of a named lazy matrix is read without its names") do
            named_lazy_values = NamedArray(LazyColumnsMatrix(permutedims(values), Threads.Atomic{Int}(0)))
            TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = IgnoreHandler
            try
                column = read_column(only(new_column_reader_per_worker(flip(named_lazy_values); n_positions = 1)), 2)
                @test !(column isa NamedArray)
                @test column == values[:, 2]
            finally
                TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = ErrorHandler
            end
        end
    end

    nested_test("stored entries of in-memory matrices") do
        values = Float64[row + column / 10 for row in 1:7, column in 1:5]
        sparse_values = sparse(Float64[row == column || row == 7 ? row + column / 10 : 0 for row in 1:7, column in 1:5])
        for matrix in (values, sparse_values, read_only_array(sparse_values), NamedArray(sparse_values))
            @test stored_entries_scratch(matrix) === nothing
            @test stored_entries_alignment(matrix) == 1
        end
    end

    nested_test("copy_columns!") do
        values = Float64[row + column / 10 for row in 1:7, column in 1:5]
        sparse_values = sparse(Float64[row == column || row == 7 ? row + column / 10 : 0 for row in 1:7, column in 1:5])
        dense_sparse_values = Matrix(sparse_values)

        nested_test("dense destinations") do
            for (source, expected) in (
                (values, values),
                (read_only_array(values), values),
                (LazyColumnsMatrix(values, Threads.Atomic{Int}(0)), values),
                (sparse_values, dense_sparse_values),
            )
                destination = fill(Float32(-1), 7, 5)
                copy_columns!(destination, source)
                @test destination == Float32.(expected)
            end
        end

        nested_test("dense destinations are written through fill_column!") do
            destination = FilledColumnsMatrix(zeros(Float32, 7, 8))
            copy_columns!(destination, values; column_offset = 3)
            @test destination.values == Float32.(hcat(zeros(7, 3), values))
            @test destination.n_filled[] == 5
            @test sort(destination.in_turn_indices) == 4:8
        end

        nested_test("strided row-major destinations") do
            destination = transpose(view(zeros(5, 14), :, 1:2:14))
            @test major_axis(destination) == Rows
            copy_columns!(destination, values)
            @test destination == values
        end

        nested_test("consecutive parts of dense destinations") do
            destination = zeros(Float32, 7, 10)
            copy_columns!(destination, values)
            copy_columns!(destination, sparse_values; column_offset = 5)
            @test destination == Float32.(hcat(values, dense_sparse_values))
        end

        nested_test("dense destinations of any layout") do
            for destination_axis in (Columns, Rows),
                source in (values, relayout(values), LazyColumnsMatrix(values, Threads.Atomic{Int}(0))),
                column_offset in (0, 5)

                n_columns = column_offset + 5
                if destination_axis == Columns
                    destination = zeros(Float32, 7, n_columns)
                else
                    destination = flip(zeros(Float32, n_columns, 7))
                end
                copy_columns!(destination, source; column_offset)
                @test major_axis(destination) == destination_axis
                @test destination == Float32.(hcat(zeros(7, column_offset), values))
            end
        end

        nested_test("sparse destinations") do
            colptr = zeros(Int32, 6)
            rowval = zeros(Int32, nnz(sparse_values))
            nzval = zeros(Float32, nnz(sparse_values))
            copy_columns!(colptr, rowval, nzval, read_only_array(sparse_values))
            @test SparseMatrixCSC(7, 5, colptr, rowval, nzval) == Float32.(sparse_values)
        end

        nested_test("sparse destinations are written one range per column") do
            colptr = zeros(Int, 6)
            rowval = RangesWrittenVector(zeros(Int, nnz(sparse_values)))
            nzval = RangesWrittenVector(zeros(Float64, nnz(sparse_values)))
            copy_columns!(colptr, rowval, nzval, sparse_values)
            @test SparseMatrixCSC(7, 5, colptr, rowval.values, nzval.values) == sparse_values
            @test rowval.n_written_ranges[] == 5
            @test nzval.n_written_ranges[] == 5
            @test sort(rowval.in_turn_indices) == colptr[1:5]
            @test sort(nzval.in_turn_indices) == colptr[1:5]
        end

        nested_test("sparse destinations of any sparse source") do
            for source in (
                view(sparse_values, :, [4, 2]),
                view(sparse_values, [1, 3, 7], 2:5),
                view(sparse_values, [7, 1, 3], :),
                transpose(sparse(transpose(sparse_values))),
            )
                expected = sparse(Matrix(source))
                colptr = zeros(Int, size(source, 2) + 1)
                rowval = zeros(Int, nnz(expected))
                nzval = zeros(Float64, nnz(expected))
                copy_columns!(colptr, rowval, nzval, source)
                @test SparseMatrixCSC(size(source)..., colptr, rowval, nzval) == expected
            end
        end

        nested_test("consecutive parts of sparse destinations") do
            expected = hcat(sparse_values, sparse_values[:, [2, 4]])
            colptr = zeros(Int, 8)
            rowval = zeros(Int, nnz(expected))
            nzval = zeros(Float64, nnz(expected))
            copy_columns!(colptr, rowval, nzval, sparse_values)
            copy_columns!(
                colptr,
                rowval,
                nzval,
                sparse_values[:, [2, 4]];
                column_offset = 5,
                nnz_offset = nnz(sparse_values),
            )
            @test SparseMatrixCSC(7, 7, colptr, rowval, nzval) == expected
        end

        nested_test("sparse destinations of dense sources") do
            for source in (
                dense_sparse_values,
                read_only_array(dense_sparse_values),
                relayout(dense_sparse_values),
                LazyColumnsMatrix(dense_sparse_values, Threads.Atomic{Int}(0)),
            )
                expected = hcat(sparse_values[:, [2, 4]], sparse_values)
                colptr = zeros(Int32, 8)
                rowval = zeros(Int32, nnz(expected))
                nzval = zeros(Float32, nnz(expected))
                copy_columns!(colptr, rowval, nzval, sparse_values[:, [2, 4]])
                copy_columns!(
                    colptr,
                    rowval,
                    nzval,
                    source;
                    column_offset = 2,
                    nnz_offset = nnz(sparse_values[:, [2, 4]]),
                )
                @test SparseMatrixCSC(7, 7, colptr, rowval, nzval) == Float32.(expected)
            end
        end

        nested_test("sparse destinations of dense sources are written one range per column") do
            n_nonzeros_per_column = dense_n_nonzeros_per_column(dense_sparse_values)
            @test n_nonzeros_per_column == diff(SparseArrays.getcolptr(sparse_values))
            colptr = zeros(Int, 6)
            rowval = RangesWrittenVector(zeros(Int, nnz(sparse_values)))
            nzval = RangesWrittenVector(zeros(Float64, nnz(sparse_values)))
            copy_columns!(colptr, rowval, nzval, dense_sparse_values; n_nonzeros_per_column)
            @test SparseMatrixCSC(7, 5, colptr, rowval.values, nzval.values) == sparse_values
            @test rowval.n_written_ranges[] == 5
            @test nzval.n_written_ranges[] == 5
            @test sort(rowval.in_turn_indices) == colptr[1:5]
            @test sort(nzval.in_turn_indices) == colptr[1:5]
        end

        nested_test("dense_n_nonzeros_per_column") do
            @test dense_n_nonzeros_per_column(values) == fill(7, 5)
            @test dense_n_nonzeros_per_column(relayout(dense_sparse_values)) == [1, 1, 1, 1, 1, 0, 5]
            @test dense_n_nonzeros_per_column(sparse_values) === nothing
            @test dense_n_nonzeros_per_column(values[:, 1]) === nothing
        end

        nested_test("sparse matrix destinations") do
            destination = copy(sparse_values)
            fill!(nonzeros(destination), 0)
            fill!(rowvals(destination), 1)
            copy_columns!(destination, sparse_values)
            @test destination == sparse_values
        end

        nested_test("destinations stored in bits") do
            bool_values = values .> 3
            @test_throws "stored in bits" copy_columns!(falses(7, 5), bool_values)
            @test_throws "stored in bits" copy_columns!(view(falses(7, 6), :, 1:5), bool_values)
            bool_sparse_values = sparse_values .> 3
            @test_throws "stored in bits" copy_columns!(
                zeros(Int, 6),
                zeros(Int, nnz(bool_sparse_values)),
                falses(nnz(bool_sparse_values)),
                bool_sparse_values,
            )
        end

        nested_test("sources without columns") do
            destination = ones(Float32, 7, 3)
            copy_columns!(destination, zeros(7, 0); column_offset = 3)
            @test destination == ones(Float32, 7, 3)

            colptr = [1, 0]
            copy_columns!(colptr, Int[], Float64[], spzeros(7, 0); column_offset = 1)
            @test colptr == [1, 1]

            colptr = [1, 0]
            copy_columns!(colptr, Int[], Float64[], zeros(7, 0); column_offset = 1)
            @test colptr == [1, 1]
        end

        nested_test("sparse destinations of dense sources without a layout") do
            source = reshape(0.0:34.0, 7, 5)
            @test major_axis(source) === nothing
            expected = sparse(Matrix(source))
            colptr = zeros(Int, 6)
            rowval = zeros(Int, nnz(expected))
            nzval = zeros(Float64, nnz(expected))
            TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = IgnoreHandler
            try
                copy_columns!(colptr, rowval, nzval, source)
            finally
                TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = ErrorHandler
            end
            @test SparseMatrixCSC(7, 5, colptr, rowval, nzval) == expected
        end

        nested_test("sizes are checked") do
            @test_throws "size(destination, 1)" copy_columns!(zeros(6, 5), values)
            @test_throws "column_offset" copy_columns!(zeros(7, 5), values; column_offset = 1)
            @test_throws "n_nonzeros_per_column" copy_columns!(
                zeros(Int, 6),
                zeros(Int, 35),
                zeros(35),
                values;
                n_nonzeros_per_column = [7, 7, 7, 7],
            )
            @test_throws "nnz_offset" copy_columns!(
                zeros(Int, 6),
                zeros(Int, 10),
                zeros(10),
                sparse_values;
                nnz_offset = 1,
            )
        end
    end

    nested_test("write_in_turn") do
        nested_test("the default only writes") do
            is_written = Ref(false)
            write_in_turn(zeros(3), 2) do
                is_written[] = true
                return nothing
            end
            @test is_written[]
        end

        nested_test("a late part bounds the held parts") do
            writer = PartsInOrderWriter()
            parallel_loop_wo_rng(1:200; name = "parts") do index
                write_in_turn(writer.turns, index, 4) do
                    if index == 1
                        sleep(0.2)
                    end
                    write_part!(writer, index)
                    return nothing
                end
                return nothing
            end
            @test writer.next_index == 201
            @test writer.max_held <= 4
        end

        nested_test("a failed part stops all waiting") do
            writer = PartsInOrderWriter()
            @test_throws "failed part" parallel_loop_wo_rng(1:200; name = "parts") do index
                write_in_turn(writer.turns, index, 4) do
                    if index == 1
                        sleep(0.2)
                        error("failed part")
                    end
                    write_part!(writer, index)
                    return nothing
                end
                return nothing
            end
            @test writer.next_index == 1
            @test writer.turns.has_failed
            write_in_turn(writer.turns, 300, 4) do
                write_part!(writer, 300)
                return nothing
            end
            @test 300 in writer.held_indices
        end
    end
end
