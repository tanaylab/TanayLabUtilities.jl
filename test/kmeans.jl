nested_test("kmeans") do
    # Two well separated clouds of five points each, so every correct clustering splits them the same way.
    values_of_points = Float64[
        0.0 0.1 0.2 0.1 0.0 10.0 10.1 10.2 10.1 10.0
        0.0 0.1 0.0 0.2 0.1 10.0 10.1 10.0 10.2 10.1
    ]

    function is_split_by_cloud(assignments::AbstractVector{<:Integer})::Bool
        return allequal(assignments[1:5]) && allequal(assignments[6:10]) && assignments[1] != assignments[6]
    end

    function make_buffers()::KMeansBuffers
        return KMeansBuffers{Float64}(; n_dims = 2, max_k = 4, n_points = 20)
    end

    nested_test("kmeans_in_buffers") do
        nested_test("without buffers") do
            result = kmeans_in_buffers(values_of_points, 2; rng = Random.Xoshiro(1))
            @test is_split_by_cloud(result.assignments)
        end

        nested_test("with buffers") do
            buffers = KMeansBuffers(make_buffers(); n_dims = 2, k = 2, n_points = 10)
            result = kmeans_in_buffers(values_of_points, 2; buffers, rng = Random.Xoshiro(1))
            @test result isa KmeansResultView
            @test is_split_by_cloud(result.assignments)
            @test sort(collect(result.counts)) == [5, 5]
        end

        nested_test("accessors") do
            result = kmeans_in_buffers(values_of_points, 2; buffers = make_buffers(), rng = Random.Xoshiro(1))
            @test Clustering.assignments(result) === result.assignments
            @test Clustering.counts(result) === result.counts
            @test Clustering.wcounts(result) === result.wcounts
            @test Clustering.nclusters(result) == 2
        end

        nested_test("with larger buffers") do
            result = kmeans_in_buffers(values_of_points, 2; buffers = make_buffers(), rng = Random.Xoshiro(1))
            @test is_split_by_cloud(result.assignments)
            @test sort(collect(result.counts)) == [5, 5]
        end

        nested_test("points of other kinds give the same clusters") do
            mask_of_points = Bool[0 1 0 1 1 0 1 0 1 1; 1 1 0 0 1 0 0 1 1 0]
            for (points, plain_points) in (
                (read_only_array(values_of_points), values_of_points),
                (view(hcat(values_of_points, values_of_points), :, 1:10), values_of_points),
                (mask_of_points, Float64.(mask_of_points)),
            )
                result = kmeans_in_buffers(points, 2; buffers = make_buffers(), rng = Random.Xoshiro(1))
                expected = kmeans_in_buffers(plain_points, 2; buffers = make_buffers(), rng = Random.Xoshiro(1))
                @test result.assignments == expected.assignments
                @test result.centers == expected.centers
            end
        end

        nested_test("points must be dense and column-major") do
            for points in (sparse(values_of_points), relayout(values_of_points))
                @test_throws "dense column-major points" kmeans_in_buffers(points, 2; buffers = make_buffers())
                @test_throws "dense column-major points" kmeans_in_buffers!(
                    points,
                    Float64[0.0 10.0; 0.0 10.0];
                    buffers = make_buffers(),
                )
            end
        end
    end

    nested_test("kmeans_in_buffers!") do
        nested_test("without buffers") do
            centers = Float64[0.0 10.0; 0.0 10.0]
            result = kmeans_in_buffers!(values_of_points, centers; rng = Random.Xoshiro(1))
            @test is_split_by_cloud(result.assignments)
        end

        nested_test("repicks a center with no points") do
            buffers = KMeansBuffers(make_buffers(); n_dims = 2, k = 2, n_points = 10)
            centers = Float64[0.0 100.0; 0.0 100.0]
            result = kmeans_in_buffers!(values_of_points, centers; buffers, rng = Random.Xoshiro(1))
            @test is_split_by_cloud(result.assignments)
        end

        nested_test("repicks a center that lost its points") do
            # The middle center has 2.0 and 2.9 after the first iteration, and loses both after its update. Removing
            # them leaves a rounding error in its sums, unless they are reset. After its repick, it has only 1.6.
            points = Float64[1.6 1.9 2.0 2.9 3.1 3.4; 0 0 0 0 0 0]
            initial_centers = Float64[1.4 2.5 3.6; 0 0 0]
            buffers = KMeansBuffers(make_buffers(); n_dims = 2, k = 3, n_points = 6)
            result = kmeans_in_buffers!(points, copy(initial_centers); buffers, maxiter = 1, rng = Random.Xoshiro(1))
            @test result.assignments == [1, 1, 1, 3, 3, 3]
            result = kmeans_in_buffers!(points, copy(initial_centers); buffers, rng = Random.Xoshiro(1))
            @test result.assignments == [2, 1, 1, 3, 3, 3]
            @test result.centers[:, 2] == [1.6, 0.0]
        end

        nested_test("repicks from unsigned points without wrapping") do
            # The costs pick the point at 20. The next draw's weights are then its squared distances from the others.
            points = UInt32[0 10 20]
            centers = zeros(1, 2)
            costs = [1e9, 1e9, 1e18]
            squared_distances = zeros(3)
            sampling_weights = zeros(3)
            rng = Random.Xoshiro(1)
            TanayLabUtilities.KMeans._repick_unused_centers!(
                centers,
                [2],
                points,
                costs,
                squared_distances,
                sampling_weights,
                rng,
            )
            @test centers[:, 2] == [20.0]
            @test sampling_weights == [400.0, 100.0, 0.0]
        end

        nested_test("repicks from Bool points") do
            # The costs pick the last point. The next draw's weights are then its squared distances from the others.
            points = Bool[0 1 1]
            centers = zeros(1, 2)
            sampling_weights = zeros(3)
            TanayLabUtilities.KMeans._repick_unused_centers!(
                centers,
                [2],
                points,
                [1e9, 1e9, 1e18],
                zeros(3),
                sampling_weights,
                Random.Xoshiro(1),
            )
            @test centers[:, 2] == [1.0]
            @test sampling_weights == [1.0, 0.0, 0.0]
        end

        nested_test("with larger buffers") do
            centers = Float64[0.0 100.0; 0.0 100.0]
            result = kmeans_in_buffers!(values_of_points, centers; buffers = make_buffers(), rng = Random.Xoshiro(1))
            @test is_split_by_cloud(result.assignments)
            @test sort(collect(result.counts)) == [5, 5]
        end

        nested_test("one cluster per point with larger buffers") do
            two_points = values_of_points[:, [1, 6]]
            result = kmeans_in_buffers!(two_points, zeros(2, 2); buffers = make_buffers(), rng = Random.Xoshiro(1))
            @test result.assignments == [1, 2]
            @test result.counts == [1, 1]
        end

        nested_test("one cluster per point") do
            two_points = values_of_points[:, [1, 6]]
            buffers = KMeansBuffers(make_buffers(); n_dims = 2, k = 2, n_points = 2)
            result = kmeans_in_buffers!(two_points, zeros(2, 2); buffers, rng = Random.Xoshiro(1))
            @test result.assignments == [1, 2]
            @test result.centers == two_points
            @test result.totalcost == 0
        end

        nested_test("a single cluster") do
            buffers = KMeansBuffers(make_buffers(); n_dims = 2, k = 1, n_points = 10)
            result = kmeans_in_buffers!(values_of_points, zeros(2, 1); buffers, rng = Random.Xoshiro(1))
            @test all(==(1), result.assignments)
            @test isapprox(vec(result.centers), vec(sum(values_of_points; dims = 2) ./ 10))
        end
    end

    nested_test("float32 points") do
        nested_test("costs are summed in float64") do
            n_dims = 20_000
            points = 1000.0f0 .+ randn(Random.Xoshiro(2), Float32, n_dims, 20)
            buffers = KMeansBuffers{Float32}(; n_dims, max_k = 2, n_points = 20)
            result = kmeans_in_buffers(points, 2; buffers, rng = Random.Xoshiro(1))
            expected_costs = [
                sum((Float64.(result.centers[:, result.assignments[point]]) .- Float64.(points[:, point])) .^ 2) for
                point in 1:20
            ]
            @test result.costs isa AbstractVector{Float32}
            @test all(abs.(result.costs .- Float32.(expected_costs)) .<= eps.(Float32.(expected_costs)))
            @test result.totalcost isa Float64
            @test isapprox(result.totalcost, sum(Float64, result.costs); rtol = 1e-12)
        end

        nested_test("centers are summed in float64") do
            n_points = 1_000_000
            points = Float32[fill(1000.1f0, 1, n_points) fill(2000.3f0, 1, n_points)]
            points .+= 0.01f0 .* randn(Random.Xoshiro(3), Float32, 1, 2 * n_points)
            buffers = KMeansBuffers{Float32}(; n_dims = 1, max_k = 2, n_points = 2 * n_points)
            result = kmeans_in_buffers!(points, Float32[1000.0 2000.0]; buffers, rng = Random.Xoshiro(1))
            expected_centers =
                [sum(Float64, points[1, 1:n_points]) sum(Float64, points[1, (n_points + 1):end])] ./ n_points
            @test isapprox(result.centers, expected_centers; rtol = 1e-7)
        end

        nested_test("centers are the means of their points") do
            # The centers after `maxiter` iterations are the means of the assignments after `maxiter - 1` iterations.
            # The last center starts with no points, so it is repicked, and its sums start again from zero.
            points = randn(Random.Xoshiro(13), Float32, 4, 2_000)
            initial_centers = points[:, 1:33]
            initial_centers[:, 33] .= 100
            for pruning in (false, true)
                buffers = KMeansBuffers{Float32}(; n_dims = 4, max_k = 33, n_points = 2_000, pruning)
                previous_assignments = nothing
                for maxiter in 1:8
                    result =
                        kmeans_in_buffers!(points, copy(initial_centers); buffers, maxiter, rng = Random.Xoshiro(1))
                    if previous_assignments !== nothing
                        for center_index in 1:33
                            member_indices = findall(==(center_index), previous_assignments)
                            if !isempty(member_indices)
                                expected_center =
                                    vec(sum(Float64, points[:, member_indices]; dims = 2)) ./ length(member_indices)
                                @test isapprox(result.centers[:, center_index], expected_center; atol = 1e-6)
                            end
                        end
                    end
                    previous_assignments = copy(result.assignments)
                end
            end
        end

        nested_test("ties go to the first center") do
            points = Float32[0 2 1; 0 0 5]
            buffers = KMeansBuffers{Float32}(; n_dims = 2, max_k = 2, n_points = 3)
            result = kmeans_in_buffers!(points, Float32[0 2; 0 0]; buffers, maxiter = 1, rng = Random.Xoshiro(1))
            @test result.assignments[3] == 1
        end

        nested_test("non-finite values are errors") do
            buffers = KMeansBuffers{Float32}(; n_dims = 2, max_k = 2, n_points = 3)
            for bad_value in (NaN32, Inf32)
                @test_throws "non-finite k-means point: 2" kmeans_in_buffers!(
                    Float32[0 bad_value 1; 0 0 5],
                    Float32[0 2; 0 0];
                    buffers,
                    rng = Random.Xoshiro(1),
                )
                @test_throws "non-finite k-means centers" kmeans_in_buffers!(
                    Float32[0 2 1; 0 0 5],
                    Float32[0 bad_value; 0 0];
                    buffers,
                    rng = Random.Xoshiro(1),
                )
            end
        end

        nested_test("parallel assignments are the same as serial ones") do
            # Enough points for several tiles. Inside a parallel loop, the assignments run serially.
            points = randn(Random.Xoshiro(4), Float32, 5, 2_000)
            initial_centers = points[:, 1:7]
            buffers = KMeansBuffers{Float32}(; n_dims = 5, max_k = 7, n_points = 2_000)
            parallel_result = kmeans_in_buffers!(points, copy(initial_centers); buffers, rng = Random.Xoshiro(1))
            parallel_assignments = copy(parallel_result.assignments)
            parallel_centers = copy(parallel_result.centers)
            serial_assignments = nothing
            serial_centers = nothing
            parallel_loop_wo_rng(1:1) do _
                serial_buffers = KMeansBuffers{Float32}(; n_dims = 5, max_k = 7, n_points = 2_000)
                serial_result =
                    kmeans_in_buffers!(points, copy(initial_centers); buffers = serial_buffers, rng = Random.Xoshiro(1))
                serial_assignments = copy(serial_result.assignments)
                serial_centers = copy(serial_result.centers)
                return nothing
            end
            @test parallel_assignments == serial_assignments
            @test parallel_centers == serial_centers
        end
    end

    nested_test("pruning") do
        # The same call with plain and with pruned assignments, which must give the same results, bit for bit.
        function is_same_with_pruning(
            points::AbstractMatrix{T},
            initial_centers::AbstractMatrix{T},
        )::Bool where {T <: AbstractFloat}
            n_dims, n_points = size(points)
            k = size(initial_centers, 2)
            results = map((false, true)) do pruning
                buffers = KMeansBuffers{T}(; n_dims, max_k = k, n_points, pruning)
                result = kmeans_in_buffers!(points, copy(initial_centers); buffers, rng = Random.Xoshiro(1))
                return (;
                    assignments = copy(result.assignments),
                    costs = copy(result.costs),
                    centers = copy(result.centers),
                    totalcost = result.totalcost,
                    iterations = result.iterations,
                )
            end
            return results[1].assignments == results[2].assignments &&
                   results[1].costs == results[2].costs &&
                   results[1].centers == results[2].centers &&
                   results[1].totalcost === results[2].totalcost &&
                   results[1].iterations == results[2].iterations
        end

        nested_test("many centers") do
            points = randn(Random.Xoshiro(5), Float32, 5, 3_000)
            @test is_same_with_pruning(points, points[:, 1:40])
        end

        nested_test("large dimensions") do
            points = randn(Random.Xoshiro(6), Float32, 40, 1_500)
            @test is_same_with_pruning(points, points[:, 1:24])
        end

        nested_test("ties") do
            points = Float32.(rand(Random.Xoshiro(7), 0:3, 3, 2_000))
            @test is_same_with_pruning(points, points[:, 1:64])
        end

        nested_test("a center with no points") do
            points = randn(Random.Xoshiro(8), Float32, 4, 2_000)
            initial_centers = points[:, 1:33]
            initial_centers[:, 33] .= 100
            @test is_same_with_pruning(points, initial_centers)
        end

        nested_test("float64 points") do
            points = randn(Random.Xoshiro(9), Float64, 6, 2_500)
            @test is_same_with_pruning(points, points[:, 1:48])
        end

        nested_test("seeded") do
            points = randn(Random.Xoshiro(10), Float32, 5, 3_000)
            results = map((false, true)) do pruning
                buffers = KMeansBuffers{Float32}(; n_dims = 5, max_k = 40, n_points = 3_000, pruning)
                result = kmeans_in_buffers(points, 40; buffers, rng = Random.Xoshiro(1))
                return (copy(result.assignments), result.totalcost)
            end
            @test results[1][1] == results[2][1]
            @test results[1][2] === results[2][2]
        end

        nested_test("larger buffers") do
            points = randn(Random.Xoshiro(12), Float32, 5, 3_000)
            initial_centers = points[:, 1:40]
            results = map((false, true)) do pruning
                buffers = KMeansBuffers{Float32}(; n_dims = 9, max_k = 50, n_points = 4_000, pruning)
                result = kmeans_in_buffers!(points, copy(initial_centers); buffers, rng = Random.Xoshiro(1))
                return (copy(result.assignments), copy(result.costs), result.totalcost, result.iterations)
            end
            @test results[1][1] == results[2][1]
            @test results[1][2] == results[2][2]
            @test results[1][3] === results[2][3]
            @test results[1][4] == results[2][4]
        end

        nested_test("few centers are not pruned") do
            points = randn(Random.Xoshiro(11), Float32, 5, 1_000)
            @test is_same_with_pruning(points, points[:, 1:8])
        end
    end

    nested_test("kmeans_in_rounds") do
        nested_test("default") do
            result = kmeans_in_rounds(values_of_points, 2; rounds = 3, rng = Random.Xoshiro(1))
            @test is_split_by_cloud(result.assignments)
        end

        nested_test("buffers") do
            result = kmeans_in_rounds(
                values_of_points,
                2;
                buffers = (make_buffers(), make_buffers()),
                rounds = 3,
                rng = Random.Xoshiro(1),
            )
            @test is_split_by_cloud(result.assignments)
        end

        nested_test("buffer_pool") do
            buffer_pool = Channel{KMeansBuffers}(Threads.nthreads())
            for _ in 1:Threads.nthreads()
                put!(buffer_pool, make_buffers())
            end
            result = kmeans_in_rounds(values_of_points, 2; buffer_pool, rounds = 3, rng = Random.Xoshiro(1))
            @test is_split_by_cloud(result.assignments)

            centers = Float64[0.0 10.0; 0.0 10.0]
            result = kmeans_in_rounds(values_of_points, 2; centers, buffer_pool, rounds = 2, rng = Random.Xoshiro(1))
            @test is_split_by_cloud(result.assignments)
        end

        nested_test("buffer_pool keeps one result") do
            n_points = 10_000
            many_points = rand(Random.Xoshiro(1), 2, n_points)
            buffer_pool = Channel{KMeansBuffers}(Threads.nthreads())
            for _ in 1:Threads.nthreads()
                put!(buffer_pool, KMeansBuffers{Float64}(; n_dims = 2, max_k = 4, n_points))
            end
            run_rounds(rounds) = kmeans_in_rounds(many_points, 3; buffer_pool, rounds, rng = Random.Xoshiro(1))
            run_rounds(1)
            run_rounds(8)
            allocated_by_one_round = @allocated run_rounds(1)
            allocated_by_eight_rounds = @allocated run_rounds(8)
            @test allocated_by_eight_rounds - allocated_by_one_round < (sizeof(Int) + sizeof(Float64)) * n_points
        end

        nested_test("centers") do
            centers = Float64[0.0 10.0; 0.0 10.0]
            result = kmeans_in_rounds(
                values_of_points,
                2;
                centers,
                buffers = (make_buffers(), make_buffers()),
                rounds = 2,
                rng = Random.Xoshiro(1),
            )
            @test is_split_by_cloud(result.assignments)
        end

        nested_test("min_size") do
            result = kmeans_in_rounds(values_of_points, 2; min_size = 3, rounds = 3, rng = Random.Xoshiro(1))
            @test is_split_by_cloud(result.assignments)
        end
    end
end
