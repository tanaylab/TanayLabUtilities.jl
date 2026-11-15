"""
Higher-level K-Means functions.
"""
module KMeans

export KMeansBuffers
export KmeansResultView
export kmeans_in_buffers
export kmeans_in_buffers!
export kmeans_in_rounds

using Clustering
import Clustering.assignments
import Clustering.counts
import Clustering.nclusters
import Clustering.wcounts
using Distances
using LoopVectorization
using Random
using StatsBase

using ..Documentation
using ..FlameTime
using ..MatrixFormats
using ..MatrixLayouts
using ..ParallelLoops
using ..Types

import Random.default_rng

# The squared distance of each column of `X` from the vector `v`, summed in `Float64`.
function _sq_euclidean_colwise!(
    ds::AbstractVector{Float64},
    X::AbstractMatrix{<:Real},
    v::AbstractVector{<:Real},
)::Nothing
    d = length(v)
    n = size(X, 2)
    @check_turbo_vector(ds)
    @check_turbo_matrix(X)
    @check_turbo_vector(v)
    @turbo for j in 1:n
        s = 0.0
        for l in 1:d
            diff = Float64(X[l, j] - v[l])
            s += diff * diff
        end
        ds[j] = s
    end
    return nothing
end

"""
    KMeansBuffers{T}(; n_dims::Integer, max_k::Integer, n_points::Integer)::KMeansBuffers where {T<: AbstractFloat}
    KMeansBuffers(buffers::KMeansBuffers{T}; n_dims::Integer, k::Integer, n_points::Integer) where {T <: AbstractFloat}

Pre-allocate buffers for allocation-free K-Means computation. Create a smaller view sharing the storage with
`KMeansBuffers(buffers; n_dims, k, n_points)`. The centers and the costs are of type `T`; the sums of the centers are
`Float64`.
"""
struct KMeansBuffers{T <: AbstractFloat}
    centers::AbstractMatrix{T}               # d × k: working copy of centers
    flipped_points::AbstractMatrix{T}        # n × d: the points, for computing their distances to the centers
    center_sums::AbstractMatrix{Float64}     # d × k: the sums of the points of each center
    assignments::AbstractVector{Int}         # n: point-to-cluster assignments
    nearest_centers::AbstractVector{Int}     # n: scratch (the nearest center to each point so far)
    costs::AbstractVector{T}                 # n: assignment costs
    counts::AbstractVector{Int}              # k: points per cluster
    wcounts::AbstractVector{Int}             # k: weighted counts (Int for unweighted)
    to_update::AbstractVector{Bool}          # k: which centers need update
    unused::Vector{Int}                      # <=k: clusters with no points (dynamic)
    ds::AbstractVector{Float64}              # n: scratch (repick / seed mincosts)
    tcosts::AbstractVector{Float64}          # n: scratch (repick / seed tmpcosts)
    seed_indices::AbstractVector{Int}        # k: seed point indices for kmpp
end

function KMeansBuffers{T}(; n_dims::Integer, max_k::Integer, n_points::Integer) where {T <: AbstractFloat}
    return KMeansBuffers{T}(
        Matrix{T}(undef, n_dims, max_k),          # centers
        Matrix{T}(undef, n_points, n_dims),       # flipped_points
        Matrix{Float64}(undef, n_dims, max_k),    # center_sums
        Vector{Int}(undef, n_points),             # assignments
        Vector{Int}(undef, n_points),             # nearest_centers
        Vector{T}(undef, n_points),               # costs
        Vector{Int}(undef, max_k),                # counts
        Vector{Int}(undef, max_k),                # wcounts
        Vector{Bool}(undef, max_k),               # to_update
        sizehint!(Vector{Int}(), max_k),          # unused
        Vector{Float64}(undef, n_points),         # ds
        Vector{Float64}(undef, n_points),         # tcosts
        Vector{Int}(undef, max_k),                # seed_indices
    )
end

function KMeansBuffers(
    buffers::KMeansBuffers{T};
    n_dims::Integer,
    k::Integer,
    n_points::Integer,
) where {T <: AbstractFloat}
    return KMeansBuffers{T}(
        @view(buffers.centers[1:n_dims, 1:k]),                # centers
        @view(buffers.flipped_points[1:n_points, 1:n_dims]),  # flipped_points
        @view(buffers.center_sums[1:n_dims, 1:k]),            # center_sums
        @view(buffers.assignments[1:n_points]),               # assignments
        @view(buffers.nearest_centers[1:n_points]),           # nearest_centers
        @view(buffers.costs[1:n_points]),               # costs
        @view(buffers.counts[1:k]),                     # counts
        @view(buffers.wcounts[1:k]),                    # wcounts
        @view(buffers.to_update[1:k]),                  # to_update
        buffers.unused,                                 # unused (shared)
        @view(buffers.ds[1:n_points]),                  # ds
        @view(buffers.tcosts[1:n_points]),              # tcosts
        @view(buffers.seed_indices[1:k]),               # seed_indices
    )
end

"""
    KmeansResultView

A view into `KMeansBuffers` that provides the same accessor interface as `Clustering.KmeansResult`
(`assignments`, `counts`, `wcounts`, `nclusters`, `totalcost`) without allocating. The total cost is `Float64`.
"""
struct KmeansResultView{T <: AbstractFloat}
    centers::AbstractMatrix{T}
    assignments::AbstractVector{Int}
    costs::AbstractVector{T}
    counts::AbstractVector{Int}
    wcounts::AbstractVector{Int}
    totalcost::Float64
    iterations::Int
    converged::Bool
end

Clustering.assignments(r::KmeansResultView) = r.assignments
Clustering.counts(r::KmeansResultView) = r.counts
Clustering.wcounts(r::KmeansResultView) = r.wcounts
Clustering.nclusters(r::KmeansResultView) = length(r.counts)

"""
    kmeans_in_buffers!(
        X::AbstractMatrix{<:Real},
        centers::AbstractMatrix{<:AbstractFloat};
        buffers::Maybe{KMeansBuffers} = $(DEFAULT.buffers),
        maxiter::Integer = $(DEFAULT.maxiter),
        tol::Real = $(DEFAULT.tol),
        distance::SemiMetric = $(DEFAULT.distance),
        rng::AbstractRNG = default_rng(),
    )::Union{KmeansResult, KmeansResultView}

Same as `kmeans!`, but if `buffers` are specified, run allocation-free code. Seeding is restricted to `:kmpp`.
Implementation is otherwise the same as `Clustering.kmeans!`, except that with `buffers`, the distances, the total cost
and the sums of the centers are summed in `Float64` (the costs and the centers keep the type of the `centers`, and the
total cost is `Float64`).

The `buffers` must have room for at least the dimensions and points of `X` and the clusters of `centers`. Only the
part of them that fits these sizes is used.
"""
@documented function kmeans_in_buffers!(
    X::AbstractMatrix{<:Real},
    centers::AbstractMatrix{<:AbstractFloat};
    buffers::Maybe{KMeansBuffers} = nothing,
    maxiter::Integer = 100,
    tol::Real = 1.0e-6,
    distance::SemiMetric = SqEuclidean(),
    rng::AbstractRNG = default_rng(),
)::Union{KmeansResult, KmeansResultView}
    if buffers === nothing
        return Clustering.kmeans!(X, centers; maxiter, tol, distance, rng)
    end

    @assert distance isa SqEuclidean "Buffered kmeans only supports SqEuclidean, got: $(typeof(distance))"

    d, n = size(X)
    dc, k = size(centers)
    d == dc || throw(DimensionMismatch("Inconsistent array dimensions for `X` and `centers`."))
    (1 <= k <= n) || throw(ArgumentError("k must be from 1:n (n=$n), k=$k given."))
    buffers = _sized_buffers(buffers; n_dims = d, k, n_points = n)

    if k == n
        copyto!(centers, X)
        buffers.assignments .= 1:k
        fill!(buffers.costs, 0)
        fill!(buffers.counts, 1)
        fill!(buffers.wcounts, 1)
        return KmeansResultView(
            centers,
            buffers.assignments,
            buffers.costs,
            buffers.counts,
            buffers.wcounts,
            0.0,
            0,
            true,
        )
    end

    if k == 1
        _mean_center!(centers, buffers.center_sums, X)
    end

    return _kmeans_buffered!(X, centers, buffers, Int(maxiter), Float64(tol), rng)
end

"""
    kmeans_in_buffers(
        X::AbstractMatrix{<:Real},
        k::Integer;
        buffers::Maybe{KMeansBuffers} = $(DEFAULT.buffers),
        maxiter::Integer = $(DEFAULT.maxiter),
        tol::Real = $(DEFAULT.tol),
        distance::SemiMetric = $(DEFAULT.distance),
        rng::AbstractRNG = default_rng(),
    )::Union{KmeansResult, KmeansResultView}

Same as `kmeans`, but if `buffers` are specified, run allocation-free code. Seeding is restricted to `:kmpp`.
Implementation is otherwise identical to `Clustering.kmeans`.

The `buffers` must have room for at least the dimensions and points of `X` and `k` clusters. Only the part of them
that fits these sizes is used.
"""
@documented function kmeans_in_buffers(
    X::AbstractMatrix{<:Real},
    k::Integer;
    buffers::Maybe{KMeansBuffers} = nothing,
    maxiter::Integer = 100,
    tol::Real = 1.0e-6,
    distance::SemiMetric = SqEuclidean(),
    rng::AbstractRNG = default_rng(),
)::Union{KmeansResult, KmeansResultView}
    if buffers === nothing
        return Clustering.kmeans(X, k; maxiter, tol, distance, rng)
    end

    @assert distance isa SqEuclidean "Buffered kmeans only supports SqEuclidean, got: $(typeof(distance))"

    d, n = size(X)
    (1 <= k <= n) || throw(ArgumentError("k must be from 1:n (n=$n), k=$k given."))
    buffers = _sized_buffers(buffers; n_dims = d, k, n_points = n)

    _kmpp_seed!(X, k, buffers, rng)
    @views copyto!(buffers.centers[:, 1:k], X[:, buffers.seed_indices[1:k]])

    return kmeans_in_buffers!(X, @view(buffers.centers[:, 1:k]); buffers, maxiter, tol, distance, rng)
end

# The part of the `buffers` that fits the input. Buffers of exactly this size are returned as they are.
function _sized_buffers(buffers::KMeansBuffers; n_dims::Integer, k::Integer, n_points::Integer)::KMeansBuffers
    if _are_sized(buffers.centers, buffers.assignments, n_dims, k, n_points)
        return buffers
    else
        return KMeansBuffers(buffers; n_dims, k, n_points)
    end
end

# Whether the `centers` are `n_dims` × `k` and the `assignments` are of `n_points`. This is a function barrier for the
# abstract field types of `KMeansBuffers`.
function _are_sized(
    centers::AbstractMatrix,
    assignments::AbstractVector,
    n_dims::Integer,
    k::Integer,
    n_points::Integer,
)::Bool
    return size(centers) == (n_dims, k) && length(assignments) == n_points
end

function _kmpp_seed!(X::AbstractMatrix{<:Real}, k::Integer, buffers::KMeansBuffers, rng::AbstractRNG)::Nothing
    n = size(X, 2)
    iseeds = buffers.seed_indices
    mincosts = buffers.ds
    tmpcosts = buffers.tcosts

    p = rand(rng, 1:n)
    iseeds[1] = p

    if k > 1
        _sq_euclidean_colwise!(mincosts, X, view(X, :, p))
        mincosts[p] = 0

        @check_turbo_vector(mincosts)
        @check_turbo_vector(tmpcosts)
        for j in 2:k
            p = wsample(rng, 1:n, mincosts)
            iseeds[j] = p
            _sq_euclidean_colwise!(tmpcosts, X, view(X, :, p))
            @turbo for i in eachindex(mincosts)
                mincosts[i] = min(mincosts[i], tmpcosts[i])
            end
            mincosts[p] = 0
        end
    end

    return nothing
end

function _kmeans_buffered!(
    X::AbstractMatrix{<:Real},
    centers::AbstractMatrix{<:AbstractFloat},
    buffers::KMeansBuffers,
    maxiter::Int,
    tol::Float64,
    rng::AbstractRNG,
)::Union{KmeansResult, KmeansResultView}
    k = size(centers, 2)

    assignments = buffers.assignments
    costs = buffers.costs
    counts = buffers.counts
    wcounts = buffers.wcounts
    to_update = buffers.to_update
    unused = buffers.unused

    center_sums = buffers.center_sums
    nearest_centers = buffers.nearest_centers
    nearest_distances = buffers.ds

    # The distances are computed from a copy of the points whose rows are the points, so the loop across the points
    # reads contiguous memory.
    flipped_points = buffers.flipped_points
    relayout!(flip(flipped_points), X)

    _update_assignments!(
        centers,
        flipped_points,
        assignments,
        costs,
        counts,
        to_update,
        unused,
        nearest_centers,
        nearest_distances;
        is_init = true,
    )
    objv = sum(Float64, costs)

    t = 0
    converged = false

    while !converged && t < maxiter
        t += 1

        _update_centers!(X, assignments, to_update, centers, center_sums, wcounts)

        if !isempty(unused)
            _repick_unused_centers!(centers, unused, X, costs, buffers.ds, buffers.tcosts, rng)
            for i in unused
                to_update[i] = true
            end
        end

        _update_assignments!(
            centers,
            flipped_points,
            assignments,
            costs,
            counts,
            to_update,
            unused,
            nearest_centers,
            nearest_distances;
            is_init = false,
        )

        prev_objv = objv
        objv = sum(Float64, costs)
        objv_change = objv - prev_objv

        if (k == 1) || (abs(objv_change) < tol)
            converged = true
        end
    end

    return KmeansResultView(centers, assignments, costs, counts, wcounts, objv, t, converged)
end

# The number of points whose distances to each center are computed together, so their rows of the flipped points stay
# in the L1 cache while the centers pass over them.
const ASSIGNMENT_TILE_SIZE = 256

# Update the nearest center of each point of the tile `tile_index` (and its distance) with each of the `centers`.
function _assign_tile!(
    centers::AbstractMatrix{<:AbstractFloat},
    flipped_points::AbstractMatrix{<:Real},
    nearest_centers::AbstractVector{Int},
    nearest_distances::AbstractVector{Float64},
    tile_index::Integer,
)::Nothing
    n, d = size(flipped_points)
    first_point = (tile_index - 1) * ASSIGNMENT_TILE_SIZE + 1
    last_point = min(first_point + ASSIGNMENT_TILE_SIZE - 1, n)
    @check_turbo_matrix(centers)
    @check_turbo_matrix(flipped_points)
    @check_turbo_vector(nearest_centers)
    @check_turbo_vector(nearest_distances)
    for i in axes(centers, 2)
        @turbo for j in first_point:last_point
            s = 0.0
            for l in 1:d
                diff = Float64(flipped_points[j, l] - centers[l, i])
                s += diff * diff
            end
            is_closer = s < nearest_distances[j]
            nearest_distances[j] = ifelse(is_closer, s, nearest_distances[j])
            nearest_centers[j] = ifelse(is_closer, i, nearest_centers[j])
        end
    end
    return nothing
end

function _update_assignments!(
    centers::AbstractMatrix{<:AbstractFloat},
    flipped_points::AbstractMatrix{<:Real},
    assignments::AbstractVector{Int},
    costs::AbstractVector{<:AbstractFloat},
    counts::AbstractVector{Int},
    to_update::AbstractVector{Bool},
    unused::Vector{Int},
    nearest_centers::AbstractVector{Int},
    nearest_distances::AbstractVector{Float64};
    is_init::Bool,
)::Nothing
    n = size(flipped_points, 1)
    k = size(centers, 2)

    fill!(counts, 0)
    empty!(unused)
    fill!(to_update, is_init)

    @assert all(isfinite, centers) "non-finite k-means centers"

    # Each point keeps the first center at its minimal distance. A non-finite point has no finite distance, so it
    # keeps none. The `Inf` only seeds the minimum (approved). The assert after the tiles checks that each point found a
    # center.
    fill!(nearest_centers, 0)
    fill!(nearest_distances, Inf)
    # The tiles are fixed, and each writes only its own points, so the results don't depend on the number of threads.
    # Inside another parallel loop, the tiles run in a plain loop, which doesn't allocate.
    n_tiles = cld(n, ASSIGNMENT_TILE_SIZE)
    if is_in_parallel_loop()
        for tile_index in 1:n_tiles
            _assign_tile!(centers, flipped_points, nearest_centers, nearest_distances, tile_index)
        end
    else
        parallel_loop_wo_rng(1:n_tiles; name = "kmeans_assignments") do tile_index
            _assign_tile!(centers, flipped_points, nearest_centers, nearest_distances, tile_index)
            return nothing
        end
    end

    @inbounds for j in 1:n
        min_a = nearest_centers[j]
        @assert min_a > 0 "non-finite k-means point: $(j)"
        min_cost = nearest_distances[j]

        if !is_init
            pa = assignments[j]
            if pa != min_a
                to_update[min_a] = true
                to_update[pa] = true
            end
        end
        assignments[j] = min_a
        costs[j] = min_cost
        counts[min_a] += 1
    end

    for i in 1:k
        if counts[i] == 0
            push!(unused, i)
            to_update[i] = false
        end
    end

    return nothing
end

function _update_centers!(
    X::AbstractMatrix{<:Real},
    assignments::AbstractVector{Int},
    to_update::AbstractVector{Bool},
    centers::AbstractMatrix{<:AbstractFloat},
    center_sums::AbstractMatrix{Float64},
    wcounts::AbstractVector{Int},
)::Nothing
    d, n = size(X)
    k = size(centers, 2)

    @inbounds for j in 1:k
        if to_update[j]
            wcounts[j] = 0
            for i in 1:d
                center_sums[i, j] = 0.0
            end
        end
    end

    @inbounds for j in 1:n
        cj = assignments[j]
        if to_update[cj]
            for i in 1:d
                center_sums[i, cj] += X[i, j]
            end
            wcounts[cj] += 1
        end
    end

    @inbounds for j in 1:k
        if to_update[j]
            cj = wcounts[j]
            @assert cj > 0
            for i in 1:d
                centers[i, j] = center_sums[i, j] / cj
            end
        end
    end

    return nothing
end

# Set the single center to the mean of all the points of `X`, summed in `Float64`.
function _mean_center!(
    centers::AbstractMatrix{<:AbstractFloat},
    center_sums::AbstractMatrix{Float64},
    X::AbstractMatrix{<:Real},
)::Nothing
    d, n = size(X)
    @assert n > 0
    @inbounds for i in 1:d
        center_sums[i, 1] = 0.0
    end
    @inbounds for j in 1:n
        for i in 1:d
            center_sums[i, 1] += X[i, j]
        end
    end
    @inbounds for i in 1:d
        centers[i, 1] = center_sums[i, 1] / n
    end
    return nothing
end

function _repick_unused_centers!(
    centers::AbstractMatrix{<:AbstractFloat},
    unused::Vector{Int},
    X::AbstractMatrix{<:Real},
    costs::AbstractVector{<:Real},
    ds::AbstractVector{<:Real},
    sampling_weights::AbstractVector{<:Real},
    rng::AbstractRNG,
)::Nothing
    n = size(X, 2)
    copyto!(sampling_weights, costs)

    @check_turbo_vector(sampling_weights)
    @check_turbo_vector(ds)
    for i in unused
        j = wsample(rng, 1:n, sampling_weights)
        centers[:, i] .= view(X, :, j)
        _sq_euclidean_colwise!(ds, X, view(X, :, j))
        ds[j] = 0
        @turbo for l in eachindex(sampling_weights)
            sampling_weights[l] = min(sampling_weights[l], ds[l])
        end
    end

    return nothing
end

"""
    kmeans_in_rounds(
        values_of_points::AbstractMatrix{<:AbstractFloat},
        k::Integer;
        centers::Maybe{AbstractMatrix{<:AbstractFloat}} = $(DEFAULT.centers),
        buffers::Maybe{Tuple{KMeansBuffers, KMeansBuffers}} = $(DEFAULT.buffers),
        buffer_pool::Maybe{Channel} = $(DEFAULT.buffer_pool),
        rounds::Integer = $(DEFAULT.rounds),
        min_size::Maybe{Int} = $(DEFAULT.min_size),
        rng::AbstractRNG = default_rng(),
    )::Union{KmeansResult, KmeansResultView}

Run `kmeans` multiple times with different random seeds (using `rng`) and return the best results. This is needed
because K-Means is a heuristic and tends to occasionally get stuck in a local minimum.

If `buffer_pool` is specified (a `Channel{KMeansBuffers}` sized to the available concurrency), the rounds run in
parallel via a nested [`parallel_loop_with_rng`](@ref), which seeds each round's rng reproducibly from `rng` and the
round index. Each round takes a `KMeansBuffers` from the pool, runs allocation-free [`kmeans_in_buffers`](@ref) /
[`kmeans_in_buffers!`](@ref), and returns the buffer to the pool. A round whose result is the best so far copies it
into the single returned result. Rounds with equal scores are ranked by their index, so the winner doesn't depend on
the order in which the rounds finish. Mutually exclusive with `buffers`.

If `buffers` (the legacy swap pair) is specified, runs allocation-free serially: each round overwrites the
`current_buf` and swaps it with `best_buf` when it improves.

If neither is specified (the default), falls back to using `Clustering.kmeans` / `Clustering.kmeans!`, allocating per
round.

If `min_size` is specified, rounds are ranked first by the number of clusters whose count is below `min_size`
(smaller is better) and then by the kmeans cost; otherwise rounds are ranked by the cost alone.
"""
@documented function kmeans_in_rounds(
    values_of_points::AbstractMatrix{<:AbstractFloat},
    k::Integer;
    centers::Maybe{AbstractMatrix{<:AbstractFloat}} = nothing,
    buffers::Maybe{Tuple{KMeansBuffers, KMeansBuffers}} = nothing,
    buffer_pool::Maybe{Channel} = nothing,
    rounds::Integer = 10,
    min_size::Maybe{Int} = nothing,
    rng::AbstractRNG = default_rng(),
)::Union{KmeansResult, KmeansResultView}
    @assert buffers === nothing || buffer_pool === nothing
    if buffer_pool !== nothing
        return kmeans_in_rounds_parallel(values_of_points, k; centers, buffer_pool, rounds, min_size, rng)
    end
    if buffers !== nothing
        n_dims = size(values_of_points, 1)
        n_points = size(values_of_points, 2)
        buffers = (KMeansBuffers(buffers[1]; n_dims, k, n_points), KMeansBuffers(buffers[2]; n_dims, k, n_points))
    end
    best_buf = buffers === nothing ? nothing : buffers[1]
    current_buf = buffers === nothing ? nothing : buffers[2]
    # The `typemax(Float64)` (an `Inf`) only seeds the best score (approved); the assert after the rounds checks one
    # won.
    best_score = (typemax(Int), typemax(Float64))
    best_kmeans_result = nothing

    for _ in 1:rounds
        round_buf = current_buf
        if centers === nothing
            kmeans_result = flame_timed("kmeans") do
                return kmeans_in_buffers(values_of_points, k; buffers = round_buf, rng)
            end
        else
            if round_buf !== nothing
                copyto!(@view(round_buf.centers[:, 1:k]), centers)
            end
            kmeans_result = flame_timed("kmeans") do
                return kmeans_in_buffers!(
                    values_of_points,
                    round_buf === nothing ? copy(centers) : @view(round_buf.centers[:, 1:k]);
                    buffers = round_buf,
                    rng,
                )
            end
        end

        n_below_min = min_size === nothing ? 0 : count(<(min_size), counts(kmeans_result))
        score = (n_below_min, Float64(kmeans_result.totalcost))
        if score < best_score
            best_score = score
            best_kmeans_result = kmeans_result
            if buffers !== nothing
                best_buf, current_buf = current_buf, best_buf
            end
        end
    end

    @assert best_kmeans_result !== nothing
    return best_kmeans_result
end

# Parallel implementation of `kmeans_in_rounds`: each round runs as a nested task via `parallel_loop_with_rng` (which
# handles the reproducible per-round rng), with its own per-round buffer taken from `buffer_pool`. A round whose
# result is the best so far (by its score, then by its index) copies it into the single owned result, so the buffer
# can be returned to the pool immediately.
function kmeans_in_rounds_parallel(
    values_of_points::AbstractMatrix{<:AbstractFloat},
    k::Integer;
    centers::Maybe{AbstractMatrix{<:AbstractFloat}},
    buffer_pool::Channel,
    rounds::Integer,
    min_size::Maybe{Int},
    rng::AbstractRNG,
)::KmeansResultView
    return kmeans_in_rounds_parallel(
        buffers_element_type(fetch(buffer_pool)),
        values_of_points,
        k;
        centers,
        buffer_pool,
        rounds,
        min_size,
        rng,
    )
end

function kmeans_in_rounds_parallel(
    ::Type{T},
    values_of_points::AbstractMatrix{<:AbstractFloat},
    k::Integer;
    centers::Maybe{AbstractMatrix{<:AbstractFloat}},
    buffer_pool::Channel,
    rounds::Integer,
    min_size::Maybe{Int},
    rng::AbstractRNG,
)::KmeansResultView{T} where {T <: AbstractFloat}
    n_dims = size(values_of_points, 1)
    n_points = size(values_of_points, 2)

    best_centers = Matrix{T}(undef, n_dims, k)
    best_assignments = Vector{Int}(undef, n_points)
    best_costs = Vector{T}(undef, n_points)
    best_counts = Vector{Int}(undef, k)
    best_wcounts = Vector{Int}(undef, k)
    best_totalcost = Ref(0.0)
    best_iterations = Ref(0)
    is_best_converged = Ref(false)
    # The `typemax(Float64)` (an `Inf`) only seeds the best key (approved); the assert after the rounds checks one won.
    best_key = Ref((typemax(Int), typemax(Float64), typemax(Int)))
    best_lock = ReentrantLock()

    parallel_loop_with_rng(
        1:rounds;
        nested = true,
        policy = :greedy,
        name = "kmeans_in_rounds",
        rng,
    ) do round_index, round_rng
        full_buffer = take!(buffer_pool)
        try
            round_buffer = KMeansBuffers(full_buffer; n_dims, k, n_points)
            kmeans_result = if centers === nothing
                kmeans_in_buffers(values_of_points, k; buffers = round_buffer, rng = round_rng)
            else
                copyto!(@view(round_buffer.centers[:, 1:k]), centers)
                kmeans_in_buffers!(
                    values_of_points,
                    @view(round_buffer.centers[:, 1:k]);
                    buffers = round_buffer,
                    rng = round_rng,
                )
            end

            n_below_min = min_size === nothing ? 0 : count(<(min_size), kmeans_result.counts)
            key = (n_below_min, Float64(kmeans_result.totalcost), round_index)
            lock(best_lock) do
                if key < best_key[]
                    best_key[] = key
                    copyto!(best_centers, kmeans_result.centers)
                    copyto!(best_assignments, kmeans_result.assignments)
                    copyto!(best_costs, kmeans_result.costs)
                    copyto!(best_counts, kmeans_result.counts)
                    copyto!(best_wcounts, kmeans_result.wcounts)
                    best_totalcost[] = kmeans_result.totalcost
                    best_iterations[] = kmeans_result.iterations
                    is_best_converged[] = kmeans_result.converged
                end
                return nothing
            end
        finally
            put!(buffer_pool, full_buffer)
        end
        return nothing
    end

    @assert best_key[][3] <= rounds
    return KmeansResultView(
        best_centers,
        best_assignments,
        best_costs,
        best_counts,
        best_wcounts,
        best_totalcost[],
        best_iterations[],
        is_best_converged[],
    )
end

# The element type of the values of some `buffers`.
function buffers_element_type(::KMeansBuffers{T})::Type where {T <: AbstractFloat}
    return T
end

end
