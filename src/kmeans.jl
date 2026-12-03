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
using SparseArrays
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

# Pruned assignments. The centers are split into groups, and each point keeps a lower bound on its distance to the
# centers of each group other than its own (Yinyang k-means). A point whose own distance is below a group's bound skips
# the group's centers. This gives the same results as the plain assignment: a center is skipped only if it is strictly
# farther than the point's center, so ties still go to the first center, and every computed distance has the plain
# kernel's arithmetic. The points that kept their center since the last re-sort are searched in place in the flipped
# points, sorted by their centers; the points that moved since are gathered from their columns and searched apart.

# Below this many centers, the plain assignment is faster.
const MIN_PRUNED_K = 32

# With at least this many dimensions, pruning is faster from `MIN_PRUNED_K_OF_LARGE_DIMS` centers.
const MIN_LARGE_DIMS = 31

# The fewest centers for pruning with at least `MIN_LARGE_DIMS` dimensions.
const MIN_PRUNED_K_OF_LARGE_DIMS = 24

# The centers per group, from `MIN_PRUNED_K` centers.
const CENTERS_PER_GROUP = 32

# The centers per group, below `MIN_PRUNED_K` centers.
const CENTERS_PER_GROUP_OF_SMALL_K = 12

# When more than this fraction of the points moved since the last re-sort, the flipped points are sorted again.
const MAX_STRAYS_FRACTION = 0.1

# A group needed by at most this fraction of a tile's points is searched for these points only, gathered.
const MAX_GATHERED_FRACTION = 0.5

# The relative margin a bound must clear to skip a distance, covering the rounding of the bounds.
const BOUND_MARGIN = 1e-9

# Whether to prune the assignments of `k` centers in `n_dims` dimensions.
function _is_pruned_by_size(n_dims::Integer, k::Integer)::Bool
    return k >= MIN_PRUNED_K || (n_dims >= MIN_LARGE_DIMS && k >= MIN_PRUNED_K_OF_LARGE_DIMS)
end

# The number of groups for pruning the assignments of `k` centers.
function _n_groups(k::Integer)::Int
    return cld(k, k >= MIN_PRUNED_K ? CENTERS_PER_GROUP : CENTERS_PER_GROUP_OF_SMALL_K)
end

# The most groups for any number of centers up to `max_k`.
function _max_n_groups(max_k::Integer)::Int
    return max(_n_groups(max_k), _n_groups(min(max_k, MIN_PRUNED_K - 1)))
end

# The buffers of the pruned assignments, for up to `max_k` centers, `n_points` points and `n_dims` dimensions. The rows
# of the tile buffers are a tile's points; their columns, where they have any, are groups.
struct PruningBuffers{T <: AbstractFloat}
    group_per_center::Vector{Int}
    center_per_group_position::Vector{Int}           # the centers, by group
    first_position_per_group::Vector{Int}            # into `center_per_group_position`, and one past the last group
    group_centers::Matrix{Float64}                   # d x groups: the mean of each group's centers, for grouping them
    n_centers_per_group::Vector{Int}
    group_ordered_centers::Matrix{T}                 # k x d: the centers, by group
    previous_centers::Matrix{T}                      # d x k
    max_movement_per_group::Vector{Float64}
    point_per_slot::Vector{Int}                      # the flipped points' rows, sorted by center at the last re-sort
    home_point_per_slot::Vector{Int}                 # 0 for a point that moved since the last re-sort
    home_center_per_slot::Vector{Int}
    slot_per_point::Vector{Int}
    first_slot_per_center::Vector{Int}               # and one past the last center
    own_squared_per_slot::Vector{Float64}
    best_squared_per_slot::Vector{Float64}
    best_center_per_slot::Vector{Int}
    lower_per_slot_per_group::Matrix{Float64}        # n x groups
    other_lower_per_slot_per_group::Matrix{Float64}  # n x groups: the destination of a re-sort
    stray_points::Vector{Int}                        # the points that moved since the last re-sort
    best_center_per_stray::Vector{Int}
    best_squared_per_stray::Vector{Float64}
    stray_tile_points::Matrix{T}                     # tile x d
    stray_tile_point::Vector{Int}
    stray_tile_assigned::Vector{Int}
    stray_tile_own::Vector{Float64}
    stray_tile_best_squared::Vector{Float64}
    stray_tile_best_center::Vector{Int}
    stray_tile_lower::Matrix{Float64}                # tile x groups
    min1_per_row_per_group::Matrix{Float64}          # tile x groups: the smallest distance to the group's centers
    argmin1_per_row_per_group::Matrix{Int}           # tile x groups
    min2_per_row_per_group::Matrix{Float64}          # tile x groups: the second smallest distance
    mode_per_group::Vector{Int}                      # 0: skipped, 1: dense, 2: gathered
    needed_rows_per_group::Matrix{Int}               # tile x groups: the tile's rows that need the group, if gathered
    n_needed_per_group::Vector{Int}
    gathered_points::Matrix{T}                       # tile x d
    gathered_best_squared::Vector{Float64}
    gathered_best_center::Vector{Int}
    distance_block::Matrix{Float64}                  # tile x k
end

function PruningBuffers{T}(; n_dims::Integer, max_k::Integer, n_points::Integer) where {T <: AbstractFloat}
    max_n_groups = _max_n_groups(max_k)
    return PruningBuffers{T}(
        Vector{Int}(undef, max_k),
        Vector{Int}(undef, max_k),
        Vector{Int}(undef, max_n_groups + 1),
        Matrix{Float64}(undef, n_dims, max_n_groups),
        Vector{Int}(undef, max_n_groups),
        Matrix{T}(undef, max_k, n_dims),
        Matrix{T}(undef, n_dims, max_k),
        Vector{Float64}(undef, max_n_groups),
        Vector{Int}(undef, n_points),
        Vector{Int}(undef, n_points),
        Vector{Int}(undef, n_points),
        Vector{Int}(undef, n_points),
        Vector{Int}(undef, max_k + 1),
        Vector{Float64}(undef, n_points),
        Vector{Float64}(undef, n_points),
        Vector{Int}(undef, n_points),
        Matrix{Float64}(undef, n_points, max_n_groups),
        Matrix{Float64}(undef, n_points, max_n_groups),
        Vector{Int}(undef, n_points),
        Vector{Int}(undef, n_points),
        Vector{Float64}(undef, n_points),
        Matrix{T}(undef, ASSIGNMENT_TILE_SIZE, n_dims),
        Vector{Int}(undef, ASSIGNMENT_TILE_SIZE),
        Vector{Int}(undef, ASSIGNMENT_TILE_SIZE),
        Vector{Float64}(undef, ASSIGNMENT_TILE_SIZE),
        Vector{Float64}(undef, ASSIGNMENT_TILE_SIZE),
        Vector{Int}(undef, ASSIGNMENT_TILE_SIZE),
        Matrix{Float64}(undef, ASSIGNMENT_TILE_SIZE, max_n_groups),
        Matrix{Float64}(undef, ASSIGNMENT_TILE_SIZE, max_n_groups),
        Matrix{Int}(undef, ASSIGNMENT_TILE_SIZE, max_n_groups),
        Matrix{Float64}(undef, ASSIGNMENT_TILE_SIZE, max_n_groups),
        Vector{Int}(undef, max_n_groups),
        Matrix{Int}(undef, ASSIGNMENT_TILE_SIZE, max_n_groups),
        Vector{Int}(undef, max_n_groups),
        Matrix{T}(undef, ASSIGNMENT_TILE_SIZE, n_dims),
        Vector{Float64}(undef, ASSIGNMENT_TILE_SIZE),
        Vector{Int}(undef, ASSIGNMENT_TILE_SIZE),
        Matrix{Float64}(undef, ASSIGNMENT_TILE_SIZE, max_k),
    )
end

"""
    KMeansBuffers{T}(;
        n_dims::Integer,
        max_k::Integer,
        n_points::Integer,
        pruning::Bool = false,
    )::KMeansBuffers where {T<: AbstractFloat}
    KMeansBuffers(buffers::KMeansBuffers{T}; n_dims::Integer, k::Integer, n_points::Integer) where {T <: AbstractFloat}

Pre-allocate buffers for allocation-free K-Means computation. Create a smaller view sharing the storage with
`KMeansBuffers(buffers; n_dims, k, n_points)`. The centers and the costs are of type `T`; the sums of the centers are
`Float64`. With `pruning`, also pre-allocate the buffers for pruning the assignments of the points to the centers (see
[`kmeans_in_buffers!`](@ref)).
"""
struct KMeansBuffers{T <: AbstractFloat}
    centers::AbstractMatrix{T}               # d x k: working copy of centers
    flipped_points::AbstractMatrix{T}        # n x d: the points, for computing their distances to the centers
    center_sums::AbstractMatrix{Float64}     # d x k: the sums of the points of each center
    assignments::AbstractVector{Int}         # n: point-to-cluster assignments
    previous_assignments::AbstractVector{Int}  # n: point-to-cluster assignments at the last update of the centers
    nearest_centers::AbstractVector{Int}     # n: scratch (the nearest center to each point so far)
    costs::AbstractVector{T}                 # n: assignment costs
    counts::AbstractVector{Int}              # k: points per cluster
    wcounts::AbstractVector{Int}             # k: weighted counts (Int for unweighted)
    to_update::AbstractVector{Bool}          # k: which centers need update
    unused::Vector{Int}                      # <=k: clusters with no points (dynamic)
    ds::AbstractVector{Float64}              # n: scratch (repick / seed mincosts)
    tcosts::AbstractVector{Float64}          # n: scratch (repick / seed tmpcosts)
    seed_indices::AbstractVector{Int}        # k: seed point indices for kmpp
    pruning::Maybe{PruningBuffers{T}}        # the buffers of the pruned assignments (shared by the views)
end

function KMeansBuffers{T}(;
    n_dims::Integer,
    max_k::Integer,
    n_points::Integer,
    pruning::Bool = false,
) where {T <: AbstractFloat}
    return KMeansBuffers{T}(
        Matrix{T}(undef, n_dims, max_k),          # centers
        Matrix{T}(undef, n_points, n_dims),       # flipped_points
        Matrix{Float64}(undef, n_dims, max_k),    # center_sums
        Vector{Int}(undef, n_points),             # assignments
        Vector{Int}(undef, n_points),             # previous_assignments
        Vector{Int}(undef, n_points),             # nearest_centers
        Vector{T}(undef, n_points),               # costs
        Vector{Int}(undef, max_k),                # counts
        Vector{Int}(undef, max_k),                # wcounts
        Vector{Bool}(undef, max_k),               # to_update
        sizehint!(Vector{Int}(), max_k),          # unused
        Vector{Float64}(undef, n_points),         # ds
        Vector{Float64}(undef, n_points),         # tcosts
        Vector{Int}(undef, max_k),                # seed_indices
        pruning ? PruningBuffers{T}(; n_dims, max_k, n_points) : nothing,  # pruning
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
        @view(buffers.previous_assignments[1:n_points]),      # previous_assignments
        @view(buffers.nearest_centers[1:n_points]),           # nearest_centers
        @view(buffers.costs[1:n_points]),               # costs
        @view(buffers.counts[1:k]),                     # counts
        @view(buffers.wcounts[1:k]),                    # wcounts
        @view(buffers.to_update[1:k]),                  # to_update
        buffers.unused,                                 # unused (shared)
        @view(buffers.ds[1:n_points]),                  # ds
        @view(buffers.tcosts[1:n_points]),              # tcosts
        @view(buffers.seed_indices[1:k]),               # seed_indices
        buffers.pruning,                                # pruning (shared)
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
total cost is `Float64`). After the first iteration, the sums of the centers are updated by the points that moved,
instead of being summed again.

If the `buffers` were created with `pruning`, the assignments of the points to the centers are pruned when there are at
least $(MIN_PRUNED_K) centers, or $(MIN_PRUNED_K_OF_LARGE_DIMS) centers in at least $(MIN_LARGE_DIMS) dimensions: a
point skips the centers that bounds on their distances prove to be farther than its own center. This gives the same
results, and is faster for many centers, but it runs serially, so it suits calls inside a parallel loop.

The `buffers` must have room for at least the dimensions and points of `X` and the clusters of `centers`. Only the
part of them that fits these sizes is used. With `buffers`, `X` must be dense and column-major.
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
    @assert !issparse(X) && major_axis(X) == Columns "Buffered kmeans only supports dense column-major points"

    d, n = size(X)
    dc, k = size(centers)
    d == dc || throw(DimensionMismatch("Inconsistent array dimensions for `X` and `centers`."))
    (1 <= k <= n) || throw(ArgumentError("k must be from 1:n (n=$n), k=$k given."))
    buffers = _sized_buffers(buffers; n_dims = d, k, n_points = n)

    return _kmeans_in_sized_buffers!(X, centers, buffers, Int(maxiter), Float64(tol), rng, false)
end

# Run k-means from the `centers` in `buffers` of exactly the sizes of the input. If `is_flipped`, the buffers' flipped
# points already hold the points.
function _kmeans_in_sized_buffers!(
    X::AbstractMatrix{<:Real},
    centers::AbstractMatrix{<:AbstractFloat},
    buffers::KMeansBuffers,
    maxiter::Int,
    tol::Float64,
    rng::AbstractRNG,
    is_flipped::Bool,
)::KmeansResultView
    n = size(X, 2)
    k = size(centers, 2)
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

    return _kmeans_buffered!(X, centers, buffers, maxiter, tol, rng, is_flipped)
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
that fits these sizes is used. With `buffers`, `X` must be dense and column-major.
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
    @assert !issparse(X) && major_axis(X) == Columns "Buffered kmeans only supports dense column-major points"

    d, n = size(X)
    (1 <= k <= n) || throw(ArgumentError("k must be from 1:n (n=$n), k=$k given."))
    buffers = _sized_buffers(buffers; n_dims = d, k, n_points = n)

    relayout!(flip(buffers.flipped_points), X)
    centers = @view(buffers.centers[:, 1:k])
    _kmpp_seed!(centers, buffers.flipped_points, buffers.seed_indices, buffers.ds, buffers.tcosts, rng)

    return _kmeans_in_sized_buffers!(X, centers, buffers, Int(maxiter), Float64(tol), rng, true)
end

# The part of the `buffers` that fits the input. Buffers of exactly this size are returned as they are.
function _sized_buffers(buffers::KMeansBuffers; n_dims::Integer, k::Integer, n_points::Integer)::KMeansBuffers
    if _are_sized(buffers.centers, buffers.assignments, n_dims, k, n_points)
        return buffers
    else
        return KMeansBuffers(buffers; n_dims, k, n_points)
    end
end

# Whether the `centers` are `n_dims` x `k` and the `assignments` are of `n_points`. This is a function barrier for the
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

# The number of points per block of the seeding's running totals.
const SEEDING_BLOCK_SIZE = 256

# Fold the squared distance of each point of block `block_index` of the flipped points from the seed in column
# `center_index` of `centers` into the point's minimal squared distance from the seeds, and return the block's total of
# these.
function _fold_seed_block!(
    min_cost_per_point::AbstractVector{Float64},
    flipped_points::AbstractMatrix{<:Real},
    centers::AbstractMatrix{<:AbstractFloat},
    center_index::Int,
    block_index::Int,
)::Float64
    n_points, n_dims = size(flipped_points)
    first_point = (block_index - 1) * SEEDING_BLOCK_SIZE + 1
    last_point = min(first_point + SEEDING_BLOCK_SIZE - 1, n_points)
    @check_turbo_vector(min_cost_per_point)
    @check_turbo_matrix(flipped_points)
    @check_turbo_matrix(centers)
    block_total = 0.0
    @turbo for point_index in first_point:last_point
        squared_distance = 0.0
        for dimension_index in 1:n_dims
            difference = Float64(flipped_points[point_index, dimension_index] - centers[dimension_index, center_index])
            squared_distance += difference * difference
        end
        min_cost = min(min_cost_per_point[point_index], squared_distance)
        min_cost_per_point[point_index] = min_cost
        block_total += min_cost
    end
    return block_total
end

# Pick `k` k-means++ seeds of the flipped points into the columns of `centers` (and their indices into the
# `seed_indices`): the first uniformly, and each next one with probability proportional to its minimal squared distance
# from the seeds so far. The draw walks the totals of blocks of points (in the first entries of `total_per_block`), then
# the points of the chosen block.
function _kmpp_seed!(
    centers::AbstractMatrix{<:AbstractFloat},
    flipped_points::AbstractMatrix{<:Real},
    seed_indices::AbstractVector{Int},
    min_cost_per_point::AbstractVector{Float64},
    total_per_block::AbstractVector{Float64},
    rng::AbstractRNG,
)::Nothing
    n_points, n_dims = size(flipped_points)
    k = size(centers, 2)
    n_blocks = cld(n_points, SEEDING_BLOCK_SIZE)
    fill!(min_cost_per_point, Inf)  # Only seeds the minimum (approved).

    seed = rand(rng, 1:n_points)
    for center_index in 1:k
        if center_index > 1
            total = 0.0
            for block_index in 1:n_blocks
                total += total_per_block[block_index]
            end
            target = rand(rng) * total
            block_index = 1
            cumulative = total_per_block[1]
            while cumulative < target && block_index < n_blocks
                block_index += 1
                cumulative += total_per_block[block_index]
            end
            cumulative -= total_per_block[block_index]

            # Rounding may leave the target past the block's points; then the last point with a cost is picked. If no
            # point has a cost (all are seeds), the block's first point is picked.
            first_point = (block_index - 1) * SEEDING_BLOCK_SIZE + 1
            last_point = min(first_point + SEEDING_BLOCK_SIZE - 1, n_points)
            seed = first_point
            for point_index in first_point:last_point
                cost = min_cost_per_point[point_index]
                if cost > 0
                    seed = point_index
                    cumulative += cost
                    cumulative >= target && break
                end
            end
        end
        seed_indices[center_index] = seed
        for dimension_index in 1:n_dims
            centers[dimension_index, center_index] = flipped_points[seed, dimension_index]
        end
        if center_index < k
            for block_index in 1:n_blocks
                total_per_block[block_index] =
                    _fold_seed_block!(min_cost_per_point, flipped_points, centers, center_index, block_index)
            end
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
    is_flipped::Bool,
)::Union{KmeansResult, KmeansResultView}
    k = size(centers, 2)

    assignments = buffers.assignments
    previous_assignments = buffers.previous_assignments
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

    pruning = buffers.pruning
    if pruning !== nothing && _is_pruned_by_size(size(X, 1), k)
        objv, t, converged = _pruned_kmeans!(
            X,
            centers,
            pruning,
            flipped_points,
            assignments,
            previous_assignments,
            costs,
            counts,
            wcounts,
            to_update,
            unused,
            center_sums,
            buffers.ds,
            buffers.tcosts,
            maxiter,
            tol,
            rng,
            is_flipped,
        )
        return KmeansResultView(centers, assignments, costs, counts, wcounts, objv, t, converged)
    end

    if !is_flipped
        relayout!(flip(flipped_points), X)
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
        is_init = true,
    )
    objv = sum(Float64, costs)

    t = 0
    converged = false

    while !converged && t < maxiter
        t += 1

        _update_centers!(
            X,
            assignments,
            previous_assignments,
            to_update,
            centers,
            center_sums,
            wcounts;
            is_first = t == 1,
        )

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
    fill!(counts, 0)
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

    _collect_unused!(unused, to_update, counts)
    return nothing
end

# Collect the centers with no points into `unused`, and mark them as not needing an update.
function _collect_unused!(unused::Vector{Int}, to_update::AbstractVector{Bool}, counts::AbstractVector{Int})::Nothing
    empty!(unused)
    for center_index in eachindex(counts)
        if counts[center_index] == 0
            push!(unused, center_index)
            to_update[center_index] = false
        end
    end
    return nothing
end

# Set the `centers` marked `to_update` to the means of their points. The first update of a call sums the points of every
# center. A later update moves the points whose center changed since the previous update from the sums of their old
# center to those of their new one, in point order, so the sums don't depend on how the assignments were found. The
# sums of a center with no points are exactly zero.
function _update_centers!(
    X::AbstractMatrix{<:Real},
    assignments::AbstractVector{Int},
    previous_assignments::AbstractVector{Int},
    to_update::AbstractVector{Bool},
    centers::AbstractMatrix{<:AbstractFloat},
    center_sums::AbstractMatrix{Float64},
    wcounts::AbstractVector{Int};
    is_first::Bool,
)::Nothing
    d, n = size(X)
    k = size(centers, 2)

    if is_first
        fill!(center_sums, 0.0)
        fill!(wcounts, 0)
        @inbounds for j in 1:n
            cj = assignments[j]
            for i in 1:d
                center_sums[i, cj] += X[i, j]
            end
            wcounts[cj] += 1
            previous_assignments[j] = cj
        end
    else
        @inbounds for j in 1:n
            cj = assignments[j]
            pj = previous_assignments[j]
            if cj != pj
                for i in 1:d
                    value = X[i, j]
                    center_sums[i, pj] -= value
                    center_sums[i, cj] += value
                end
                wcounts[pj] -= 1
                wcounts[cj] += 1
                previous_assignments[j] = cj
            end
        end
        @inbounds for j in 1:k
            if wcounts[j] == 0
                for i in 1:d
                    center_sums[i, j] = 0.0
                end
            end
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

# Repick each of the `unused` centers as a point of `X`, drawn with a weight. The weights start as the `costs`. Each
# repick lowers them to the squared distances from its new center, where these are smaller. The `ds` and
# `sampling_weights` are scratch.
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
        _sq_euclidean_colwise!(ds, X, view(centers, :, i))
        ds[j] = 0
        @turbo for l in eachindex(sampling_weights)
            sampling_weights[l] = min(sampling_weights[l], ds[l])
        end
    end

    return nothing
end

# The squared distance of each row of `rows` from the single `center_index`, also as the row's best.
function _run_own_pass!(
    own_squared_per_row::AbstractVector{Float64},
    best_squared_per_row::AbstractVector{Float64},
    best_center_per_row::AbstractVector{Int},
    row_points::AbstractMatrix{<:Real},
    centers::AbstractMatrix{<:AbstractFloat},
    center_index::Int,
    rows::UnitRange{Int},
)::Nothing
    n_dims = size(row_points, 2)
    @check_turbo_vector(own_squared_per_row)
    @check_turbo_vector(best_squared_per_row)
    @check_turbo_vector(best_center_per_row)
    @check_turbo_matrix(row_points)
    @check_turbo_matrix(centers)
    @turbo for row in rows
        squared_distance = 0.0
        for dimension_index in 1:n_dims
            difference = Float64(row_points[row, dimension_index] - centers[dimension_index, center_index])
            squared_distance += difference * difference
        end
        own_squared_per_row[row] = squared_distance
        best_squared_per_row[row] = squared_distance
        best_center_per_row[row] = center_index
    end
    return nothing
end

# The squared distance of each row of `rows` from its own assigned center, also as the row's best.
function _gathered_own_pass!(
    own_squared_per_row::AbstractVector{Float64},
    best_squared_per_row::AbstractVector{Float64},
    best_center_per_row::AbstractVector{Int},
    assigned_center_per_row::AbstractVector{Int},
    row_points::AbstractMatrix{<:Real},
    centers::AbstractMatrix{<:AbstractFloat},
    rows::UnitRange{Int},
)::Nothing
    n_dims = size(row_points, 2)
    @check_turbo_vector(own_squared_per_row)
    @check_turbo_vector(best_squared_per_row)
    @check_turbo_vector(best_center_per_row)
    @check_turbo_vector(assigned_center_per_row)
    @check_turbo_matrix(row_points)
    @check_turbo_matrix(centers)
    @turbo for row in rows
        center_index = assigned_center_per_row[row]
        squared_distance = 0.0
        for dimension_index in 1:n_dims
            difference = Float64(row_points[row, dimension_index] - centers[dimension_index, center_index])
            squared_distance += difference * difference
        end
        own_squared_per_row[row] = squared_distance
        best_squared_per_row[row] = squared_distance
        best_center_per_row[row] = center_index
    end
    return nothing
end

# How many rows of `rows` with a point can't skip the group whose lower bounds are `lower_per_row`.
function _count_needing_rows(
    point_per_row::AbstractVector{Int},
    own_squared_per_row::AbstractVector{Float64},
    lower_per_row::AbstractVector{Float64},
    rows::UnitRange{Int},
)::Int
    @check_turbo_vector(point_per_row)
    @check_turbo_vector(own_squared_per_row)
    @check_turbo_vector(lower_per_row)
    n_needed = 0
    @turbo for row in rows
        lower = lower_per_row[row] * (1 - BOUND_MARGIN)
        is_skipped = (point_per_row[row] == 0) | ((lower > 0) & (own_squared_per_row[row] < lower * lower))
        n_needed += ifelse(is_skipped, 0, 1)
    end
    return n_needed
end

# Whether a row can't skip a group, by its own squared distance and its lower bound of the group.
@inline function _is_needing(own_squared::Float64, lower::Float64)::Bool
    margin_lower = lower * (1 - BOUND_MARGIN)
    return !(margin_lower > 0 && own_squared < margin_lower * margin_lower)
end

# The squared distances of the rows `1:n_rows` from the group's centers (the rows of `group_centers`), with the plain
# kernel's arithmetic.
function _fill_distance_block!(
    squared_per_row_per_center::AbstractMatrix{Float64},
    row_points::AbstractMatrix,
    group_centers::AbstractMatrix,
    n_rows::Int,
)::Nothing
    n_dims = size(row_points, 2)
    n_group_centers = size(group_centers, 1)
    @check_turbo_matrix(squared_per_row_per_center)
    @check_turbo_matrix(row_points)
    @check_turbo_matrix(group_centers)
    @turbo for center_position in 1:n_group_centers, row in 1:n_rows
        squared_distance = 0.0
        for dimension_index in 1:n_dims
            difference = Float64(row_points[row, dimension_index] - group_centers[center_position, dimension_index])
            squared_distance += difference * difference
        end
        squared_per_row_per_center[row, center_position] = squared_distance
    end
    return nothing
end

# Fold one center's column of the distance block into the rows' best (the first center on ties) and into the rows' two
# smallest distances to the group's centers.
function _merge_center_column!(
    squared_per_row_per_center::AbstractMatrix{Float64},
    center_position::Int,
    center_index::Int,
    n_rows::Int,
    best_squared_per_row::AbstractVector{Float64},
    best_center_per_row::AbstractVector{Int},
    min1_per_row::AbstractVector{Float64},
    argmin1_per_row::AbstractVector{Int},
    min2_per_row::AbstractVector{Float64},
)::Nothing
    @check_turbo_matrix(squared_per_row_per_center)
    @check_turbo_vector(best_squared_per_row)
    @check_turbo_vector(best_center_per_row)
    @check_turbo_vector(min1_per_row)
    @check_turbo_vector(argmin1_per_row)
    @check_turbo_vector(min2_per_row)
    @turbo for row in 1:n_rows
        squared_distance = squared_per_row_per_center[row, center_position]
        is_closer =
            (squared_distance < best_squared_per_row[row]) |
            ((squared_distance == best_squared_per_row[row]) & (center_index < best_center_per_row[row]))
        best_squared_per_row[row] = ifelse(is_closer, squared_distance, best_squared_per_row[row])
        best_center_per_row[row] = ifelse(is_closer, center_index, best_center_per_row[row])
        is_new_min = squared_distance < min1_per_row[row]
        min2_per_row[row] = ifelse(is_new_min, min1_per_row[row], min(min2_per_row[row], squared_distance))
        argmin1_per_row[row] = ifelse(is_new_min, center_index, argmin1_per_row[row])
        min1_per_row[row] = ifelse(is_new_min, squared_distance, min1_per_row[row])
    end
    return nothing
end

# Search the centers of a group for the rows `1:n_rows`, updating their best and their two smallest distances to the
# group's centers. The two smallest distances start as `Inf`, which a group with no other center keeps (a bound of no
# candidate, approved).
function _search_group_centers!(
    pruning::PruningBuffers,
    group_index::Int,
    row_points::AbstractMatrix,
    n_rows::Int,
    best_squared_per_row::AbstractVector{Float64},
    best_center_per_row::AbstractVector{Int},
    min1_per_row::AbstractVector{Float64},
    argmin1_per_row::AbstractVector{Int},
    min2_per_row::AbstractVector{Float64},
)::Nothing
    @views fill!(min1_per_row[1:n_rows], Inf)
    @views fill!(min2_per_row[1:n_rows], Inf)
    @views fill!(argmin1_per_row[1:n_rows], 0)
    positions = pruning.first_position_per_group[group_index]:(pruning.first_position_per_group[group_index + 1] - 1)
    n_dims = size(row_points, 2)
    _fill_distance_block!(
        pruning.distance_block,
        row_points,
        view(pruning.group_ordered_centers, positions, 1:n_dims),
        n_rows,
    )
    for (center_position, position) in enumerate(positions)
        _merge_center_column!(
            pruning.distance_block,
            center_position,
            pruning.center_per_group_position[position],
            n_rows,
            best_squared_per_row,
            best_center_per_row,
            min1_per_row,
            argmin1_per_row,
            min2_per_row,
        )
    end
    return nothing
end

# Set the lower bound of each row of `rows` with a point to its distance to the group's nearest center other than its
# best. A row with no point keeps its bound.
function _update_dense_lower_bounds!(
    lower_per_row::AbstractVector{Float64},
    point_per_row::AbstractVector{Int},
    best_center_per_row::AbstractVector{Int},
    min1_per_row::AbstractVector{Float64},
    argmin1_per_row::AbstractVector{Int},
    min2_per_row::AbstractVector{Float64},
    rows::UnitRange{Int},
)::Nothing
    @check_turbo_vector(lower_per_row)
    @check_turbo_vector(point_per_row)
    @check_turbo_vector(best_center_per_row)
    @check_turbo_vector(min1_per_row)
    @check_turbo_vector(argmin1_per_row)
    @check_turbo_vector(min2_per_row)
    @turbo for row in rows
        lower_squared = ifelse(argmin1_per_row[row] == best_center_per_row[row], min2_per_row[row], min1_per_row[row])
        lower_per_row[row] = ifelse(point_per_row[row] == 0, lower_per_row[row], sqrt(lower_squared))
    end
    return nothing
end

# Search the groups for the rows of a tile, whose points (0 for a row to skip) are `point_per_row`, updating their best
# centers and the lower bounds of the groups searched for them. With `is_init`, all the groups are searched for all the
# rows. A group needed by few rows is searched for them only, gathered from the columns of `values_of_points`.
function _search_tile!(
    pruning::PruningBuffers,
    values_of_points::AbstractMatrix{<:Real},
    row_points::AbstractMatrix,
    point_per_row::AbstractVector{Int},
    own_squared_per_row::AbstractVector{Float64},
    best_squared_per_row::AbstractVector{Float64},
    best_center_per_row::AbstractVector{Int},
    assigned_center_per_row::AbstractVector{Int},
    lower_per_row_per_group::AbstractMatrix{Float64},
    n_groups::Int,
    is_init::Bool,
)::Nothing
    n_rows = length(point_per_row)
    rows = 1:n_rows
    n_dims = size(row_points, 2)
    for group_index in 1:n_groups
        lower_per_row = view(lower_per_row_per_group, :, group_index)
        min1_per_row = view(pruning.min1_per_row_per_group, :, group_index)
        argmin1_per_row = view(pruning.argmin1_per_row_per_group, :, group_index)
        min2_per_row = view(pruning.min2_per_row_per_group, :, group_index)
        n_needed = is_init ? n_rows : _count_needing_rows(point_per_row, own_squared_per_row, lower_per_row, rows)
        if n_needed == 0
            pruning.mode_per_group[group_index] = 0
        elseif is_init || n_needed > MAX_GATHERED_FRACTION * n_rows
            pruning.mode_per_group[group_index] = 1
            _search_group_centers!(
                pruning,
                group_index,
                row_points,
                n_rows,
                best_squared_per_row,
                best_center_per_row,
                min1_per_row,
                argmin1_per_row,
                min2_per_row,
            )
        else
            pruning.mode_per_group[group_index] = 2
            n_needed_rows = 0
            @inbounds for row in rows
                if point_per_row[row] != 0 && _is_needing(own_squared_per_row[row], lower_per_row[row])
                    n_needed_rows += 1
                    pruning.needed_rows_per_group[n_needed_rows, group_index] = row
                end
            end
            pruning.n_needed_per_group[group_index] = n_needed_rows
            @inbounds for position in 1:n_needed_rows
                row = pruning.needed_rows_per_group[position, group_index]
                pruning.gathered_best_squared[position] = best_squared_per_row[row]
                pruning.gathered_best_center[position] = best_center_per_row[row]
                point_index = point_per_row[row]
                for dimension_index in 1:n_dims
                    pruning.gathered_points[position, dimension_index] = values_of_points[dimension_index, point_index]
                end
            end
            _search_group_centers!(
                pruning,
                group_index,
                view(pruning.gathered_points, :, 1:n_dims),
                n_needed_rows,
                pruning.gathered_best_squared,
                pruning.gathered_best_center,
                min1_per_row,
                argmin1_per_row,
                min2_per_row,
            )
            @inbounds for position in 1:n_needed_rows
                row = pruning.needed_rows_per_group[position, group_index]
                best_squared_per_row[row] = pruning.gathered_best_squared[position]
                best_center_per_row[row] = pruning.gathered_best_center[position]
            end
        end
    end

    # The bounds of the searched groups, by the rows' final best centers.
    for group_index in 1:n_groups
        mode = pruning.mode_per_group[group_index]
        if mode == 1
            _update_dense_lower_bounds!(
                view(lower_per_row_per_group, :, group_index),
                point_per_row,
                best_center_per_row,
                view(pruning.min1_per_row_per_group, :, group_index),
                view(pruning.argmin1_per_row_per_group, :, group_index),
                view(pruning.min2_per_row_per_group, :, group_index),
                rows,
            )
        elseif mode == 2
            @inbounds for position in 1:pruning.n_needed_per_group[group_index]
                row = pruning.needed_rows_per_group[position, group_index]
                lower_squared = if pruning.argmin1_per_row_per_group[position, group_index] == best_center_per_row[row]
                    pruning.min2_per_row_per_group[position, group_index]
                else
                    pruning.min1_per_row_per_group[position, group_index]
                end
                lower_per_row_per_group[row, group_index] = sqrt(lower_squared)
            end
        end
    end

    # A row whose best changed keeps its old center's distance in the bound of that center's group, unless the group
    # was searched for it.
    if !is_init
        @inbounds for row in rows
            assigned_center = assigned_center_per_row[row]
            if point_per_row[row] != 0 && best_center_per_row[row] != assigned_center
                assigned_group = pruning.group_per_center[assigned_center]
                mode = pruning.mode_per_group[assigned_group]
                if mode != 1
                    is_searched = false
                    if mode == 2
                        for position in 1:pruning.n_needed_per_group[assigned_group]
                            if pruning.needed_rows_per_group[position, assigned_group] == row
                                is_searched = true
                                break
                            end
                        end
                    end
                    if !is_searched
                        lower_per_row_per_group[row, assigned_group] =
                            min(lower_per_row_per_group[row, assigned_group], sqrt(own_squared_per_row[row]))
                    end
                end
            end
        end
    end
    return nothing
end

# Group the `k` centers into `n_groups` by a few Lloyd iterations over the centers, and list the centers by group.
function _group_centers!(pruning::PruningBuffers, centers::AbstractMatrix{<:AbstractFloat}, n_groups::Int)::Nothing
    n_dims, k = size(centers)
    group_per_center = view(pruning.group_per_center, 1:k)
    group_centers = view(pruning.group_centers, 1:n_dims, 1:n_groups)
    n_centers_per_group = view(pruning.n_centers_per_group, 1:n_groups)
    for center_index in 1:k
        group_per_center[center_index] = mod1(center_index, n_groups)
    end
    for _ in 1:5
        fill!(group_centers, 0.0)
        fill!(n_centers_per_group, 0)
        @inbounds for center_index in 1:k
            group_index = group_per_center[center_index]
            for dimension_index in 1:n_dims
                group_centers[dimension_index, group_index] += centers[dimension_index, center_index]
            end
            n_centers_per_group[group_index] += 1
        end
        @inbounds for group_index in 1:n_groups, dimension_index in 1:n_dims
            if n_centers_per_group[group_index] > 0
                group_centers[dimension_index, group_index] /= n_centers_per_group[group_index]
            end
        end
        @inbounds for center_index in 1:k
            nearest_group = 0
            nearest_squared_distance = Inf  # Only seeds the minimum (approved).
            for group_index in 1:n_groups
                squared_distance = 0.0
                for dimension_index in 1:n_dims
                    difference =
                        Float64(centers[dimension_index, center_index]) - group_centers[dimension_index, group_index]
                    squared_distance += difference * difference
                end
                if squared_distance < nearest_squared_distance
                    nearest_squared_distance = squared_distance
                    nearest_group = group_index
                end
            end
            @assert nearest_group > 0
            group_per_center[center_index] = nearest_group
        end
    end

    fill!(n_centers_per_group, 0)
    for center_index in 1:k
        n_centers_per_group[group_per_center[center_index]] += 1
    end
    pruning.first_position_per_group[1] = 1
    for group_index in 1:n_groups
        pruning.first_position_per_group[group_index + 1] =
            pruning.first_position_per_group[group_index] + n_centers_per_group[group_index]
    end
    fill!(n_centers_per_group, 0)
    for center_index in 1:k
        group_index = group_per_center[center_index]
        position = pruning.first_position_per_group[group_index] + n_centers_per_group[group_index]
        n_centers_per_group[group_index] += 1
        pruning.center_per_group_position[position] = center_index
    end
    return nothing
end

# Copy the centers, by group, into the rows of `group_ordered_centers`.
function _fill_group_ordered_centers!(pruning::PruningBuffers, centers::AbstractMatrix{<:AbstractFloat})::Nothing
    n_dims, k = size(centers)
    @inbounds for dimension_index in 1:n_dims, position in 1:k
        pruning.group_ordered_centers[position, dimension_index] =
            centers[dimension_index, pruning.center_per_group_position[position]]
    end
    return nothing
end

# Sort the flipped points by their `assignments`, from the columns of `values_of_points`, carrying each point's bounds
# from `old_lower_per_slot_per_group` at its old slot to `new_lower_per_slot_per_group` at its new one.
function _sort_home_slots!(
    pruning::PruningBuffers,
    flipped_points::AbstractMatrix{<:Real},
    values_of_points::AbstractMatrix{<:Real},
    assignments::AbstractVector{Int},
    k::Int,
    n_groups::Int,
    old_lower_per_slot_per_group::AbstractMatrix{Float64},
    new_lower_per_slot_per_group::AbstractMatrix{Float64},
)::Nothing
    n_dims, n_points = size(values_of_points)
    first_slot_per_center = pruning.first_slot_per_center
    fill!(view(first_slot_per_center, 1:(k + 1)), 0)
    @inbounds for point_index in 1:n_points
        first_slot_per_center[assignments[point_index] + 1] += 1
    end
    first_slot_per_center[1] = 1
    @inbounds for center_index in 1:k
        first_slot_per_center[center_index + 1] += first_slot_per_center[center_index]
    end
    @inbounds for point_index in 1:n_points
        center_index = assignments[point_index]
        slot = first_slot_per_center[center_index]
        first_slot_per_center[center_index] = slot + 1
        old_slot = pruning.slot_per_point[point_index]
        for group_index in 1:n_groups
            new_lower_per_slot_per_group[slot, group_index] = old_lower_per_slot_per_group[old_slot, group_index]
        end
        pruning.point_per_slot[slot] = point_index
        pruning.home_point_per_slot[slot] = point_index
        pruning.home_center_per_slot[slot] = center_index
        for dimension_index in 1:n_dims
            flipped_points[slot, dimension_index] = values_of_points[dimension_index, point_index]
        end
    end
    @inbounds for center_index in k:-1:1
        first_slot_per_center[center_index + 1] = first_slot_per_center[center_index]
    end
    first_slot_per_center[1] = 1
    @inbounds for slot in 1:n_points
        pruning.slot_per_point[pruning.point_per_slot[slot]] = slot
    end
    return nothing
end

# Search the strays of tile `tile_index`: gather them from the columns of `values_of_points` with their bounds, search
# them, scatter their bounds back, and keep their best centers and distances by position.
function _search_stray_tile!(
    pruning::PruningBuffers,
    values_of_points::AbstractMatrix{<:Real},
    centers::AbstractMatrix{<:AbstractFloat},
    assignments::AbstractVector{Int},
    lower_per_slot_per_group::AbstractMatrix{Float64},
    tile_index::Int,
    n_strays::Int,
    n_groups::Int,
)::Nothing
    n_dims = size(values_of_points, 1)
    first_position = (tile_index - 1) * ASSIGNMENT_TILE_SIZE + 1
    positions = first_position:min(first_position + ASSIGNMENT_TILE_SIZE - 1, n_strays)
    @inbounds for (tile_row, position) in enumerate(positions)
        point_index = pruning.stray_points[position]
        pruning.stray_tile_point[tile_row] = point_index
        pruning.stray_tile_assigned[tile_row] = assignments[point_index]
        for dimension_index in 1:n_dims
            pruning.stray_tile_points[tile_row, dimension_index] = values_of_points[dimension_index, point_index]
        end
        slot = pruning.slot_per_point[point_index]
        for group_index in 1:n_groups
            pruning.stray_tile_lower[tile_row, group_index] = lower_per_slot_per_group[slot, group_index]
        end
    end
    tile_rows = 1:length(positions)
    _gathered_own_pass!(
        pruning.stray_tile_own,
        pruning.stray_tile_best_squared,
        pruning.stray_tile_best_center,
        pruning.stray_tile_assigned,
        view(pruning.stray_tile_points, :, 1:n_dims),
        centers,
        tile_rows,
    )
    _search_tile!(
        pruning,
        values_of_points,
        view(pruning.stray_tile_points, tile_rows, 1:n_dims),
        view(pruning.stray_tile_point, tile_rows),
        view(pruning.stray_tile_own, tile_rows),
        view(pruning.stray_tile_best_squared, tile_rows),
        view(pruning.stray_tile_best_center, tile_rows),
        view(pruning.stray_tile_assigned, tile_rows),
        view(pruning.stray_tile_lower, tile_rows, :),
        n_groups,
        false,
    )
    @inbounds for (tile_row, position) in enumerate(positions)
        slot = pruning.slot_per_point[pruning.stray_points[position]]
        for group_index in 1:n_groups
            lower_per_slot_per_group[slot, group_index] = pruning.stray_tile_lower[tile_row, group_index]
        end
        pruning.best_center_per_stray[position] = pruning.stray_tile_best_center[tile_row]
        pruning.best_squared_per_stray[position] = pruning.stray_tile_best_squared[tile_row]
    end
    return nothing
end

# Run k-means from the `centers` with pruned assignments, serially. The same as the plain `_kmeans_buffered!`, and
# gives the same results.
function _pruned_kmeans!(
    values_of_points::AbstractMatrix{<:Real},
    centers::AbstractMatrix{<:AbstractFloat},
    pruning::PruningBuffers,
    flipped_points::AbstractMatrix{<:Real},
    assignments::AbstractVector{Int},
    previous_assignments::AbstractVector{Int},
    costs::AbstractVector{<:AbstractFloat},
    counts::AbstractVector{Int},
    wcounts::AbstractVector{Int},
    to_update::AbstractVector{Bool},
    unused::Vector{Int},
    center_sums::AbstractMatrix{Float64},
    ds::AbstractVector{Float64},
    tcosts::AbstractVector{Float64},
    maxiter::Int,
    tol::Float64,
    rng::AbstractRNG,
    is_flipped::Bool,
)::Tuple{Float64, Int, Bool}
    n_dims, n_points = size(values_of_points)
    k = size(centers, 2)
    n_groups = _n_groups(k)
    n_tiles = cld(n_points, ASSIGNMENT_TILE_SIZE)
    max_strays = max(1, floor(Int, MAX_STRAYS_FRACTION * n_points))

    lower_per_slot_per_group = view(pruning.lower_per_slot_per_group, 1:n_points, 1:n_groups)
    other_lower_per_slot_per_group = view(pruning.other_lower_per_slot_per_group, 1:n_points, 1:n_groups)
    previous_centers = view(pruning.previous_centers, 1:n_dims, 1:k)
    max_movement_per_group = view(pruning.max_movement_per_group, 1:n_groups)
    home_point_per_slot = view(pruning.home_point_per_slot, 1:n_points)
    home_center_per_slot = view(pruning.home_center_per_slot, 1:n_points)
    own_squared_per_slot = view(pruning.own_squared_per_slot, 1:n_points)
    best_squared_per_slot = view(pruning.best_squared_per_slot, 1:n_points)
    best_center_per_slot = view(pruning.best_center_per_slot, 1:n_points)

    @assert all(isfinite, centers) "non-finite k-means centers"
    _group_centers!(pruning, centers, n_groups)
    _fill_group_ordered_centers!(pruning, centers)

    # The initial full search, with the slots in point order.
    if !is_flipped
        relayout!(flip(flipped_points), values_of_points)
    end
    @inbounds for point_index in 1:n_points
        pruning.point_per_slot[point_index] = point_index
        pruning.slot_per_point[point_index] = point_index
        home_point_per_slot[point_index] = point_index
        home_center_per_slot[point_index] = 0
    end
    # The `Inf` only seeds the minimum (approved); a non-finite point keeps no center, as the assert below checks.
    fill!(best_squared_per_slot, Inf)
    fill!(best_center_per_slot, 0)
    for tile_index in 1:n_tiles
        first_slot = (tile_index - 1) * ASSIGNMENT_TILE_SIZE + 1
        slots = first_slot:min(first_slot + ASSIGNMENT_TILE_SIZE - 1, n_points)
        _search_tile!(
            pruning,
            values_of_points,
            view(flipped_points, slots, :),
            view(home_point_per_slot, slots),
            view(own_squared_per_slot, slots),
            view(best_squared_per_slot, slots),
            view(best_center_per_slot, slots),
            view(home_center_per_slot, slots),
            view(other_lower_per_slot_per_group, slots, :),
            n_groups,
            true,
        )
    end
    fill!(counts, 0)
    fill!(to_update, true)
    @inbounds for point_index in 1:n_points
        best_center = best_center_per_slot[point_index]
        @assert best_center > 0 "non-finite k-means point: $(point_index)"
        assignments[point_index] = best_center
        costs[point_index] = best_squared_per_slot[point_index]
        counts[best_center] += 1
    end
    _collect_unused!(unused, to_update, counts)
    _sort_home_slots!(
        pruning,
        flipped_points,
        values_of_points,
        assignments,
        k,
        n_groups,
        other_lower_per_slot_per_group,
        lower_per_slot_per_group,
    )
    n_strays = 0
    objv = sum(Float64, costs)

    t = 0
    converged = false
    while !converged && t < maxiter
        t += 1

        previous_centers .= centers
        _update_centers!(
            values_of_points,
            assignments,
            previous_assignments,
            to_update,
            centers,
            center_sums,
            wcounts;
            is_first = t == 1,
        )
        if !isempty(unused)
            _repick_unused_centers!(centers, unused, values_of_points, costs, ds, tcosts, rng)
            for i in unused
                to_update[i] = true
            end
        end
        @assert all(isfinite, centers) "non-finite k-means centers"
        _fill_group_ordered_centers!(pruning, centers)

        # The bounds drop by the largest movement of a center of their group.
        fill!(max_movement_per_group, 0.0)
        @inbounds for center_index in 1:k
            squared_movement = 0.0
            for dimension_index in 1:n_dims
                difference =
                    Float64(centers[dimension_index, center_index]) -
                    Float64(previous_centers[dimension_index, center_index])
                squared_movement += difference * difference
            end
            group_index = pruning.group_per_center[center_index]
            max_movement_per_group[group_index] = max(max_movement_per_group[group_index], sqrt(squared_movement))
        end
        @check_turbo_matrix(lower_per_slot_per_group)
        for group_index in 1:n_groups
            movement = max_movement_per_group[group_index]
            @turbo for slot in 1:n_points
                lower_per_slot_per_group[slot, group_index] -= movement
            end
        end

        # The points that kept their center since the last re-sort, in place.
        for center_index in 1:k
            slots = pruning.first_slot_per_center[center_index]:(pruning.first_slot_per_center[center_index + 1] - 1)
            if !isempty(slots)
                _run_own_pass!(
                    own_squared_per_slot,
                    best_squared_per_slot,
                    best_center_per_slot,
                    flipped_points,
                    centers,
                    center_index,
                    slots,
                )
            end
        end
        for tile_index in 1:n_tiles
            first_slot = (tile_index - 1) * ASSIGNMENT_TILE_SIZE + 1
            slots = first_slot:min(first_slot + ASSIGNMENT_TILE_SIZE - 1, n_points)
            _search_tile!(
                pruning,
                values_of_points,
                view(flipped_points, slots, :),
                view(home_point_per_slot, slots),
                view(own_squared_per_slot, slots),
                view(best_squared_per_slot, slots),
                view(best_center_per_slot, slots),
                view(home_center_per_slot, slots),
                view(lower_per_slot_per_group, slots, :),
                n_groups,
                false,
            )
        end

        # The points that moved since the last re-sort, gathered.
        fill!(to_update, false)
        for tile_index in 1:cld(n_strays, ASSIGNMENT_TILE_SIZE)
            _search_stray_tile!(
                pruning,
                values_of_points,
                centers,
                assignments,
                lower_per_slot_per_group,
                tile_index,
                n_strays,
                n_groups,
            )
        end
        @inbounds for position in 1:n_strays
            point_index = pruning.stray_points[position]
            best_center = pruning.best_center_per_stray[position]
            assigned_center = assignments[point_index]
            if best_center != assigned_center
                to_update[best_center] = true
                to_update[assigned_center] = true
                assignments[point_index] = best_center
            end
            costs[point_index] = pruning.best_squared_per_stray[position]
        end

        # A point that moved away from its home center becomes a stray.
        @inbounds for slot in 1:n_points
            point_index = home_point_per_slot[slot]
            if point_index != 0
                best_center = best_center_per_slot[slot]
                costs[point_index] = best_squared_per_slot[slot]
                home_center = home_center_per_slot[slot]
                if best_center != home_center
                    to_update[best_center] = true
                    to_update[home_center] = true
                    assignments[point_index] = best_center
                    home_point_per_slot[slot] = 0
                    n_strays += 1
                    pruning.stray_points[n_strays] = point_index
                end
            end
        end
        if n_strays > max_strays
            _sort_home_slots!(
                pruning,
                flipped_points,
                values_of_points,
                assignments,
                k,
                n_groups,
                lower_per_slot_per_group,
                other_lower_per_slot_per_group,
            )
            lower_per_slot_per_group, other_lower_per_slot_per_group =
                other_lower_per_slot_per_group, lower_per_slot_per_group
            n_strays = 0
        end

        fill!(counts, 0)
        @inbounds for point_index in 1:n_points
            counts[assignments[point_index]] += 1
        end
        _collect_unused!(unused, to_update, counts)

        prev_objv = objv
        objv = sum(Float64, costs)
        objv_change = objv - prev_objv
        if (k == 1) || (abs(objv_change) < tol)
            converged = true
        end
    end

    return (objv, t, converged)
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
round. With `buffer_pool` or `buffers`, `values_of_points` must be dense and column-major.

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
