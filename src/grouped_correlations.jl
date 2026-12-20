"""
Incremental Pearson correlations, one per series, between a fixed set of per-point values and a mutable set of per-point
values, where the points are partitioned into groups. Replacing the variable values of some groups, then updating the
totals, cheaply updates every per-series correlation. A per-point `is_active` mask filters which points contribute to
the correlations - inactive points are excluded from every sum and from the effective `n` used in the correlation.

Only the sums of each group are stored here. The caller computes a group's sums from its points, for example by
[`fill_group_sums!`](@ref), and passes them to [`replace_group!`](@ref) or [`mean_correlation_if_group_replaced`](@ref).
A caller whose groups share points can compute the sums of the shared parts once, and add them up per group.
"""
module GroupedCorrelations

export GroupedSeriesCorrelations
export correlation_per_series!
export fill_group_sums!
export mean_correlation
export mean_correlation_if_group_replaced
export replace_group!
export update_totals!

using Base.Threads

using ..CheckedTurbo
using ..MatrixLayouts

import ..ParallelLoops.is_stored_in_bits

"""
Incremental Pearson correlations between a fixed and a variable value per point, for each of several series, where the
points are partitioned into `n_groups` groups. Each group holds the sums of its active points and their number. The
per-series totals add the groups in order, so they don't depend on the order in which groups were replaced.
"""
struct GroupedSeriesCorrelations
    n_series::Int
    n_groups::Int
    n_active_per_group::Vector{Int}
    sum_fixed_per_series::Vector{Float64}
    sum_squared_fixed_per_series::Vector{Float64}
    sum_variable_per_series::Vector{Float64}
    sum_squared_variable_per_series::Vector{Float64}
    sum_product_per_series::Vector{Float64}
    sum_fixed_per_series_per_group::Matrix{Float64}
    sum_squared_fixed_per_series_per_group::Matrix{Float64}
    sum_variable_per_series_per_group::Matrix{Float64}
    sum_squared_variable_per_series_per_group::Matrix{Float64}
    sum_product_per_series_per_group::Matrix{Float64}
    are_totals_stale::Atomic{Bool}
end

"""
    GroupedSeriesCorrelations(n_groups::Integer, n_series::Integer)::GroupedSeriesCorrelations

Create the incremental correlations of `n_series` series over `n_groups` groups, all of them empty. Fill each group with
[`replace_group!`](@ref), then call [`update_totals!`](@ref) before querying the correlations.
"""
function GroupedSeriesCorrelations(n_groups::Integer, n_series::Integer)::GroupedSeriesCorrelations
    return GroupedSeriesCorrelations(
        n_series,
        n_groups,
        zeros(Int, n_groups),
        zeros(n_series),
        zeros(n_series),
        zeros(n_series),
        zeros(n_series),
        zeros(n_series),
        zeros(n_series, n_groups),
        zeros(n_series, n_groups),
        zeros(n_series, n_groups),
        zeros(n_series, n_groups),
        zeros(n_series, n_groups),
        Atomic{Bool}(true),
    )
end

"""
    update_totals!(grouped::GroupedSeriesCorrelations)::Nothing

Compute the per-series totals from the sums of the groups, adding the groups in order. This is required after
[`replace_group!`](@ref) calls, before querying the correlations. The totals don't depend on the order of the
replacements.
"""
function update_totals!(grouped::GroupedSeriesCorrelations)::Nothing
    sum_fixed_per_series = grouped.sum_fixed_per_series
    sum_squared_fixed_per_series = grouped.sum_squared_fixed_per_series
    sum_variable_per_series = grouped.sum_variable_per_series
    sum_squared_variable_per_series = grouped.sum_squared_variable_per_series
    sum_product_per_series = grouped.sum_product_per_series
    sum_fixed_per_series_per_group = grouped.sum_fixed_per_series_per_group
    sum_squared_fixed_per_series_per_group = grouped.sum_squared_fixed_per_series_per_group
    sum_variable_per_series_per_group = grouped.sum_variable_per_series_per_group
    sum_squared_variable_per_series_per_group = grouped.sum_squared_variable_per_series_per_group
    sum_product_per_series_per_group = grouped.sum_product_per_series_per_group
    fill!(sum_fixed_per_series, 0.0)
    fill!(sum_squared_fixed_per_series, 0.0)
    fill!(sum_variable_per_series, 0.0)
    fill!(sum_squared_variable_per_series, 0.0)
    fill!(sum_product_per_series, 0.0)
    # Each series adds its groups in order; vectorizing across the series doesn't change that order.
    for group_index in 1:grouped.n_groups
        @checked_turbo for series_index in 1:grouped.n_series
            sum_fixed_per_series[series_index] += sum_fixed_per_series_per_group[series_index, group_index]
            sum_squared_fixed_per_series[series_index] +=
                sum_squared_fixed_per_series_per_group[series_index, group_index]
            sum_variable_per_series[series_index] += sum_variable_per_series_per_group[series_index, group_index]
            sum_squared_variable_per_series[series_index] +=
                sum_squared_variable_per_series_per_group[series_index, group_index]
            sum_product_per_series[series_index] += sum_product_per_series_per_group[series_index, group_index]
        end
    end
    grouped.are_totals_stale[] = false
    return nothing
end

# Assert the totals were computed after the last `replace_group!`.
@inline function assert_totals_are_current(grouped::GroupedSeriesCorrelations)::Nothing
    @assert !grouped.are_totals_stale[] "the totals are stale: call update_totals! after replace_group!"
    return nothing
end

# How much of `n` times the sum of the squares a variance `n sum(x^2) - sum(x)^2` must exceed to count as nonzero. A
# constant series leaves only the rounding residue of the subtraction, which this rejects.
const CORRELATION_VARIANCE_RELATIVE_GUARD = 1e-9

# Pearson correlation reconstructed from the sums and the effective active-point count. Returns 0 for an undefined case
# (fewer than 2 active points, or a variance within the `CORRELATION_VARIANCE_RELATIVE_GUARD`), as
# `zero_cor_between_vectors` returns 0 for a constant series. The raw sums aren't centered, so rounding may take the
# ratio slightly past +/-1, and it is clamped.
function correlation_from_sums(
    sum_fixed::Float64,
    sum_squared_fixed::Float64,
    sum_variable::Float64,
    sum_squared_variable::Float64,
    sum_product::Float64,
    n_active::Int,
)::Float64
    if n_active < 2
        return 0.0
    end
    covariance = n_active * sum_product - sum_fixed * sum_variable
    variance_fixed = n_active * sum_squared_fixed - sum_fixed * sum_fixed
    variance_variable = n_active * sum_squared_variable - sum_variable * sum_variable
    if variance_fixed <= CORRELATION_VARIANCE_RELATIVE_GUARD * n_active * sum_squared_fixed ||
       variance_variable <= CORRELATION_VARIANCE_RELATIVE_GUARD * n_active * sum_squared_variable
        return 0.0
    end
    correlation = clamp(covariance / sqrt(variance_fixed * variance_variable), -1.0, 1.0)
    @assert !isnan(correlation)
    return correlation
end

# Sum of per-group active counts.
@inline function total_active_points(grouped::GroupedSeriesCorrelations)::Int
    total = 0
    @inbounds for group_index in 1:grouped.n_groups
        total += grouped.n_active_per_group[group_index]
    end
    return total
end

"""
    correlation_per_series!(
        grouped::GroupedSeriesCorrelations,
        correlation_per_series::AbstractVector{<:AbstractFloat},
    )::AbstractVector{<:AbstractFloat}

Fill `correlation_per_series` with the current per-series Pearson correlation between the fixed and variable values
(over the active points), and return it. Undefined cases (zero variance, or fewer than 2 active points) get 0.
"""
function correlation_per_series!(
    grouped::GroupedSeriesCorrelations,
    correlation_per_series::AbstractVector{<:AbstractFloat},
)::AbstractVector{<:AbstractFloat}
    @assert_vector(correlation_per_series, grouped.n_series)
    assert_totals_are_current(grouped)
    n_active = total_active_points(grouped)
    @inbounds for series_index in 1:grouped.n_series
        correlation_per_series[series_index] = correlation_from_sums(
            grouped.sum_fixed_per_series[series_index],
            grouped.sum_squared_fixed_per_series[series_index],
            grouped.sum_variable_per_series[series_index],
            grouped.sum_squared_variable_per_series[series_index],
            grouped.sum_product_per_series[series_index],
            n_active,
        )
    end
    return correlation_per_series
end

# The mean of the `total_correlation` over the `n_series`, or 0 if there are no series.
function mean_over_series(total_correlation::Float64, n_series::Integer)::Float64
    return n_series == 0 ? 0.0 : total_correlation / n_series
end

"""
    mean_correlation(grouped::GroupedSeriesCorrelations)::Float64

The mean over all series of the current per-series correlation (undefined cases counted as 0, and 0 if there are no
series). Allocation-free.
"""
function mean_correlation(grouped::GroupedSeriesCorrelations)::Float64
    assert_totals_are_current(grouped)
    n_active = total_active_points(grouped)
    total_correlation = 0.0
    @inbounds for series_index in 1:grouped.n_series
        total_correlation += correlation_from_sums(
            grouped.sum_fixed_per_series[series_index],
            grouped.sum_squared_fixed_per_series[series_index],
            grouped.sum_variable_per_series[series_index],
            grouped.sum_squared_variable_per_series[series_index],
            grouped.sum_product_per_series[series_index],
            n_active,
        )
    end
    return mean_over_series(total_correlation, grouped.n_series)
end

"""
    fill_group_sums!(;
        sum_fixed_per_series::AbstractVector{Float64},
        sum_squared_fixed_per_series::AbstractVector{Float64},
        sum_variable_per_series::AbstractVector{Float64},
        sum_squared_variable_per_series::AbstractVector{Float64},
        sum_product_per_series::AbstractVector{Float64},
        fixed_per_source_per_series_position::AbstractMatrix{<:Real},
        variable_per_source_per_series_position::AbstractMatrix{<:Real},
        is_active_per_source::AbstractVector{Bool},
        source_index_per_point::AbstractVector{<:Integer},
        series_position_per_series::AbstractVector{<:Integer},
    )::Int

Fill the sums of a group's active points for each series, and return the number of its active points. The fixed and
variable values and the mask are read from `fixed_per_source_per_series_position`,
`variable_per_source_per_series_position` and `is_active_per_source`, which are indexed by a "source" axis (e.g. the
cells of a block). `source_index_per_point[p]` gives the source index of the group's point `p`, and
`series_position_per_series[s]` gives the source column of series `s`. The gather happens inside `@turbo`, so
`is_active_per_source` can't be stored in bits (e.g. a `BitVector`). Allocation-free.
"""
function fill_group_sums!(;
    sum_fixed_per_series::AbstractVector{Float64},
    sum_squared_fixed_per_series::AbstractVector{Float64},
    sum_variable_per_series::AbstractVector{Float64},
    sum_squared_variable_per_series::AbstractVector{Float64},
    sum_product_per_series::AbstractVector{Float64},
    fixed_per_source_per_series_position::AbstractMatrix{<:Real},
    variable_per_source_per_series_position::AbstractMatrix{<:Real},
    is_active_per_source::AbstractVector{Bool},
    source_index_per_point::AbstractVector{<:Integer},
    series_position_per_series::AbstractVector{<:Integer},
)::Int
    n_series = length(series_position_per_series)
    @assert_vector(sum_fixed_per_series, n_series)
    @assert_vector(sum_squared_fixed_per_series, n_series)
    @assert_vector(sum_variable_per_series, n_series)
    @assert_vector(sum_squared_variable_per_series, n_series)
    @assert_vector(sum_product_per_series, n_series)
    @assert !is_stored_in_bits(is_active_per_source) "the gathered is_active_per_source can't be stored in bits"
    n_points = length(source_index_per_point)
    n_active = 0
    @inbounds for point_index in 1:n_points
        if is_active_per_source[source_index_per_point[point_index]]
            n_active += 1
        end
    end
    @inbounds for series_index in 1:n_series
        series_position = series_position_per_series[series_index]
        sum_fixed = 0.0
        sum_squared_fixed = 0.0
        sum_variable = 0.0
        sum_squared_variable = 0.0
        sum_product = 0.0
        @checked_turbo for point_index in 1:n_points
            source_index = source_index_per_point[point_index]
            is_active = Float64(is_active_per_source[source_index])
            active_fixed = is_active * Float64(fixed_per_source_per_series_position[source_index, series_position])
            active_variable =
                is_active * Float64(variable_per_source_per_series_position[source_index, series_position])
            sum_fixed += active_fixed
            sum_squared_fixed += active_fixed * active_fixed
            sum_variable += active_variable
            sum_squared_variable += active_variable * active_variable
            sum_product += active_fixed * active_variable
        end
        sum_fixed_per_series[series_index] = sum_fixed
        sum_squared_fixed_per_series[series_index] = sum_squared_fixed
        sum_variable_per_series[series_index] = sum_variable
        sum_squared_variable_per_series[series_index] = sum_squared_variable
        sum_product_per_series[series_index] = sum_product
    end
    return n_active
end

# Assert that a group's sums have one entry per series.
function assert_group_sums(
    grouped::GroupedSeriesCorrelations,
    group_index::Integer,
    sum_fixed_per_series::AbstractVector{Float64},
    sum_squared_fixed_per_series::AbstractVector{Float64},
    sum_variable_per_series::AbstractVector{Float64},
    sum_squared_variable_per_series::AbstractVector{Float64},
    sum_product_per_series::AbstractVector{Float64},
)::Nothing
    @assert 1 <= group_index <= grouped.n_groups
    @assert_vector(sum_fixed_per_series, grouped.n_series)
    @assert_vector(sum_squared_fixed_per_series, grouped.n_series)
    @assert_vector(sum_variable_per_series, grouped.n_series)
    @assert_vector(sum_squared_variable_per_series, grouped.n_series)
    @assert_vector(sum_product_per_series, grouped.n_series)
    return nothing
end

"""
    mean_correlation_if_group_replaced(
        grouped::GroupedSeriesCorrelations,
        group_index::Integer;
        sum_fixed_per_series::AbstractVector{Float64},
        sum_squared_fixed_per_series::AbstractVector{Float64},
        sum_variable_per_series::AbstractVector{Float64},
        sum_squared_variable_per_series::AbstractVector{Float64},
        sum_product_per_series::AbstractVector{Float64},
        n_active::Integer,
    )::Float64

The mean per-series correlation that would result if group `group_index`'s sums and number of active points were
replaced by the given ones, without committing the change. The fixed values of the group's active points must be the
ones it was filled with. Allocation-free and side-effect-free, so it is safe to call concurrently on a shared `grouped`.
"""
function mean_correlation_if_group_replaced(
    grouped::GroupedSeriesCorrelations,
    group_index::Integer;
    sum_fixed_per_series::AbstractVector{Float64},
    sum_squared_fixed_per_series::AbstractVector{Float64},
    sum_variable_per_series::AbstractVector{Float64},
    sum_squared_variable_per_series::AbstractVector{Float64},
    sum_product_per_series::AbstractVector{Float64},
    n_active::Integer,
)::Float64
    assert_group_sums(
        grouped,
        group_index,
        sum_fixed_per_series,
        sum_squared_fixed_per_series,
        sum_variable_per_series,
        sum_squared_variable_per_series,
        sum_product_per_series,
    )
    assert_totals_are_current(grouped)
    candidate_n_active = total_active_points(grouped) - grouped.n_active_per_group[group_index] + n_active
    total_correlation = 0.0
    @inbounds for series_index in 1:grouped.n_series
        candidate_sum_fixed =
            grouped.sum_fixed_per_series[series_index] -
            grouped.sum_fixed_per_series_per_group[series_index, group_index] + sum_fixed_per_series[series_index]
        candidate_sum_squared_fixed =
            grouped.sum_squared_fixed_per_series[series_index] -
            grouped.sum_squared_fixed_per_series_per_group[series_index, group_index] +
            sum_squared_fixed_per_series[series_index]
        candidate_sum_variable =
            grouped.sum_variable_per_series[series_index] -
            grouped.sum_variable_per_series_per_group[series_index, group_index] + sum_variable_per_series[series_index]
        candidate_sum_squared_variable =
            grouped.sum_squared_variable_per_series[series_index] -
            grouped.sum_squared_variable_per_series_per_group[series_index, group_index] +
            sum_squared_variable_per_series[series_index]
        candidate_sum_product =
            grouped.sum_product_per_series[series_index] -
            grouped.sum_product_per_series_per_group[series_index, group_index] + sum_product_per_series[series_index]
        total_correlation += correlation_from_sums(
            candidate_sum_fixed,
            candidate_sum_squared_fixed,
            candidate_sum_variable,
            candidate_sum_squared_variable,
            candidate_sum_product,
            candidate_n_active,
        )
    end
    return mean_over_series(total_correlation, grouped.n_series)
end

"""
    replace_group!(
        grouped::GroupedSeriesCorrelations,
        group_index::Integer;
        sum_fixed_per_series::AbstractVector{Float64},
        sum_squared_fixed_per_series::AbstractVector{Float64},
        sum_variable_per_series::AbstractVector{Float64},
        sum_squared_variable_per_series::AbstractVector{Float64},
        sum_product_per_series::AbstractVector{Float64},
        n_active::Integer,
    )::Nothing

Commit new sums and a new number of active points for group `group_index`. This doesn't update the totals: call
[`update_totals!`](@ref) once after committing all the changed groups, before querying the correlations.
Allocation-free. Calls for different groups of the same `grouped` may run concurrently, but not with queries of it.
"""
function replace_group!(
    grouped::GroupedSeriesCorrelations,
    group_index::Integer;
    sum_fixed_per_series::AbstractVector{Float64},
    sum_squared_fixed_per_series::AbstractVector{Float64},
    sum_variable_per_series::AbstractVector{Float64},
    sum_squared_variable_per_series::AbstractVector{Float64},
    sum_product_per_series::AbstractVector{Float64},
    n_active::Integer,
)::Nothing
    assert_group_sums(
        grouped,
        group_index,
        sum_fixed_per_series,
        sum_squared_fixed_per_series,
        sum_variable_per_series,
        sum_squared_variable_per_series,
        sum_product_per_series,
    )
    @views grouped.sum_fixed_per_series_per_group[:, group_index] .= sum_fixed_per_series
    @views grouped.sum_squared_fixed_per_series_per_group[:, group_index] .= sum_squared_fixed_per_series
    @views grouped.sum_variable_per_series_per_group[:, group_index] .= sum_variable_per_series
    @views grouped.sum_squared_variable_per_series_per_group[:, group_index] .= sum_squared_variable_per_series
    @views grouped.sum_product_per_series_per_group[:, group_index] .= sum_product_per_series
    grouped.n_active_per_group[group_index] = n_active
    grouped.are_totals_stale[] = true
    return nothing
end

end
