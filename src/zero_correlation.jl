"""
A version of `cor` that never returns NaN. Two constant vectors correlate 1, and a constant vector correlates 0 with a
non-constant one.
"""
module ZeroCorrelation

export ZeroCorrelationBuffers
export zero_cor_between_matrices_columns
export zero_cor_between_matrix_columns
export zero_cor_between_vector_and_matrix_columns
export zero_cor_between_vectors

using LinearAlgebra
using LoopVectorization
using SparseArrays

using ..Brief
using ..CheckedTurbo
using ..FlameTime
using ..Handlers
using ..MatrixLayouts
using ..ParallelLoops
using ..Types

# The element type of the correlations of values of type `T`: their own float type, or `Float32` for integers.
function correlation_eltype(::Type{T})::Type{<:AbstractFloat} where {T <: Real}
    return T <: AbstractFloat ? T : Float32
end

# The `values`, copied to a `Vector` if a `@turbo` loop can't read them as they are (e.g. a sparse vector).
function turbo_compatible_values(values::AbstractVector{<:Real})::AbstractVector{<:Real}
    return LoopVectorization.check_args(values) ? values : Vector(values)
end

# The mean of the `values` in `Float64`, and whether they are all the same (as are no values).
function mean_and_is_constant(values::AbstractVector{<:Real})::Tuple{Float64, Bool}
    if isempty(values)
        return (0.0, true)
    end
    first_value = Float64(first(values))
    total = 0.0
    total_distance = 0.0
    @checked_turbo for index in eachindex(values)
        value = Float64(values[index])
        total += value
        total_distance += abs(value - first_value)
    end
    return (total / length(values), total_distance == 0.0)
end

# The product of two vectors, centered by their means, and the squared norm of the centered right vector, summed in
# `Float64`. The order of the sums doesn't depend on any number of threads, unlike in a BLAS matrix-vector product.
function centered_product_and_squared_norm(
    left_vector::AbstractVector{<:Real},
    left_mean::Float64,
    right_vector::AbstractVector{<:Real},
    right_mean::Float64,
)::Tuple{Float64, Float64}
    product = 0.0
    squared_norm = 0.0
    @checked_turbo for index in eachindex(left_vector)
        centered_right = Float64(right_vector[index]) - right_mean
        product += (Float64(left_vector[index]) - left_mean) * centered_right
        squared_norm += centered_right * centered_right
    end
    return (product, squared_norm)
end

# The correlation of two non-constant vectors, from their centered product and centered squared norms. Rounding may take
# the ratio slightly outside `[-1, 1]`, so it is clamped.
function zero_cor_of_centered_sums(product::Float64, left_squared_norm::Float64, right_squared_norm::Float64)::Float64
    correlation = clamp(product / sqrt(left_squared_norm * right_squared_norm), -1.0, 1.0)
    @assert !isnan(correlation)
    return correlation
end

# The number of columns in each panel of a side of the correlations that is converted part by part.
const PANEL_WIDTH = 64

# A side with at most this many columns is converted whole, once, while the panels of the other side stream past it.
const MAX_RESIDENT_COLUMNS = 256

# How the correlations of `n_left_columns` with `n_right_columns` are computed in blocks: the width of the panels of
# the resident side (each converted once, and multiplied by every panel of the other side), the width of the panels of
# the streamed side, and whether the resident side is the right one. This depends only on the numbers of columns, so the
# blocks, and the bits of the result, don't depend on the number of threads.
function panels_plan(n_left_columns::Integer, n_right_columns::Integer)::Tuple{Int, Int, Bool}
    is_right_resident = n_right_columns < n_left_columns
    n_resident_columns = is_right_resident ? n_right_columns : n_left_columns
    n_streamed_columns = is_right_resident ? n_left_columns : n_right_columns
    resident_width = n_resident_columns <= MAX_RESIDENT_COLUMNS ? n_resident_columns : PANEL_WIDTH
    streamed_width = min(n_streamed_columns, PANEL_WIDTH)
    return (resident_width, streamed_width, is_right_resident)
end

"""
    ZeroCorrelationBuffers(; n_rows::Integer, n_left_columns::Integer, n_right_columns::Integer)

Pre-allocated buffers for [`zero_cor_between_matrices_columns`](@ref) of matrices of at most `n_rows`, with
`n_left_columns` and `n_right_columns`, or for [`zero_cor_between_matrix_columns`](@ref) of a matrix of at most
`n_rows` with `n_left_columns` (which must be the same as `n_right_columns`). Given these and a `result`, the
correlations allocate nothing, and are computed by the calling task only. A parallel loop that computes correlations in
each of its iterations creates these once per worker, before the loop.
"""
struct ZeroCorrelationBuffers
    resident_panel::Matrix{Float64}
    streamed_panel::Matrix{Float64}
    block::Matrix{Float64}
    streamed_mean_per_column::Vector{Float64}
    streamed_scale_per_column::Vector{Float64}
end

function ZeroCorrelationBuffers(;
    n_rows::Integer,
    n_left_columns::Integer,
    n_right_columns::Integer,
)::ZeroCorrelationBuffers
    resident_width, streamed_width, is_right_resident = panels_plan(n_left_columns, n_right_columns)
    n_resident_columns = is_right_resident ? n_right_columns : n_left_columns
    n_streamed_columns = is_right_resident ? n_left_columns : n_right_columns
    is_one_resident_panel = n_resident_columns <= resident_width
    return new_zero_correlation_buffers(;
        n_rows,
        resident_width,
        streamed_width,
        n_statistics_columns = is_one_resident_panel ? 0 : n_streamed_columns,
    )
end

# Buffers for blocks of `resident_width` by `streamed_width`. Each panel has a row more than the `n_rows`, which marks
# the constant columns. If `is_resident_panel_shared`, the resident panel is converted once, into a panel shared by all
# workers, so these hold none.
function new_zero_correlation_buffers(;
    n_rows::Integer,
    resident_width::Integer,
    streamed_width::Integer,
    n_statistics_columns::Integer,
    is_resident_panel_shared::Bool = false,
)::ZeroCorrelationBuffers
    return ZeroCorrelationBuffers(
        Matrix{Float64}(undef, n_rows + 1, is_resident_panel_shared ? 0 : resident_width),
        Matrix{Float64}(undef, n_rows + 1, streamed_width),
        Matrix{Float64}(undef, resident_width, streamed_width),
        Vector{Float64}(undef, n_statistics_columns),
        Vector{Float64}(undef, n_statistics_columns),
    )
end

# The columns of a dense column-major `Matrix`, or of a view of some of its rows and columns, read directly. The `rows`
# are a range, or a vector of row indices of the `parent`.
struct PlainColumns{T <: Real, R <: AbstractVector{<:Integer}, C <: AbstractVector{<:Integer}}
    parent::Matrix{T}
    rows::R
    columns::C
end

# The columns of any other matrix, read through column readers.
struct ReadColumns{M <: AbstractMatrix}
    matrix::M
end

# How to read the columns of a `matrix`, by the type of its canonical form.
function column_source(matrix::AbstractMatrix)::Union{PlainColumns, ReadColumns}
    return canonical_column_source(canonical_array(matrix), matrix)
end

function canonical_column_source(canonical_matrix::Matrix{<:Real}, ::AbstractMatrix)::PlainColumns
    return PlainColumns(canonical_matrix, 1:size(canonical_matrix, 1), 1:size(canonical_matrix, 2))
end

function canonical_column_source(
    canonical_matrix::SubArray{<:Real, 2, <:Matrix, <:Tuple{AbstractVector{<:Integer}, AbstractVector{<:Integer}}},
    ::AbstractMatrix,
)::PlainColumns
    rows, columns = parentindices(canonical_matrix)
    return PlainColumns(parent(canonical_matrix), plain_rows(rows), columns)
end

function canonical_column_source(::AbstractMatrix, matrix::AbstractMatrix)::ReadColumns
    return ReadColumns(matrix)
end

function plain_rows(rows::AbstractUnitRange{<:Integer})::UnitRange{Int}
    return Int(first(rows)):Int(last(rows))
end

function plain_rows(rows::AbstractVector{<:Integer})::AbstractVector{<:Integer}
    return rows
end

# Whether reading the columns of a `matrix` again is cheap (plain dense storage in memory), so correlations can read
# them once per panel of the other side.
function is_cheap_to_read_again(matrix::AbstractMatrix)::Bool
    return column_source(matrix) isa PlainColumns
end

# A plain copy of a `matrix` whose columns are costly to read again (sparse, lazy, row-major or without a layout), for
# correlations that read each of its columns once per panel of the other side.
function materialized_for_correlations(matrix::AbstractMatrix)::Matrix
    handle_abnormal(GLOBAL_INEFFICIENT_ACTION_HANDLER) do
        return """
            materializing a matrix for its correlations
            for matrix: $(brief(matrix))
            """
    end
    materialized = Matrix{eltype(matrix)}(undef, size(matrix))
    copy_columns!(materialized, matrix)
    return materialized
end

# The columns of a matrix read through a column reader per worker of a loop.
struct ReaderColumns{V <: AbstractVector{<:ColumnReader}}
    reader_per_worker::V
end

# Call the `action` with the columns of a `source` for loops of up to `n_positions`: plain columns as they are, others
# through column readers, which prefetch the stored entries of the matrix while the `action` runs.
function with_loop_source(action::Function, source::PlainColumns, ::Integer)::Nothing
    action(source)
    return nothing
end

function with_loop_source(action::Function, source::ReadColumns, n_positions::Integer)::Nothing
    with_column_reader_per_worker(source.matrix; n_positions) do column_reader_per_worker
        action(ReaderColumns(column_reader_per_worker))
        return nothing
    end
    return nothing
end

# Fill the column `panel_column` of the `panel` with the values of the column at `position` of a `source`, in `Float64`,
# read by the worker `worker_id`. Return the mean of the values, and the scale that makes their centered values have a
# unit norm (0 for a constant column). Each value is read once.
function fill_panel_column_with_statistics!(
    panel::AbstractMatrix{Float64},
    panel_column::Integer,
    source::PlainColumns{<:Real, UnitRange{Int}},
    ::Integer,
    position::Integer,
)::Tuple{Float64, Float64}
    parent_matrix = source.parent
    first_row = first(source.rows)
    n_rows = length(source.rows)
    column = Int(source.columns[position])
    first_value = Float64(parent_matrix[first_row, column])
    total = 0.0
    total_distance = 0.0
    @checked_turbo for index in 1:n_rows
        value = Float64(parent_matrix[first_row + index - 1, column])
        panel[index, panel_column] = value
        total += value
        total_distance += abs(value - first_value)
    end
    return panel_column_mean_and_scale(panel, panel_column, total, total_distance)
end

function fill_panel_column_with_statistics!(
    panel::AbstractMatrix{Float64},
    panel_column::Integer,
    source::PlainColumns,
    ::Integer,
    position::Integer,
)::Tuple{Float64, Float64}
    parent_matrix = source.parent
    rows = source.rows
    column = Int(source.columns[position])
    first_value = Float64(parent_matrix[Int(rows[1]), column])
    total = 0.0
    total_distance = 0.0
    @checked_turbo for index in eachindex(rows)
        value = Float64(parent_matrix[Int(rows[index]), column])
        panel[index, panel_column] = value
        total += value
        total_distance += abs(value - first_value)
    end
    return panel_column_mean_and_scale(panel, panel_column, total, total_distance)
end

function fill_panel_column_with_statistics!(
    panel::AbstractMatrix{Float64},
    panel_column::Integer,
    source::ReaderColumns,
    worker_id::Integer,
    position::Integer,
)::Tuple{Float64, Float64}
    @views fill_panel_column!(panel[:, panel_column], read_column(source.reader_per_worker[worker_id], position))
    n_rows = size(panel, 1)
    first_value = panel[1, panel_column]
    total = 0.0
    total_distance = 0.0
    @checked_turbo for index in 1:n_rows
        value = panel[index, panel_column]
        total += value
        total_distance += abs(value - first_value)
    end
    return panel_column_mean_and_scale(panel, panel_column, total, total_distance)
end

function fill_panel_column!(panel_column::AbstractVector{Float64}, values::AbstractVector{<:Real})::Nothing
    if issparse(values)
        panel_column .= 0
        for (row, stored_value) in zip(SparseArrays.nonzeroinds(values), nonzeros(values))
            panel_column[row] = stored_value
        end
    else
        copyto!(panel_column, values)
    end
    return nothing
end

# The mean of a column of a `panel` from the `total` of its values, and the scale that makes its centered values have a
# unit norm. The scale is 0 for a constant column, whose `total_distance` of its values from its first one is 0.
function panel_column_mean_and_scale(
    panel::AbstractMatrix{Float64},
    panel_column::Integer,
    total::Float64,
    total_distance::Float64,
)::Tuple{Float64, Float64}
    n_rows = size(panel, 1)
    column_mean = total / n_rows
    if total_distance == 0.0
        return (column_mean, 0.0)
    end
    squared_norm = 0.0
    @checked_turbo for index in 1:n_rows
        centered_value = panel[index, panel_column] - column_mean
        squared_norm += centered_value * centered_value
    end
    return (column_mean, 1.0 / sqrt(squared_norm))
end

# Fill the `panel` with the values of the columns at `positions` of a `source`, read by the worker `worker_id`, centered
# and scaled by their own means and scales. The last row of the `panel` is 1 for a constant column, and 0 for any other,
# so the product of two panels is 1 for two constant columns, and 0 for a constant column and a non-constant one.
function fill_normalized_panel!(
    panel::AbstractMatrix{Float64},
    source::Union{PlainColumns, ReaderColumns},
    worker_id::Integer,
    positions::UnitRange{Int},
)::Nothing
    n_rows = size(panel, 1) - 1
    @views values_panel = panel[1:n_rows, :]
    for (panel_column, position) in enumerate(positions)
        column_mean, column_scale =
            fill_panel_column_with_statistics!(values_panel, panel_column, source, worker_id, position)
        @checked_turbo for index in 1:n_rows
            values_panel[index, panel_column] = (values_panel[index, panel_column] - column_mean) * column_scale
        end
        panel[n_rows + 1, panel_column] = column_scale == 0.0 ? 1.0 : 0.0
    end
    return nothing
end

# Fill the `panel` with the values of the columns at `positions` of a `source`, read by the worker `worker_id`, centered
# and scaled by their precomputed means and scales, with a last row that marks the constant columns, as above. Each
# value is read once.
function fill_normalized_panel!(
    panel::AbstractMatrix{Float64},
    source::PlainColumns{<:Real, UnitRange{Int}},
    ::Integer,
    positions::UnitRange{Int},
    mean_per_column::AbstractVector{Float64},
    scale_per_column::AbstractVector{Float64},
)::Nothing
    parent_matrix = source.parent
    first_row = first(source.rows)
    n_rows = length(source.rows)
    for (panel_column, position) in enumerate(positions)
        column = Int(source.columns[position])
        column_mean = mean_per_column[position]
        column_scale = scale_per_column[position]
        @checked_turbo for index in 1:n_rows
            panel[index, panel_column] =
                (Float64(parent_matrix[first_row + index - 1, column]) - column_mean) * column_scale
        end
        panel[n_rows + 1, panel_column] = column_scale == 0.0 ? 1.0 : 0.0
    end
    return nothing
end

function fill_normalized_panel!(
    panel::AbstractMatrix{Float64},
    source::PlainColumns,
    ::Integer,
    positions::UnitRange{Int},
    mean_per_column::AbstractVector{Float64},
    scale_per_column::AbstractVector{Float64},
)::Nothing
    parent_matrix = source.parent
    rows = source.rows
    for (panel_column, position) in enumerate(positions)
        column = Int(source.columns[position])
        column_mean = mean_per_column[position]
        column_scale = scale_per_column[position]
        @checked_turbo for index in eachindex(rows)
            panel[index, panel_column] = (Float64(parent_matrix[Int(rows[index]), column]) - column_mean) * column_scale
        end
        panel[length(rows) + 1, panel_column] = column_scale == 0.0 ? 1.0 : 0.0
    end
    return nothing
end

# The streamed side of several resident panels is always plain (a costly one is materialized first).
function fill_normalized_panel!(  # UNTESTED
    ::AbstractMatrix{Float64},
    ::ReaderColumns,
    ::Integer,
    ::UnitRange{Int},
    ::AbstractVector{Float64},
    ::AbstractVector{Float64},
)::Nothing
    @assert false
    return nothing
end

# Write a `block` of correlations to the `output` at the `left_positions` and `right_positions`, clamped to `[-1, 1]`,
# since rounding may take a correlation slightly past them.
function write_block!(
    output::AbstractMatrix{<:AbstractFloat},
    block::AbstractMatrix{Float64},
    left_positions::UnitRange{Int},
    right_positions::UnitRange{Int},
)::Nothing
    for (block_column, right_position) in enumerate(right_positions)
        for (block_row, left_position) in enumerate(left_positions)
            output[left_position, right_position] = clamp(block[block_row, block_column], -1.0, 1.0)
        end
    end
    return nothing
end

function write_flipped_block!(
    output::AbstractMatrix{<:AbstractFloat},
    block::AbstractMatrix{Float64},
    left_positions::UnitRange{Int},
    right_positions::UnitRange{Int},
)::Nothing
    for (block_row, right_position) in enumerate(right_positions)
        for (block_column, left_position) in enumerate(left_positions)
            output[left_position, right_position] = clamp(block[block_row, block_column], -1.0, 1.0)
        end
    end
    return nothing
end

# The positions of the columns of the panel at `panel_index`, for panels of `width` of `n_columns`.
function panel_positions(panel_index::Integer, width::Integer, n_columns::Integer)::UnitRange{Int}
    return ((panel_index - 1) * width + 1):min(panel_index * width, n_columns)
end

# The correlations of the columns of the `left_matrix` with those of the `right_matrix` (the same object if
# `is_symmetric`), into the `output`. Each block of the output is the product of a `Float64` panel of each side, by one
# BLAS product. Without `buffers`, the blocks are computed in parallel, each by a single BLAS thread.
function correlate_columns!(
    output::AbstractMatrix{<:AbstractFloat},
    left_matrix::AbstractMatrix{<:Real},
    right_matrix::AbstractMatrix{<:Real};
    is_symmetric::Bool,
    buffers::Maybe{ZeroCorrelationBuffers},
)::Nothing
    n_rows, n_left_columns = size(left_matrix)
    n_right_columns = size(right_matrix, 2)
    @assert size(right_matrix, 1) == n_rows
    @assert size(output) == (n_left_columns, n_right_columns)
    if n_left_columns == 0 || n_right_columns == 0
        return nothing
    end
    if n_rows == 0
        # Columns of no values are constant.
        output .= 1
        return nothing
    end

    resident_width, streamed_width, is_right_resident = panels_plan(n_left_columns, n_right_columns)
    resident_matrix, streamed_matrix = is_right_resident ? (right_matrix, left_matrix) : (left_matrix, right_matrix)
    n_resident_columns = size(resident_matrix, 2)
    n_streamed_columns = size(streamed_matrix, 2)
    is_one_resident_panel = n_resident_columns <= resident_width
    if !is_one_resident_panel && !is_cheap_to_read_again(streamed_matrix)
        streamed_matrix = materialized_for_correlations(streamed_matrix)
        if is_symmetric
            resident_matrix = streamed_matrix
        end
    end

    if buffers !== nothing
        @assert size(buffers.resident_panel, 1) > n_rows
        @assert size(buffers.streamed_panel, 1) > n_rows
        @assert size(buffers.resident_panel, 2) == resident_width
        @assert size(buffers.streamed_panel, 2) == streamed_width
        @assert length(buffers.streamed_mean_per_column) == (is_one_resident_panel ? 0 : n_streamed_columns)
    end

    correlate_blocks!(
        output,
        column_source(resident_matrix),
        column_source(streamed_matrix),
        buffers;
        n_rows,
        n_resident_columns,
        n_streamed_columns,
        resident_width,
        streamed_width,
        is_symmetric,
        is_right_resident,
    )
    return nothing
end

function correlate_blocks!(
    output::AbstractMatrix{<:AbstractFloat},
    resident_source::Union{PlainColumns, ReadColumns},
    streamed_source::Union{PlainColumns, ReadColumns},
    buffers::Maybe{ZeroCorrelationBuffers};
    n_rows::Int,
    n_resident_columns::Int,
    n_streamed_columns::Int,
    resident_width::Int,
    streamed_width::Int,
    is_symmetric::Bool,
    is_right_resident::Bool,
)::Nothing
    n_resident_panels = cld(n_resident_columns, resident_width)
    n_streamed_panels = cld(n_streamed_columns, streamed_width)
    is_one_resident_panel = n_resident_panels == 1
    is_upper_blocks_only = is_symmetric && !is_one_resident_panel

    # With one resident panel, it is converted once and shared, each value of both sides is read once, and the loop is
    # over the streamed panels. Otherwise, the loop is over the resident panels, each worker converts its own, and each
    # value of the streamed side is read once per resident panel; its means and scales are computed once, first.
    n_positions = is_one_resident_panel ? n_streamed_panels : n_resident_panels
    n_panel_rows = n_rows + 1
    shared_resident_panel = if buffers === nothing
        Matrix{Float64}(undef, n_panel_rows, is_one_resident_panel ? resident_width : 0)
    else
        buffers.resident_panel
    end
    streamed_mean_per_column = if buffers === nothing
        Vector{Float64}(undef, is_one_resident_panel ? 0 : n_streamed_columns)
    else
        buffers.streamed_mean_per_column
    end
    streamed_scale_per_column = if buffers === nothing
        Vector{Float64}(undef, is_one_resident_panel ? 0 : n_streamed_columns)
    else
        buffers.streamed_scale_per_column
    end

    # The columns of each side are read through the same readers in all the loops. A side shared by both (e.g., the
    # columns of a matrix correlated with themselves) has one set of readers.
    function correlate_panels(
        resident_columns::Union{PlainColumns, ReaderColumns},
        streamed_columns::Union{PlainColumns, ReaderColumns},
    )::Nothing
        if is_one_resident_panel
            @views shared_panel = shared_resident_panel[1:n_panel_rows, 1:n_resident_columns]
            fill_normalized_panel!(shared_panel, resident_columns, 1, 1:n_resident_columns)
        end

        function visit_statistics(
            panel_index::Integer,
            worker_id::Integer,
            worker_buffers::ZeroCorrelationBuffers,
        )::Nothing
            positions = panel_positions(panel_index, streamed_width, n_streamed_columns)
            @views panel = worker_buffers.streamed_panel[1:n_rows, 1:length(positions)]
            for (panel_column, position) in enumerate(positions)
                streamed_mean_per_column[position], streamed_scale_per_column[position] =
                    fill_panel_column_with_statistics!(panel, panel_column, streamed_columns, worker_id, position)
            end
            return nothing
        end

        function visit_blocks(position::Integer, worker_id::Integer, worker_buffers::ZeroCorrelationBuffers)::Nothing
            if is_one_resident_panel
                resident_positions = 1:n_resident_columns
                @views resident_panel = shared_resident_panel[1:n_panel_rows, 1:n_resident_columns]
                streamed_panel_indices = position:position
            else
                resident_positions = panel_positions(position, resident_width, n_resident_columns)
                @views resident_panel = worker_buffers.resident_panel[1:n_panel_rows, 1:length(resident_positions)]
                fill_normalized_panel!(resident_panel, resident_columns, worker_id, resident_positions)
                streamed_panel_indices = (is_upper_blocks_only ? position : 1):n_streamed_panels
            end
            for streamed_panel_index in streamed_panel_indices
                streamed_positions = panel_positions(streamed_panel_index, streamed_width, n_streamed_columns)
                @views streamed_panel = worker_buffers.streamed_panel[1:n_panel_rows, 1:length(streamed_positions)]
                if is_one_resident_panel
                    fill_normalized_panel!(streamed_panel, streamed_columns, worker_id, streamed_positions)
                else
                    fill_normalized_panel!(
                        streamed_panel,
                        streamed_columns,
                        worker_id,
                        streamed_positions,
                        streamed_mean_per_column,
                        streamed_scale_per_column,
                    )
                end
                @views block = worker_buffers.block[1:length(resident_positions), 1:length(streamed_positions)]
                mul!(block, transpose(resident_panel), streamed_panel)
                if is_right_resident
                    write_flipped_block!(output, block, streamed_positions, resident_positions)
                else
                    write_block!(output, block, resident_positions, streamed_positions)
                    if is_upper_blocks_only && streamed_panel_index != position
                        write_flipped_block!(output, block, streamed_positions, resident_positions)
                    end
                end
            end
            return nothing
        end

        if buffers !== nothing
            if !is_one_resident_panel
                for panel_index in 1:n_streamed_panels
                    visit_statistics(panel_index, 1, buffers)
                end
            end
            for position in 1:n_positions
                visit_blocks(position, 1, buffers)
            end
        else
            buffers_per_worker = ZeroCorrelationBuffers[
                new_zero_correlation_buffers(;
                    n_rows,
                    resident_width,
                    streamed_width,
                    n_statistics_columns = 0,
                    is_resident_panel_shared = is_one_resident_panel,
                ) for _ in 1:max_worker_id(max(n_positions, n_streamed_panels))
            ]
            if !is_one_resident_panel
                parallel_loop_wo_rng(1:n_streamed_panels; name = "zero_cor.statistics") do panel_index
                    worker_id = current_worker_id(panel_index, n_streamed_panels)
                    visit_statistics(panel_index, worker_id, buffers_per_worker[worker_id])
                    return nothing
                end
            end
            parallel_loop_wo_rng(1:n_positions; name = "zero_cor.blocks") do position
                worker_id = current_worker_id(position, n_positions)
                visit_blocks(position, worker_id, buffers_per_worker[worker_id])
                return nothing
            end
        end
        return nothing
    end

    n_reader_positions = buffers === nothing ? max(n_positions, n_streamed_panels) : 1
    with_loop_source(streamed_source, n_reader_positions) do streamed_columns
        if resident_source === streamed_source
            correlate_panels(streamed_columns, streamed_columns)
        else
            with_loop_source(resident_source, n_reader_positions) do resident_columns
                correlate_panels(resident_columns, streamed_columns)
                return nothing
            end
        end
        return nothing
    end
    return nothing
end

"""
    zero_cor_between_matrix_columns(
        matrix::AbstractMatrix{<:Real};
        result::Maybe{AbstractMatrix{<:AbstractFloat}} = nothing,
        buffers::Maybe{ZeroCorrelationBuffers} = nothing,
    )::AbstractMatrix{<:AbstractFloat}

Same as `cor`, except for constant columns. Two constant columns correlate 1, even if their values differ. A constant
column correlates 0 with a non-constant one. Without rows, all columns are constant.

The sums are in `Float64`, and the result doesn't depend on the number of threads. The result is computed in blocks of
columns, each by a BLAS product of `Float64` panels, so the `matrix` is never copied whole. A `matrix` of at most 256
columns is read once. A wider one is read once per block, so if it is costly to read again (sparse, lazy, row-major or
without a layout), it is first copied into plain dense storage, which invokes the
[`GLOBAL_INEFFICIENT_ACTION_HANDLER`](@ref).

Without `buffers`, the blocks are computed in parallel, each by a single BLAS thread. Given
[`ZeroCorrelationBuffers`](@ref) and a `result`, this allocates nothing and runs in the calling task only (e.g. in an
iteration of a parallel loop, where BLAS runs a single thread).

```jldoctest
m = [1 2 3 4; 1 3 2 5];
zero_cor_between_matrix_columns(m)

# output

4\u00d74 Matrix{Float32}:
 1.0   0.0   0.0   0.0
 0.0   1.0  -1.0   1.0
 0.0  -1.0   1.0  -1.0
 0.0   1.0  -1.0   1.0
```
"""
function zero_cor_between_matrix_columns(
    matrix::AbstractMatrix{<:Real};
    result::Maybe{AbstractMatrix{<:AbstractFloat}} = nothing,
    buffers::Maybe{ZeroCorrelationBuffers} = nothing,
)::AbstractMatrix{<:AbstractFloat}
    return flame_timed("zero_cor_between_matrix_columns") do
        n_columns = size(matrix, 2)
        T = correlation_eltype(eltype(matrix))
        @assert result === nothing || size(result) == (n_columns, n_columns)
        output = result === nothing ? Matrix{T}(undef, n_columns, n_columns) : result
        correlate_columns!(output, matrix, matrix; is_symmetric = true, buffers)
        return output
    end
end

"""
    zero_cor_between_matrices_columns(
        left_matrix::AbstractMatrix{<:Real},
        right_matrix::AbstractMatrix{<:Real};
        result::Maybe{AbstractMatrix{<:AbstractFloat}} = nothing,
        buffers::Maybe{ZeroCorrelationBuffers} = nothing,
    )::AbstractMatrix{<:AbstractFloat}

Same as `cor`, except for constant columns, as in [`zero_cor_between_matrix_columns`](@ref).

The sums are in `Float64`, and the result doesn't depend on the number of threads. The result is computed in blocks of
columns, each by a BLAS product of `Float64` panels, so neither matrix is copied whole. If one of the matrices has at
most 256 columns, each value of both is read once, so either may be a view, sparse or lazy. Otherwise, the columns of
one matrix are read once per block, so if it is costly to read again (sparse, lazy, row-major or without a layout), it
is first copied into plain dense storage, which invokes the [`GLOBAL_INEFFICIENT_ACTION_HANDLER`](@ref).

Without `buffers`, the blocks are computed in parallel, each by a single BLAS thread. Given
[`ZeroCorrelationBuffers`](@ref) and a `result`, this allocates nothing and runs in the calling task only (e.g. in an
iteration of a parallel loop, where BLAS runs a single thread).

```jldoctest
m = [1 2 3 4; 1 3 2 5];
n = [1 2 3; 1 3 2];
zero_cor_between_matrices_columns(m, n)

# output

4\u00d73 Matrix{Float32}:
 1.0   0.0   0.0
 0.0   1.0  -1.0
 0.0  -1.0   1.0
 0.0   1.0  -1.0
```
"""
function zero_cor_between_matrices_columns(
    left_matrix::AbstractMatrix{<:Real},
    right_matrix::AbstractMatrix{<:Real};
    result::Maybe{AbstractMatrix{<:AbstractFloat}} = nothing,
    buffers::Maybe{ZeroCorrelationBuffers} = nothing,
)::AbstractMatrix{<:AbstractFloat}
    return flame_timed("zero_cor_between_matrices_columns") do
        n_left_columns = size(left_matrix, 2)
        n_right_columns = size(right_matrix, 2)
        T = correlation_eltype(promote_type(eltype(left_matrix), eltype(right_matrix)))
        @assert result === nothing || size(result) == (n_left_columns, n_right_columns)
        output = result === nothing ? Matrix{T}(undef, n_left_columns, n_right_columns) : result
        correlate_columns!(output, left_matrix, right_matrix; is_symmetric = false, buffers)
        return output
    end
end

"""
    zero_cor_between_vectors(left_vector::AbstractVector, right_vector::AbstractVector)::AbstractFloat

Same as `cor`, except for constant vectors. Two constant vectors correlate 1, even if their values differ. A constant
vector correlates 0 with a non-constant one. Empty vectors are constant.

```jldoctest
using StatsBase

println(cor([1.0, 1.0], [1.0, 2.0]))
println(cor([1.0, 1.0], [2.0, 2.0]))
println(cor([1.0, 2.0], [1.0, 2.0]))

# output

NaN
NaN
1.0
```

```jldoctest
println(zero_cor_between_vectors([1.0, 1.0], [1.0, 2.0]))
println(zero_cor_between_vectors([1.0, 1.0], [2.0, 2.0]))
println(zero_cor_between_vectors([1.0, 2.0], [1.0, 2.0]))

# output

0.0
1.0
1.0
```
"""
function zero_cor_between_vectors(
    left_vector::AbstractVector{<:Real},
    right_vector::AbstractVector{<:Real},
)::AbstractFloat
    n_values = length(left_vector)
    @assert length(right_vector) == n_values
    T = correlation_eltype(promote_type(eltype(left_vector), eltype(right_vector)))

    left_values = turbo_compatible_values(left_vector)
    right_values = turbo_compatible_values(right_vector)
    left_mean, is_left_constant = mean_and_is_constant(left_values)
    right_mean, is_right_constant = mean_and_is_constant(right_values)
    if is_left_constant || is_right_constant
        return T(is_left_constant && is_right_constant ? 1 : 0)
    end

    left_squared_norm, _ = centered_product_and_squared_norm(left_values, left_mean, left_values, left_mean)
    product, right_squared_norm = centered_product_and_squared_norm(left_values, left_mean, right_values, right_mean)
    return T(zero_cor_of_centered_sums(product, left_squared_norm, right_squared_norm))
end

"""
    zero_cor_between_vector_and_matrix_columns(
        left_vector::AbstractVector{<:Real},
        right_matrix::AbstractMatrix{<:Real};
        result::Maybe{AbstractVector{<:AbstractFloat}} = nothing,
    )::AbstractVector{<:AbstractFloat}

Similar to `cor`, except for constant vectors, as in [`zero_cor_between_vectors`](@ref), and returns a vector. This
does zero allocations if the `result` is provided and the inputs are dense. A sparse vector, or a sparse column, is
copied to a dense vector first. The sums are in `Float64`, in an order that doesn't depend on any number of threads.

```jldoctest
using StatsBase

println(cor.(Ref([1.0, 1.0]), eachcol([1.0 2.0; 2.0 1.0])))
println(cor.(Ref([1.0, 2.0]), eachcol([1.0 2.0; 2.0 1.0])))

# output

[NaN, NaN]
[1.0, -1.0]
```

```jldoctest
println(zero_cor_between_vector_and_matrix_columns([1.0, 1.0], [1.0 2.0; 2.0 1.0]))
println(zero_cor_between_vector_and_matrix_columns([1.0, 2.0], [1.0 2.0; 2.0 1.0]))

# output

[0.0, 0.0]
[1.0, -1.0]
```
"""
function zero_cor_between_vector_and_matrix_columns(
    left_vector::AbstractVector{<:Real},
    right_matrix::AbstractMatrix{<:Real};
    result::Maybe{AbstractVector{<:AbstractFloat}} = nothing,
)::AbstractVector{<:AbstractFloat}
    n_rows, n_columns = size(right_matrix)
    @assert length(left_vector) == n_rows
    T = correlation_eltype(promote_type(eltype(left_vector), eltype(right_matrix)))

    @assert result === nothing || length(result) == n_columns
    output = result === nothing ? Vector{T}(undef, n_columns) : result

    left_values = turbo_compatible_values(left_vector)
    left_mean, is_left_constant = mean_and_is_constant(left_values)
    left_squared_norm = if is_left_constant
        0.0
    else
        first(centered_product_and_squared_norm(left_values, left_mean, left_values, left_mean))
    end

    # Each column is read twice: once for its mean, then for its centered product with the vector and its norm.
    for column_index in 1:n_columns
        @views right_column = turbo_compatible_values(right_matrix[:, column_index])
        right_mean, is_right_constant = mean_and_is_constant(right_column)
        if is_left_constant || is_right_constant
            output[column_index] = is_left_constant && is_right_constant ? 1 : 0
        else
            product, right_squared_norm =
                centered_product_and_squared_norm(left_values, left_mean, right_column, right_mean)
            output[column_index] = T(zero_cor_of_centered_sums(product, left_squared_norm, right_squared_norm))
        end
    end

    return output
end

end
