"""
Visit the stored entries of columns of a sparse matrix in parallel, reading the matrix once, in storage order.

Each task owns a band of the rows, and visits only the entries of its band, so tasks never write to the same state. The
columns pass through the bands in windows, so the bands work on different windows at the same time. A lazy matrix
(which reads its data on demand) is decoded once, and a memory mapped matrix is read from its file once, in storage
order, so a cold matrix is read sequentially rather than at random.
"""
module BandSweeps

export SWEEP_WINDOW_ENTRIES
export split_rows_into_bands
export sweep_columns_in_bands

using ..HandoffRings
using ..MatrixLayouts
using ..MemoryMappings
using ..ParallelLoops
using SparseArrays

"""
The default number of stored entries in a window of [`sweep_columns_in_bands`](@ref). A window holds more only when a
single column does.
"""
const SWEEP_WINDOW_ENTRIES = 32 * 1024

"""
    split_rows_into_bands(weight_per_row::AbstractVector{<:Real}, n_bands::Integer)::Vector{UnitRange{Int}}

Split the rows into `n_bands` contiguous ranges, which cover all of them in order, with about equal sums of their
`weight_per_row`. A band may be empty, e.g. when there are more bands than rows. The weight of a row is typically its
number of stored entries, for the `rows_per_band` of [`sweep_columns_in_bands`](@ref).
"""
function split_rows_into_bands(weight_per_row::AbstractVector{<:Real}, n_bands::Integer)::Vector{UnitRange{Int}}
    @assert n_bands > 0
    n_rows = length(weight_per_row)
    total_weight = sum(weight_per_row; init = 0.0)
    rows_per_band = Vector{UnitRange{Int}}(undef, n_bands)
    first_row = 1
    cumulative_weight = 0.0
    for band_index in 1:n_bands
        last_row = first_row - 1
        if band_index == n_bands
            last_row = n_rows
        else
            target_weight = total_weight * band_index / n_bands
            while last_row < n_rows && cumulative_weight + weight_per_row[last_row + 1] <= target_weight
                last_row += 1
                cumulative_weight += weight_per_row[last_row]
            end
        end
        rows_per_band[band_index] = first_row:last_row
        first_row = last_row + 1
    end
    return rows_per_band
end

# The stored entries of the windows of `sweep_columns_in_bands`, when all of them are in memory.
struct InMemorySweepEntries{R <: AbstractVector{<:Integer}, V <: AbstractVector}
    row_index_per_entry::R
    value_per_entry::V
end

# The stored entries of the windows of `sweep_columns_in_bands` of a lazy matrix, decoded into a buffer per window slot.
struct DecodedSweepEntries{M <: AbstractMatrix, S, I <: Integer, V}
    matrix::M
    alignment::Int
    scratch_per_band::Vector{S}
    row_index_per_entry_per_slot::Vector{Vector{I}}
    value_per_entry_per_slot::Vector{Vector{V}}
end

# The row indices and values of the window whose stored entries start at `first_entry`, held in the window slot `slot`,
# and the offset of the window's entries in them.
function window_arrays(entries::InMemorySweepEntries, ::Integer, ::Integer)::Tuple
    return (entries.row_index_per_entry, entries.value_per_entry, 0)
end

function window_arrays(entries::DecodedSweepEntries, slot::Integer, first_entry::Integer)::Tuple
    return (entries.row_index_per_entry_per_slot[slot], entries.value_per_entry_per_slot[slot], first_entry - 1)
end

# Decode the share of the band `band_index` of the stored entries `first_entry:last_entry` of the window `window_index`
# into its window slot `slot`. The entries are cut at multiples of the alignment, and the pieces are dealt to the bands
# in turn, starting at a different band in each window.
#
# Entries in memory need no decoding. Instead, the band touches each memory page of its share of the entries, a
# contiguous range of them. So a memory mapped matrix is read from its file in storage order, by all the bands, ahead
# of the visits, rather than by the first band to visit each window.
function decode_window_share!(
    entries::InMemorySweepEntries,
    band_index::Integer,
    n_bands::Integer,
    ::Integer,
    ::Integer,
    first_entry::Integer,
    last_entry::Integer,
)::Nothing
    n_entries = last_entry - first_entry + 1
    share_first_entry = first_entry + div(n_entries * (band_index - 1), n_bands)
    share_last_entry = first_entry + div(n_entries * band_index, n_bands) - 1
    share_entries = share_first_entry:share_last_entry
    touch_mapped_pages(entries.row_index_per_entry, share_entries)
    touch_mapped_pages(entries.value_per_entry, share_entries)
    return nothing
end

function decode_window_share!(
    entries::DecodedSweepEntries,
    band_index::Integer,
    n_bands::Integer,
    window_index::Integer,
    slot::Integer,
    first_entry::Integer,
    last_entry::Integer,
)::Nothing
    row_index_per_entry = entries.row_index_per_entry_per_slot[slot]
    value_per_entry = entries.value_per_entry_per_slot[slot]
    scratch = entries.scratch_per_band[band_index]
    alignment = entries.alignment
    offset = first_entry - 1
    piece_index = 0
    piece_first_entry = first_entry
    while piece_first_entry <= last_entry
        piece_last_entry = min(last_entry, (div(piece_first_entry - 1, alignment) + 1) * alignment)
        piece_index += 1
        if mod(piece_index + window_index, n_bands) == band_index - 1
            buffer_range = (piece_first_entry - offset):(piece_last_entry - offset)
            read_stored_entries!(  # NOJET
                view(row_index_per_entry, buffer_range),
                view(value_per_entry, buffer_range),
                scratch,
                entries.matrix,
                piece_first_entry:piece_last_entry,
            )
        end
        piece_first_entry = piece_last_entry + 1
    end
    return nothing
end

"""
    sweep_columns_in_bands(
        visit::Function,
        matrix::AbstractMatrix;
        rows_per_band::AbstractVector{<:AbstractUnitRange{<:Integer}},
        columns::AbstractVector{<:Integer} = 1:size(matrix, 2),
        name::AbstractString = ".sweep_columns_in_bands",
        window_entries::Integer = SWEEP_WINDOW_ENTRIES,
    )::Nothing

Call `visit(band_index, column_index, row_index_per_entry, value_per_entry, entries)` for each of the `rows_per_band`
and each of the `columns` of a sparse `matrix`, in the order of the columns. The `entries` are the positions in
`row_index_per_entry` and `value_per_entry` of the column's stored entries in the band's rows. These arrays are valid
only during the call.

The `rows_per_band` are contiguous ranges which cover all the rows in order, e.g. from [`split_rows_into_bands`](@ref).
There are at most [`max_concurrent_workers`](@ref) of them. The `columns` are ascending. The `matrix` is a
`SparseMatrixCSC` as returned by [`plain_array`](@ref), or a lazy sparse matrix type which reads its stored entries
through [`read_stored_entries!`](@ref).

The bands run at the same time, one task each. The columns are cut into windows of whole columns, each with at most
`window_entries` stored entries, unless a single column has more. Each window passes from the first band to the last,
so the bands work on different windows at the same time. The stored entries of a lazy matrix are decoded a few windows
ahead, each band decoding its share of each window. The memory pages of entries in memory are touched the same way, so
a memory mapped matrix is read in storage order. Nothing is allocated per window.

If a visit throws, the other bands stop, and its exception is rethrown.
"""
function sweep_columns_in_bands(
    visit::Function,
    matrix::AbstractMatrix;
    rows_per_band::AbstractVector{<:AbstractUnitRange{<:Integer}},
    columns::AbstractVector{<:Integer} = 1:size(matrix, 2),
    name::AbstractString = ".sweep_columns_in_bands",
    window_entries::Integer = SWEEP_WINDOW_ENTRIES,
)::Nothing
    n_rows = size(matrix, 1)
    n_bands = length(rows_per_band)
    @assert 1 <= n_bands <= max_concurrent_workers()
    @assert first(rows_per_band[1]) == 1 && last(rows_per_band[end]) == n_rows
    @assert all(band_index -> first(rows_per_band[band_index]) == last(rows_per_band[band_index - 1]) + 1, 2:n_bands)
    @assert all(position -> columns[position - 1] < columns[position], 2:length(columns))
    if isempty(columns)
        return nothing
    end

    scratch_per_band = Any[stored_entries_scratch(matrix) for _ in 1:n_bands]
    is_in_memory = any(isnothing, scratch_per_band)
    plain_matrix = is_in_memory ? plain_array(matrix) : nothing
    @assert !is_in_memory || plain_matrix isa SparseMatrixCSC
    colptr = SparseArrays.getcolptr(is_in_memory ? plain_matrix : matrix)
    first_position_per_window, max_window_entries, max_window_columns =
        windows_of_columns(colptr, columns, window_entries)

    n_slots = 2 * n_bands
    sweep_entries = if is_in_memory
        InMemorySweepEntries(rowvals(plain_matrix), nonzeros(plain_matrix))
    else
        DecodedSweepEntries(
            matrix,
            stored_entries_alignment(matrix),
            identity.(scratch_per_band),
            buffer_per_slot(SparseArrays.indtype(matrix), n_slots, max_window_entries),
            buffer_per_slot(eltype(matrix), n_slots, max_window_entries),
        )
    end
    start_per_window_column_per_slot = buffer_per_slot(Int, n_slots, max_window_columns)
    ring_capacity::Int = n_bands + 1
    ring_per_band = HandoffRing{Int}[HandoffRing{Int}(ring_capacity) for _ in 1:n_bands]

    # The first band to fail fails every ring, which releases the other bands from their waits. Only its exception is
    # rethrown.
    did_fail = Threads.Atomic{Bool}(false)
    parallel_loop_wo_rng(1:n_bands; name) do band_index
        try
            sweep_band!(
                visit,
                band_index,
                rows_per_band[band_index],
                n_bands,
                colptr,
                columns,
                first_position_per_window,
                sweep_entries,
                start_per_window_column_per_slot,
                ring_per_band,
            )
        catch
            if !Threads.atomic_xchg!(did_fail, true)
                for ring in ring_per_band
                    fail!(ring)
                end
                rethrow()
            end
        end
        return nothing
    end

    return nothing
end

# Cut the `columns` into the windows of `sweep_columns_in_bands`: runs of whole columns, each with at most
# `window_entries` stored entries (in `colptr`) unless a single column has more. Return the first position (in the
# `columns`) of each window followed by one past the last, the most entries of a window, and the most columns of one.
function windows_of_columns(
    colptr::AbstractVector{<:Integer},
    columns::AbstractVector{<:Integer},
    window_entries::Integer,
)::Tuple{Vector{Int}, Int, Int}
    n_positions = length(columns)
    first_position_per_window = Int[]
    max_window_entries = 0
    max_window_columns = 0
    position = 1
    while position <= n_positions
        push!(first_position_per_window, position)
        first_window_position = position
        first_entry = Int(colptr[columns[position]])
        position += 1
        while position <= n_positions && Int(colptr[columns[position] + 1]) - first_entry <= window_entries
            position += 1
        end
        max_window_entries = max(max_window_entries, Int(colptr[columns[position - 1] + 1]) - first_entry)
        max_window_columns = max(max_window_columns, position - first_window_position)
    end
    push!(first_position_per_window, n_positions + 1)
    return (first_position_per_window, max_window_entries, max_window_columns)
end

# A buffer of `n_elements` elements of type `T` for each of the `n_slots` window slots of `sweep_columns_in_bands`.
function buffer_per_slot(::Type{T}, n_slots::Integer, n_elements::Integer)::Vector{Vector{T}} where {T}
    return Vector{T}[Vector{T}(undef, n_elements) for _ in 1:n_slots]
end

# The work of one band of `sweep_columns_in_bands`. Token `t` decodes the band's share of window `t + n_bands`, then
# visits window `t`. The first band starts token `t` only after the last band is done with token `t - n_bands`. So the
# window it visits is fully decoded, and no band uses the slot of the window it decodes (the window index modulo
# `2 * n_bands`).
function sweep_band!(
    visit::Function,
    band_index::Integer,
    rows::AbstractUnitRange{<:Integer},
    n_bands::Integer,
    colptr::AbstractVector{<:Integer},
    columns::AbstractVector{<:Integer},
    first_position_per_window::AbstractVector{<:Integer},
    sweep_entries::Union{InMemorySweepEntries, DecodedSweepEntries},
    start_per_window_column_per_slot::AbstractVector{<:AbstractVector{<:Integer}},
    ring_per_band::AbstractVector{<:HandoffRing{Int}},
)::Nothing
    n_windows = length(first_position_per_window) - 1
    n_slots = 2 * n_bands
    input_ring = ring_per_band[band_index == 1 ? n_bands : band_index - 1]
    output_ring = ring_per_band[band_index]
    last_row = last(rows)
    is_last_band = band_index == n_bands

    for token in (1 - n_bands):n_windows
        if band_index > 1
            @assert take!(input_ring) == token
        elseif token >= 1
            @assert take!(input_ring) == token - n_bands
        end

        decoded_window = token + n_bands
        if decoded_window <= n_windows
            decode_window_share!(
                sweep_entries,
                band_index,
                n_bands,
                decoded_window,
                mod1(decoded_window, n_slots),
                Int(colptr[columns[first_position_per_window[decoded_window]]]),
                Int(colptr[columns[first_position_per_window[decoded_window + 1] - 1] + 1]) - 1,
            )
        end

        if token >= 1
            slot = mod1(token, n_slots)
            first_position = first_position_per_window[token]
            row_index_per_entry, value_per_entry, offset =
                window_arrays(sweep_entries, slot, Int(colptr[columns[first_position]]))
            start_per_window_column = start_per_window_column_per_slot[slot]
            for position in first_position:(first_position_per_window[token + 1] - 1)
                window_column = position - first_position + 1
                column_index = columns[position]
                first_entry =
                    band_index == 1 ? Int(colptr[column_index]) - offset : start_per_window_column[window_column]
                last_column_entry = Int(colptr[column_index + 1]) - 1 - offset
                if is_last_band
                    end_entry = last_column_entry + 1
                else
                    end_entry = first_entry
                    @inbounds while end_entry <= last_column_entry && row_index_per_entry[end_entry] <= last_row
                        end_entry += 1
                    end
                    start_per_window_column[window_column] = end_entry
                end
                visit(band_index, column_index, row_index_per_entry, value_per_entry, first_entry:(end_entry - 1))
            end
        end

        put!(output_ring, token)
    end

    return nothing
end

end  # module
