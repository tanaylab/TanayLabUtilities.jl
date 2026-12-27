# A sparse matrix that reads its stored entries only through `read_stored_entries!`, decoding them in groups of
# `alignment`, like a lazy sparse matrix type.
struct LazyStoredEntries{Tv, Ti <: Integer} <: SparseArrays.AbstractSparseMatrixCSC{Tv, Ti}
    matrix::SparseMatrixCSC{Tv, Ti}
    alignment::Int
end

function Base.size(matrix::LazyStoredEntries)::Tuple{Int, Int}
    return size(matrix.matrix)
end

function SparseArrays.getcolptr(matrix::LazyStoredEntries)::AbstractVector{<:Integer}
    return SparseArrays.getcolptr(matrix.matrix)
end

# The ranges of the stored entries of a `LazyStoredEntries` whose memory was asked for (e.g., by a prefetch), while
# recording them.
const IS_RECORDING_ASKED_ENTRY_RANGES = Ref(false)
const ASKED_ENTRY_RANGES = UnitRange{Int}[]
const ASKED_ENTRY_RANGES_LOCK = ReentrantLock()

function TanayLabUtilities.MemoryMappings.stored_entries_memory(
    matrix::LazyStoredEntries,
    entry_range::AbstractUnitRange{<:Integer},
)::Vector{AbstractVector}
    if IS_RECORDING_ASKED_ENTRY_RANGES[]
        lock(ASKED_ENTRY_RANGES_LOCK) do
            push!(ASKED_ENTRY_RANGES, entry_range)
            return nothing
        end
    end
    return stored_entries_memory(matrix.matrix, entry_range)
end

function TanayLabUtilities.ParallelLoops.stored_entries_scratch(matrix::LazyStoredEntries)::SparseMatrixCSC
    return matrix.matrix
end

function TanayLabUtilities.ParallelLoops.stored_entries_alignment(matrix::LazyStoredEntries)::Int
    return matrix.alignment
end

function TanayLabUtilities.ParallelLoops.read_stored_entries!(
    rowval_buffer::AbstractVector{<:Integer},
    nzval_buffer::AbstractVector,
    scratch::SparseMatrixCSC,
    ::LazyStoredEntries,
    entry_range::AbstractUnitRange{<:Integer},
)::Nothing
    copyto!(rowval_buffer, view(rowvals(scratch), entry_range))
    copyto!(nzval_buffer, view(nonzeros(scratch), entry_range))
    return nothing
end

# A random matrix of small counts, with an empty row and an empty column.
function random_counts_matrix(n_rows::Integer, n_columns::Integer)::Matrix{UInt32}
    rng = Random.MersenneTwister(123)
    matrix = UInt32[rand(rng) < 0.2 ? rand(rng, 1:9) : 0 for _ in 1:n_rows, _ in 1:n_columns]
    matrix[7, :] .= 0
    matrix[:, 5] .= 0
    return matrix
end

# The values that `sweep_columns_in_bands` visits, per row and column. A visit of a row outside its band fails the test.
function swept_values(
    matrix::AbstractMatrix,
    columns::AbstractVector{<:Integer},
    rows_per_band::AbstractVector{<:AbstractUnitRange{<:Integer}};
    window_entries::Integer,
)::Matrix{UInt32}
    swept = zeros(UInt32, size(matrix))
    is_out_of_band_per_band = fill(false, length(rows_per_band))
    sweep_columns_in_bands(
        matrix;
        rows_per_band,
        columns,
        window_entries,
    ) do band_index, column_index, row_index_per_entry, value_per_entry, entries
        for entry in entries
            row_index = row_index_per_entry[entry]
            is_in_band = row_index in rows_per_band[band_index]
            is_out_of_band_per_band[band_index] |= !is_in_band
            swept[row_index, column_index] += is_in_band ? value_per_entry[entry] : 0
        end
        return nothing
    end
    @test !any(is_out_of_band_per_band)
    return swept
end

# The bytes `sweep_columns_in_bands` allocates for visiting the `columns`.
function sweep_allocated_bytes(
    matrix::AbstractMatrix,
    columns::AbstractVector{<:Integer},
    rows_per_band::AbstractVector{<:AbstractUnitRange{<:Integer}};
    window_entries::Integer,
)::Int
    total_per_band = zeros(UInt64, length(rows_per_band))
    return @allocated sweep_columns_in_bands(
        matrix;
        rows_per_band,
        columns,
        window_entries,
    ) do band_index, _, _, value_per_entry, entries
        for entry in entries
            total_per_band[band_index] += value_per_entry[entry]
        end
        return nothing
    end
end

nested_test("band_sweeps") do
    nested_test("split_rows_into_bands") do
        weight_per_row = [1, 5, 2, 2, 8, 1, 1, 3, 0, 4]
        for n_bands in 1:12
            rows_per_band = split_rows_into_bands(weight_per_row, n_bands)
            @test length(rows_per_band) == n_bands
            @test vcat(collect.(rows_per_band)...) == 1:length(weight_per_row)
            @test maximum(rows -> sum(weight_per_row[rows]; init = 0), rows_per_band) <=
                  sum(weight_per_row) / n_bands + maximum(weight_per_row)
        end
    end

    nested_test("sweep_columns_in_bands") do
        n_rows = 200
        n_columns = 1000
        window_entries = 512
        dense_matrix = random_counts_matrix(n_rows, n_columns)
        sparse_matrix = sparse(dense_matrix)
        lazy_matrix = LazyStoredEntries(sparse_matrix, 7)
        weight_per_row = vec(sum(dense_matrix .> 0; dims = 2))

        for (storage, matrix) in (("memory", sparse_matrix), ("lazy", lazy_matrix))
            nested_test(storage) do
                nested_test("bands") do
                    for n_bands in 1:Threads.nthreads()
                        rows_per_band = split_rows_into_bands(weight_per_row, n_bands)
                        for columns in (1:n_columns, 2:3:n_columns, Int[])
                            expected = zeros(UInt32, n_rows, n_columns)
                            expected[:, columns] .= dense_matrix[:, columns]
                            @test swept_values(matrix, columns, rows_per_band; window_entries) == expected
                        end
                    end
                end

                nested_test("all_columns") do
                    rows_per_band = split_rows_into_bands(weight_per_row, Threads.nthreads())
                    @test swept_values(matrix, 1:n_columns, rows_per_band; window_entries = SWEEP_WINDOW_ENTRIES) ==
                          dense_matrix
                end

                nested_test("serial") do
                    rows_per_band = [1:n_rows]
                    swept_per_position = Vector{Matrix{UInt32}}(undef, 2)
                    parallel_loop_wo_rng(1:2) do position
                        @assert max_concurrent_workers() == 1
                        swept_per_position[position] = swept_values(matrix, 1:n_columns, rows_per_band; window_entries)
                        return nothing
                    end
                    @test all(==(dense_matrix), swept_per_position)
                end

                nested_test("failure") do
                    rows_per_band = split_rows_into_bands(weight_per_row, Threads.nthreads())
                    @test_throws "fail band" sweep_columns_in_bands(
                        matrix;
                        rows_per_band,
                        window_entries,
                    ) do band_index, column_index, _, _, _
                        if band_index == length(rows_per_band) && column_index == 500
                            error("fail band")
                        end
                        return nothing
                    end
                end

                nested_test("allocations") do
                    rows_per_band = split_rows_into_bands(weight_per_row, Threads.nthreads())
                    few_columns = 1:div(n_columns, 4)
                    sweep_allocated_bytes(matrix, few_columns, rows_per_band; window_entries)
                    sweep_allocated_bytes(matrix, 1:n_columns, rows_per_band; window_entries)
                    n_few_bytes = sweep_allocated_bytes(matrix, few_columns, rows_per_band; window_entries)
                    n_many_bytes = sweep_allocated_bytes(matrix, 1:n_columns, rows_per_band; window_entries)
                    n_extra_windows = div(nnz(sparse_matrix) * 3, 4 * window_entries)
                    @test (n_many_bytes - n_few_bytes) / n_extra_windows < 64
                end
            end
        end

        nested_test("some columns") do
            with_prefetch_overrides(false; piece_bytes = 1024) do
                columns = (div(n_columns, 2) + 1):n_columns
                rows_per_band = split_rows_into_bands(weight_per_row, Threads.nthreads())
                expected = zeros(UInt32, n_rows, n_columns)
                expected[:, columns] .= dense_matrix[:, columns]
                lock(ASKED_ENTRY_RANGES_LOCK) do
                    empty!(ASKED_ENTRY_RANGES)
                    return nothing
                end
                IS_RECORDING_ASKED_ENTRY_RANGES[] = true
                try
                    @test swept_values(lazy_matrix, columns, rows_per_band; window_entries) == expected
                finally
                    IS_RECORDING_ASKED_ENTRY_RANGES[] = false
                end
                all_entries = 1:nnz(sparse_matrix)
                first_column_entry = SparseArrays.getcolptr(sparse_matrix)[first(columns)]
                asked_entry_ranges = lock(() -> filter(!=(all_entries), ASKED_ENTRY_RANGES), ASKED_ENTRY_RANGES_LOCK)
                @test !isempty(asked_entry_ranges)
                @test all(entry_range -> first(entry_range) >= first_column_entry, asked_entry_ranges)
            end
        end
    end
end
