using TanayLabUtilities

using Distances
using Documenter
using LinearAlgebra
using Logging
using NamedArrays
using NestedTests
using ProgressMeter
using SparseArrays
using SpecialFunctions
using StatsBase
using Test

import Clustering
import ConcurrentUtils
import Random
import TanayLabUtilities.ParallelLoops.new_column_reader_per_worker

setup_logger(; level = Info)

test_prefixes(ARGS)

Random.seed!(123456)
TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER = ErrorHandler
abort_on_first_failure(true)
start_hang_watchdog()

# A read-only array type whose reads are costly, like a lazy array that reads its data on demand.
struct CostlyReadOnly <: AbstractVector{Int}
    values::Vector{Int}
    n_reads::Base.RefValue{Int}
end

Base.size(array::CostlyReadOnly) = size(array.values)

function Base.getindex(array::CostlyReadOnly, index::Int)::Int
    array.n_reads[] += 1
    return array.values[index]
end

function TanayLabUtilities.ReadOnlyArrays.is_read_only_array(::CostlyReadOnly)::Bool
    return true
end

# A `Bool` vector that counts how many of its elements were read.
struct CountingBools <: AbstractVector{Bool}
    values::Vector{Bool}
    n_reads::Base.RefValue{Int}
end

Base.size(array::CountingBools) = size(array.values)

function Base.getindex(array::CountingBools, index::Int)::Bool
    array.n_reads[] += 1
    return array.values[index]
end

# An index vector that counts how many of its elements were read, from any thread.
struct CountingIndices <: AbstractVector{Int}
    values::Vector{Int}
    n_reads::Threads.Atomic{Int}
end

Base.size(array::CountingIndices) = size(array.values)

function Base.getindex(array::CountingIndices, index::Int)::Int
    Threads.atomic_add!(array.n_reads, 1)
    return array.values[index]
end

# A matrix that counts how many of its elements were read, like a lazy matrix. Its plain storage is the wrapped matrix.
struct CountingMatrix <: AbstractMatrix{Float64}
    values::Matrix{Float64}
    n_reads::Base.RefValue{Int}
end

Base.size(matrix::CountingMatrix) = size(matrix.values)

function Base.getindex(matrix::CountingMatrix, row::Int, column::Int)::Float64
    matrix.n_reads[] += 1
    return matrix.values[row, column]
end

function TanayLabUtilities.MatrixLayouts.plain_array(
    matrix::CountingMatrix;
    flip_as::Maybe{Type} = nothing,  # NOLINT
    contiguous::Bool = false,  # NOLINT
)::Matrix{Float64}
    return matrix.values
end

# A vector that counts how many of its elements were read, like a lazy vector. Its plain storage is the wrapped vector.
struct CountingVector <: AbstractVector{Float64}
    values::AbstractVector{Float64}
    n_reads::Base.RefValue{Int}
end

Base.size(vector::CountingVector) = size(vector.values)

function Base.getindex(vector::CountingVector, index::Int)::Float64
    vector.n_reads[] += 1
    return vector.values[index]
end

function TanayLabUtilities.MatrixLayouts.plain_array(
    vector::CountingVector;
    flip_as::Maybe{Type} = nothing,  # NOLINT
    contiguous::Bool = false,  # NOLINT
)::AbstractVector{Float64}
    return vector.values
end

# A matrix whose plain storage is row-major. Its plain storage is the flip of the wrapped matrix.
struct RowMajorMatrix <: AbstractMatrix{Float64}
    flipped_values::Matrix{Float64}
end

Base.size(matrix::RowMajorMatrix) = reverse(size(matrix.flipped_values))

function Base.getindex(matrix::RowMajorMatrix, row::Int, column::Int)::Float64  # UNTESTED
    return matrix.flipped_values[column, row]
end

function TanayLabUtilities.MatrixLayouts.plain_array(
    matrix::RowMajorMatrix;
    flip_as::Maybe{Type} = nothing,  # NOLINT
    contiguous::Bool = false,  # NOLINT
)::Transpose{Float64, Matrix{Float64}}
    return transpose(matrix.flipped_values)
end

# A writable matrix without a layout, since it has no strides.
struct NoLayoutMatrix{T} <: AbstractMatrix{T}
    values::Matrix{T}
end

Base.size(matrix::NoLayoutMatrix) = size(matrix.values)

function Base.getindex(matrix::NoLayoutMatrix{T}, row::Int, column::Int)::T where {T}
    return matrix.values[row, column]
end

function Base.setindex!(matrix::NoLayoutMatrix, value::Any, row::Int, column::Int)::Nothing
    matrix.values[row, column] = value
    return nothing
end

# A lazy matrix that reads its columns one at a time. Reading it element by element, or all of it, fails.
struct LazyColumnsMatrix <: AbstractMatrix{Float64}
    values::Matrix{Float64}
    n_scratches::Threads.Atomic{Int}
end

Base.size(matrix::LazyColumnsMatrix) = size(matrix.values)

function Base.getindex(::LazyColumnsMatrix, ::Int, ::Int)::Float64  # UNTESTED
    return error("read a lazy matrix element by element")
end

function TanayLabUtilities.MatrixLayouts.major_axis(::LazyColumnsMatrix)::Maybe{Int8}
    return Columns
end

function TanayLabUtilities.ParallelLoops.column_scratch(matrix::LazyColumnsMatrix)::Vector{Float64}
    Threads.atomic_add!(matrix.n_scratches, 1)
    return Vector{Float64}(undef, size(matrix, 1))
end

function TanayLabUtilities.ParallelLoops.read_column!(
    scratch::Vector{Float64},
    matrix::LazyColumnsMatrix,
    column_index::Integer,
)::Vector{Float64}
    return copyto!(scratch, view(matrix.values, :, column_index))
end

# A lazy matrix which is materialized right after its first column scratch is taken, as if by another task. Like a
# materialized lazy matrix, it then has no column scratch.
struct MaterializingColumnsMatrix <: AbstractMatrix{Float64}
    values::Matrix{Float64}
    n_scratches::Threads.Atomic{Int}
end

Base.size(matrix::MaterializingColumnsMatrix) = size(matrix.values)

function Base.getindex(::MaterializingColumnsMatrix, ::Int, ::Int)::Float64  # UNTESTED
    return error("read a lazy matrix element by element")
end

function TanayLabUtilities.MatrixLayouts.major_axis(::MaterializingColumnsMatrix)::Maybe{Int8}
    return Columns
end

function TanayLabUtilities.ParallelLoops.column_scratch(matrix::MaterializingColumnsMatrix)::Maybe{Vector{Float64}}
    if Threads.atomic_add!(matrix.n_scratches, 1) == 0
        return Vector{Float64}(undef, size(matrix, 1))
    else
        return nothing
    end
end

function TanayLabUtilities.ParallelLoops.read_column!(  # FLAKY TESTED
    scratch::Vector{Float64},
    matrix::MaterializingColumnsMatrix,
    column_index::Integer,
)::Vector{Float64}
    return copyto!(scratch, view(matrix.values, :, column_index))
end

function TanayLabUtilities.MatrixLayouts.plain_array(
    matrix::MaterializingColumnsMatrix;
    flip_as::Maybe{Type} = nothing,  # NOLINT
    contiguous::Bool = false,  # NOLINT
)::Matrix{Float64}
    return matrix.values
end

# A matrix written one column at a time through `fill_column!`, which counts the columns it writes, and collects the
# indices given to `write_in_turn`. Writing it element by element fails.
struct FilledColumnsMatrix <: AbstractMatrix{Float32}
    values::Matrix{Float32}
    n_filled::Threads.Atomic{Int}
    in_turn_indices::Vector{Int}
    in_turn_lock::ReentrantLock
end

function FilledColumnsMatrix(values::Matrix{Float32})::FilledColumnsMatrix
    return FilledColumnsMatrix(values, Threads.Atomic{Int}(0), Int[], ReentrantLock())
end

Base.size(matrix::FilledColumnsMatrix) = size(matrix.values)

function TanayLabUtilities.ParallelLoops.write_in_turn(
    write::Function,
    matrix::FilledColumnsMatrix,
    column_index::Integer,
)::Nothing
    lock(matrix.in_turn_lock) do
        push!(matrix.in_turn_indices, column_index)
        return nothing
    end
    write()
    return nothing
end

function Base.setindex!(::FilledColumnsMatrix, ::Any, ::Int, ::Int)::Nothing  # UNTESTED
    return error("wrote a matrix element by element")
end

function TanayLabUtilities.ParallelLoops.fill_column!(
    fill::Function,
    matrix::FilledColumnsMatrix,
    column_index::Integer,
)::Nothing
    buffer = Vector{Float32}(undef, size(matrix, 1))
    fill(buffer)
    matrix.values[:, column_index] .= buffer
    Threads.atomic_add!(matrix.n_filled, 1)
    return nothing
end

# A writer of parts in order, which holds the parts written before their turn, and counts the most it held at once.
mutable struct PartsInOrderWriter
    turns::WriteTurns
    lock::ReentrantLock
    next_index::Int
    held_indices::Set{Int}
    max_held::Int
end

function PartsInOrderWriter()::PartsInOrderWriter
    return PartsInOrderWriter(WriteTurns(), ReentrantLock(), 1, Set{Int}(), 0)
end

# Write the part at `index`, or hold it if this isn't its turn. Writing a part also writes the held parts that follow
# it.
function write_part!(writer::PartsInOrderWriter, index::Integer)::Nothing
    lock(writer.lock) do
        if index != writer.next_index
            push!(writer.held_indices, index)
            writer.max_held = max(writer.max_held, length(writer.held_indices))
        else
            writer.next_index += 1
            while writer.next_index in writer.held_indices
                delete!(writer.held_indices, writer.next_index)
                writer.next_index += 1
            end
            advance_turns!(writer.turns, writer.next_index)
        end
        return nothing
    end
    return nothing
end

# A vector written only through `copyto!` of ranges, like a destination that streams its writes. It counts the ranges,
# from any thread, and collects the indices given to `write_in_turn`.
struct RangesWrittenVector{T} <: AbstractVector{T}
    values::Vector{T}
    n_written_ranges::Threads.Atomic{Int}
    in_turn_indices::Vector{Int}
    in_turn_lock::ReentrantLock
end

function RangesWrittenVector(values::Vector{T})::RangesWrittenVector{T} where {T}
    return RangesWrittenVector(values, Threads.Atomic{Int}(0), Int[], ReentrantLock())
end

Base.size(vector::RangesWrittenVector) = size(vector.values)

function TanayLabUtilities.ParallelLoops.write_in_turn(
    write::Function,
    vector::RangesWrittenVector,
    first_index::Integer,
)::Nothing
    lock(vector.in_turn_lock) do
        push!(vector.in_turn_indices, first_index)
        return nothing
    end
    write()
    return nothing
end

function Base.getindex(vector::RangesWrittenVector{T}, index::Int)::T where {T}  # UNTESTED
    return vector.values[index]
end

function Base.setindex!(::RangesWrittenVector, ::Any, ::Int)::Nothing  # UNTESTED
    return error("wrote a vector element by element")
end

function Base.copyto!(
    destination::RangesWrittenVector,
    destination_offset::Integer,
    source::AbstractVector,
    source_offset::Integer,
    n_elements::Integer,
)::RangesWrittenVector
    copyto!(destination.values, destination_offset, source, source_offset, n_elements)
    Threads.atomic_add!(destination.n_written_ranges, 1)
    return destination
end

# The sum of each of the `columns` of the `matrix`, computed by `parallel_foreach_column_wo_rng`.
function column_sums(
    matrix::AbstractMatrix;
    columns::AbstractVector{<:Integer} = 1:size(matrix, 2),
    kwargs...,
)::Vector{Float64}
    sums = zeros(length(columns))
    parallel_foreach_column_wo_rng(matrix; columns, kwargs...) do position, _, column
        sums[position] = sum(column)
        return nothing
    end
    return sums
end

# Like `column_sums`, serially, into preallocated `sums`, so it allocates only what `parallel_foreach_column_wo_rng`
# does.
function sum_columns!(sums::Vector{Float64}, matrix::AbstractMatrix, columns::AbstractVector{<:Integer})::Nothing
    parallel_foreach_column_wo_rng(matrix; columns, policy = :serial) do position, _, column
        sums[position] = sum(column)
        return nothing
    end
    return nothing
end

# Run the `action` with prefetch pieces of `piece_bytes`, 4 per chunk, populated by workers or not.
function with_prefetch_overrides(
    action::Function,
    is_populated_by_workers::Bool;
    piece_bytes::Integer = 64 * 1024,
)::Nothing
    TanayLabUtilities.MemoryMappings.PREFETCH_SIZES_OVERRIDE[] = (piece_bytes, 4)
    TanayLabUtilities.MemoryMappings.IS_POPULATED_BY_WORKERS_OVERRIDE[] = is_populated_by_workers
    try
        action()
    finally
        TanayLabUtilities.MemoryMappings.PREFETCH_SIZES_OVERRIDE[] = nothing
        TanayLabUtilities.MemoryMappings.IS_POPULATED_BY_WORKERS_OVERRIDE[] = nothing
    end
    return nothing
end

nested_test("doctests") do
    DocMeta.setdocmeta!(TanayLabUtilities, :DocTestSetup, :(using TanayLabUtilities); recursive = true)
    return doctest(TanayLabUtilities; manual = false)
end

include("types.jl")
include("barriers.jl")
include("flame_time.jl")
include("logger.jl")
include("parallel_storage.jl")
include("documentation.jl")
include("read_only_arrays.jl")
include("matrix_layouts.jl")
include("checked_turbo.jl")
include("parallel_loops.jl")
include("matrix_formats.jl")
include("kmeans.jl")
include("parallel_distances.jl")
include("mostly_read_write_locks.jl")
include("handoff_rings.jl")
include("cached_ispath.jl")
include("global_weak_cache.jl")
include("sparse_statistics.jl")
include("sparse_columns.jl")
include("permute.jl")
include("downsample.jl")
include("grouped_correlations.jl")
include("chi_squared.jl")
include("zero_correlation.jl")
include("memory_mappings.jl")
include("band_sweeps.jl")
include("bits_loops.jl")
include("strip_major_matrices.jl")
include("compile_reports.jl")
include("workloads.jl")

run_nested_tests()
