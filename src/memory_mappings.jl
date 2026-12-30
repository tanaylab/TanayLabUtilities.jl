"""
Memory-map files with small pages.

A page fault reads at least its whole page. Linux may back a mapping with 2 MB transparent huge pages, so an access of a
few bytes would read 2 MB. This defeats the point of memory-mapping a large file, which is to read only the bytes that
are used. So every mapping made here turns off transparent huge pages.

New files written here keep their pages in the page cache, so mapping them later in the same process doesn't read them
back from a network server. Their descriptors are held open until they are released, and their data is sent to the
server in the background.

Data cold on a network server reads fast only in the order of the file. A prefetch makes the memory of the stored
entries of an array resident in that order, ahead of the code which reads them, and that code waits for the entries it
is about to read. Consumers don't call these functions. The loops and readers of the arrays do, so that whatever reads
an array through them gets the prefetch. The patterns:

A loop over the columns in order waits for the last entry of each column before reading it:

```julia
with_stored_entries_prefetch(matrix) do prefetch
    parallel_loop_wo_rng(1:size(matrix, 2); name = "...") do column_index
        wait_for_stored_entries(prefetch, last_stored_entry_of_column(matrix, column_index))
        visit(column_index, read_column(reader, column_index))
        return nothing
    end
end
```

Reading all of an array, to access its storage directly, waits for its last entry. This is what
[`plain_array`](@ref TanayLabUtilities.MatrixLayouts.plain_array) and
[`densify`](@ref TanayLabUtilities.MatrixFormats.densify) do before returning plain storage:

```julia
with_stored_entries_prefetch(array) do prefetch
    wait_for_stored_entries(prefetch, n_entries)
    return nothing
end
```

Readers of scattered columns (e.g., the columns of each group in turn) wait for the entries of each column they read,
inside the same `with_stored_entries_prefetch` around their loop. The prefetch still makes the entries resident in
storage order, so a read waits only for entries beyond the frontier. Readers of some of the columns pass them as
`columns`, so only their entries are prefetched.

Code inside a parallel loop gets no prefetch, so its reads fault their pages, in parallel.
"""
module MemoryMappings

export MEMORY_PIECE_BYTES
export StoredMemory
export available_memory_bytes
export mmap_new_file_with_small_pages
export mmap_with_small_pages
export read_file_with_cached_pages
export release_written_files
export remap_with_small_pages!
export remove_written_files
export sync_in_background
export stored_entries_memory
export wait_for_background_syncs
export wait_for_stored_entries
export with_stored_entries_prefetch
export write_file_with_cached_pages

using ..Brief
using ..Handlers
using ..ReadOnlyArrays
using ..Types
using NamedArrays
using SparseArrays

import ..MatrixLayouts
import ..MatrixLayouts.is_contiguous_array
import ..MatrixLayouts.n_stored_values
import SparseArrays.AbstractSparseMatrixCSC

import Mmap

# Platform-specific MAP_ANON flag value for `mmap(2)` (Darwin uses 0x1000; Linux and other BSDs use 0x20).
@static if Sys.isapple()
    const MAP_ANON_FLAG = Cint(0x1000)
else
    const MAP_ANON_FLAG = Cint(0x20)
end
const MAP_PRIVATE_FLAG = Cint(0x02)
const MAP_SHARED_FLAG = Cint(0x01)
const MAP_FIXED_FLAG = Cint(0x10)
const PROT_NONE_FLAG = Cint(0x00)
const PROT_READ_FLAG = Cint(0x01)
const PROT_WRITE_FLAG = Cint(0x02)
const MADV_NOHUGEPAGE = Cint(15)
const F_GETFL = Cint(3)
const O_ACCMODE = Cint(3)
const O_RDONLY = Cint(0)
const UV_FS = Cint(6)  # The `uv_req_type` of a libuv file system request.

"""
    mmap_with_small_pages(
        path::AbstractString,
        ::Type{ArrayT},
        dims::Maybe{Union{Integer, Tuple{Vararg{Integer}}}} = nothing,
        offset::Integer = 0;
        mode::AbstractString = "r",
        reserved_kb::Maybe{Integer} = nothing,
    )::ArrayT where {T, ArrayT <: Array{T}}

    mmap_with_small_pages(
        io::IOStream,
        ::Type{ArrayT},
        dims::Maybe{Union{Integer, Tuple{Vararg{Integer}}}} = nothing,
        offset::Integer = 0;
        reserved_kb::Maybe{Integer} = nothing,
    )::ArrayT where {T, ArrayT <: Array{T}}

Memory-map an array of `dims` elements from a file, starting `offset` bytes into it. If `dims` is `nothing`, the array
is a vector of the rest of the file. The file is given by its `path`, and opened in the `mode` (`"r"` or `"r+"`), or as
an open `io`. The `io` form avoids opening the file again, when mapping several parts of an open file. The mapping never
grows the file, and turns off transparent huge pages. It is unmapped when the array is garbage collected. Mapping by
`path` a file this process wrote uses its held descriptor (see [`write_file_with_cached_pages`](@ref)), and throws if
writing the file failed.

If `reserved_kb` is given, the array is a `Vector{UInt8}` of `reserved_kb` KB (1024 bytes each) of address space. The
first `dims` bytes of the file are mapped at its start, and the rest can't be accessed until
[`remap_with_small_pages!`](@ref) maps more of the file there. The `offset` must be zero.
"""
function mmap_with_small_pages(
    path::AbstractString,
    ::Type{ArrayT},
    dims::Maybe{Union{Integer, Tuple{Vararg{Integer}}}} = nothing,
    offset::Integer = 0;
    mode::AbstractString = "r",
    reserved_kb::Maybe{Integer} = nothing,
)::ArrayT where {T, ArrayT <: Array{T}}
    @assert mode in ("r", "r+")
    return open_through_written_fd_cache(path, mode) do io
        return mmap_file(io, ArrayT, dims, offset, kb_as_bytes(reserved_kb); is_read_only = mode == "r")
    end
end

function mmap_with_small_pages(
    io::IOStream,
    ::Type{ArrayT},
    dims::Maybe{Union{Integer, Tuple{Vararg{Integer}}}} = nothing,
    offset::Integer = 0;
    reserved_kb::Maybe{Integer} = nothing,
)::ArrayT where {T, ArrayT <: Array{T}}
    return mmap_file(io, ArrayT, dims, offset, kb_as_bytes(reserved_kb); is_read_only = false)
end

function kb_as_bytes(kb::Maybe{Integer})::Maybe{Int}
    if kb === nothing
        return nothing
    else
        return Int(kb) * 1024
    end
end

"""
    read_file_with_cached_pages(
        path::AbstractString,
        ::Type{ArrayT},
        dims::Maybe{Union{Integer, Tuple{Vararg{Integer}}}} = nothing,
    )::ArrayT where {T, ArrayT <: Array{T}}

Read an array of `dims` elements from the start of the file at the `path` into memory. If `dims` is `nothing`, the array
is a vector of the whole file. This is for files too small to be worth a memory mapping of their own: each mapping
counts against the process's limit (`vm.max_map_count`). Reading a file this process wrote uses its held descriptor, as
[`mmap_with_small_pages`](@ref) does, so its pages come from the page cache, and throws if writing the file failed.
"""
function read_file_with_cached_pages(
    path::AbstractString,
    ::Type{ArrayT},
    dims::Maybe{Union{Integer, Tuple{Vararg{Integer}}}} = nothing,
)::ArrayT where {T, ArrayT <: Array{T}}
    @assert isbitstype(T)
    return open_through_written_fd_cache(path, "r") do io
        if dims === nothing
            @assert ArrayT <: Vector
            array = ArrayT(undef, div(filesize(io), sizeof(T)))
        else
            array = ArrayT(undef, dims)
        end
        n_bytes = length(array) * sizeof(T)
        if n_bytes > filesize(io)
            error("reading $(n_bytes) bytes is past the end of the file: $(path)")
        end
        # A held descriptor may be read by other tasks at the same time, so this reads at an offset, without seeking.
        n_read_bytes = 0
        GC.@preserve array while n_read_bytes < n_bytes
            n_new_bytes = ccall(
                :pread,
                Cssize_t,
                (Cint, Ptr{UInt8}, Csize_t, Int64),
                file_descriptor(io),
                Ptr{UInt8}(pointer(array)) + n_read_bytes,
                Csize_t(n_bytes - n_read_bytes),
                Int64(n_read_bytes),
            )
            if n_new_bytes <= 0
                error("pread of $(path) failed: $(n_new_bytes < 0 ? Base.Libc.strerror() : "end of file")")  # UNTESTED
            end
            n_read_bytes += n_new_bytes
        end
        return array
    end
end

function file_descriptor(io::IOStream)::Cint
    return Base.cconvert(Cint, fd(io))
end

# The protection that the access mode of the descriptor allows. A stream made by `fdio` is `iswritable` even when its
# descriptor is read-only, so this asks the descriptor.
function mapping_protection(io::IOStream)::Cint
    access_mode = ccall(:fcntl, Cint, (Cint, Cint, Cint...), file_descriptor(io), F_GETFL)
    if access_mode == -1
        error("fcntl F_GETFL failed: $(Base.Libc.strerror())")  # UNTESTED
    end
    return access_mode & O_ACCMODE == O_RDONLY ? PROT_READ_FLAG : PROT_READ_FLAG | PROT_WRITE_FLAG
end

function mmap_file(
    io::IOStream,
    ::Type{ArrayT},
    maybe_dims::Maybe{Union{Integer, Tuple{Vararg{Integer}}}},
    offset::Integer,
    reserved_bytes::Maybe{Integer};
    is_read_only::Bool,
)::ArrayT where {T, ArrayT <: Array{T}}
    if maybe_dims === nothing
        @assert ArrayT <: Vector
        dims = div(filesize(io) - offset, sizeof(T))
    else
        dims = maybe_dims
    end
    n_bytes = prod(dims) * sizeof(T)
    if offset + n_bytes > filesize(io)
        error("mapping $(n_bytes) bytes at offset $(offset) is past the end of the file: $(io.name)")
    end
    protection = is_read_only ? PROT_READ_FLAG : mapping_protection(io)

    if reserved_bytes !== nothing
        @assert ArrayT == Vector{UInt8}
        @assert offset == 0
        @assert n_bytes <= reserved_bytes
        base = reserve_addresses(reserved_bytes)
        if n_bytes > 0
            map_file_with_small_pages(io, n_bytes, 0, protection, base)
        end
        return wrap_mapping(Vector{UInt8}, base, reserved_bytes, reserved_bytes)
    end

    if n_bytes == 0
        return ArrayT(undef, dims)
    end
    page_offset = offset % Mmap.PAGESIZE  # NOLINT
    mapped_bytes = n_bytes + page_offset
    base = map_file_with_small_pages(io, mapped_bytes, offset - page_offset, protection, nothing)
    return wrap_mapping(ArrayT, base, mapped_bytes, dims)
end

# Map `n_bytes` of the file `io`, starting at the (page-aligned) `file_offset`, and turn off transparent huge pages for
# them. Every file mapping is made here. If `base` is given, map them there, replacing whatever was mapped there.
# Otherwise, map them wherever the kernel chooses. Return the address of the mapping.
function map_file_with_small_pages(
    io::IOStream,
    n_bytes::Integer,
    file_offset::Integer,
    protection::Cint,
    base::Maybe{Ptr{Cvoid}},
)::Ptr{Cvoid}
    mapped = ccall(
        :mmap,
        Ptr{Cvoid},
        (Ptr{Cvoid}, Csize_t, Cint, Cint, Cint, Int64),
        base === nothing ? Ptr{Cvoid}(0) : base,
        Csize_t(n_bytes),
        protection,
        base === nothing ? MAP_SHARED_FLAG : MAP_SHARED_FLAG | MAP_FIXED_FLAG,
        file_descriptor(io),
        Int64(file_offset),
    )
    if reinterpret(Int, mapped) == -1 || (base !== nothing && mapped != base)
        reason = Base.Libc.strerror()  # UNTESTED
        error("mmap of $(n_bytes) bytes at offset $(file_offset) failed: $(reason): $(io.name)")  # UNTESTED
    end
    @static if Sys.islinux()
        result = ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), mapped, Csize_t(n_bytes), MADV_NOHUGEPAGE)
        if result != 0
            error("madvise of $(n_bytes) bytes at $(mapped) failed: $(Base.Libc.strerror())")  # UNTESTED
        end
    end
    return mapped
end

# Reserve `n_bytes` of address space as an anonymous `PROT_NONE` mapping. It takes no RAM and no file space. On failure
# (typically because reservations which are no longer used, but not yet collected, fill the address space), collect them
# and try once more.
function reserve_addresses(n_bytes::Integer)::Ptr{Cvoid}
    base = try_reserve_addresses(n_bytes)
    if reinterpret(Int, base) == -1
        GC.gc()  # UNTESTED
        base = try_reserve_addresses(n_bytes)  # UNTESTED
        if reinterpret(Int, base) == -1  # UNTESTED
            error("mmap reservation of $(n_bytes) bytes failed: $(Base.Libc.strerror())")  # UNTESTED
        end
    end
    return base
end

function try_reserve_addresses(n_bytes::Integer)::Ptr{Cvoid}
    return ccall(
        :mmap,
        Ptr{Cvoid},
        (Ptr{Cvoid}, Csize_t, Cint, Cint, Cint, Int64),
        Ptr{Cvoid}(0),
        Csize_t(n_bytes),
        PROT_NONE_FLAG,
        MAP_PRIVATE_FLAG | MAP_ANON_FLAG,
        Cint(-1),
        Int64(0),
    )
end

# Wrap the `mapped_bytes` at `base` as an array, which starts at the end of the page offset. The array's finalizer
# unmaps them.
function wrap_mapping(
    ::Type{ArrayT},
    base::Ptr{Cvoid},
    mapped_bytes::Integer,
    dims::Union{Integer, Tuple{Vararg{Integer}}},
)::ArrayT where {T, ArrayT <: Array{T}}
    page_offset = mapped_bytes - prod(dims) * sizeof(T)
    array = unsafe_wrap(ArrayT, Ptr{T}(base + page_offset), dims; own = false)
    finalizer(array) do _
        ccall(:munmap, Cint, (Ptr{Cvoid}, Csize_t), base, Csize_t(mapped_bytes))
        return nothing
    end
    return array
end

"""
    remap_with_small_pages!(array::Vector{UInt8}, io::IOStream, n_bytes::Integer)::Nothing

Map the first `n_bytes` of the file `io` at the start of the `array`, which [`mmap_with_small_pages`](@ref) returned
with `reserved_kb`. This makes the array access more of a grown file, or less of a shrunk one. The address of the
array doesn't change.
"""
function remap_with_small_pages!(array::Vector{UInt8}, io::IOStream, n_bytes::Integer)::Nothing
    @assert n_bytes <= length(array)
    if n_bytes > 0
        map_file_with_small_pages(io, n_bytes, 0, mapping_protection(io), Ptr{Cvoid}(pointer(array)))
    end
    return nothing
end

"""
    StoredMemory(address::Ptr{UInt8}, n_bytes::Int)

A piece of the memory that holds stored entries of an array (see [`stored_entries_memory`](@ref)): the `address` of its
first byte, and its number of bytes. The memory belongs to the array, so the address is valid while the array is alive
and isn't resized. Code that uses the address keeps the array alive (with `GC.@preserve`).
"""
struct StoredMemory
    address::Ptr{UInt8}
    n_bytes::Int
end

"""
    stored_entries_memory(
        array::AbstractArray,
        entry_range::AbstractUnitRange{<:Integer},
    )::Vector{StoredMemory}

The memory that holds the stored entries `entry_range` of the `array`, as [`StoredMemory`](@ref) pieces of the vectors
that hold it, one per vector. The entries are those of `rowvals` and `nonzeros` for a sparse matrix, and the elements in
storage order for a dense array, so entry `k` of every vector of a sparse matrix is the same entry. Only vectors of bits
types hold their values, so a vector of other values (e.g., `String`) is left out. This is empty for an array whose
entries are in no memory it can name (e.g., they are computed on demand). A type which holds its data in another form
(e.g., compressed chunks of a memory-mapped file) adds a method returning the memory of the bytes of the chunks which
hold these entries.
"""
function stored_entries_memory(::AbstractArray, ::AbstractUnitRange{<:Integer})::Vector{StoredMemory}
    return StoredMemory[]
end

function stored_entries_memory(array::Array, entry_range::AbstractUnitRange{<:Integer})::Vector{StoredMemory}
    memory = StoredMemory[]
    push_values_memory!(memory, vec(array), entry_range)
    return memory
end

function stored_entries_memory(
    vector::SubArray{<:Any, 1, <:Array, <:Tuple{AbstractUnitRange{Int}}, true},
    entry_range::AbstractUnitRange{<:Integer},
)::Vector{StoredMemory}
    memory = StoredMemory[]
    push_values_memory!(memory, vector, entry_range)
    return memory
end

function stored_entries_memory(matrix::SparseMatrixCSC, entry_range::AbstractUnitRange{<:Integer})::Vector{StoredMemory}
    memory = StoredMemory[]
    push_values_memory!(memory, rowvals(matrix), entry_range)
    push_values_memory!(memory, nonzeros(matrix), entry_range)
    return memory
end

# Push the memory of the `entry_range` of the `values` to the `memory`, if the values are held in it. Values which
# aren't bits (e.g., `String`) are held elsewhere, and the vector holds only references to them.
function push_values_memory!(
    memory::Vector{StoredMemory},
    values::AbstractVector,
    entry_range::AbstractUnitRange{<:Integer},
)::Nothing
    if isbitstype(eltype(values))
        push!(
            memory,
            StoredMemory(Ptr{UInt8}(pointer(values, first(entry_range))), length(entry_range) * Base.elsize(values)),
        )
    end
    return nothing
end

function stored_entries_memory(array::NamedArray, entry_range::AbstractUnitRange{<:Integer})::Vector{StoredMemory}
    return stored_entries_memory(array.array, entry_range)
end

function stored_entries_memory(array::ReadOnlyArray, entry_range::AbstractUnitRange{<:Integer})::Vector{StoredMemory}
    return stored_entries_memory(parent(array), entry_range)
end

const MADV_WILLNEED = Cint(3)
const MADV_POPULATE_READ = Cint(22)  # Since Linux 5.14.

"""
    MEMORY_PIECE_BYTES = 8 << 20

The bytes of the pieces in which memory-mapped data is read: each piece of a prefetch (see
[`with_stored_entries_prefetch`](@ref)) makes this many bytes resident, and a column loop (see
[`parallel_foreach_column_wo_rng`](@ref TanayLabUtilities.ParallelLoops.parallel_foreach_column_wo_rng)) claims
consecutive columns whose stored entries take about this many bytes.
"""
const MEMORY_PIECE_BYTES = 8 << 20

# The advised entries of a prefetch reach at most this fraction of the available memory ahead of its claimed pieces.
const PREFETCH_AHEAD_SHARE = 4

# The pieces of a prefetch advised at once (`MADV_WILLNEED`).
const PREFETCH_BATCH_PIECES = 4

# The bytes of a piece and the number of pieces advised ahead by a prefetch, for the tests; `nothing` uses the defaults.
const PREFETCH_SIZES_OVERRIDE = Ref{Maybe{Tuple{Int, Int}}}(nothing)

# The bytes of memory available to new data, for the tests; `nothing` asks the system.
const AVAILABLE_MEMORY_BYTES_OVERRIDE = Ref{Maybe{Int}}(nothing)

# The bytes of a piece of a prefetch.
function prefetch_piece_bytes()::Int
    sizes_override = PREFETCH_SIZES_OVERRIDE[]
    return sizes_override === nothing ? MEMORY_PIECE_BYTES : sizes_override[1]
end

# Whether we are inside a parallel loop. The loops of `ParallelLoops` (see its `is_in_parallel_loop`), which is loaded
# after this module, set this key.
function is_inside_parallel_loop()::Bool
    return haskey(task_local_storage(), :is_in_parallel_loop)
end

# Whether the kernel supports `MADV_POPULATE_READ`, once probed.
const IS_POPULATE_READ_SUPPORTED = Ref{Maybe{Bool}}(nothing)

"""
A prefetch of the stored entries of an array, or of some of its columns, made by [`with_stored_entries_prefetch`](@ref).
The entries it covers are ranges of the stored entries, in storage order. Its frontier is the number of leading covered
entries whose memory is resident. [`wait_for_stored_entries`](@ref) waits for the frontier. Ahead of it are the leading
covered entries which were advised (`MADV_WILLNEED`), and those whose advice was claimed. The fields other than the
atomic ones are changed under the lock of the `condition`.
"""
mutable struct StoredEntriesPrefetch
    const array::AbstractArray
    const n_array_entries::Int
    const first_entry_per_range::Vector{Int}
    const n_entries_before_per_range::Vector{Int}
    const n_entries::Int
    const n_entries_per_piece::Int
    const n_entries_ahead::Int
    const condition::Threads.Condition
    @atomic n_populated_entries::Int
    @atomic is_stopped::Bool
    n_claimed_pieces::Int
    is_populated_per_piece::Vector{Bool}
    n_claimed_batches::Int
    is_advised_per_batch::Vector{Bool}
    n_advised_entries::Int
end

"""
    with_stored_entries_prefetch(
        action::Function,
        array::AbstractArray;
        columns::Maybe{AbstractVector{<:Integer}} = nothing,
    )::Any

Call the `action` with a prefetch of the stored entries of the `array` (see [`stored_entries_memory`](@ref)), and return
its result. Given `columns` (in any order) of a matrix, the prefetch covers only their stored entries. Waiting for an
entry of another column waits for the covered entries before it. The prefetch makes the memory of the entries resident
in storage order, ahead of the code which reads them, which waits for them with [`wait_for_stored_entries`](@ref). It
stops when the `action` returns or throws. The `action` is given `nothing` if the memory of the covered entries is less
than one 8 MB piece (e.g., there are no stored entries, or no memory they are in), as prefetching it would cost more
than it saves. It is also given `nothing` inside a parallel loop (see `is_in_parallel_loop` of `ParallelLoops`), whose
iterations' reads fault their pages in parallel.

The memory is made resident in 8 MB pieces, in order, by the code waiting for it: each waiter claims the next piece and
populates it, so the waiting workers of a loop have as many reads in flight as there are workers. A piece is populated
with `MADV_POPULATE_READ` if the kernel supports it (Linux 5.14 and later). Otherwise its pages which aren't resident
are touched. Before a piece is populated, the kernel is told it will need it (`MADV_WILLNEED`). The caller advises the
first 4 pieces, and each claim of a piece advises the next 4 pieces, while the advised ones are less than a quarter of
the available memory ahead of it. Prefetching is advisory. If it fails, the error is logged, and the reads fault the
pages as they would without it. The pages behind the readers are left for the kernel to evict.
"""
function with_stored_entries_prefetch(
    action::Function,
    array::AbstractArray;
    columns::Maybe{AbstractVector{<:Integer}} = nothing,
)::Any
    prefetch = if is_inside_parallel_loop()
        nothing
    else
        new_stored_entries_prefetch(array, columns)
    end
    if prefetch === nothing
        return action(nothing)
    end
    try
        return action(prefetch)
    finally
        stop_stored_entries_prefetch(prefetch)
    end
end

"""
    wait_for_stored_entries(prefetch::Maybe{StoredEntriesPrefetch}, last_entry::Integer)::Nothing

Return once the memory of the covered stored entries `1:last_entry` of the array of the `prefetch` is resident, or the
prefetch stopped. Until then, this populates the next pieces, unless others already are. Given `nothing` (see
[`with_stored_entries_prefetch`](@ref)), this returns at once.
"""
function wait_for_stored_entries(::Nothing, ::Integer)::Nothing
    return nothing
end

function wait_for_stored_entries(prefetch::StoredEntriesPrefetch, last_entry::Integer)::Nothing
    @assert last_entry <= prefetch.n_array_entries
    n_covered_entries = n_covered_entries_through(prefetch, last_entry)
    if (@atomic prefetch.n_populated_entries) >= n_covered_entries || (@atomic prefetch.is_stopped)
        return nothing
    end
    lock(prefetch.condition) do
        while (@atomic prefetch.n_populated_entries) < n_covered_entries && !(@atomic prefetch.is_stopped)
            if prefetch.n_claimed_pieces < length(prefetch.is_populated_per_piece) &&
               prefetch.n_advised_entries >= last(piece_entries(prefetch, prefetch.n_claimed_pieces + 1))
                prefetch.n_claimed_pieces += 1
                piece_index = prefetch.n_claimed_pieces
                batch_index = claim_next_batch!(prefetch, last(piece_entries(prefetch, piece_index)))
                unlock(prefetch.condition)
                try
                    advise_batch(prefetch, batch_index)
                    populate_piece(prefetch, piece_index)
                finally
                    lock(prefetch.condition)
                end
                complete_batch!(prefetch, batch_index)
                complete_piece!(prefetch, piece_index)
            else
                @assert prefetch.n_claimed_pieces == length(prefetch.is_populated_per_piece) ||
                        last(batch_entries(prefetch, prefetch.n_claimed_batches)) >=
                        last(piece_entries(prefetch, prefetch.n_claimed_pieces + 1))
                wait(prefetch.condition)
            end
        end
        return nothing
    end
    return nothing
end

# A prefetch of the stored entries of the `array`, or of its `columns`, or `nothing` if their memory is less than one
# piece. Its first batch is advised.
function new_stored_entries_prefetch(
    array::AbstractArray,
    columns::Maybe{AbstractVector{<:Integer}},
)::Maybe{StoredEntriesPrefetch}
    n_array_entries = something(n_stored_values(array), length(array))
    if n_array_entries == 0
        return nothing
    end
    sizes_override = PREFETCH_SIZES_OVERRIDE[]
    piece_bytes = prefetch_piece_bytes()
    n_array_bytes = stored_entries_bytes(array, 1:n_array_entries)
    if n_array_bytes < piece_bytes
        return nothing
    end
    first_entry_per_range, n_entries_before_per_range = covered_entry_ranges(array, n_array_entries, columns)
    n_entries = n_entries_before_per_range[end]
    n_bytes = if n_entries == n_array_entries
        n_array_bytes
    else
        memory_bytes(covered_entries_memory(array, first_entry_per_range, n_entries_before_per_range, 1:n_entries))
    end
    if n_bytes < piece_bytes
        return nothing
    end
    n_pieces_ahead = if sizes_override === nothing
        max(PREFETCH_BATCH_PIECES, fld(fld(available_memory_bytes(), PREFETCH_AHEAD_SHARE), MEMORY_PIECE_BYTES))
    else
        sizes_override[2]
    end
    n_entries_per_piece = clamp(fld(piece_bytes * n_entries, n_bytes), 1, n_entries)
    n_pieces = cld(n_entries, n_entries_per_piece)
    prefetch = StoredEntriesPrefetch(
        array,
        n_array_entries,
        first_entry_per_range,
        n_entries_before_per_range,
        n_entries,
        n_entries_per_piece,
        n_pieces_ahead * n_entries_per_piece,
        Threads.Condition(),
        0,
        false,
        0,
        zeros(Bool, n_pieces),
        1,
        zeros(Bool, cld(n_pieces, PREFETCH_BATCH_PIECES)),
        0,
    )
    advise_batch(prefetch, 1)
    lock(prefetch.condition) do
        complete_batch!(prefetch, 1)
        return nothing
    end
    return prefetch
end

# The first entry of each range of the stored entries of the `array` that a prefetch covers, and the number of covered
# entries before each range, followed by their total: all the entries, or those of the `columns` of a matrix, in storage
# order. The entries of adjacent columns are one range.
function covered_entry_ranges(::AbstractArray, n_array_entries::Integer, ::Nothing)::Tuple{Vector{Int}, Vector{Int}}
    return (Int[1], Int[0, n_array_entries])
end

function covered_entry_ranges(
    matrix::AbstractMatrix,
    ::Integer,
    columns::AbstractUnitRange{<:Integer},
)::Tuple{Vector{Int}, Vector{Int}}
    if isempty(columns)
        return (Int[], Int[0])
    end
    first_entry = last_stored_entry_of_column(matrix, first(columns) - 1) + 1
    last_entry = last_stored_entry_of_column(matrix, last(columns))
    if last_entry < first_entry
        return (Int[], Int[0])
    else
        return (Int[first_entry], Int[0, last_entry - first_entry + 1])
    end
end

function covered_entry_ranges(
    matrix::AbstractMatrix,
    ::Integer,
    columns::AbstractVector{<:Integer},
)::Tuple{Vector{Int}, Vector{Int}}
    first_entry_per_range = Int[]
    n_entries_before_per_range = Int[0]
    last_covered_entry = 0
    for column_index in (issorted(columns) ? columns : sort(columns))
        first_entry = last_stored_entry_of_column(matrix, column_index - 1) + 1
        last_entry = last_stored_entry_of_column(matrix, column_index)
        if last_entry >= first_entry && last_entry > last_covered_entry
            n_column_entries = last_entry - first_entry + 1
            if !isempty(first_entry_per_range) && first_entry == last_covered_entry + 1
                n_entries_before_per_range[end] += n_column_entries
            else
                push!(first_entry_per_range, first_entry)
                push!(n_entries_before_per_range, n_entries_before_per_range[end] + n_column_entries)
            end
            last_covered_entry = last_entry
        end
    end
    return (first_entry_per_range, n_entries_before_per_range)
end

# The index of the last stored entry of the column `column_index` of the `storage` (in storage order). This is before
# the first entry of the column if it has none.
function last_stored_entry_of_column(storage::AbstractSparseMatrixCSC, column_index::Integer)::Int
    return Int(SparseArrays.getcolptr(storage)[column_index + 1]) - 1  # NOLINT
end

function last_stored_entry_of_column(storage::AbstractMatrix, column_index::Integer)::Int
    return column_index * size(storage, 1)
end

# The memory of the covered entries `covered_range` (counted among the covered entries) of the `array`, whose ranges are
# given by `first_entry_per_range` and `n_entries_before_per_range` (see `covered_entry_ranges`).
function covered_entries_memory(
    array::AbstractArray,
    first_entry_per_range::AbstractVector{<:Integer},
    n_entries_before_per_range::AbstractVector{<:Integer},
    covered_range::AbstractUnitRange{<:Integer},
)::Vector{StoredMemory}
    if length(first_entry_per_range) == 1
        offset = first_entry_per_range[1] - 1
        return stored_entries_memory(array, (first(covered_range) + offset):(last(covered_range) + offset))
    end
    memory = StoredMemory[]
    range_index = searchsortedlast(n_entries_before_per_range, first(covered_range) - 1)
    covered_entry = first(covered_range)
    while covered_entry <= last(covered_range)
        last_range_covered_entry = min(last(covered_range), n_entries_before_per_range[range_index + 1])
        first_entry = first_entry_per_range[range_index] + covered_entry - n_entries_before_per_range[range_index] - 1
        append!(
            memory,
            stored_entries_memory(array, first_entry:(first_entry + last_range_covered_entry - covered_entry)),
        )
        covered_entry = last_range_covered_entry + 1
        range_index += 1
    end
    return memory
end

function covered_entries_memory(
    prefetch::StoredEntriesPrefetch,
    covered_range::AbstractUnitRange{<:Integer},
)::Vector{StoredMemory}
    return covered_entries_memory(
        prefetch.array,
        prefetch.first_entry_per_range,
        prefetch.n_entries_before_per_range,
        covered_range,
    )
end

# The number of the entries covered by the `prefetch` that are at most `last_entry` (in storage order).
function n_covered_entries_through(prefetch::StoredEntriesPrefetch, last_entry::Integer)::Int
    range_index = searchsortedlast(prefetch.first_entry_per_range, last_entry)
    if range_index == 0
        return 0
    end
    n_entries_before = prefetch.n_entries_before_per_range[range_index]
    n_range_entries = prefetch.n_entries_before_per_range[range_index + 1] - n_entries_before
    return n_entries_before + min(last_entry - prefetch.first_entry_per_range[range_index] + 1, n_range_entries)
end

# The covered entries of the piece `piece_index` of the `prefetch` (counted among the covered entries).
function piece_entries(prefetch::StoredEntriesPrefetch, piece_index::Integer)::UnitRange{Int}
    first_entry = (piece_index - 1) * prefetch.n_entries_per_piece + 1
    return first_entry:min(prefetch.n_entries, first_entry + prefetch.n_entries_per_piece - 1)
end

# Make the memory of the stored entries of the piece `piece_index` of the `prefetch` resident. Failures are logged, as
# prefetching is advisory.
function populate_piece(prefetch::StoredEntriesPrefetch, piece_index::Integer)::Nothing
    array = prefetch.array
    try
        GC.@preserve array for memory in covered_entries_memory(prefetch, piece_entries(prefetch, piece_index))
            if is_populate_read_supported()
                advise_memory(memory, MADV_POPULATE_READ)  # UNTESTED
            elseif !is_memory_resident(memory)
                touch_bytes_pages(memory.address, memory.n_bytes)
            end
        end
    catch exception
        @error "prefetching stored entries failed" exception = (exception, catch_backtrace())  # UNTESTED
    end
    return nothing
end

# Record that the piece `piece_index` of the `prefetch` is populated, and move the frontier past the populated pieces
# which follow it. The caller holds the lock.
function complete_piece!(prefetch::StoredEntriesPrefetch, piece_index::Integer)::Nothing
    prefetch.is_populated_per_piece[piece_index] = true
    @atomic prefetch.n_populated_entries = n_leading_done_entries(
        prefetch.is_populated_per_piece,
        @atomic(prefetch.n_populated_entries),
        prefetch.n_entries_per_piece,
        prefetch.n_entries,
    )
    notify(prefetch.condition)
    return nothing
end

# The number of the leading entries of the `n_entries` whose parts (of `n_entries_per_part` entries each) are done in
# `is_done_per_part`, given that the first `n_done_entries` are.
function n_leading_done_entries(
    is_done_per_part::AbstractVector{Bool},
    n_done_entries::Integer,
    n_entries_per_part::Integer,
    n_entries::Integer,
)::Int
    part_index = div(n_done_entries, n_entries_per_part) + 1
    while part_index <= length(is_done_per_part) && is_done_per_part[part_index]
        n_done_entries = min(n_entries, part_index * n_entries_per_part)
        part_index += 1
    end
    return n_done_entries
end

# The covered entries of the batch `batch_index` of the `prefetch` (counted among the covered entries).
function batch_entries(prefetch::StoredEntriesPrefetch, batch_index::Integer)::UnitRange{Int}
    n_entries_per_batch = PREFETCH_BATCH_PIECES * prefetch.n_entries_per_piece
    first_entry = (batch_index - 1) * n_entries_per_batch + 1
    return first_entry:min(prefetch.n_entries, first_entry + n_entries_per_batch - 1)
end

# Claim the next batch of the `prefetch` to advise, if the claimed ones are less than `n_entries_ahead` ahead of
# `last_entry`, and return its index, or `nothing`. The caller holds the lock.
function claim_next_batch!(prefetch::StoredEntriesPrefetch, last_entry::Integer)::Maybe{Int}
    if prefetch.n_claimed_batches == length(prefetch.is_advised_per_batch) ||
       last(batch_entries(prefetch, prefetch.n_claimed_batches)) >= last_entry + prefetch.n_entries_ahead
        return nothing
    else
        prefetch.n_claimed_batches += 1
        return prefetch.n_claimed_batches
    end
end

# Advise the kernel that the batch `batch_index` of the stored entries of the `prefetch` will be needed. Failures are
# logged, as prefetching is advisory.
function advise_batch(::StoredEntriesPrefetch, ::Nothing)::Nothing
    return nothing
end

function advise_batch(prefetch::StoredEntriesPrefetch, batch_index::Integer)::Nothing
    array = prefetch.array
    try
        GC.@preserve array for memory in covered_entries_memory(prefetch, batch_entries(prefetch, batch_index))
            advise_memory(memory, MADV_WILLNEED)
        end
    catch exception
        @error "advising stored entries failed" exception = (exception, catch_backtrace())  # UNTESTED
    end
    return nothing
end

# Record that the batch `batch_index` of the `prefetch` is advised, and move the advised entries past the advised
# batches which follow it. The caller holds the lock.
function complete_batch!(::StoredEntriesPrefetch, ::Nothing)::Nothing
    return nothing
end

function complete_batch!(prefetch::StoredEntriesPrefetch, batch_index::Integer)::Nothing
    prefetch.is_advised_per_batch[batch_index] = true
    prefetch.n_advised_entries = n_leading_done_entries(
        prefetch.is_advised_per_batch,
        prefetch.n_advised_entries,
        PREFETCH_BATCH_PIECES * prefetch.n_entries_per_piece,
        prefetch.n_entries,
    )
    notify(prefetch.condition)
    return nothing
end

# Stop the `prefetch`.
function stop_stored_entries_prefetch(prefetch::StoredEntriesPrefetch)::Nothing
    stop_populating!(prefetch)
    return nothing
end

# Mark the `prefetch` as stopped, and release its waiters.
function stop_populating!(prefetch::StoredEntriesPrefetch)::Nothing
    lock(prefetch.condition) do
        @atomic prefetch.is_stopped = true
        notify(prefetch.condition)
        return nothing
    end
    return nothing
end

# Whether the kernel supports `MADV_POPULATE_READ`. This is probed once, on a page of its own.
function is_populate_read_supported()::Bool
    is_supported = IS_POPULATE_READ_SUPPORTED[]
    if is_supported === nothing
        is_supported = probe_populate_read()
        IS_POPULATE_READ_SUPPORTED[] = is_supported
    end
    return is_supported
end

function probe_populate_read()::Bool
    page_bytes = Int(ccall(:getpagesize, Cint, ()))
    base = ccall(
        :mmap,
        Ptr{Cvoid},
        (Ptr{Cvoid}, Csize_t, Cint, Cint, Cint, Int64),
        Ptr{Cvoid}(0),
        Csize_t(page_bytes),
        PROT_READ_FLAG,
        MAP_PRIVATE_FLAG | MAP_ANON_FLAG,
        Cint(-1),
        Int64(0),
    )
    @assert reinterpret(Int, base) != -1
    result = ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), base, Csize_t(page_bytes), MADV_POPULATE_READ)
    ccall(:munmap, Cint, (Ptr{Cvoid}, Csize_t), base, Csize_t(page_bytes))
    return result == 0
end

# The number of bytes of the memory which holds the stored entries `entry_range` of the `array`.
function stored_entries_bytes(array::AbstractArray, entry_range::AbstractUnitRange{<:Integer})::Int
    return memory_bytes(stored_entries_memory(array, entry_range))
end

# The total number of bytes of the `memory` pieces.
function memory_bytes(memory::Vector{StoredMemory})::Int
    n_bytes = 0
    for piece in memory
        n_bytes += piece.n_bytes
    end
    return n_bytes
end

# Give the kernel the `advice` (`MADV_WILLNEED` or `MADV_POPULATE_READ`) for the pages of the `memory`. Failures are
# logged once, as the advice is advisory. The caller keeps the array of the memory alive.
function advise_memory(memory::StoredMemory, advice::Cint)::Nothing
    if memory.n_bytes > 0
        address, n_bytes = page_aligned(memory.address, memory.n_bytes)
        result = ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), address, Csize_t(n_bytes), advice)
        if result != 0
            @warn "madvise $(advice) of $(n_bytes) bytes failed: $(Base.Libc.strerror())" maxlog = 1  # UNTESTED
        end
    end
    return nothing
end

# Whether all the pages of the `memory` are resident, by `mincore`. The caller keeps the array of the memory alive.
function is_memory_resident(memory::StoredMemory)::Bool
    if memory.n_bytes == 0
        return true  # UNTESTED
    end
    address, n_bytes = page_aligned(memory.address, memory.n_bytes)
    page_bytes = Int(ccall(:getpagesize, Cint, ()))
    residency = Vector{UInt8}(undef, div(n_bytes, page_bytes))
    result = ccall(:mincore, Cint, (Ptr{Cvoid}, Csize_t, Ptr{UInt8}), address, Csize_t(n_bytes), residency)
    return result == 0 && all(page_residency -> page_residency & 0x01 != 0, residency)
end

# The page-aligned address and length of the pages which hold the `n_bytes` at the `address`.
function page_aligned(address::Ptr{UInt8}, n_bytes::Integer)::Tuple{Ptr{Cvoid}, Int}
    page_bytes = UInt(ccall(:getpagesize, Cint, ()))
    first_address = UInt(address) & ~(page_bytes - 1)
    end_address = (UInt(address) + UInt(n_bytes) + page_bytes - 1) & ~(page_bytes - 1)
    return (Ptr{Cvoid}(first_address), Int(end_address - first_address))
end

function MatrixLayouts.make_resident(array::AbstractArray)::Nothing
    if !is_inside_parallel_loop()
        n_entries = something(n_stored_values(array), length(array))
        if n_entries > 0
            make_entries_resident(array, n_entries, stored_entries_bytes(array, 1:n_entries))
        end
    end
    return nothing
end

function MatrixLayouts.make_resident(matrix::SparseMatrixCSC)::Nothing
    if !is_inside_parallel_loop()
        colptr = SparseArrays.getcolptr(matrix)
        touch_mapped_entries(colptr, 1:length(colptr))
        invoke(MatrixLayouts.make_resident, Tuple{AbstractArray}, matrix)
    end
    return nothing
end

# A contiguous view of an `Array` is made resident through the range of the memory of its parent which holds it. A view
# with gaps is left alone, since the range which holds it may be much larger than it.
function MatrixLayouts.make_resident(array::SubArray)::Nothing
    parent_array = parent(array)
    if parent_array isa Array && !isempty(array) && is_contiguous_array(array) && !is_inside_parallel_loop()
        linear_indices = LinearIndices(parent_array)
        first_linear_index = linear_indices[first.(parentindices(array))...]
        last_linear_index = linear_indices[last.(parentindices(array))...]
        memory_range = min(first_linear_index, last_linear_index):max(first_linear_index, last_linear_index)
        invoke(MatrixLayouts.make_resident, Tuple{AbstractArray}, view(vec(parent_array), memory_range))
    end
    return nothing
end

# Make the memory of the `n_entries` stored entries of the `array`, of `n_bytes`, resident in storage order, if there is
# a piece of them. Data the page cache couldn't keep is reported to the `GLOBAL_INEFFICIENT_ACTION_HANDLER`.
function make_entries_resident(array::AbstractArray, n_entries::Integer, n_bytes::Integer)::Nothing
    if n_bytes >= prefetch_piece_bytes()
        if is_small_enough_to_be_resident(n_bytes)
            with_stored_entries_prefetch(array) do prefetch
                wait_for_stored_entries(prefetch, n_entries)
                return nothing
            end
        else
            handle_abnormal(MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER) do
                return """
                    too large to make resident: $(n_bytes) bytes
                    available memory: $(available_memory_bytes()) bytes
                    for array: $(brief(array))
                    """
            end
        end
    end
    return nothing
end

# Make the pages of the `entries` of a `vector` resident, in order, without starting a task (e.g., the `colptr` of a
# sparse matrix). A vector with no memory of its entries is left alone.
function touch_mapped_entries(::AbstractVector, ::AbstractUnitRange{<:Integer})::Nothing
    return nothing
end

function touch_mapped_entries(vector::DenseVector, entries::AbstractUnitRange{<:Integer})::Nothing
    if !isempty(entries)
        @assert 1 <= first(entries) && last(entries) <= length(vector)
        GC.@preserve vector begin
            touch_bytes_pages(Ptr{UInt8}(pointer(vector, first(entries))), length(entries) * sizeof(eltype(vector)))
        end
    end
    return nothing
end

# Read one byte of each memory page of the `n_bytes` starting at the `address`. Each page reaches a safepoint, so a
# garbage collection doesn't wait for a page fault on each of them.
function touch_bytes_pages(address::Ptr{UInt8}, n_bytes::Integer)::Nothing
    if n_bytes > 0
        page_bytes = Int(ccall(:getpagesize, Cint, ()))
        for offset in 0:page_bytes:(n_bytes - 1)
            Base.donotdelete(unsafe_load(address + offset))
            GC.safepoint()
        end
        Base.donotdelete(unsafe_load(address + n_bytes - 1))
    end
    return nothing
end

# Whether the page cache can keep `n_bytes` of data: no more than half of the available memory (Linux's `MemAvailable`,
# which counts the page cache that could be dropped; elsewhere, the free memory).
function is_small_enough_to_be_resident(n_bytes::Integer)::Bool
    return n_bytes <= div(available_memory_bytes(), 2)
end

"""
    available_memory_bytes()::Int

The bytes of memory available to new data. On Linux, this is `MemAvailable` of `/proc/meminfo`, which counts the page
cache that could be dropped. Elsewhere, it is the free memory.
"""
function available_memory_bytes()::Int
    available_memory_override = AVAILABLE_MEMORY_BYTES_OVERRIDE[]
    if available_memory_override !== nothing
        return available_memory_override
    end
    if Sys.islinux()
        for line in eachline("/proc/meminfo")
            if startswith(line, "MemAvailable:")
                return parse(Int, split(line)[2]) * 1024
            end
        end
    end
    return Int(Sys.free_memory())  # UNTESTED
end

# The handling of new files below rests on measurements of NFSv3 on Linux. A file written through its descriptor while a
# mapping of it exists keeps its pages cached. A file written without such a mapping is read back from the server when
# it is mapped. The cached pages are dropped at the first open after the last descriptor and mapping of the file are
# gone. So the descriptor of a written file is held until the file is released or the process exits, and later maps of
# the file use it. All of this needs review for newer network protocols, such as NFSv4.2.

const ZERO_BYTES = zeros(UInt8, 1 << 20)

const WRITTEN_FD_CACHE_LOCK = ReentrantLock()

# The held stream of each file this process wrote, by its absolute path.
const WRITTEN_FD_CACHE = Dict{String, IOStream}()

# The background sync of each written file which may still be running, by its absolute path.
const PENDING_SYNC_PER_PATH = Dict{String, Task}()

# The error of each written file whose sync or close failed, by its absolute path.
const FAILED_WRITES = Dict{String, String}()

function __init__()::Nothing
    atexit(release_written_files_at_exit)
    return nothing
end

function release_written_files_at_exit()::Nothing
    try
        release_written_paths(() -> collect(keys(WRITTEN_FD_CACHE)))
        wait_for_background_syncs()
    catch exception
        @error "releasing the written files at exit failed" exception = (exception, catch_backtrace())  # UNTESTED
        exit(1)  # UNTESTED
    end
    return nothing
end

"""
    write_file_with_cached_pages(path::AbstractString, array::AbstractArray)::Nothing

Write the elements of the `array` to a new file at the `path`, replacing any existing one. A `BitArray` is written one
byte per element, like a `Vector{Bool}`. The written pages stay in
the page cache, so mapping the file later in this process doesn't read them back from a network server. For this, the
file's descriptor is held open until [`release_written_files`](@ref) or the process exits. The data is sent to the
server in the background, as by [`sync_in_background`](@ref).
"""
function write_file_with_cached_pages(path::AbstractString, array::AbstractArray)::Nothing
    @assert isbitstype(eltype(array))
    n_bytes = length(array) * sizeof(eltype(array))
    io = open_new_file(path, n_bytes)
    try
        if n_bytes > 0
            # Mapping the file after writing it would read it all back from the server.
            base = map_file_with_small_pages(io, n_bytes, 0, mapping_protection(io), nothing)
            try
                if array isa BitArray
                    # `write` would write the packed bits. The elements are copied one byte each into the mapping.
                    copyto!(unsafe_wrap(Array, Ptr{Bool}(base), length(array)), array)
                else
                    write(io, array)
                    flush(io)
                end
            finally
                ccall(:munmap, Cint, (Ptr{Cvoid}, Csize_t), base, Csize_t(n_bytes))
            end
        end
    finally
        hold_written_file(path, io)
    end
    sync_in_background(path)
    return nothing
end

"""
    mmap_new_file_with_small_pages(
        path::AbstractString,
        ::Type{ArrayT},
        dims::Union{Integer, Tuple{Vararg{Integer}}},
    )::ArrayT where {T, ArrayT <: Array{T}}

Create a new file of `dims` zero elements at the `path`, replacing any existing one, and memory-map it for writing, as
by [`mmap_with_small_pages`](@ref). The caller fills the array, then calls [`sync_in_background`](@ref) for the
`path`. The pages written through the array stay in the page cache, so mapping the file later in this process doesn't
read them back from a network server. For this, the file's descriptor is held open until
[`release_written_files`](@ref) or the process exits.
"""
function mmap_new_file_with_small_pages(
    path::AbstractString,
    ::Type{ArrayT},
    dims::Union{Integer, Tuple{Vararg{Integer}}},
)::ArrayT where {T, ArrayT <: Array{T}}
    n_bytes = prod(dims) * sizeof(T)
    io = open_new_file(path, n_bytes)
    try
        array = mmap_file(io, ArrayT, dims, 0, nothing; is_read_only = false)
        if n_bytes > 0 && !is_reported_hole(io)
            write_zeros(io, n_bytes)
        end
        return array
    finally
        hold_written_file(path, io)
    end
end

# Open a new file of `n_bytes` zero bytes at the `path` for reading and writing, replacing any existing one. Release a
# previous file written there, and forget any failure to write it. The stream doesn't own its descriptor, which
# `release_written_files` closes.
function open_new_file(path::AbstractString, n_bytes::Integer)::IOStream
    absolute_path = abspath(path)
    release_written_paths(() -> haskey(WRITTEN_FD_CACHE, absolute_path) ? [absolute_path] : String[])
    lock(WRITTEN_FD_CACHE_LOCK) do
        delete!(FAILED_WRITES, absolute_path)
        return nothing
    end
    flags = Base.Filesystem.JL_O_RDWR | Base.Filesystem.JL_O_CREAT | Base.Filesystem.JL_O_TRUNC
    descriptor = ccall(:open, Cint, (Cstring, Cint, Cuint...), path, flags, 0o666)
    systemerror("open of $(path)", descriptor == -1)
    io = fdio(path, descriptor)
    try
        truncate(io, n_bytes)
    catch
        ccall(:close, Cint, (Cint,), descriptor)  # UNTESTED
        rethrow()  # UNTESTED
    end
    return io
end

# Whether new files report their holes, for the tests; `nothing` asks the filesystem.
const IS_REPORTED_HOLE_OVERRIDE = Ref{Maybe{Bool}}(nothing)

# Whether the filesystem reports that the new (truncated) file of `io` is a hole: that it has no data from its start
# (`SEEK_DATA` fails with `ENXIO`). If so, a page fault on it reads nothing. Otherwise (NFSv3 can't report holes), a
# page fault on a page that isn't cached reads it from the server, even in a new file, and zeros written through the
# descriptor put the pages in the cache without reading them.
function is_reported_hole(io::IOStream)::Bool
    is_reported_hole_override = IS_REPORTED_HOLE_OVERRIDE[]
    if is_reported_hole_override !== nothing
        return is_reported_hole_override
    end
    @static if Sys.islinux()
        offset = ccall(:lseek, Int64, (Cint, Int64, Cint), fd(io), 0, SEEK_DATA)
        if offset >= 0
            return false
        else
            errno = Libc.errno()
            systemerror("lseek of $(io.name)", errno != ENXIO)
            return true
        end
    else
        return true
    end
end

const SEEK_DATA = Cint(3)  # Linux

const ENXIO = Cint(6)  # Linux

function write_zeros(io::IOStream, n_bytes::Integer)::Nothing
    n_written = 0
    while n_written < n_bytes
        n_written += write(io, view(ZERO_BYTES, 1:min(length(ZERO_BYTES), n_bytes - n_written)))
    end
    flush(io)
    return nothing
end

# Hold the `io` of the file written at the `path` in the written descriptors cache. While precompiling, close it
# instead, since nothing is read back then, and holding it would make the release at exit hang precompilation.
function hold_written_file(path::AbstractString, io::IOStream)::Nothing
    absolute_path = abspath(path)
    if ccall(:jl_generating_output, Cint, ()) == 1
        close_file_descriptor(absolute_path, file_descriptor(io))  # UNTESTED
    else
        lock(WRITTEN_FD_CACHE_LOCK) do
            WRITTEN_FD_CACHE[absolute_path] = io
            return nothing
        end
    end
    return nothing
end

"""
    sync_in_background(path::AbstractString)::Nothing

Send the data of the file at the `path`, which [`mmap_new_file_with_small_pages`](@ref) created and the caller filled,
to its server, without waiting for it. [`write_file_with_cached_pages`](@ref) does this by itself. On a network
filesystem this takes seconds per GB. If it fails, the error is logged. Mapping the file by its `path` in this process
then throws it, and so does [`wait_for_background_syncs`](@ref), until the file is written again. This does nothing if
the file's descriptor isn't held.
"""
function sync_in_background(path::AbstractString)::Nothing
    absolute_path = abspath(path)
    lock(WRITTEN_FD_CACHE_LOCK) do
        io = get(WRITTEN_FD_CACHE, absolute_path, nothing)
        if io !== nothing
            previous_sync = get(PENDING_SYNC_PER_PATH, absolute_path, nothing)
            # As `Threads.@spawn :interactive` does, whose internal `_spawn_set_thrpool` this calls, but running a
            # named `BackgroundSync` rather than a closure.
            task = Task(BackgroundSync(absolute_path, file_descriptor(io), previous_sync))
            task.sticky = false
            Threads._spawn_set_thrpool(task, :interactive)
            schedule(task)
            PENDING_SYNC_PER_PATH[absolute_path] = task
        end
        return nothing
    end
    return nothing
end

# The body of the task which syncs the `descriptor` of the file at the `path`, after the `previous_sync` of the same
# file, if any. It is a named type, so the workload can compile it, since precompiling holds no descriptor to sync.
struct BackgroundSync
    path::String
    descriptor::Cint
    previous_sync::Maybe{Task}
end

function (background_sync::BackgroundSync)()::Nothing
    sync_file_descriptor(background_sync.path, background_sync.descriptor, background_sync.previous_sync)
    return nothing
end

# Sync the `descriptor` of the file at the `path`, after the `previous_sync` of the same file, if any.
function sync_file_descriptor(path::AbstractString, descriptor::Cint, previous_sync::Maybe{Task})::Nothing
    try
        if previous_sync !== nothing
            wait(previous_sync)  # UNTESTED
        end
        report_write_result(path, descriptor_request(cglobal(:uv_fs_fsync), descriptor))
    catch exception
        report_write_failure(path, sprint(showerror, exception, catch_backtrace()))
    finally
        lock(WRITTEN_FD_CACHE_LOCK) do
            if get(PENDING_SYNC_PER_PATH, path, nothing) === current_task()
                delete!(PENDING_SYNC_PER_PATH, path)
            end
            return nothing
        end
    end
    return nothing
end

# Record and log the failure to write the file at the `path`, if the `result` of a libuv call is an error.
function report_write_result(path::AbstractString, result::Cint)::Nothing
    if result != 0
        report_write_failure(path, Libc.strerror(-result))
    end
    return nothing
end

# Record and log the `failure` to write the file at the `path`.
function report_write_failure(path::AbstractString, failure::AbstractString)::Nothing
    lock(WRITTEN_FD_CACHE_LOCK) do
        FAILED_WRITES[path] = failure
        return nothing
    end
    @error "writing the file: $(path) failed: $(failure)"
    return nothing
end

# Close the `descriptor` of the file at the `path`, and record and log a failure.
function close_file_descriptor(path::AbstractString, descriptor::Cint)::Nothing
    report_write_result(path, descriptor_request(cglobal(:uv_fs_close), descriptor))
    return nothing
end

# The result of the libuv file system function `uv_function` (`uv_fs_fsync` or `uv_fs_close`) on the `descriptor`.
function descriptor_request(uv_function::Ptr{Cvoid}, descriptor::Cint)::Cint
    return file_system_request() do loop, request, callback
        return ccall(uv_function, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Cint, Ptr{Cvoid}), loop, request, descriptor, callback)
    end
end

# The completion callback of a `file_system_request`. It wakes the waiting task with the request's result, or frees the
# request if nothing waits for it any more.
function file_system_request_done(request::Ptr{Cvoid})::Nothing
    data = Base.uv_req_data(request)
    if data == C_NULL
        free_file_system_request(request)  # UNTESTED
    else
        task = unsafe_pointer_to_objref(data)::Task
        Base.uv_req_set_data(request, C_NULL)
        schedule(task, Cint(ccall(:uv_fs_get_result, Cssize_t, (Ptr{Cvoid},), request)))
    end
    return nothing
end

function free_file_system_request(request::Ptr{Cvoid})::Nothing
    ccall(:uv_fs_req_cleanup, Cvoid, (Ptr{Cvoid},), request)
    Libc.free(request)
    return nothing
end

# Run a libuv file system request, and return its result (0 or the negated `errno`). The `submit` function starts it,
# given the event loop, the request and the completion callback. libuv runs the request on its own thread, which never
# runs Julia code, so the garbage collector never waits for it. The current task waits for the completion without
# blocking its thread. This follows Base's pattern for asynchronous libuv requests (as in `Sockets.getaddrinfo`).
# While precompiling, the request runs here and now, by passing no event loop and no callback.
function file_system_request(submit::Function)::Cint
    request = Libc.malloc(ccall(:uv_req_size, Csize_t, (Cint,), UV_FS))
    if ccall(:jl_generating_output, Cint, ()) == 1
        result = submit(C_NULL, request, C_NULL)  # UNTESTED
        free_file_system_request(request)  # UNTESTED
        return result  # UNTESTED
    end

    Base.uv_req_set_data(request, C_NULL)
    Base.iolock_begin()
    result = submit(Base.eventloop(), request, @cfunction(file_system_request_done, Cvoid, (Ptr{Cvoid},)))
    if result < 0
        Base.iolock_end()  # UNTESTED
        free_file_system_request(request)  # UNTESTED
        return result  # UNTESTED
    end

    task = current_task()
    Base.preserve_handle(task)
    Base.sigatomic_begin()
    Base.uv_req_set_data(request, task)
    Base.iolock_end()
    try
        Base.sigatomic_end()
        result = wait()::Cint
    finally
        Base.sigatomic_end()
        Base.iolock_begin()
        queue = task.queue
        if queue !== nothing
            Base.list_deletefirst!(queue::Base.IntrusiveLinkedList{Task}, task)  # UNTESTED
        end
        if Base.uv_req_data(request) == C_NULL
            free_file_system_request(request)
        else
            # The wait was interrupted: the callback will free the request.
            Base.uv_req_set_data(request, C_NULL)  # UNTESTED
            ccall(:uv_cancel, Cint, (Ptr{Cvoid},), request)  # UNTESTED
        end
        Base.iolock_end()
        Base.unpreserve_handle(task)
    end
    return result
end

"""
    release_written_files(path::AbstractString)::Nothing

Close the held descriptors of the files written at the `path`, or anywhere under it if it is a directory (see
[`write_file_with_cached_pages`](@ref)). Do this before deleting or renaming such files. On NFS, deleting a file with an
open descriptor leaves a hidden `.nfs...` file behind until the descriptor is closed, and the directory can't be
removed meanwhile. This first waits for any background sync of these files. A failure to close is logged and recorded,
as for [`sync_in_background`](@ref).
"""
function release_written_files(path::AbstractString)::Nothing
    absolute_path = abspath(path)
    directory_prefix = endswith(absolute_path, '/') ? absolute_path : absolute_path * '/'
    release_written_paths() do
        return String[
            written_path for written_path in keys(WRITTEN_FD_CACHE) if
            written_path == absolute_path || startswith(written_path, directory_prefix)
        ]
    end
    return nothing
end

"""
    remove_written_files(path::AbstractString; force::Bool = false, recursive::Bool = false)::Nothing

Remove the file or directory at the `path`, as `rm` does, after [`release_written_files`](@ref) for it.
"""
function remove_written_files(path::AbstractString; force::Bool = false, recursive::Bool = false)::Nothing
    release_written_files(path)
    rm(path; force, recursive)
    return nothing
end

# Close the held descriptors of the written files whose absolute paths `released_paths` returns, after their background
# syncs. The lock is held while `released_paths` runs, and each path it returns is held in `WRITTEN_FD_CACHE`.
function release_written_paths(released_paths::Function)::Nothing
    released = lock(WRITTEN_FD_CACHE_LOCK) do
        return Tuple{String, IOStream, Maybe{Task}}[
            (path, pop!(WRITTEN_FD_CACHE, path), pop!(PENDING_SYNC_PER_PATH, path, nothing)) for
            path in released_paths()
        ]
    end
    for (written_path, io, pending_sync) in released
        if pending_sync !== nothing
            wait(pending_sync)
        end
        close_file_descriptor(written_path, file_descriptor(io))
    end
    return nothing
end

"""
    wait_for_background_syncs()::Nothing

Wait until every background sync (see [`sync_in_background`](@ref)) is done. Throw an error listing the written files
whose sync or close failed, if any. This also runs when the process exits, after closing the held descriptors of all
the written files. If a sync or close failed, the process then exits with status 1.
"""
function wait_for_background_syncs()::Nothing
    while true
        pending_syncs = lock(() -> collect(values(PENDING_SYNC_PER_PATH)), WRITTEN_FD_CACHE_LOCK)
        if isempty(pending_syncs)
            break
        end
        foreach(wait, pending_syncs)
    end
    failures = lock(() -> sort!(collect(FAILED_WRITES)), WRITTEN_FD_CACHE_LOCK)
    if !isempty(failures)
        error(join(String["writing the file: $(path) failed: $(failure)" for (path, failure) in failures], "\n"))
    end
    return nothing
end

# Run the `action` on the held stream of the file written at the `path`, if there is one. Otherwise run it on the file
# opened in the `mode`, and close it afterwards. Throw if writing the file failed.
function open_through_written_fd_cache(action::Function, path::AbstractString, mode::AbstractString)::Any
    absolute_path = abspath(path)
    io = lock(WRITTEN_FD_CACHE_LOCK) do
        failure = get(FAILED_WRITES, absolute_path, nothing)
        if failure !== nothing
            error("writing the file: $(path) failed: $(failure)")
        end
        return get(WRITTEN_FD_CACHE, absolute_path, nothing)
    end
    if io === nothing
        return open(action, path, mode)
    else
        return action(io)
    end
end

end  # module
