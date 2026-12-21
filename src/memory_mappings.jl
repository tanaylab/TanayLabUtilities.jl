"""
Memory-map files with small pages.

A page fault reads at least its whole page. Linux may back a mapping with 2 MB transparent huge pages, so an access of a
few bytes would read 2 MB. This defeats the point of memory-mapping a large file, which is to read only the bytes that
are used. So every mapping made here turns off transparent huge pages.

New files written here keep their pages in the page cache, so mapping them later in the same process doesn't read them
back from a network server. Their descriptors are held open until they are released, and their data is sent to the
server in the background.
"""
module MemoryMappings

export mmap_new_file_with_small_pages
export mmap_with_small_pages
export release_written_files
export remap_with_small_pages!
export remove_written_files
export sync_in_background
export touch_mapped_pages
export wait_for_background_syncs
export write_file_with_cached_pages

using ..ParallelLoops
using ..Types
using SparseArrays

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
        reserved_bytes::Maybe{Integer} = nothing,
    )::ArrayT where {T, ArrayT <: Array{T}}

    mmap_with_small_pages(
        io::IOStream,
        ::Type{ArrayT},
        dims::Maybe{Union{Integer, Tuple{Vararg{Integer}}}} = nothing,
        offset::Integer = 0;
        reserved_bytes::Maybe{Integer} = nothing,
    )::ArrayT where {T, ArrayT <: Array{T}}

Memory-map an array of `dims` elements from a file, starting `offset` bytes into it. If `dims` is `nothing`, the array
is a vector of the rest of the file. The file is given by its `path`, and opened in the `mode` (`"r"` or `"r+"`), or as
an open `io`. The `io` form avoids opening the file again, when mapping several parts of an open file. The mapping never
grows the file, and turns off transparent huge pages. It is unmapped when the array is garbage collected. Mapping by
`path` a file this process wrote uses its held descriptor (see [`write_file_with_cached_pages`](@ref)), and throws if
writing the file failed.

If `reserved_bytes` is given, the array is a `Vector{UInt8}` of `reserved_bytes` of address space. The first `dims`
bytes of the file are mapped at its start, and the rest can't be accessed until [`remap_with_small_pages!`](@ref) maps
more of the file there. The `offset` must be zero.
"""
function mmap_with_small_pages(
    path::AbstractString,
    ::Type{ArrayT},
    dims::Maybe{Union{Integer, Tuple{Vararg{Integer}}}} = nothing,
    offset::Integer = 0;
    mode::AbstractString = "r",
    reserved_bytes::Maybe{Integer} = nothing,
)::ArrayT where {T, ArrayT <: Array{T}}
    @assert mode in ("r", "r+")
    return open_through_written_fd_cache(path, mode) do io
        return mmap_file(io, ArrayT, dims, offset, reserved_bytes; is_read_only = mode == "r")
    end
end

function mmap_with_small_pages(
    io::IOStream,
    ::Type{ArrayT},
    dims::Maybe{Union{Integer, Tuple{Vararg{Integer}}}} = nothing,
    offset::Integer = 0;
    reserved_bytes::Maybe{Integer} = nothing,
)::ArrayT where {T, ArrayT <: Array{T}}
    return mmap_file(io, ArrayT, dims, offset, reserved_bytes; is_read_only = false)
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
with `reserved_bytes`. This makes the array access more of a grown file, or less of a shrunk one. The address of the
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
    touch_mapped_pages(array::AbstractArray)::Nothing
    touch_mapped_pages(vector::DenseVector, entries::AbstractUnitRange{<:Integer})::Nothing

Read one byte of each memory page of the data of the `array`, so that the pages of a memory-mapped file are in the page
cache before code reads them in another order (e.g., the columns of each group in turn). Cold data on a network server
reads fast only in the order of the file, so this reads it in that order, in parallel. The data of a dense `Array`, or
the `colptr`, `rowval` and `nzval` of a `SparseMatrixCSC`, is read. Any other array is left alone. Nothing is read if
the data is larger than half of the available memory, since the page cache couldn't keep it.

Given the `entries` of a `vector`, this reads the pages of just these entries, in order, without starting a parallel
loop. This is for code that already reads different parts of the data in parallel.
"""
function touch_mapped_pages(::AbstractArray)::Nothing
    return nothing
end

function touch_mapped_pages(array::Array)::Nothing
    touch_vectors_pages((array,))
    return nothing
end

function touch_mapped_pages(matrix::SparseMatrixCSC)::Nothing
    touch_vectors_pages((SparseArrays.getcolptr(matrix), rowvals(matrix), nonzeros(matrix)))
    return nothing
end

function touch_mapped_pages(::AbstractVector, ::AbstractUnitRange{<:Integer})::Nothing
    return nothing
end

function touch_mapped_pages(vector::DenseVector, entries::AbstractUnitRange{<:Integer})::Nothing
    if !isempty(entries)
        @assert 1 <= first(entries) && last(entries) <= length(vector)
        GC.@preserve vector begin
            touch_bytes_pages(Ptr{UInt8}(pointer(vector, first(entries))), length(entries) * sizeof(eltype(vector)))
        end
    end
    return nothing
end

# The bytes each position of the parallel loop of `touch_mapped_pages` reads the pages of.
const TOUCH_CHUNK_BYTES = 8 << 20

function touch_vectors_pages(arrays::Tuple)::Nothing
    n_bytes_per_array = Int[sizeof(array) for array in arrays]
    if is_small_enough_to_touch(sum(n_bytes_per_array))
        n_chunks_per_array = Int[cld(n_bytes, TOUCH_CHUNK_BYTES) for n_bytes in n_bytes_per_array]
        n_chunks = sum(n_chunks_per_array)
        if n_chunks > 0
            GC.@preserve arrays begin
                address_per_array = Ptr{UInt8}[Ptr{UInt8}(pointer(array)) for array in arrays]
                parallel_loop_wo_rng(1:n_chunks; name = "touch_mapped_pages") do chunk_index
                    array_index = 1
                    while chunk_index > n_chunks_per_array[array_index]
                        chunk_index -= n_chunks_per_array[array_index]
                        array_index += 1
                    end
                    first_byte = (chunk_index - 1) * TOUCH_CHUNK_BYTES
                    n_chunk_bytes = min(TOUCH_CHUNK_BYTES, n_bytes_per_array[array_index] - first_byte)
                    touch_bytes_pages(address_per_array[array_index] + first_byte, n_chunk_bytes)
                    return nothing
                end
            end
        end
    end
    return nothing
end

# Read one byte of each memory page of the `n_bytes` starting at the `address`.
function touch_bytes_pages(address::Ptr{UInt8}, n_bytes::Integer)::Nothing
    if n_bytes > 0
        page_bytes = Int(ccall(:getpagesize, Cint, ()))
        for offset in 0:page_bytes:(n_bytes - 1)
            Base.donotdelete(unsafe_load(address + offset))
        end
        Base.donotdelete(unsafe_load(address + n_bytes - 1))
    end
    return nothing
end

# Whether the page cache can keep `n_bytes` of data: no more than half of the available memory (Linux's `MemAvailable`,
# which counts the page cache that could be dropped; elsewhere, the free memory).
function is_small_enough_to_touch(n_bytes::Integer)::Bool
    return n_bytes <= div(available_memory_bytes(), 2)
end

function available_memory_bytes()::Int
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
        if n_bytes > 0 && is_without_block_device(io)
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

# Whether the file of `io` is on a filesystem without a block device. This is a heuristic for a network filesystem.
# Every network filesystem gets an anonymous device, whose major number is 0. But so do some local ones (tmpfs, btrfs,
# overlayfs). NFSv3 can't report holes, so a page fault on a page that isn't cached reads it from the server, even in a
# new file. Zeros written through the descriptor put the pages in the cache without reading them. On a local filesystem
# without a block device, writing these zeros is wasted.
function is_without_block_device(io::IOStream)::Bool
    @static if Sys.islinux()
        device = stat(io).device
        major = ((device >> 8) & 0xfff) | ((device >> 32) & ~UInt64(0xfff))
        return major == 0
    else
        return false
    end
end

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
