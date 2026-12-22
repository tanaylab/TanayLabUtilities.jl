"""
Cache big expensive objects (that consume a lot of OS resources).
"""
module GlobalWeakCache

export get_through_global_weak_cache

using Base.Threads

using ..PendingValues
using ..Types

const GLOBAL_LOCK = ReentrantLock()

# Each entry is the `mtime`, the inode and a weak reference to the value, or a pending value while its getter runs.
const GLOBAL_CACHE = Dict{Tuple{AbstractString, Any}, Union{PendingValue, Tuple{Float64, UInt64, WeakRef}}}()

"""
    get_through_global_weak_cache(getter::Function, path::AbstractString, key::Any)::Any

Get some object associated with a `path` and identified by the `key` from the global cache (if it is there) or invoke
the `getter` to obtain it (and cache it for future reference). As a convenience, the `getter` is passed the `path` and
`key`. If `purge` is set, then any existing value is ignored and is replaced by the result of the `getter`. The file's
inode is always compared, so a cached entry is invalidated if the file at `path` has been replaced (for example, by `rm`
followed by re-creation). The inode is recorded after the `getter` runs, so a `getter` which creates the file gets its
object reused by the next call. The inode is read without syncing with a network file server, so a lookup doesn't wait
for the file's dirty pages to be written. By default, the `mtime` of the file is **not** checked: callers are assumed to
be the sole writers of the file, and their own writes (which bump the `mtime`) must not throw away a cached object that
is still in use. If the caller instead wants to treat external `mtime` changes as invalidation (for example, because the
file may be rewritten by an unrelated process), set `check_mtime = true`.

This is thread-safe. The `getter` runs with no lock held, so getters of different paths or keys run in parallel. A call
for a path and key whose getter is running waits for it, and reuses its object. If that getter fails, the call runs its
own `getter`. A `getter` must not ask for its own path and key, since that would wait forever. This is meant for
"expensive" OS operations such as `mmap`, not for memoizing functions results for performance.

The cache holds weak references to the objects, so they are let go if there remain no active references to them (outside
the cache).

!!! note

    Use absolute paths to ensure correct results.

```jldoctest
first = get_through_global_weak_cache("fake path", :test) do _
    return [1]
end
@assert first == [1]
@assert first === get_through_global_weak_cache("fake path", :test) do _
    @assert false
end

second = get_through_global_weak_cache("fake path", :test; purge = true) do _
    return [2]
end
@assert second == [2];

first = second = nothing
GC.gc()
third = get_through_global_weak_cache("fake path", :test) do _
    return [3]
end
@assert third == [3];

# output

```
"""
function get_through_global_weak_cache(
    getter::Function,
    path::AbstractString,
    key::Any;
    purge::Bool = false,
    check_mtime::Bool = false,
)::Any
    path_key = (path, key)
    while true
        cached_value, pending_value, is_new_pending_value = lookup_global_weak_cache(path_key; purge, check_mtime)

        if pending_value === nothing
            @debug "Reuse $(key) for $(path)"
            return cached_value
        end

        if is_new_pending_value
            @debug "Get $(key) for $(path)"
            return compute_pending_value!(
                () -> getter(key),
                pending_value;
                store = value -> store_in_global_weak_cache!(path_key, pending_value, value; check_mtime),
                discard = () -> discard_from_global_weak_cache!(path_key, pending_value),
            )
        end

        wait_for_pending_value(pending_value)
    end
end

# Look up the `path_key` in the cache. Returns the cached value if it is valid. Otherwise, returns the pending value of
# the getter that is running, or a new pending value put in the cache for the caller to compute.
function lookup_global_weak_cache(
    path_key::Tuple{AbstractString, Any};
    purge::Bool,
    check_mtime::Bool,
)::Tuple{Any, Maybe{PendingValue}, Bool}
    path = path_key[1]
    current_inode = file_inode(path)
    current_mtime = check_mtime ? stat(path).mtime : 0.0
    return lock(GLOBAL_LOCK) do
        cached = get(GLOBAL_CACHE, path_key, nothing)
        if cached isa PendingValue
            return (nothing, cached, false)
        end

        if !purge && cached !== nothing
            cached_mtime, cached_inode, cached_weak_ref = cached
            # Read once: the GC may clear the weak reference at any time.
            cached_value = cached_weak_ref.value
            if cached_value !== nothing &&
               current_inode == cached_inode &&
               (!check_mtime || current_mtime == cached_mtime)
                return (cached_value, nothing, false)
            end
        end

        pending_value = PendingValue()
        GLOBAL_CACHE[path_key] = pending_value
        return (nothing, pending_value, true)
    end
end

function store_in_global_weak_cache!(
    path_key::Tuple{AbstractString, Any},
    pending_value::PendingValue,
    value::Any;
    check_mtime::Bool,
)::Nothing
    # The getter may have created the file.
    path = path_key[1]
    current_inode = file_inode(path)
    current_mtime = check_mtime ? stat(path).mtime : 0.0
    lock(GLOBAL_LOCK) do
        @assert GLOBAL_CACHE[path_key] === pending_value
        GLOBAL_CACHE[path_key] = (current_mtime, current_inode, WeakRef(value))
        return nothing
    end
    return nothing
end

function discard_from_global_weak_cache!(path_key::Tuple{AbstractString, Any}, pending_value::PendingValue)::Nothing
    lock(GLOBAL_LOCK) do
        @assert GLOBAL_CACHE[path_key] === pending_value
        delete!(GLOBAL_CACHE, path_key)
        return nothing
    end
    return nothing
end

const AT_FDCWD = Cint(-100)
const AT_STATX_DONT_SYNC = Cint(0x4000)
const STATX_INO = Cuint(0x100)
const STATX_BUFFER_SIZE = 256  # The size of `struct statx`.
const STATX_INO_OFFSET = 32  # The offset of `stx_ino` in `struct statx`.

# The inode number of the file at the `path`, or 0 if there is no such file. On Linux, this asks only for what the
# kernel already knows (`AT_STATX_DONT_SYNC`). A plain `stat` of a file on NFS with dirty pages first writes all of them
# to the server.
function file_inode(path::AbstractString)::UInt64
    @static if Sys.islinux()
        buffer = Vector{UInt8}(undef, STATX_BUFFER_SIZE)
        result = ccall(
            :statx,
            Cint,
            (Cint, Cstring, Cint, Cuint, Ptr{UInt8}),
            AT_FDCWD,
            path,
            AT_STATX_DONT_SYNC,
            STATX_INO,
            buffer,
        )
        if result != 0
            return UInt64(0)
        end
        return GC.@preserve buffer unsafe_load(Ptr{UInt64}(pointer(buffer) + STATX_INO_OFFSET))
    else
        return stat(path).inode
    end
end

end
