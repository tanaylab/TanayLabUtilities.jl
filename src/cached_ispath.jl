"""
Speed up `stat` calls, avoiding going to the OS. This greatly speeds up operations when working with NFS data. It
assumes that all relevant filesystem modification operations are done through the API here. External modifications can
be supported by specifying a timeout, so that the actual filesystem will be queried eventually for fresh results.
"""
module CachedIsPath

using ConcurrentUtils
using Dates
using DataStructures

export cached_ispath
export report_created!
export report_deleted!
export report_modified!

using ..FlameTime
using ..MostlyReadWriteLocks
using ..Types

struct DirectoryFiles
    file_names::Set{String}
    fetched_at::DateTime
end

struct DirectoryRedirect
    real_directory::String
    fetched_at::DateTime
end

"""
How long to hold on to `ispath` results before going back to the OS and asking for an updated result.
This can be controlled by setting the `TLU_IS_PATH_CACHE_TIMEOUT` environment variable.

By default, this is set to a negative value, meaning we cache everything forever. This is fastest and works as long as
the code using [`cached_ispath`](@ref) also invokes [`report_modified!`](@ref) (for example, the `Daf` file system
`FilesDaf` format does this). If the code is designed to deal with external modifications to the file system, it should
contain additional calls to [`report_modified!`](@ref) to force refreshing the cache.

If this is zero then [`cached_ispath`](@ref) ignores the cache and simply calls `ispath`. This is slow (especially when
accessing network disks) but is "safest" as we will always return the correct answer regardless of anything. This is
provided as a failsafe method for disabling the mechanism.

Otherwise this can be set to the number of seconds to hold cache entries for. A low value (a few seconds) will
significantly improve performance while still allowing multiple processes to (eventually) react to external changes to
the file system. This is provided for completeness.
"""
IS_PATH_CACHE_TIMEOUT::Float64 = -1

const IS_PATH_CACHE_LOCK = MostlyReadWriteLock()

const IS_PATH_CACHE_DICT = SortedDict{String, Union{DirectoryFiles, DirectoryRedirect}}()

# The real directory of each directory path, once it was resolved, so each path is resolved only once.
const REAL_DIRECTORY_PER_DIRECTORY = Dict{String, String}()

# The number of reports so far. A directory listing read while a report happened isn't cached, since it may be stale.
const REPORTS_COUNT = Threads.Atomic{Int}(0)

function __init__()::Nothing
    timeout = get(ENV, "TLU_IS_PATH_CACHE_TIMEOUT", nothing)
    if timeout !== nothing
        global IS_PATH_CACHE_TIMEOUT  # UNTESTED
        IS_PATH_CACHE_TIMEOUT = parse(Float64, timeout)  # UNTESTED
    end
    if IS_PATH_CACHE_TIMEOUT > 0
        @info "Will cache ispath data for $(IS_PATH_CACHE_TIMEOUT) seconds"  # UNTESTED
    elseif IS_PATH_CACHE_TIMEOUT < 0
        @info "Will cache ispath data forever"
    end
    return nothing
end

function normalize_path(path::AbstractString)::String
    if path == "/"
        return String(path)
    else
        return abspath(rstrip(path, '/'))
    end
end

function resolve_realpath(path::AbstractString)::String
    current = path
    while true
        try
            resolved = realpath(current)
            if current === path
                return resolved
            end
            return resolved * SubString(path, ncodeunits(current) + 1)
        catch
            current = dirname(current)
        end
    end
end

function collect_subtree!(to_delete::Vector{String}, path::AbstractString)::Nothing
    prefix = path * "/"
    token = searchsortedfirst(IS_PATH_CACHE_DICT, prefix)
    while token !== pastendsemitoken(IS_PATH_CACHE_DICT)
        key = deref_key((IS_PATH_CACHE_DICT, token))
        if !startswith(key, prefix)
            break
        end
        push!(to_delete, key)  # UNTESTED
        token = advance((IS_PATH_CACHE_DICT, token))  # UNTESTED
    end
    return nothing
end

"""
    report_modified!(path::AbstractString)::Nothing

Report that the specified file or directory was modified in some way, so delete all relevant cached data. This includes
the list of files in the containing directory; if a directory is modified, all the cached data data for all its
sub-directories is deleted as well. This is meant for forcing a refresh after changes made outside the code that uses
the cache. Code that knows it created or deleted a path should call [`report_created!`](@ref) or
[`report_deleted!`](@ref) instead, which keep the list of files in the containing directory, so it isn't read again.
"""
function report_modified!(path::AbstractString)::Nothing
    path = normalize_path(path)
    @debug "report_modified! $(path)"
    real_path = path == "/" ? path : joinpath(real_directory_of(dirname(path)), basename(path))
    lock(IS_PATH_CACHE_LOCK) do
        Threads.atomic_add!(REPORTS_COUNT, 1)
        delete_cached_subtrees!(String[dirname(path), path, dirname(real_path), real_path])
        return nothing
    end
    return nothing
end

"""
    report_created!(path::AbstractString)::Nothing

Report that the specified file or directory was created, or rewritten in place. If the list of files in the containing
directory is cached, the name is added to it, instead of the list being read again. On a network file system, reading a
directory waits behind any data still being sent to the server.
"""
function report_created!(path::AbstractString)::Nothing
    @debug "report_created! $(path)"
    report_entry_change!(path) do file_names, name
        push!(file_names, name)
        return nothing
    end
    return nothing
end

"""
    report_deleted!(path::AbstractString)::Nothing

Report that the specified file or directory was deleted. If the list of files in the containing directory is cached, the
name is removed from it, instead of the list being read again. If a directory is deleted, all the cached data for it and
its sub-directories is deleted as well.
"""
function report_deleted!(path::AbstractString)::Nothing
    @debug "report_deleted! $(path)"
    report_entry_change!(path) do file_names, name
        delete!(file_names, name)
        return nothing
    end
    return nothing
end

# Report a change of the entry at the `path` in its directory. If the list of files in the directory is cached,
# `update!` changes it in place, given the entry's name. The list is only read under the lock, so this is safe, and it
# doesn't copy the list. All the cached data of the entry itself is deleted.
function report_entry_change!(update!::Function, path::AbstractString)::Nothing
    path = normalize_path(path)
    if path == "/"
        # The root is not an entry of any directory.
        return nothing
    end
    name = basename(path)
    real_directory = real_directory_of(dirname(path))
    lock(IS_PATH_CACHE_LOCK) do
        Threads.atomic_add!(REPORTS_COUNT, 1)
        entry = get(IS_PATH_CACHE_DICT, real_directory, nothing)
        if entry isa DirectoryFiles
            update!(entry.file_names, name)
        end
        delete_cached_subtrees!(String[path, joinpath(real_directory, name)])
        return nothing
    end
    return nothing
end

# The real directory of the `directory` path. It is resolved only the first time it is needed.
function real_directory_of(directory::AbstractString)::String
    known_real_directory = lock_read(IS_PATH_CACHE_LOCK) do
        return get(REAL_DIRECTORY_PER_DIRECTORY, directory, nothing)
    end
    if known_real_directory !== nothing
        return known_real_directory
    end
    real_directory = resolve_realpath(directory)
    lock(IS_PATH_CACHE_LOCK) do
        REAL_DIRECTORY_PER_DIRECTORY[directory] = real_directory
        return nothing
    end
    return real_directory
end

# Delete all the cached data of each of the paths `to_delete` and of everything under it, following directory redirects.
function delete_cached_subtrees!(to_delete::Vector{String})::Nothing
    index = 0
    while index < length(to_delete)
        index += 1
        key = to_delete[index]
        collect_subtree!(to_delete, key)
        entry = get(IS_PATH_CACHE_DICT, key, nothing)
        if entry isa DirectoryRedirect
            push!(to_delete, entry.real_directory)
            collect_subtree!(to_delete, entry.real_directory)
        end
    end

    for key in to_delete
        delete!(IS_PATH_CACHE_DICT, key)
        @debug "- delete! $(key)"
    end

    for directory in collect(keys(REAL_DIRECTORY_PER_DIRECTORY))
        if any(deleted -> directory == deleted || startswith(directory, deleted * "/"), to_delete)
            delete!(REAL_DIRECTORY_PER_DIRECTORY, directory)
        end
    end

    return nothing
end

# Whether the `directory` has an entry called `name`. If the list of files in the directory is cached, this looks the
# name up in it. Otherwise it reads the directory, and caches its list of files. The reports change a cached list in
# place, so it is only read under the lock.
function is_cached_directory_entry(directory::AbstractString, name::AbstractString)::Bool
    @assert IS_PATH_CACHE_TIMEOUT != 0

    is_cached, is_entry, readdir_target = lock_read(IS_PATH_CACHE_LOCK) do
        target = directory
        entry = get(IS_PATH_CACHE_DICT, target, nothing)
        while entry isa DirectoryRedirect
            if IS_PATH_CACHE_TIMEOUT > 0 && (now() - entry.fetched_at).value / 1000.0 >= IS_PATH_CACHE_TIMEOUT
                return (false, false, target)  # UNTESTED
            end
            target = entry.real_directory
            entry = get(IS_PATH_CACHE_DICT, target, nothing)
        end
        if entry isa DirectoryFiles
            if IS_PATH_CACHE_TIMEOUT < 0 || (now() - entry.fetched_at).value / 1000.0 < IS_PATH_CACHE_TIMEOUT
                return (true, name in entry.file_names, target)
            end
        end
        return (false, false, target)
    end

    if is_cached
        return is_entry
    end

    # Only reading the directory is timed. A cached list is a lookup, which costs less than timing it.
    return flame_timed("cached_readdir") do
        fetched_at = now()
        reports_count = REPORTS_COUNT[]
        real_directory = resolve_realpath(readdir_target)
        file_names = try
            Set(readdir(real_directory))
        catch exception
            if exception isa Base.IOError && exception.code in (Base.UV_ENOENT, Base.UV_ENOTDIR)
                # As in `ispath`, nothing is under a missing directory or under a file. This isn't cached.
                return false
            else
                rethrow()  # UNTESTED
            end
        end
        is_listed = name in file_names

        lock(IS_PATH_CACHE_LOCK) do
            if REPORTS_COUNT[] != reports_count
                return nothing  # UNTESTED
            end
            REAL_DIRECTORY_PER_DIRECTORY[directory] = real_directory
            if real_directory != directory
                IS_PATH_CACHE_DICT[directory] = DirectoryRedirect(real_directory, fetched_at)
                @debug "cached_readdir redirect $(directory) -> $(real_directory)"

                if readdir_target != directory
                    IS_PATH_CACHE_DICT[readdir_target] = DirectoryRedirect(real_directory, fetched_at)
                    @debug "cached_readdir redirect $(readdir_target) -> $(real_directory)"
                end
            end

            IS_PATH_CACHE_DICT[real_directory] = DirectoryFiles(file_names, fetched_at)
            return nothing
        end
        return is_listed
    end
end

"""
    cached_ispath(path::AbstractString)::Bool

Same as `ispath`, except that if less than [`IS_PATH_CACHE_TIMEOUT`](@ref) has passed since the last time
`cached_ispath` was called for the same path, we reuse the result. If [`IS_PATH_CACHE_TIMEOUT`](@ref) is zero, this
ignores the cache and simply calls `ispath`. If [`IS_PATH_CACHE_TIMEOUT`](@ref) is negative, we always return the cached
result.
"""
function cached_ispath(path::AbstractString)::Bool
    if IS_PATH_CACHE_TIMEOUT == 0
        return ispath(path)  # UNTESTED
    else
        path = normalize_path(path)
        if path == "/"
            # The root is not an entry of any directory, and it always exists.
            return true
        end
        result = is_cached_directory_entry(dirname(path), basename(path))
        @debug "cached_ispath $(result) $(path)"
        return result
    end
end

end # module
