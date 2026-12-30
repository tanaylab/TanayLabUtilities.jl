# The memory of all the entries of a `vector` (see `stored_entries_memory`).
function whole_vector_memory(vector::AbstractVector)::StoredMemory
    return StoredMemory(Ptr{UInt8}(pointer(vector)), length(vector) * sizeof(eltype(vector)))
end

# The `VmFlags` line of the mapping in `/proc/self/smaps` that contains the `address`.
function vm_flags_at(address::Ptr)::String
    is_in_mapping = false
    for line in eachline("/proc/self/smaps")
        range_match = match(r"^([0-9a-f]+)-([0-9a-f]+) ", line)
        if range_match !== nothing
            is_in_mapping =
                parse(UInt, range_match[1]; base = 16) <= UInt(address) < parse(UInt, range_match[2]; base = 16)
        elseif is_in_mapping && startswith(line, "VmFlags:")
            return line
        end
    end
    return ""  # UNTESTED
end

# The path of the file mapped at the `address`, by `/proc/self/maps`, or the empty string if none is.
function mapped_path_at(address::Integer)::String
    for line in eachline("/proc/self/maps")
        fields = split(line)
        first_address, last_address = parse.(UInt, split(fields[1], "-"); base = 16)
        if first_address <= address < last_address
            return length(fields) >= 6 ? fields[6] : ""
        end
    end
    return ""
end

function mapped_address_of_dropped_array(path::AbstractString)::UInt
    array = mmap_with_small_pages(path, Vector{Float64}, 10)
    return UInt(pointer(array))
end

# The held stream of the file this process wrote at the `path`, or `nothing` if it isn't held.
function held_stream(path::AbstractString)::Maybe{IOStream}
    return get(TanayLabUtilities.MemoryMappings.WRITTEN_FD_CACHE, abspath(path), nothing)
end

# Write the file at the `path` out and drop its pages from the page cache (the file must be on a block device).
function evict_file_pages(path::AbstractString)::Nothing
    open(path, "r") do io
        descriptor = Base.cconvert(Cint, fd(io))
        @assert ccall(:fsync, Cint, (Cint,), descriptor) == 0
        POSIX_FADV_DONTNEED = Cint(4)
        @assert ccall(:posix_fadvise, Cint, (Cint, Int64, Int64, Cint), descriptor, 0, 0, POSIX_FADV_DONTNEED) == 0
        return nothing
    end
    return nothing
end

# The number of pages of the memory of the `array`, and how many of them are in the page cache, by `mincore`.
function resident_pages(array::Array)::Tuple{Int, Int}
    page_bytes = Int(ccall(:getpagesize, Cint, ()))
    address = UInt(pointer(array))
    first_page_address = address - address % page_bytes
    n_pages = cld(Int(address - first_page_address) + sizeof(array), page_bytes)
    residency = Vector{UInt8}(undef, n_pages)
    @assert ccall(
        :mincore,
        Cint,
        (Ptr{Cvoid}, Csize_t, Ptr{UInt8}),
        Ptr{Cvoid}(first_page_address),
        n_pages * page_bytes,
        residency,
    ) == 0
    return (n_pages, count(byte -> byte & 0x01 != 0, residency))
end

# Map a fresh copy of the `values` whose pages aren't in the page cache.
function mapped_evicted_vector(directory::AbstractString, name::AbstractString, values::Vector{T})::Vector{T} where {T}
    path = joinpath(directory, name)
    write(path, values)
    evict_file_pages(path)
    vector = mmap_with_small_pages(path, Vector{T})
    n_pages, n_resident_pages = resident_pages(vector)
    @assert n_resident_pages < n_pages
    return vector
end

function check_new_mapped_file(directory::AbstractString; is_reported_hole::Maybe{Bool} = nothing)::Nothing
    path = joinpath(directory, "new.bin")
    write(path, collect(UInt8, 1:100))
    TanayLabUtilities.MemoryMappings.IS_REPORTED_HOLE_OVERRIDE[] = is_reported_hole
    matrix = try
        mmap_new_file_with_small_pages(path, Matrix{Float32}, (2, 3))
    finally
        TanayLabUtilities.MemoryMappings.IS_REPORTED_HOLE_OVERRIDE[] = nothing
    end
    # Written zeros are data.
    @test TanayLabUtilities.MemoryMappings.is_reported_hole(held_stream(path)) == (is_reported_hole !== false)
    @test matrix == zeros(Float32, 2, 3)
    matrix .= Float32[1 3 5; 2 4 6]
    sync_in_background(path)
    wait_for_background_syncs()
    @test reinterpret(Float32, read(path)) == Float32.(1:6)
    @test mmap_with_small_pages(path, Matrix{Float32}, (2, 3)) == Float32[1 3 5; 2 4 6]
    release_written_files(path)
    @test held_stream(path) === nothing
    return nothing
end

nested_test("memory_mappings") do
    path = joinpath(mktempdir(), "values.bin")
    write(path, collect(Float64, 1:1000))

    nested_test("available_memory_bytes") do
        @test 0 < available_memory_bytes() <= Sys.total_memory()
    end

    nested_test("a vector at an offset") do
        vector = mmap_with_small_pages(path, Vector{Float64}, 100, 24)
        @test vector == collect(Float64, 4:103)
        @test mapped_path_at(UInt(pointer(vector))) == realpath(path)
        @test isempty(mapped_path_at(0))
        @test occursin(" nh", vm_flags_at(pointer(vector)))
    end

    nested_test("a writable matrix") do
        matrix = mmap_with_small_pages(path, Matrix{Float64}, (10, 20); mode = "r+")
        @test matrix[3, 2] == 13
        matrix[3, 2] = -13
        finalize(matrix)
        @test reinterpret(Float64, read(path, 13 * 8))[13] == -13
        return mmap_with_small_pages(path, Matrix{Float64}, (10, 20); mode = "r+")[3, 2] = 13
    end

    nested_test("sections of an open file") do
        open(path, "r") do io
            first = mmap_with_small_pages(io, Vector{Float64}, 10)
            second = mmap_with_small_pages(io, Vector{Float64}, 10, 8000 - 80)
            @test first == collect(Float64, 1:10)
            @test second == collect(Float64, 991:1000)
            borrowed_io = Base.fdio(Int(Base.cconvert(Cint, fd(io))))
            @test mmap_with_small_pages(borrowed_io, Vector{Float64}, 2, 16) == [3.0, 4.0]
            return nothing
        end
    end

    nested_test("the rest of the file") do
        @test length(mmap_with_small_pages(path, Vector{UInt8})) == 8000
        @test mmap_with_small_pages(path, Vector{Float64}, nothing, 7984) == [999.0, 1000.0]
    end

    nested_test("no elements") do
        @test length(mmap_with_small_pages(path, Vector{Float64}, 0)) == 0
    end

    nested_test("past the end") do
        @test_throws "past the end of the file" mmap_with_small_pages(path, Vector{Float64}, 1000, 8)
    end

    nested_test("collected") do
        address = mapped_address_of_dropped_array(path)
        GC.gc()
        GC.gc()
        @test mapped_path_at(address) != realpath(path)
    end

    nested_test("read into memory") do
        vector = read_file_with_cached_pages(path, Vector{Float64})
        @test vector == collect(Float64, 1:1000)
        @test mapped_path_at(UInt(pointer(vector))) != realpath(path)
        @test read_file_with_cached_pages(path, Matrix{Float64}, (10, 20)) == reshape(collect(Float64, 1:200), 10, 20)
        @test length(read_file_with_cached_pages(path, Vector{Float64}, 0)) == 0
        @test_throws "past the end of the file" read_file_with_cached_pages(path, Vector{Float64}, 1001)
    end

    nested_test("reserved") do
        grown_path = joinpath(mktempdir(), "grown.bin")
        write(grown_path, collect(UInt8, 1:100))
        open(grown_path, "r+") do io
            bytes = mmap_with_small_pages(io, Vector{UInt8}, 100; reserved_kb = 1 << 10)
            @test length(bytes) == 1 << 20
            @test bytes[1:100] == collect(UInt8, 1:100)
            @test occursin(" nh", vm_flags_at(pointer(bytes)))
            seekend(io)
            write(io, collect(UInt8, 101:150))
            flush(io)
            remap_with_small_pages!(bytes, io, 150)
            @test bytes[101:150] == collect(UInt8, 101:150)
            @test occursin(" nh", vm_flags_at(pointer(bytes)))
            bytes[150] = 0
            finalize(bytes)
            return nothing
        end
        @test read(grown_path)[150] == 0
    end

    nested_test("written with cached pages") do
        written_path = joinpath(mktempdir(), "written.bin")
        write(written_path, collect(UInt8, 1:100))
        write_file_with_cached_pages(written_path, Float32[1 3; 2 4])
        wait_for_background_syncs()
        @test held_stream(written_path) !== nothing
        @test reinterpret(Float32, read(written_path)) == Float32[1, 2, 3, 4]

        nested_test("read into memory") do
            @test held_stream(written_path) !== nothing
            @test read_file_with_cached_pages(written_path, Vector{Float32}) == Float32[1, 2, 3, 4]
        end

        nested_test("read only") do
            vector = mmap_with_small_pages(written_path, Vector{Float32})
            @test vector == Float32[1, 2, 3, 4]
            @test !occursin(" wr", vm_flags_at(pointer(vector)))
        end

        nested_test("writable") do
            vector = mmap_with_small_pages(written_path, Vector{Float32}; mode = "r+")
            @test occursin(" wr", vm_flags_at(pointer(vector)))
            vector[2] = 5
            release_written_files(written_path)
            @test held_stream(written_path) === nothing
            @test reinterpret(Float32, read(written_path)) == Float32[1, 5, 3, 4]
        end

        nested_test("rewritten") do
            write_file_with_cached_pages(written_path, Float32[])
            wait_for_background_syncs()
            @test filesize(written_path) == 0
            release_written_files(written_path)
            @test held_stream(written_path) === nothing
        end

        # A `BitArray` is written one byte per element, like a `Vector{Bool}`, not as its packed bits.
        nested_test("bits") do
            write_file_with_cached_pages(written_path, BitVector([true, false, true, true]))
            wait_for_background_syncs()
            @test read(written_path) == UInt8[1, 0, 1, 1]
            release_written_files(written_path)
            @test held_stream(written_path) === nothing
        end
    end

    nested_test("released directory") do
        directory = mktempdir()
        mkpath(joinpath(directory, "sub"))
        first_path = joinpath(directory, "first.bin")
        second_path = joinpath(directory, "sub", "second.bin")
        other_path = joinpath(directory * "_other", "other.bin")
        mkpath(dirname(other_path))
        write_file_with_cached_pages(first_path, UInt8[1])
        write_file_with_cached_pages(second_path, UInt8[2])
        write_file_with_cached_pages(other_path, UInt8[3])

        nested_test("released") do
            release_written_files(directory)
            @test held_stream(first_path) === nothing
            @test held_stream(second_path) === nothing
            @test held_stream(other_path) !== nothing
            release_written_files(other_path)
            @test held_stream(other_path) === nothing
        end

        nested_test("removed") do
            remove_written_files(directory; recursive = true)
            @test !ispath(directory)
            @test held_stream(first_path) === nothing
            @test held_stream(second_path) === nothing
            remove_written_files(other_path)
            @test !ispath(other_path)
            @test held_stream(other_path) === nothing
        end
    end

    nested_test("new mapped file") do
        nested_test("reported hole") do
            nested_test("disk") do
                return check_new_mapped_file(mktempdir())
            end

            nested_test("memory") do
                return check_new_mapped_file(mktempdir("/dev/shm"))
            end
        end

        nested_test("written zeros") do
            return check_new_mapped_file(mktempdir(); is_reported_hole = false)
        end

        nested_test("data") do
            path = joinpath(mktempdir(), "data.bin")
            write(path, collect(UInt8, 1:100))
            open(path, "r") do io
                @test !TanayLabUtilities.MemoryMappings.is_reported_hole(io)
                return nothing
            end
        end

        nested_test("no elements") do
            empty_path = joinpath(mktempdir(), "empty.bin")
            vector = mmap_new_file_with_small_pages(empty_path, Vector{Float32}, 0)
            @test length(vector) == 0
            sync_in_background(empty_path)
            wait_for_background_syncs()
            @test filesize(empty_path) == 0
            release_written_files(empty_path)
            @test held_stream(empty_path) === nothing
        end
    end

    nested_test("not held") do
        not_held_path = joinpath(mktempdir(), "not_held.bin")
        write(not_held_path, UInt8[1])
        sync_in_background(not_held_path)
        release_written_files(not_held_path)
        wait_for_background_syncs()
        @test mmap_with_small_pages(not_held_path, Vector{UInt8}) == UInt8[1]
    end

    nested_test("failed sync") do
        failed_path = joinpath(mktempdir(), "failed.bin")
        lock(TanayLabUtilities.MemoryMappings.WRITTEN_FD_CACHE_LOCK) do
            TanayLabUtilities.MemoryMappings.WRITTEN_FD_CACHE[abspath(failed_path)] = Base.fdio(failed_path, 999_999)
            return nothing
        end
        @test_logs (:error, r"writing the file: .*failed.bin failed: Bad file descriptor") begin
            sync_in_background(failed_path)
            @test_throws "failed.bin failed: Bad file descriptor" wait_for_background_syncs()
        end
        @test_throws "failed.bin failed: Bad file descriptor" mmap_with_small_pages(failed_path, Vector{UInt8})
        @test_throws "failed.bin failed: Bad file descriptor" read_file_with_cached_pages(failed_path, Vector{UInt8})
        @test_logs (:error, r"writing the file: .*failed.bin failed: Bad file descriptor") begin
            release_written_files(failed_path)
        end
        write_file_with_cached_pages(failed_path, UInt8[7])
        wait_for_background_syncs()
        @test mmap_with_small_pages(failed_path, Vector{UInt8}) == UInt8[7]
        return release_written_files(failed_path)
    end

    nested_test("touched entries") do
        directory = mktempdir()
        touch_mapped_entries = TanayLabUtilities.MemoryMappings.touch_mapped_entries

        nested_test("range") do
            vector = mapped_evicted_vector(directory, "range.bin", collect(Float64, 1:(256 * 1024)))
            entries = (64 * 1024 + 1):(192 * 1024)
            touch_mapped_entries(vector, entries)
            GC.@preserve vector begin
                section = Base.unsafe_wrap(Array, pointer(vector, first(entries)), length(entries))
                n_pages, n_resident_pages = resident_pages(section)
                @test n_resident_pages == n_pages
            end
        end

        nested_test("other") do
            vector = mapped_evicted_vector(directory, "other.bin", collect(Float64, 1:(256 * 1024)))
            touch_mapped_entries(view(vector, 1:2:length(vector)), 1:(64 * 1024))
            n_pages, n_resident_pages = resident_pages(vector)
            @test n_resident_pages < n_pages
        end

        nested_test("too large") do
            @test TanayLabUtilities.MemoryMappings.is_small_enough_to_be_resident(0)
            @test !TanayLabUtilities.MemoryMappings.is_small_enough_to_be_resident(typemax(Int))
        end
    end

    nested_test("prefetched stored entries") do
        directory = mktempdir()

        nested_test("populated by the waiters") do
            with_prefetch_overrides() do
                vector = mapped_evicted_vector(directory, "waiters.bin", collect(Float64, 1:(256 * 1024)))
                with_stored_entries_prefetch(vector) do prefetch
                    sleep(0.5)
                    @test (@atomic prefetch.n_populated_entries) == 0
                    wait_for_stored_entries(prefetch, length(vector))
                    return nothing
                end
                n_pages, n_resident_pages = resident_pages(vector)
                @test n_resident_pages == n_pages
            end
        end

        nested_test("advised ahead") do
            n_pieces_ahead = 16
            with_prefetch_overrides(; n_pieces_ahead) do
                vector = mapped_evicted_vector(directory, "advised.bin", collect(Float64, 1:(256 * 1024)))
                with_stored_entries_prefetch(vector) do prefetch
                    n_entries_per_piece = prefetch.n_entries_per_piece
                    n_entries_per_batch = 4 * n_entries_per_piece
                    n_entries_ahead = n_pieces_ahead * n_entries_per_piece
                    @test prefetch.n_advised_entries == n_entries_per_batch
                    is_ahead_reached = false
                    for piece_index in 1:cld(length(vector), n_entries_per_piece)
                        last_entry = min(length(vector), piece_index * n_entries_per_piece)
                        wait_for_stored_entries(prefetch, last_entry)
                        n_populated_entries = @atomic prefetch.n_populated_entries
                        @test prefetch.n_advised_entries >= n_populated_entries
                        @test prefetch.n_advised_entries < n_populated_entries + n_entries_ahead + n_entries_per_batch
                        if prefetch.n_advised_entries >= min(length(vector), n_populated_entries + n_entries_ahead)
                            is_ahead_reached = true
                        end
                    end
                    @test is_ahead_reached
                    @test prefetch.n_advised_entries == length(vector)
                    return nothing
                end
            end
        end

        nested_test("workers") do
            with_prefetch_overrides() do
                n_rows = 64
                n_columns = 4 * 1024
                values = collect(Float64, 1:(n_rows * n_columns))
                vector = mapped_evicted_vector(directory, "workers.bin", values)
                matrix = reshape(vector, n_rows, n_columns)
                sum_per_column = zeros(Float64, n_columns)
                with_stored_entries_prefetch(matrix) do prefetch
                    parallel_loop_wo_rng(1:n_columns; name = "prefetched columns") do column_index
                        wait_for_stored_entries(prefetch, column_index * n_rows)
                        sum_per_column[column_index] = sum(view(matrix, :, column_index))
                        return nothing
                    end
                    return nothing
                end
                @test sum_per_column == vec(sum(reshape(values, n_rows, n_columns); dims = 1))
                n_pages, n_resident_pages = resident_pages(vector)
                @test n_resident_pages == n_pages
            end
        end

        nested_test("sparse") do
            with_prefetch_overrides() do
                n_columns = 64 * 1024
                colptr = collect(Int64, 1:(n_columns + 1))
                rowval = mapped_evicted_vector(directory, "sparse_rowval.bin", ones(Int64, n_columns))
                nzval = mapped_evicted_vector(directory, "sparse_nzval.bin", collect(Float64, 1:n_columns))
                matrix = SparseMatrixCSC(1, n_columns, colptr, rowval, nzval)
                with_stored_entries_prefetch(matrix) do prefetch
                    wait_for_stored_entries(prefetch, n_columns)
                    return nothing
                end
                for vector in (rowval, nzval)
                    n_pages, n_resident_pages = resident_pages(vector)
                    @test n_resident_pages == n_pages
                end
            end
        end

        nested_test("wrapped") do
            matrix = SparseMatrixCSC(1, 2, [1, 2, 3], [1, 1], [1.0, 2.0])
            memory = stored_entries_memory(ReadOnlyArray(NamedArray(matrix)), 1:2)
            @test length(memory) == 2
            @test memory[1] == whole_vector_memory(rowvals(matrix))
            @test memory[2] == whole_vector_memory(nonzeros(matrix))
            @test memory[2].n_bytes == 2 * sizeof(Float64)
        end

        nested_test("resident") do
            with_prefetch_overrides() do
                vector = collect(Float64, 1:(256 * 1024))
                GC.@preserve vector begin
                    @test TanayLabUtilities.MemoryMappings.is_memory_resident(whole_vector_memory(vector))
                end
                with_stored_entries_prefetch(vector) do prefetch
                    wait_for_stored_entries(prefetch, length(vector))
                    @test prefetch.n_populated_entries == length(vector)
                    return nothing
                end
            end
        end

        nested_test("stopped") do
            with_prefetch_overrides() do
                vector = mapped_evicted_vector(directory, "stopped.bin", collect(Float64, 1:(256 * 1024)))
                stopped_prefetch = nothing
                @test_throws "thrown" with_stored_entries_prefetch(vector) do prefetch
                    stopped_prefetch = prefetch
                    error("thrown")
                    return nothing
                end
                @test stopped_prefetch.is_stopped
                return wait_for_stored_entries(stopped_prefetch, length(vector))
            end
        end

        nested_test("columns") do
            with_prefetch_overrides(; piece_bytes = 8 * 1024) do
                n_rows = 1024
                n_columns = 64
                vector = mapped_evicted_vector(directory, "columns.bin", collect(Float64, 1:(n_rows * n_columns)))
                matrix = reshape(vector, n_rows, n_columns)
                with_stored_entries_prefetch(matrix; columns = [64, 2, 3, 63]) do prefetch
                    @test prefetch.first_entry_per_range == [n_rows + 1, 62 * n_rows + 1]
                    @test prefetch.n_entries == 4 * n_rows
                    wait_for_stored_entries(prefetch, 10 * n_rows)
                    @test prefetch.n_populated_entries >= 2 * n_rows
                    wait_for_stored_entries(prefetch, n_columns * n_rows)
                    @test prefetch.n_populated_entries == 4 * n_rows
                    return nothing
                end
            end
        end

        nested_test("no covered entries") do
            with_prefetch_overrides(; piece_bytes = 16) do
                matrix = SparseMatrixCSC(2, 4, [1, 3, 3, 3, 5], [1, 2, 1, 2], [1.0, 2.0, 3.0, 4.0])
                for columns in (Int[], 1:0, 2:3, [3, 2])
                    with_stored_entries_prefetch(matrix; columns) do prefetch
                        @test prefetch === nothing
                        return nothing
                    end
                end
                with_stored_entries_prefetch(matrix; columns = [4]) do prefetch
                    @test prefetch.n_entries == 2
                    wait_for_stored_entries(prefetch, 2)
                    wait_for_stored_entries(prefetch, 4)
                    @test prefetch.n_populated_entries == 2
                    return nothing
                end
            end
        end

        nested_test("in a parallel loop") do
            with_prefetch_overrides() do
                vector = collect(Float64, 1:(256 * 1024))
                is_prefetched_per_position = zeros(Bool, 2)
                parallel_loop_wo_rng(1:2; name = "prefetches") do position
                    with_stored_entries_prefetch(vector) do prefetch
                        is_prefetched_per_position[position] = prefetch !== nothing
                        wait_for_stored_entries(prefetch, length(vector))
                        return nothing
                    end
                    return nothing
                end
                @test !any(is_prefetched_per_position)
            end
        end

        nested_test("strings") do
            strings = fill("a", 2, 3)
            @test isempty(stored_entries_memory(strings, 1:6))
            @test plain_array(strings) === strings
            sparse_strings = SparseMatrixCSC(2, 3, [1, 2, 3, 4], [1, 2, 1], ["a", "b", "c"])
            memory = stored_entries_memory(sparse_strings, 1:3)
            @test length(memory) == 1
            @test memory[1] == whole_vector_memory(rowvals(sparse_strings))
        end

        nested_test("no memory") do
            vector = collect(Float64, 1:10)
            @test isempty(stored_entries_memory(view(vector, 1:2:10), 1:5))
            with_stored_entries_prefetch(view(vector, 1:2:10)) do prefetch
                @test prefetch === nothing
                wait_for_stored_entries(prefetch, 5)
                return nothing
            end
            with_stored_entries_prefetch(Float64[]) do prefetch
                @test prefetch === nothing
                return nothing
            end
        end

        nested_test("nested prefetches") do
            with_prefetch_overrides() do
                first_vector = mapped_evicted_vector(directory, "first.bin", collect(Float64, 1:(4 * 1024 * 1024)))
                second_vector = mapped_evicted_vector(directory, "second.bin", collect(Float64, 1:(4 * 1024 * 1024)))
                with_stored_entries_prefetch(first_vector) do first_prefetch
                    with_stored_entries_prefetch(second_vector) do second_prefetch
                        wait_for_stored_entries(second_prefetch, 1)
                        @test (@atomic first_prefetch.n_populated_entries) < length(first_vector)
                        wait_for_stored_entries(second_prefetch, length(second_vector))
                        return nothing
                    end
                    wait_for_stored_entries(first_prefetch, length(first_vector))
                    return nothing
                end
            end
        end
    end

    nested_test("plain arrays are made resident") do
        directory = mktempdir()

        nested_test("vector") do
            with_prefetch_overrides() do
                vector = mapped_evicted_vector(directory, "vector.bin", collect(Float64, 1:(256 * 1024)))
                @test plain_array(vector) === vector
                n_pages, n_resident_pages = resident_pages(vector)
                @test n_resident_pages == n_pages
            end
        end

        nested_test("sparse") do
            with_prefetch_overrides() do
                n_columns = 64 * 1024
                colptr = mapped_evicted_vector(directory, "colptr.bin", collect(Int64, 1:(n_columns + 1)))
                rowval = mapped_evicted_vector(directory, "rowval.bin", ones(Int64, n_columns))
                nzval = mapped_evicted_vector(directory, "nzval.bin", collect(Float64, 1:n_columns))
                matrix = SparseMatrixCSC(1, n_columns, colptr, rowval, nzval)
                @test plain_array(matrix) === matrix
                for vector in (colptr, rowval, nzval)
                    n_pages, n_resident_pages = resident_pages(vector)
                    @test n_resident_pages == n_pages
                end
            end
        end

        nested_test("wrapped") do
            with_prefetch_overrides() do
                vector = mapped_evicted_vector(directory, "wrapped.bin", collect(Float64, 1:(256 * 1024)))
                @test plain_array(NamedArray(read_only_array(vector))) === vector
                n_pages, n_resident_pages = resident_pages(vector)
                @test n_resident_pages == n_pages
            end
        end

        nested_test("view with gaps") do
            with_prefetch_overrides() do
                # Larger than the readahead of a page fault (`read_ahead_kb` may be 4 MB).
                vector = mapped_evicted_vector(directory, "gaps.bin", collect(Float64, 1:(8 * 1024 * 1024)))
                matrix = reshape(vector, 1024, 8 * 1024)
                rows = view(matrix, 1:2, :)
                @test densify(rows) === rows
                n_pages, n_resident_pages = resident_pages(vector)
                @test n_resident_pages < n_pages / 2
            end
        end

        nested_test("columns of a view") do
            with_prefetch_overrides() do
                vector = mapped_evicted_vector(directory, "view.bin", collect(Float64, 1:(4 * 1024 * 1024)))
                matrix = reshape(vector, 1024, 4 * 1024)
                columns = view(matrix, :, 1:512)
                @test plain_array(columns) === columns
                n_pages, n_resident_pages = resident_pages(vector)
                @test n_pages / 8 <= n_resident_pages < n_pages / 2
            end
        end

        nested_test("too large") do
            with_prefetch_overrides() do
                vector = mapped_evicted_vector(directory, "large.bin", collect(Float64, 1:(256 * 1024)))
                TanayLabUtilities.MemoryMappings.AVAILABLE_MEMORY_BYTES_OVERRIDE[] = 1024
                try
                    @test_throws "too large to make resident" plain_array(vector)
                finally
                    TanayLabUtilities.MemoryMappings.AVAILABLE_MEMORY_BYTES_OVERRIDE[] = nothing
                end
                n_pages, n_resident_pages = resident_pages(vector)
                @test n_resident_pages < n_pages
            end
        end

        nested_test("column readers") do
            with_prefetch_overrides() do
                # Larger than the readahead of a page fault (`read_ahead_kb` may be 4 MB).
                vector = mapped_evicted_vector(directory, "readers.bin", collect(Float64, 1:(8 * 1024 * 1024)))
                matrix = reshape(vector, 64, 128 * 1024)
                column_reader = only(new_column_reader_per_worker(matrix; n_positions = 1))
                @test read_column(column_reader, 1) == collect(Float64, 1:64)
                n_pages, n_resident_pages = resident_pages(vector)
                @test n_resident_pages < n_pages / 2
            end
        end
    end
end
