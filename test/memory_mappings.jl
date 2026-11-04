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

nested_test("memory_mappings") do
    path = joinpath(mktempdir(), "values.bin")
    write(path, collect(Float64, 1:1000))

    nested_test("a vector at an offset") do
        vector = mmap_with_small_pages(path, Vector{Float64}, 100, 24)
        @test vector == collect(Float64, 4:103)
        @test mapped_path_at(UInt(pointer(vector))) == realpath(path)
        @test mapped_path_at(0) == ""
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

    nested_test("reserved") do
        grown_path = joinpath(mktempdir(), "grown.bin")
        write(grown_path, collect(UInt8, 1:100))
        open(grown_path, "r+") do io
            bytes = mmap_with_small_pages(io, Vector{UInt8}, 100; reserved_bytes = 1 << 20)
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
end
